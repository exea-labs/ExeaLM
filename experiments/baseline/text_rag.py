"""The baseline every later stage of the library architecture must beat (docs/library_architecture.md, order, step 1):
the strongest cheap text search we can run without training anything, with the model's weights left as they are.

    1. E5-large-v2 ranks the question's candidate paragraphs; its top 50 go on.
    2. A cross-encoder (BAAI/bge-reranker-v2-m3, Chen et al., 2024) reads the question with each of the 50 and orders
       them. A cross-encoder reads the question and the paragraph together, so it judges relevance better than
       comparing two separately computed vectors, at the cost of one pass per paragraph.
    3. The top 5 go before the question as text, filling the two windows the model reads: our models keep about 90%
       of what they read one window back and nothing two windows back (results/expanse/README.md, section 27), so
       the evidence and the question together stay within two windows, with room for the answer to begin.
    4. Draft and search again (section 35): the model writes a one-line answer from that evidence; E5 and the
       cross-encoder search again for the question plus the draft, and the new order is fused with the first by
       reciprocal rank, so a wrong draft cannot steer far. Two rounds.

Arms, the evidence each answer is written from and scored with:
    none        no evidence
    e5_top3     E5's top 3 in one window (2,500 characters): the setting of sections 31 to 36
    e5_top5     E5's top 5 across two windows
    e5_draft1   e5_top5, then one round of draft and search again with E5 alone (fused with E5's first order)
    ce_top5     the cross-encoder's top 5 across two windows
    ce_draft1   ce_top5, then one round of draft and search again (E5's top 50 for the question and draft, the
                cross-encoder on those, fused with ce_top5's order)
    ce_draft2   a second round, from ce_draft1's evidence
    gold        the annotators' evidence, where a set has it: an upper bound

Measured, set by set:
    coverage    how often the gold paragraphs are in each ranking's top 3, 5, 10 and 20, and in what the model is
                given: any of them, and all of them (a multi-hop question needs every hop)
    accuracy    QASPER, HotpotQA, MuSiQue: token F1 and exact match of the generated answer (its first line, greedy)
                against the reference, with SQuAD's normalization (QASPER: the first annotator's answer, as
                indep_build.py's items hold it; MuSiQue: the answer or any of its aliases). PubMedQA: whether
                " Yes", " No" or " Maybe" is the likeliest start of the answer. Code: none here (pass@1 needs the
                tests run, a later step). Bits per byte of the reference answer for every set.
    time        seconds per question on one GPU, batched: query embedding, re-ranking and each generation a pipeline
                needs. Passage vectors are precomputed, as in a library index, so they are not counted.

The kill rule (docs/library_architecture.md): a later stage is kept only if it is at least 3 points more accurate than
this baseline, at no more than twice its time. "This baseline" is, set by set, the most accurate arm other than none
and gold (for code, the lowest bits), chosen on the same questions it is reported on. That choice favours the
baseline, so beating it is the harder test.

Pools (--pools name=path, several at once so each model loads once):
    paper     QASPER test with the paper in hand: the paper's paragraphs ($E/qasper_test_items.jsonl)
    hotpotqa  HotpotQA's distractor setting, validation (Yang et al., 2018): 10 paragraphs a question, 2 supporting
    musique   MuSiQue-Ans validation (Trivedi et al., 2022): 20 paragraphs a question, 2 to 4 supporting
    library   the library's general search (general_search.py's candidates): QASPER, PubMedQA, BigCodeBench, DS-1000

    python experiments/baseline/text_rag.py items --set hotpotqa --parquet $E/raw/hotpotqa_distractor_validation.parquet \\
        --n 1000 --out $E/hotpotqa_dev_items.jsonl                           # any environment with pyarrow
    python experiments/baseline/text_rag.py run --pools paper=$E/qasper_test_items.jsonl \\
        hotpotqa=$E/hotpotqa_dev_items.jsonl musique=$E/musique_dev_items.jsonl library=$E/general_cands.jsonl \\
        --per_set 400 --ckpts runs/ragpost_exealm_3b_v2 --out results/expanse/text_rag_3b.json \\
        --rows_out $E/text_rag_3b.jsonl                                      # the environment with transformers
"""
import argparse
import json
import math
import os
import random
import re
import string
import sys
import time
from collections import Counter

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "trm"))
sys.path.insert(0, os.path.join(HERE, "..", "external"))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from evidence_loop import drafts, head_of, load_ckpt, paired, pick, rrf  # noqa: E402
from exealm import MemoryContext  # noqa: E402

ARMS = ("none", "e5_top3", "e5_top5", "e5_draft1", "ce_top2", "ce_top3", "ce_top5", "ce_draft1", "ce_draft2", "gold")
SEARCHED = ARMS[1:-1]                       # the arms the baseline is chosen from
SETS = ("qasper_paper", "hotpotqa", "musique", "qasper", "pubmedqa", "bigcodebench", "ds1000", "scicode",
        "nq", "triviaqa", "popqa", "hotpot_open", "musique_open")            # the last five: odqa_items.py
CODE = ("bigcodebench", "ds1000", "scicode")
CHOICES = ("Yes", "No", "Maybe")
ONE_WINDOW = ("none", "e5_top3")            # generations timed apart from the longer two-window prompts
# searches, re-rankings and generations each pipeline needs, and the arms whose generations they are
COST = dict(none=(0, 0, ["none"]), e5_top3=(1, 0, ["e5_top3"]), e5_top5=(1, 0, ["e5_top5"]),
            e5_draft1=(2, 0, ["e5_top5", "e5_draft1"]), ce_top2=(1, 1, ["ce_top2"]), ce_top3=(1, 1, ["ce_top3"]),
            ce_top5=(1, 1, ["ce_top5"]),
            ce_draft1=(2, 2, ["ce_top5", "ce_draft1"]), ce_draft2=(3, 3, ["ce_top5", "ce_draft1", "ce_draft2"]))


# ---------------------------------------------------------------------------------------------------------- answers
def norm(s):
    """SQuAD's answer normalization: lower case, no punctuation, no articles, single spaces."""
    s = "".join(ch for ch in s.lower() if ch not in set(string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


def f1_em(pred, refs):
    """The best token F1 and exact match of pred against any reference."""
    best_f, best_e = 0.0, 0.0
    p = norm(pred).split()
    for ref in refs:
        g = norm(ref).split()
        e = float(p == g)
        if not p or not g:
            f = e
        else:
            n = sum((Counter(p) & Counter(g)).values())
            f = 0.0 if n == 0 else 2 * n / (len(p) + len(g))
        best_f, best_e = max(best_f, f), max(best_e, e)
    return best_f, best_e


# --------------------------------------------------------------------------------------------------------- evidence
def pack(paras, order, ntok, budget, k=5, floor=32):
    """Up to k paragraphs in order, within `budget` tokens (ntok(text) counts them, a blank line between paragraphs
    counted as one): [(index, text)], the last one cut to the tokens left if at least `floor` are. Best first."""
    kept, used = [], 0
    for i in order[:k]:
        left = budget - used
        if left < floor:
            break
        p = paras[i]
        n = ntok(p) + 1
        if n > left:
            p = cut_tokens(p, left - 1, ntok)
            n = left
        kept.append((int(i), p))
        used += n
    return kept


def cut_tokens(text, n, ntok):
    """The longest prefix of text, cut at a space, that ntok counts as at most n tokens (a binary search)."""
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if ntok(text[:mid]) <= n:
            lo = mid
        else:
            hi = mid - 1
    cut = text.rfind(" ", 0, lo)
    return text[:cut if cut > lo // 2 else lo]


def head(kept):
    """The text before the question: the best paragraph last, next to it."""
    return "".join(t + "\n\n" for _, t in reversed(kept))


def coverage(order, gold, ks=(3, 5, 10, 20)):
    """For each k: (any gold paragraph in the top k, all of them in the top k)."""
    return {k: (bool(gold & set(order[:k])), gold <= set(order[:k])) for k in ks}


def ce_orders(score, queries, rows, e5_orders, top=50):
    """Each row's order with the cross-encoder's order of E5's top `top` first, then the rest in E5's order.
    score(pairs) gives one score per (query, paragraph) pair; ties keep E5's order."""
    pairs, owner = [], []
    for i, r in enumerate(rows):
        for j in e5_orders[i][:top]:
            pairs.append((queries[i], r["paras"][j]))
            owner.append(i)
    s = score(pairs) if pairs else []
    out, at = [], 0
    for i in range(len(rows)):
        head_ = e5_orders[i][:top]
        sc = s[at:at + len(head_)]
        at += len(head_)
        ranked = [head_[j] for j in sorted(range(len(head_)), key=lambda j: -float(sc[j]))]
        out.append(ranked + list(e5_orders[i][top:]))
    return out


class Reranker:
    """A released cross-encoder through transformers: one relevance score per (query, paragraph) pair."""

    def __init__(self, name, dev):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.dev = dev
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            name, dtype=torch.float16 if dev.type == "cuda" else torch.float32).to(dev).eval()

    @torch.no_grad()
    def __call__(self, pairs, bs=128):
        order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]) + len(pairs[i][1]))
        out = np.empty(len(pairs), dtype=np.float32)
        for b in range(0, len(order), bs):
            idx = order[b:b + bs]
            enc = self.tok([pairs[i][0] for i in idx], [pairs[i][1] for i in idx], padding=True, truncation=True,
                           max_length=512, return_tensors="pt").to(self.dev)
            out[idx] = self.model(**enc).logits.view(-1).float().cpu().numpy()
        return out


# ---------------------------------------------------------------------------------------------------------- scoring
@torch.no_grad()
def score_text(model, tok, eot, text, cut, dev, choice_ids=None, window=512, max_tokens=4096):
    """evidence_loop.bits_ours (bits on the tokens that end after character `cut`, read window by window), and with
    choice_ids the log-probability of each of those tokens as the first token after `cut`."""
    enc = tok.encode(text)
    ids, offs = [eot] + enc.ids, [(0, 0)] + list(enc.offsets)
    pos = [i for i, (s, e) in enumerate(offs) if e > cut and i > 0]
    if len(ids) > max_tokens:
        drop = len(ids) - max_tokens
        ids, pos = ids[drop:], [p - drop for p in pos if p - drop > 0]
    x = torch.tensor([ids], device=dev)
    state, logits = {}, []
    for s in range(0, len(ids), window):
        logits.append(model(x[:, s:s + window], MemoryContext(stream=state))[0])
    lp = torch.cat(logits, 1)[0].float().log_softmax(-1)
    p = torch.tensor(pos, device=dev)
    bits = float(-lp[p - 1].gather(1, x[0, p][:, None]).sum() / math.log(2))
    if choice_ids is None:
        return bits, None
    return bits, [float(lp[pos[0] - 1, c]) for c in choice_ids]


def paired_diff(A, B, groups, rng, draws=2000):
    """100 x (mean of A - mean of B), with a 95% interval from resampling groups."""
    ug, inv = np.unique(groups, return_inverse=True)
    a, b, n = np.bincount(inv, A), np.bincount(inv, B), np.bincount(inv)
    take = rng.integers(0, len(ug), size=(draws, len(ug)))
    d = 100 * (a[take].sum(1) - b[take].sum(1)) / n[take].sum(1)
    lo, hi = np.percentile(d, [2.5, 97.5])
    return dict(points=round(float(100 * (A.mean() - B.mean())), 2), ci95=[round(float(lo), 2), round(float(hi), 2)])


def baseline_of(arms, code):
    """The arm a later stage must beat: the most accurate searched arm (code: the lowest bits)."""
    have = [x for x in SEARCHED if x in arms]
    if code:
        return min(have, key=lambda x: arms[x]["bpb"])
    return max(have, key=lambda x: arms[x]["acc"])


# ------------------------------------------------------------------------------------------------------------ items
def hotpot_item(r):
    titles, sents = r["context"]["title"], r["context"]["sentences"]
    sup = set(r["supporting_facts"]["title"])
    return dict(set="hotpotqa", id=r["id"], question=r["question"], answers=[r["answer"]],
                paras=[f"{t}: {''.join(s).strip()}" for t, s in zip(titles, sents)],
                gold=[i for i, t in enumerate(titles) if t in sup], type=r["type"], level=r["level"])


def musique_item(r):
    ps = r["paragraphs"]
    return dict(set="musique", id=r["id"], question=r["question"], answers=[r["answer"]] + list(r["answer_aliases"]),
                paras=[f"{p['title']}: {p['paragraph_text'].strip()}" for p in ps],
                gold=[i for i, p in enumerate(ps) if p["is_supporting"]], hops=r["id"].split("__")[0])


def items(a):
    """A sample of a multi-hop set's validation questions as JSONL rows (they hold the benchmark's text: keep the file
    outside the repository)."""
    import pyarrow.parquet as pq
    rows = pq.read_table(a.parquet).to_pylist()
    make = dict(hotpotqa=hotpot_item, musique=musique_item)[a.set]
    out = [make(r) for r in rows if r.get("answerable", True)]
    if a.n and a.n < len(out):
        keep = sorted(random.Random(0).sample(range(len(out)), a.n))
        out = [out[i] for i in keep]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for it in out:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"wrote {len(out)} {a.set} questions to {a.out}")


def order_arm(x):
    """An order's arm name split into the order's name and how many it gives: "gate_top2" is ("gate", 2), "chain_auto"
    ("chain", "auto"), as many as each question's order line says (its "k")."""
    name, m = x.rsplit("_", 1)
    return name, ("auto" if m == "auto" else int(m[len("top"):]))


def query_of(prefix):
    p = prefix.rstrip()
    return p.rsplit("Answer:", 1)[0].strip() if p.endswith("Answer:") else prefix


def gold_rows(paras, pasted):
    ev = [e for e in (pasted or "").split("\n") if e]
    return {i for i, p in enumerate(paras) if any(e[:200] in p for e in ev)}


def load_pool(name, path, per_set=0, limit=0):
    rows = []
    if name == "paper":
        for line in open(path, encoding="utf-8"):
            it = json.loads(line)
            paras = [p for p in it["source"].split("\n")[1:] if len(p) > 40]   # qasper_select.py's paragraphs
            if paras:
                rows.append(dict(id=it["id"], set="qasper_paper", group=it["id"].split("/")[0], key="paper:" + it["id"].split("/")[0],
                                 paras=paras, query=it["prefix"].split("\n")[1][len("Question: "):],
                                 prefix=it["prefix"], target=it["target"], refs=[it["target"].strip()],
                                 gold=gold_rows(paras, it.get("pasted")), gold_text=it.get("pasted"), kind="qa"))
    elif name in ("hotpotqa", "musique"):
        for line in open(path, encoding="utf-8"):
            it = json.loads(line)
            rows.append(dict(id=it["id"], set=name, group=it["id"], key=f"{name}:{it['id']}", paras=it["paras"],
                             query=it["question"], prefix=f"Question: {it['question']}\nAnswer:",
                             target=" " + it["answers"][0], refs=it["answers"], gold=set(it["gold"]), gold_text=None,
                             kind="qa"))
    elif name == "library":
        taken = Counter()
        for line in open(path, encoding="utf-8"):
            c = json.loads(line)
            it, s = c["item"], c["item"]["set"]
            if not c["paras"] or (per_set and taken[s] >= per_set):
                continue
            taken[s] += 1
            kind = "code" if s in CODE else ("choice" if s == "pubmedqa" else "qa")
            group = it["id"].split("/")[0] if s == "qasper" else it["id"].split(".")[0] if s == "scicode" else it["id"]
            rows.append(dict(id=it["id"], set=s, group=group,                      # a paper's or a problem's items
                             key=f"{s}:{it['id']}", paras=c["paras"], query=it.get("query") or query_of(it["prefix"]),
                             prefix=it["prefix"],
                             target=it["target"], refs=it.get("refs") or [it["target"].strip()],
                             gold=gold_rows(c["paras"], it.get("pasted")) if s == "qasper" else set(),
                             gold_text=it.get("pasted"), kind=kind,
                             label=it["target"].strip().split(".")[0] if kind == "choice" else None))
    else:
        raise ValueError(name)
    if limit:
        out, taken = [], Counter()
        for r in rows:
            if taken[r["set"]] < limit:
                taken[r["set"]] += 1
                out.append(r)
        rows = out
    for r in rows:
        r["bytes"] = len(r["target"].encode("utf-8"))
    return rows


# -------------------------------------------------------------------------------------------------------------- run
def clock(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()
    return time.time()


def run(a):
    t0 = time.time()
    from dense import Dense
    from exealm.data.tokenizer import load as load_tokenizer
    from exealm.train.pretrain import pick_device
    dev = pick_device(a.device)
    rows = []
    for spec in a.pools:
        name, path = spec.split("=", 1)
        rows += load_pool(name, path, a.per_set, a.limit)
    if a.sets:
        rows = [r for r in rows if r["set"] in a.sets.split(",")]
    sets = [s for s in SETS if any(r["set"] == s for r in rows)]
    orders, extra, order_secs = {}, [], {}              # --orders name=path: arms <name>_top1, 2, 3 and 5
    for spec in a.orders:
        oname, path = spec.split("=", 1)
        lines = [json.loads(line) for line in open(path, encoding="utf-8")]
        extra += [f"{oname}_top{m}" for m in (1, 2, 3, 5)]
        if any("k" in o for o in lines):                 # an order that says how many to give: <name>_auto
            extra.append(f"{oname}_auto")
        for o in lines:
            orders[(oname, o["set"], o["id"])] = (o["order"], bool(o.get("abstain")) and oname in a.abstain_orders,
                                                  o.get("k"))
            if "secs" in o:                               # the order's own selection time, a question
                order_secs.setdefault((oname, o["set"]), []).append(float(o["secs"]))
    ALL = ARMS[:-1] + tuple(extra) + ("gold",)
    by = {s: [r for r in rows if r["set"] == s] for s in sets}
    print(f"{len(rows)} questions: " + ", ".join(f"{s} {len(by[s])}" for s in sets) + f" ({time.time() - t0:.0f}s)",
          flush=True)

    tok = load_tokenizer(a.tokenizer)
    tok.no_truncation()
    tok.no_padding()
    eot = tok.token_to_id("<|endoftext|>")
    decode = lambda ids: tok.decode(ids, skip_special_tokens=True)   # noqa: E731
    counts = {}

    def ntok(text):
        if text not in counts:
            counts[text] = len(tok.encode(text).ids)
        return counts[text]

    first = [tok.encode(" " + c).ids[0] for c in CHOICES]
    if any(r["kind"] == "choice" for r in rows) and len(set(first)) < len(CHOICES):
        raise SystemExit(f"the tokenizer starts {CHOICES} with the same token; PubMedQA needs another reading")
    for r in rows:
        r["budget"] = 2 * a.window - 1 - ntok(r["prefix"]) - a.answer_room

    e5 = Dense(a.dense, dev)
    ce = Reranker(a.reranker, dev)
    vec = {}

    def e5_orders(rs, queries):
        Q = e5.embed(queries, query=True, bs=128)
        return [[int(i) for i in torch.argsort(r["P"] @ Q[n], descending=True, stable=True)] for n, r in enumerate(rs)]

    secs = {}
    for s in sets:                                          # round 0 does not depend on the model
        rs = by[s]
        for r in rs:
            if r["key"] not in vec:
                vec[r["key"]] = e5.embed(r["paras"], bs=128)
            r["P"] = vec[r["key"]]
        t = clock(dev)
        o = e5_orders(rs, [r["query"] for r in rs])
        t_e5 = (clock(dev) - t) / len(rs)
        t = clock(dev)
        c = ce_orders(ce, [r["query"] for r in rs], rs, o, a.top)
        t_ce = (clock(dev) - t) / len(rs)
        for r, oe, oc in zip(rs, o, c):
            r["order_e5"], r["order_ce"] = oe, oc
        secs[s] = dict(e5_query=round(t_e5, 4), rerank=round(t_ce, 4))
        print(f"{s}: ranked; {t_e5 * 1000:.1f} ms a query to embed, {t_ce * 1000:.1f} ms to re-rank "
              f"({time.time() - t0:.0f}s)", flush=True)

    want = set(a.arms.split(","))
    old_rows = {}
    if a.reuse:
        for line in open(a.reuse, encoding="utf-8"):
            row = json.loads(line)
            old_rows[(row["set"], row["id"])] = row["runs"]
    old_res = json.load(open(a.reuse_json)) if a.reuse_json else {}
    rng = np.random.default_rng(0)
    res = dict(arms_run=sorted(want, key=ALL.index), reused_from=a.reuse, orders=a.orders,
               questions={s: len(by[s]) for s in sets}, dense=a.dense, reranker=a.reranker, top=a.top, window=a.window, answer_room=a.answer_room, answer_tokens=a.answer_tokens, ckpts={})
    out_rows = {(r["set"], r["id"]): dict(id=r["id"], set=r["set"], gold=sorted(r["gold"]), runs={}) for r in rows}
    for ck in a.ckpts:
        model, name = load_ckpt(ck, dev)
        amp = torch.autocast("cuda", dtype=torch.bfloat16) if dev.type == "cuda" else torch.autocast("cpu", enabled=False)
        rec = {}
        for s in sets:
            rs = by[s]
            given = {x: {} for x in ALL}                     # arm -> row id -> [(index, text)]
            heads = {x: {} for x in ALL}
            for r in rs:
                ev = dict(none=[], e5_top3=[(i, None) for i in pick(r["paras"], r["order_e5"])],
                          e5_top5=pack(r["paras"], r["order_e5"], ntok, r["budget"]),
                          ce_top2=pack(r["paras"], r["order_ce"], ntok, r["budget"], k=2),
                          ce_top3=pack(r["paras"], r["order_ce"], ntok, r["budget"], k=3),
                          ce_top5=pack(r["paras"], r["order_ce"], ntok, r["budget"]))
                for x in extra:
                    oname, m = order_arm(x)
                    o = orders.get((oname, s, r["id"]))
                    if o is None or (m == "auto" and o[2] is None):
                        continue
                    if m == "auto":                           # as many as the order says; none where it says 0
                        ev[x] = pack(r["paras"], o[0], ntok, r["budget"], k=int(o[2])) if o[2] else []
                    else:                                     # an abstaining order gives nothing
                        ev[x] = [] if o[1] else pack(r["paras"], o[0], ntok, r["budget"], k=m)
                for x, kept in ev.items():
                    given[x][r["id"]] = kept
                    heads[x][r["id"]] = head_of(r["paras"], [i for i, _ in kept]) if x == "e5_top3" else head(kept)
                if r["gold"] and s != "qasper_paper" and s != "qasper":
                    kept = pack(r["paras"], sorted(r["gold"]), ntok, r["budget"], k=len(r["gold"]))
                    given["gold"][r["id"]], heads["gold"][r["id"]] = kept, head(kept)
                elif r["gold_text"]:
                    given["gold"][r["id"]], heads["gold"][r["id"]] = [], r["gold_text"] + "\n\n"
            answers = {x: {} for x in ALL}
            score = {x: {} for x in ALL}
            for x in ALL:                                    # arms not run now: an earlier run's rows (--reuse)
                if x in want:
                    continue
                for r in rs:
                    got = old_rows.get((s, r["id"]), {}).get(name)
                    if got and x in got["score"]:
                        given[x][r["id"]] = [(i, None) for i in got["given"].get(x, [])]
                        answers[x][r["id"]] = got["answers"].get(x, "")
                        score[x][r["id"]] = got["score"][x]
                heads[x] = {}                                 # never compared with new evidence
            gen = dict(one=[0.0, 0], two=[0.0, 0])          # generation time and answers, one window or two

            def generate(x):
                todo = [r for r in rs if r["id"] in heads[x]]
                seen = {}
                for y in ALL:                                  # the same evidence already answered under another arm
                    for r in todo:
                        if r["id"] in answers[y] and heads[y].get(r["id"]) == heads[x][r["id"]]:
                            seen[r["id"]] = answers[y][r["id"]]
                new = [r for r in todo if r["id"] not in seen]
                t = clock(dev)
                with amp:
                    got = drafts(model, [[eot] + tok.encode(heads[x][r["id"]] + r["prefix"]).ids for r in new], eot,
                                 a.answer_tokens, a.batch, window=a.window, decode=decode) if new else []
                w = gen["one" if x in ONE_WINDOW else "two"]
                w[0] += clock(dev) - t
                w[1] += len(new)
                for r, g in zip(new, got):
                    answers[x][r["id"]] = decode(g).split("\n")[0].strip()
                for rid, ans in seen.items():
                    answers[x][rid] = ans

            def again(x_from, x_to, base, rerank):
                """Draft and search again: the question plus x_from's answer, E5 (and the cross-encoder), fused with
                each row's `base` order."""
                qs = [(r["query"] + " " + answers[x_from][r["id"]]).strip() for r in rs]
                o = e5_orders(rs, qs)
                if rerank:
                    o = ce_orders(ce, qs, rs, o, a.top)
                for r, oo in zip(rs, o):
                    fused = rrf(r[base], oo)
                    r[f"order_{x_to}"] = fused
                    kept = pack(r["paras"], fused, ntok, r["budget"])
                    given[x_to][r["id"]], heads[x_to][r["id"]] = kept, head(kept)

            for x in ("none", "e5_top3", "e5_top5", "ce_top2", "ce_top3", "ce_top5", "gold", *extra):
                if x in want:
                    generate(x)
            for x_from, x_to, base, rerank in (("e5_top5", "e5_draft1", "order_e5", False),
                                               ("ce_top5", "ce_draft1", "order_ce", True),
                                               ("ce_draft1", "ce_draft2", "order_ce", True)):
                if x_to in want:
                    again(x_from, x_to, base, rerank)
                    generate(x_to)
            old_secs = old_res.get("ckpts", {}).get(name, {}).get(s, {}).get("seconds", {})
            rate = {k: v[0] / v[1] if v[1] else old_secs.get("answer_one_window" if k == "one" else
                                                              "answer_two_windows", 0.0)
                    for k, v in gen.items()}                  # seconds an answer, batched
            print(f"{name} {s}: answered ({time.time() - t0:.0f}s)", flush=True)

            with amp:
                for r in rs:
                    seen = {}
                    for x in ALL:
                        if x not in want or r["id"] not in heads[x]:
                            continue
                        h = heads[x][r["id"]]
                        if h not in seen:
                            seen[h] = score_text(model, tok, eot, h + r["prefix"] + r["target"], len(h) + len(r["prefix"]),
                                                 dev, first if r["kind"] == "choice" else None, a.window)
                        bits, lp = seen[h]
                        m = dict(bits=bits)
                        if r["kind"] == "qa":
                            m["f1"], m["em"] = f1_em(answers[x][r["id"]], r["refs"])
                            m["acc"] = m["f1"]
                        elif r["kind"] == "choice":
                            m["acc"] = float(CHOICES[int(np.argmax(lp))] == r["label"])
                        score[x][r["id"]] = m
            print(f"{name} {s}: scored ({time.time() - t0:.0f}s)", flush=True)

            # ------------------------------------------------------------------------------------------- the record
            arms = {}
            for x in ALL:
                have = [r for r in rs if r["id"] in score[x]]
                if not have:
                    continue
                m = dict(n=len(have), bpb=round(sum(score[x][r["id"]]["bits"] for r in have) /
                                                sum(r["bytes"] for r in have), 4))
                if rs[0]["kind"] != "code":
                    m["acc"] = round(100 * float(np.mean([score[x][r["id"]]["acc"] for r in have])), 2)
                if rs[0]["kind"] == "qa":
                    m["em"] = round(100 * float(np.mean([score[x][r["id"]]["em"] for r in have])), 2)
                g = [r for r in have if r["gold"]]
                if g and x != "none" and not (x == "gold" and s in ("qasper_paper", "qasper")):   # pasted, not packed
                    m["given_any"] = round(float(np.mean([bool(r["gold"] & {i for i, _ in given[x][r["id"]]})
                                                          for r in g])), 4)
                    m["given_all"] = round(float(np.mean([r["gold"] <= {i for i, _ in given[x][r["id"]]}
                                                          for r in g])), 4)
                if x in extra or x in SEARCHED:                # paragraphs given, on average
                    m["given_n"] = round(float(np.mean([len(given[x].get(r["id"], [])) for r in have])), 3)
                cost = COST.get(x) or ((1, 1, [x]) if x in extra else None)   # an order: one search, one scoring
                if cost:
                    n_e5, n_ce, gens = cost
                    m["seconds"] = round(n_e5 * secs[s]["e5_query"] + n_ce * secs[s]["rerank"] +
                                         sum(rate["one" if y in ONE_WINDOW else "two"] for y in gens) +
                                         (float(np.mean(order_secs[(order_arm(x)[0], s)]))
                                          if x in extra and (order_arm(x)[0], s) in order_secs else 0.0), 4)
                    old_arm = old_res.get("ckpts", {}).get(name, {}).get(s, {}).get("arms", {}).get(x, {})
                    if x not in want and "seconds" in old_arm:          # timed when it ran
                        m["seconds"] = old_arm["seconds"]
                arms[x] = m
            cov = dict(old_res.get("ckpts", {}).get(name, {}).get(s, {}).get("coverage", {}))
            g = [r for r in rs if r["gold"]]
            for o in ("order_e5", "order_ce", "order_e5_draft1", "order_ce_draft1", "order_ce_draft2"):
                if g and o in g[0]:
                    c = [coverage(r[o], r["gold"]) for r in g]
                    cov[o[6:]] = {f"{k}": dict(any=round(float(np.mean([v[k][0] for v in c])), 4),
                                               all=round(float(np.mean([v[k][1] for v in c])), 4)) for k in c[0]}
            groups = np.array([r["group"] for r in rs])
            code = rs[0]["kind"] == "code"
            base = baseline_of(arms, code)
            cmp = {}
            for x, y in [(x, "e5_top3") for x in SEARCHED if x != "e5_top3"] + \
                        [("ce_top5", "e5_top5"), ("ce_top2", "ce_top5"), ("ce_top3", "ce_top5"),
                         ("ce_draft1", "ce_top5"), ("ce_draft2", "ce_draft1"),
                         ("e5_draft1", "e5_top5"), ("gold", base)] + \
                        [(x, y) for x in extra for y in (f"ce_top{2 if order_arm(x)[1] == 'auto' else order_arm(x)[1]}",
                                                         base)] + [tuple(c.split("/", 1)) for c in a.compare]:
                if x not in arms or y not in arms or x == y:
                    continue
                both = [r for r in rs if r["id"] in score[x] and r["id"] in score[y]]
                gb = np.array([r["group"] for r in both])
                A = np.array([score[x][r["id"]]["bits"] for r in both])
                B = np.array([score[y][r["id"]]["bits"] for r in both])
                c = dict(bits=paired(A, B, gb, rng))
                if not code:
                    c["acc"] = paired_diff(np.array([score[x][r["id"]]["acc"] for r in both]),
                                           np.array([score[y][r["id"]]["acc"] for r in both]), gb, rng)
                cmp[f"{x}/{y}"] = c
            rec[s] = dict(arms=arms, coverage=cov, compare=cmp, seconds=dict(secs[s], answer_one_window=round(
                          rate["one"], 4), answer_two_windows=round(rate["two"], 4)),
                          baseline=dict(arm=base, acc=arms[base].get("acc"), bpb=arms[base]["bpb"],
                                        seconds=arms[base]["seconds"],
                                        to_beat=None if code else round(arms[base]["acc"] + 3, 2),
                                        time_allowed=round(2 * arms[base]["seconds"], 4)))
            print(f"== {name} {s} ({len(rs)} questions; baseline {base})", flush=True)
            for x, m in arms.items():
                print(f"   {x:10s} " + "  ".join(f"{k} {v}" for k, v in m.items()), flush=True)
            for k, v in cov.items():
                print(f"   coverage {k:10s} " + "  ".join(f"@{kk} {vv['any']:.3f}/{vv['all']:.3f}"
                                                         for kk, vv in v.items()), flush=True)
            for k, c in cmp.items():
                print(f"   {k:22s} bits {c['bits']['ratio']:.4f} [{c['bits']['ci95'][0]:.4f}, "
                      f"{c['bits']['ci95'][1]:.4f}]" + (f"  acc {c['acc']['points']:+.2f} [{c['acc']['ci95'][0]:+.2f}, "
                                                        f"{c['acc']['ci95'][1]:+.2f}]" if "acc" in c else ""), flush=True)
            for r in rs:
                out_rows[(s, r["id"])]["runs"][name] = dict(
                    given={x: [i for i, _ in given[x][r["id"]]] for x in ALL if r["id"] in given[x]},
                    answers={x: answers[x][r["id"]] for x in ALL if r["id"] in answers[x]},
                    score={x: {k: round(v, 4) for k, v in score[x][r["id"]].items()} for x in ALL
                           if r["id"] in score[x]})
            res["ckpts"][name] = rec
            save(res, out_rows, a)                            # after every set: a time limit loses only the last
        del model
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    save(res, out_rows, a)
    print(f"wrote {a.out} ({time.time() - t0:.0f}s)")


def save(res, out_rows, a):
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out + ".tmp", "w") as f:
        json.dump(res, f, indent=1)
    os.replace(a.out + ".tmp", a.out)
    if a.rows_out:
        with open(a.rows_out + ".tmp", "w", encoding="utf-8") as f:
            for row in out_rows.values():
                if row["runs"]:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
        os.replace(a.rows_out + ".tmp", a.rows_out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    it = sub.add_parser("items", help="a multi-hop set's questions as JSONL")
    it.add_argument("--set", choices=["hotpotqa", "musique"], required=True)
    it.add_argument("--parquet", required=True)
    it.add_argument("--n", type=int, default=1000)
    it.add_argument("--out", required=True)
    rn = sub.add_parser("run", help="score every arm")
    rn.add_argument("--pools", nargs="+", required=True, help="name=path: paper, hotpotqa, musique, library")
    rn.add_argument("--per_set", type=int, default=0, help="at most this many questions a set (library pool)")
    rn.add_argument("--limit", type=int, default=0, help="at most this many questions a set, every pool (tests)")
    rn.add_argument("--ckpts", nargs="+", required=True)
    rn.add_argument("--dense", default="intfloat/e5-large-v2")
    rn.add_argument("--reranker", default="BAAI/bge-reranker-v2-m3")
    rn.add_argument("--top", type=int, default=50)
    rn.add_argument("--window", type=int, default=512)
    rn.add_argument("--answer_room", type=int, default=64, help="tokens of the second window kept for the answer")
    rn.add_argument("--answer_tokens", type=int, default=48)
    rn.add_argument("--batch", type=int, default=32)
    rn.add_argument("--device", default="auto")
    rn.add_argument("--tokenizer", default="data/exealm-pretrain/slice-30b-r2/tokenizer")
    rn.add_argument("--arms", default=",".join(ARMS), help="the arms to run now; the rest come from --reuse")
    rn.add_argument("--orders", nargs="*", default=[], help="name=path: candidate orders (gate.py or chain.py order), "
                    "scored as arms <name>_top1, _top2, _top3 and _top5, and <name>_auto when the lines say how many "
                    "to give (k); a line's secs (selection time) is added to its arms' time; never the baseline")
    rn.add_argument("--sets", default=None, help="only these sets (comma-separated)")
    rn.add_argument("--compare", nargs="*", default=[], help="x/y: more pairs of arms to compare, such as "
                    "cgate_auto/chain_auto")
    rn.add_argument("--abstain_orders", nargs="*", default=[], help="order names whose abstain flags are kept: "
                    "their arms give no evidence where the order abstains")
    rn.add_argument("--reuse", default=None, help="an earlier run's --rows_out: the arms not run now, per question")
    rn.add_argument("--reuse_json", default=None, help="that run's --out: its coverage and answer times")
    rn.add_argument("--out", required=True)
    rn.add_argument("--rows_out", default=None, help="every question's evidence, answers and scores (model text: "
                    "keep it outside the repository)")
    a = ap.parse_args(argv)
    items(a) if a.cmd == "items" else run(a)


if __name__ == "__main__":
    main()
