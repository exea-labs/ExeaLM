"""The gate (docs/library_architecture.md, order, step 3): which of the shortlisted paragraphs the reader gets.

The text-search baseline (results/expanse/README.md, section 39) found the gap between the best cheap search and the
annotators' evidence, 8 to 13 points of answer F1, to be selection: given five paragraphs that hold both of a
HotpotQA question's annotated paragraphs, the 3B's exact match is 23.3; given those two alone, 33.5. The gate re-scores
the shortlist so that the few paragraphs the reader gets are the ones that help it answer.

Labels are hindsight, from the reader itself, never human relevance judgements: for each training question, the
re-ranker's top K candidates (as text_rag.py ranks them: E5-large-v2's top 50, then bge-reranker-v2-m3), and the
reader's bits per byte on the known answer
    alone   given each candidate by itself, in one window before the question
    paired  given each candidate together with the candidate that was best alone (a bridge paragraph, which names the
            entity the answer paragraph is about, helps only in such a pair)
A candidate is credited with what it saves itself: alone, or beside the best candidate (hindsight()). The gate is
bge-reranker-v2-m3 fine-tuned so that the softmax of its scores over a question's K candidates matches the softmax
of minus the labels over a temperature (in bits): the perplexity distillation of Atlas (Izacard et al., 2022) and
REPLUG (Shi et al., 2023), with the reader's loss as the teacher. It trains on HotpotQA's and MuSiQue's train
splits only, so QASPER (with the paper in hand and through the library) tests whether it carries to other questions.

The gate can abstain. Every candidate list also holds the empty paragraph, labelled with the bits given no evidence,
and with --negatives a share of questions also gets another question's shortlist (which cannot help), labelled by
the reader paragraph by paragraph. SciCode showed why (README, section 39): the library's text halved a 9B's passed
steps where nothing would have been better. The gate abstains where the empty paragraph outscores its first choice.

Stages:
    label   hindsight labels for a pool of questions (train splits for training; the evaluation sets for the oracle)
    train   fine-tune the gate on train labels, with 5% of questions held out (agreement with hindsight's best)
    order   each question's candidate order by the gate, or by hindsight (--oracle labels: the ceiling for this
            kind of label), for text_rag.py --orders name=path, which scores the top 1, 2, 3 and 5 as arms

Fixed before any evaluation score is seen: the gate's top 2 is its main arm (two paragraphs is what a two-hop question
needs and leaves room in the windows), with and without abstaining; K = 10; temperature 2 bits; one epoch at learning
rate 1e-5; a quarter of questions with a foreign shortlist. The kill rule
(docs/library_architecture.md): at least 3 F1 points above the baseline's best arm on a set, at no more than twice its
time.

    python experiments/baseline/text_rag.py items --set hotpotqa --n 20000 --parquet $E/raw/hotpotqa_train.parquet \\
        --out $E/gate/hotpotqa_train_items.jsonl                    # and musique, 20000 (all of its train split)
    python experiments/gate/gate.py label --pools hotpotqa=$E/gate/hotpotqa_train_items.jsonl \\
        musique=$E/gate/musique_train_items.jsonl --ckpt hf:ragpost_exealm_500m_v2 --out $E/gate/train_labels.jsonl
    python experiments/gate/gate.py train --labels $E/gate/train_labels.jsonl --out $P/models/gate_v1
    python experiments/gate/gate.py order --pools ... --gate $P/models/gate_v1 --out $E/gate/orders_gate.jsonl
"""
import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "baseline"))
sys.path.insert(0, os.path.join(HERE, "..", "trm"))
sys.path.insert(0, os.path.join(HERE, "..", "external"))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from text_rag import Reranker, ce_orders, cut_tokens, load_pool  # noqa: E402
from exealm import MemoryContext  # noqa: E402


# ------------------------------------------------------------------------------------------------------------ bits
def window_ids(tok, eot, evidence, prefix, target, window=512):
    """([<|endoftext|>] + tokens of evidence, prefix and target, index of the first target token), all in one window:
    the evidence (each piece followed by a blank line) is cut, last piece first, to what the window leaves."""
    ntok = lambda t: len(tok.encode(t).ids)                       # noqa: E731
    room = window - 1 - ntok(prefix + target) - 1
    kept = []
    for p in evidence:
        n = ntok(p + "\n\n")
        if n > room:
            p = cut_tokens(p, max(0, room - 1), ntok) if room > 32 else ""
            n = ntok(p + "\n\n") if p else 0
        if p:
            kept.append(p)
            room -= n
    head = "".join(p + "\n\n" for p in kept)
    enc = tok.encode(head + prefix + target)
    cut = len(head) + len(prefix)
    first = next(i for i, (s, e) in enumerate(enc.offsets) if e > cut)
    ids = [eot] + enc.ids
    return ids[:window], first + 1


@torch.no_grad()
def batch_bits(model, jobs, eot, dev, bs=64):
    """Bits on the target tokens of each (ids, first target index) job, every job one window, in batches padded on
    the right (the model reads left to right, so padding after a row changes nothing in it)."""
    out = [0.0] * len(jobs)
    order = sorted(range(len(jobs)), key=lambda i: len(jobs[i][0]))
    for b in range(0, len(order), bs):
        idx = order[b:b + bs]
        L = max(len(jobs[i][0]) for i in idx)
        x = torch.full((len(idx), L), eot, dtype=torch.long)
        for r, i in enumerate(idx):
            x[r, :len(jobs[i][0])] = torch.tensor(jobs[i][0])
        x = x.to(dev)
        lp = model(x, MemoryContext(stream={}))[0].float().log_softmax(-1)
        for r, i in enumerate(idx):
            ids, first = jobs[i]
            t = x[r, first:len(ids)]
            out[i] = float(-lp[r, first - 1:len(ids) - 1].gather(1, t[:, None]).sum() / math.log(2))
    return out


def ranked(rows, dev, dense, reranker, top=50, k=10):
    """Each row's candidates as text_rag.py ranks them: E5's order, the cross-encoder over its top `top`; the first
    k of that order become r["cands"]."""
    from dense import Dense
    e5 = Dense(dense, dev)
    vec = {}
    orders = []
    for r in rows:
        if r["key"] not in vec:
            vec[r["key"]] = e5.embed(r["paras"], bs=128)
        q = e5.embed([r["query"]], query=True)[0]
        orders.append([int(i) for i in torch.argsort(vec[r["key"]] @ q, descending=True, stable=True)])
    del e5, vec
    ce = Reranker(reranker, dev)
    co = ce_orders(ce, [r["query"] for r in rows], rows, orders, top)
    del ce
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    for r, o in zip(rows, co):
        r["order_ce"] = o
        r["cands"] = o[:k]
    return rows


def label(a):
    from exealm.data.tokenizer import load as load_tokenizer
    from exealm.train.pretrain import pick_device
    from evidence_loop import load_ckpt
    t0 = time.time()
    dev = pick_device(a.device)
    rows = []
    for spec in a.pools:
        name, path = spec.split("=", 1)
        rows += load_pool(name, path, a.per_set, a.limit)
    rows = [r for r in rows if r["kind"] == "qa"]
    print(f"{len(rows)} questions ({time.time() - t0:.0f}s)", flush=True)
    ranked(rows, dev, a.dense, a.reranker, a.top, a.k)
    print(f"ranked ({time.time() - t0:.0f}s)", flush=True)
    tok = load_tokenizer(a.tokenizer)
    tok.no_truncation()
    tok.no_padding()
    eot = tok.token_to_id("<|endoftext|>")
    model, name = load_ckpt(a.ckpt, dev)
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if dev.type == "cuda" else torch.autocast("cpu", enabled=False)
    with amp:
        jobs = []
        for r in rows:
            jobs.append(window_ids(tok, eot, [], r["prefix"], r["target"], a.window))
            jobs += [window_ids(tok, eot, [r["paras"][i]], r["prefix"], r["target"], a.window) for i in r["cands"]]
        got = batch_bits(model, jobs, eot, dev, a.batch)
        at = 0
        for r in rows:
            r["none"], r["alone"] = got[at], got[at + 1:at + 1 + len(r["cands"])]
            at += 1 + len(r["cands"])
        print(f"alone ({time.time() - t0:.0f}s)", flush=True)
        jobs = []
        for r in rows:
            b = r["cands"][int(np.argmin(r["alone"]))]
            jobs += [window_ids(tok, eot, [r["paras"][i], r["paras"][b]], r["prefix"], r["target"], a.window)
                     for i in r["cands"] if i != b]            # the best one last, next to the question
        got = batch_bits(model, jobs, eot, dev, a.batch)
        at = 0
        for r in rows:
            jb = int(np.argmin(r["alone"]))
            paired = []
            for j in range(len(r["cands"])):
                if j == jb:
                    paired.append(r["alone"][j])
                else:
                    paired.append(got[at])
                    at += 1
            r["paired"] = paired
    print(f"paired ({time.time() - t0:.0f}s)", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(dict(set=r["set"], id=r["id"], query=r["query"], cands=r["cands"],
                                    texts=[r["paras"][i] for i in r["cands"]], gold=sorted(r["gold"]),
                                    none=round(r["none"], 4), alone=[round(x, 4) for x in r["alone"]],
                                    paired=[round(x, 4) for x in r["paired"]], target_bytes=r["bytes"],
                                    reader=name), ensure_ascii=False) + "\n")
    print(f"wrote {a.out} ({time.time() - t0:.0f}s)")


def hindsight(row):
    """Each candidate's label, in bits: the answer's bits with no evidence, less what the candidate itself saves.
    The candidate that is best alone saves none - alone; any other saves the more of what it saves alone and what it
    adds beside the best one (alone[best] - paired). An irrelevant candidate, which adds nothing beside the best one,
    is labelled as no evidence; crediting a pair to every member of it would label it as good as the best one."""
    b = int(np.argmin(row["alone"]))
    return [x if j == b else min(x, y + row["none"] - row["alone"][b])
            for j, (x, y) in enumerate(zip(row["alone"], row["paired"]))]


def listwise_loss(scores, labels, temp):
    """KL from the hindsight distribution (softmax of minus the labels in bits over temp) to the gate's softmax."""
    h = torch.as_tensor(labels, dtype=torch.float32, device=scores.device)
    target = torch.softmax(-(h - h.min()) / temp, 0)
    return torch.sum(target * (torch.log(target + 1e-12) - torch.log_softmax(scores.float(), 0)))


# ----------------------------------------------------------------------------------------------------------- train
def groups_of(rows):
    """Training groups: the question, its candidates plus the empty paragraph (no evidence, the gate's abstain
    option), and their hindsight labels (no evidence: the bits with nothing before the question)."""
    return [dict(query=r["query"], texts=list(r["texts"]) + [""], labels=hindsight(r) + [r["none"]], foreign=False)
            for r in rows]


def foreign_groups(a, rows, rng):
    """Shortlists that cannot help, so that abstaining is learned from hindsight too: for a share of questions, the
    first 5 candidates of another question, each labelled by the reader's bits on this question's answer given that
    paragraph alone, plus the empty paragraph with this question's no-evidence bits."""
    if not a.negatives or not rows:
        return []
    from exealm.data.tokenizer import load as load_tokenizer
    from evidence_loop import load_ckpt
    items = {}
    for spec in a.pools:
        name, path = spec.split("=", 1)
        for r in load_pool(name, path):
            items[(r["set"], r["id"])] = (r["prefix"], r["target"])
    tok = load_tokenizer(a.tokenizer)
    tok.no_truncation()
    tok.no_padding()
    eot = tok.token_to_id("<|endoftext|>")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_ckpt(a.ckpt, dev)
    picks = rng.sample(range(len(rows)), int(a.negatives * len(rows)))
    groups, jobs = [], []
    for i in picks:
        j = rng.randrange(len(rows))
        while j == i or rows[j]["query"] == rows[i]["query"]:
            j = rng.randrange(len(rows))
        prefix, target = items[(rows[i]["set"], rows[i]["id"])]
        texts = rows[j]["texts"][:5]
        jobs += [window_ids(tok, eot, [t], prefix, target, a.window) for t in texts]
        groups.append(dict(query=rows[i]["query"], texts=texts + [""], labels=[None] * len(texts) + [rows[i]["none"]],
                           foreign=True))
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if dev.type == "cuda" else torch.autocast("cpu", enabled=False)
    with amp:
        got = batch_bits(model, jobs, eot, dev, a.batch)
    at = 0
    for g in groups:
        n = len(g["texts"]) - 1
        g["labels"][:n] = got[at:at + n]
        at += n
    del model
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return groups


def train(a):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
    torch.manual_seed(0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = [json.loads(line) for line in open(a.labels, encoding="utf-8")]
    rows = [r for r in rows if len(r["cands"]) >= 2]
    rng = random.Random(0)
    rng.shuffle(rows)
    n_val = max(1, int(len(rows) * a.val))
    val_rows, tr_rows = rows[:n_val], rows[n_val:]
    t0 = time.time()
    val = groups_of(val_rows) + foreign_groups(a, val_rows, rng)
    tr = groups_of(tr_rows) + foreign_groups(a, tr_rows, rng)
    print(f"groups: {len(tr)} training ({sum(g['foreign'] for g in tr)} foreign), {len(val)} held out "
          f"({time.time() - t0:.0f}s)", flush=True)
    tok = AutoTokenizer.from_pretrained(a.init)
    model = AutoModelForSequenceClassification.from_pretrained(a.init, dtype=torch.float32).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    steps = a.epochs * math.ceil(len(tr) / a.questions)
    sched = get_linear_schedule_with_warmup(opt, int(0.05 * steps), steps)
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if dev.type == "cuda" else torch.autocast("cpu", enabled=False)

    def scores(batch):
        pairs = [(g["query"], t) for g in batch for t in g["texts"]]
        enc = tok([q for q, _ in pairs], [t for _, t in pairs], padding=True, truncation=True, max_length=a.max_len,
                  return_tensors="pt").to(dev)
        with amp:
            s = model(**enc).logits.view(-1).float()
        out, at = [], 0
        for g in batch:
            out.append(s[at:at + len(g["texts"])])
            at += len(g["texts"])
        return out

    @torch.no_grad()
    def evaluate():
        """On held-out groups: how often the gate's first choice is hindsight's best (the empty paragraph counts),
        how often the re-ranker's first candidate is, and how often each abstains."""
        model.eval()
        n = dict(own=0, top1=0, top2=0, base1=0, hind_none=0, gate_none=0, foreign=0, foreign_none=0)
        for i in range(0, len(val), a.questions):
            batch = val[i:i + a.questions]
            for g, s in zip(batch, scores(batch)):
                best, null = int(np.argmin(g["labels"])), len(g["texts"]) - 1
                order = [int(x) for x in torch.argsort(s, descending=True).cpu()]
                if g["foreign"]:
                    n["foreign"] += 1
                    n["foreign_none"] += order[0] == null
                    continue
                n["own"] += 1
                n["top1"] += order[0] == best
                n["top2"] += best in order[:2]
                n["base1"] += best == 0                       # the re-ranker's own first choice
                n["hind_none"] += best == null
                n["gate_none"] += order[0] == null
        model.train()
        own, fo = max(1, n["own"]), max(1, n["foreign"])
        return dict(top1=round(n["top1"] / own, 4), top2=round(n["top2"] / own, 4),
                    reranker_top1=round(n["base1"] / own, 4), hindsight_abstains=round(n["hind_none"] / own, 4),
                    gate_abstains=round(n["gate_none"] / own, 4),
                    gate_abstains_on_foreign=round(n["foreign_none"] / fo, 4))

    log = dict(groups=len(tr), foreign=sum(g["foreign"] for g in tr), held_out=len(val), before=evaluate(), steps=[])
    print(f"before: {log['before']}", flush=True)
    model.train()
    t0, step = time.time(), 0
    for ep in range(a.epochs):
        rng.shuffle(tr)
        for i in range(0, len(tr), a.questions):
            batch = tr[i:i + a.questions]
            loss = 0.0
            for g, s in zip(batch, scores(batch)):
                loss = loss + listwise_loss(s, g["labels"], a.temp)
            loss = loss / len(batch)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            if step % 200 == 0 or step == steps:
                ev = evaluate()
                log["steps"].append(dict(step=step, loss=round(float(loss), 4), **ev))
                print(f"step {step}/{steps}: loss {float(loss):.4f}, held out {ev} ({time.time() - t0:.0f}s)",
                      flush=True)
    log["after"] = evaluate()
    os.makedirs(a.out, exist_ok=True)
    model.save_pretrained(a.out)
    tok.save_pretrained(a.out)
    meta = dict(init=a.init, lr=a.lr, temp=a.temp, epochs=a.epochs, questions_per_step=a.questions,
                max_len=a.max_len, labels=a.labels, negatives=a.negatives, reader=a.ckpt)
    json.dump(dict(log, **meta), open(os.path.join(a.out, "train_log.json"), "w"), indent=1)
    if a.log:
        os.makedirs(os.path.dirname(os.path.abspath(a.log)), exist_ok=True)
        json.dump(dict(log, **meta), open(a.log, "w"), indent=1)
    print(f"saved {a.out}: held out {log['after']}")


# ----------------------------------------------------------------------------------------------------------- order
def order(a):
    """{set, id, order, abstain} lines for text_rag.py --orders: by the gate's scores over E5's top 50 (abstain: the
    empty paragraph scores above the first candidate), or by hindsight over the labelled candidates (abstain: no
    candidate's label is below the no-evidence bits)."""
    out = []
    if a.oracle:
        for line in open(a.oracle, encoding="utf-8"):
            r = json.loads(line)
            h = hindsight(r)
            first = [r["cands"][j] for j in sorted(range(len(h)), key=lambda j: (h[j], j))]
            out.append(dict(set=r["set"], id=r["id"], order=first, abstain=bool(r["none"] <= min(h))))
    else:
        from exealm.train.pretrain import pick_device
        dev = pick_device(a.device)
        rows = []
        for spec in a.pools:
            name, path = spec.split("=", 1)
            rows += load_pool(name, path, a.per_set, a.limit)
        ranked(rows, dev, a.dense, a.gate, a.top, a.top)        # the gate in place of the re-ranker
        g = Reranker(a.gate, dev)
        s = g([p for r in rows for p in ((r["query"], ""), (r["query"], r["paras"][r["order_ce"][0]]))])
        out = [dict(set=r["set"], id=r["id"], order=r["order_ce"], abstain=bool(s[2 * k] > s[2 * k + 1]))
               for k, r in enumerate(rows)]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for o in out:
            f.write(json.dumps(o) + "\n")
    by = {}
    for o in out:
        by.setdefault(o["set"], []).append(o["abstain"])
    print(f"wrote {len(out)} orders to {a.out}; abstains: " +
          ", ".join(f"{k} {sum(v)}/{len(v)}" for k, v in by.items()))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def pools(p):
        p.add_argument("--pools", nargs="+", default=[], help="name=path, as text_rag.py takes them")
        p.add_argument("--per_set", type=int, default=0)
        p.add_argument("--limit", type=int, default=0)
        p.add_argument("--dense", default="intfloat/e5-large-v2")
        p.add_argument("--top", type=int, default=50)
        p.add_argument("--device", default="auto")

    lb = sub.add_parser("label")
    pools(lb)
    lb.add_argument("--reranker", default="BAAI/bge-reranker-v2-m3")
    lb.add_argument("--k", type=int, default=10)
    lb.add_argument("--ckpt", required=True)
    lb.add_argument("--tokenizer", default="data/exealm-pretrain/slice-30b-r2/tokenizer")
    lb.add_argument("--window", type=int, default=512)
    lb.add_argument("--batch", type=int, default=64)
    lb.add_argument("--out", required=True)
    tr = sub.add_parser("train")
    tr.add_argument("--labels", required=True)
    tr.add_argument("--init", default="BAAI/bge-reranker-v2-m3")
    tr.add_argument("--lr", type=float, default=1e-5)
    tr.add_argument("--temp", type=float, default=2.0, help="bits: a candidate 2 bits worse is e times less likely")
    tr.add_argument("--epochs", type=int, default=1)
    tr.add_argument("--questions", type=int, default=8, help="questions a step (each with its K candidates)")
    tr.add_argument("--max_len", type=int, default=384)
    tr.add_argument("--val", type=float, default=0.05)
    tr.add_argument("--log", default=None, help="also write the training log here (in the repository)")
    tr.add_argument("--negatives", type=float, default=0.0, help="this share of questions also gets another "
                    "question's shortlist, labelled by the reader (so abstaining is learned); needs --pools, --ckpt")
    tr.add_argument("--pools", nargs="+", default=[], help="the labelled questions' items, for their answers")
    tr.add_argument("--ckpt", default=None, help="the reader that labels the foreign shortlists")
    tr.add_argument("--tokenizer", default="data/exealm-pretrain/slice-30b-r2/tokenizer")
    tr.add_argument("--window", type=int, default=512)
    tr.add_argument("--batch", type=int, default=64)
    tr.add_argument("--out", required=True)
    od = sub.add_parser("order")
    pools(od)
    od.add_argument("--gate", default=None, help="the trained gate (a cross-encoder folder)")
    od.add_argument("--oracle", default=None, help="labels: order by hindsight instead")
    od.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    dict(label=label, train=train, order=order)[a.cmd](a)


if __name__ == "__main__":
    main()
