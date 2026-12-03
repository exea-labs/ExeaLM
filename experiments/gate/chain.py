"""The chain selector (docs/library_architecture.md, "Candidates", the combination generator): which of the
shortlisted paragraphs the reader gets, picked one at a time. Each pick is scored with the question and the picks
before it, and the selector stops by picking the empty paragraph.

Why. The first gate (results/expanse/README.md, section 40) scored each paragraph against the question alone and
learned from the reader's loss. On HotpotQA its top 2 held both annotated paragraphs for 53.5% of questions, against
73.5% for the re-ranker's top 2, and the hindsight labels it learned from held both for 35.9%. A bridge paragraph,
which names the entity the answer paragraph is about, saves the reader few bits once the answer paragraph is there,
so labels from the reader's loss drop it. Both annotated paragraphs together lift the 3B's answer F1 from 40.4 (the
re-ranker's top 2) to 47.9. A paragraph that matters only beside another cannot be found by scoring it against the
question alone: the second hop shares the bridge entity with the first pick, not with the question. Reading the picks
so far into the query is the method of multi-hop dense retrieval (Xiong et al., 2021) and Beam Retrieval (Zhang et al.,
2024), here with a cross-encoder over the re-ranker's shortlist.

Labels are the sets' own supporting-paragraph annotations, as Avneh decided for the combination generator: HotpotQA's
and MuSiQue's train splits, and QASPER's train split (the evidence paragraphs an annotator marked). No evaluation split
is trained on. The reader's loss is not used here; choosing among what the selector offers stays the gate's job.

Training groups, from each question's re-ranker top K with any missing supporting paragraph swapped in for the
lowest-ranked other candidate (at evaluation a missing one is the search's loss, not the selector's):
    hop t     the question and t supporting paragraphs already picked (a random order, so either hop may come first),
              the other candidates and the empty paragraph; right picks are every supporting paragraph not yet
              picked, or the empty paragraph once all are. The loss is minus the log of the probability the softmax
              of the scores gives to all right picks together, so the selector may take the hops in any order.
    noise     in 20% of groups after the first hop, the picks so far also hold the best-ranked paragraph that is not
              supporting, with the same right picks: one wrong pick must not end the chain or steer it.
    foreign   for a quarter of questions, another question's top 5 (never one about the same paper), where the empty
              paragraph is the only right pick: abstaining at the first hop.

Fixed before any evaluation score is seen: K = 10, at most 4 picks, greedy; each pick cut to 600 characters in the
query; bge-reranker-v2-m3 as the start, learning rate 1e-5, one epoch, 16 groups a step, 512 tokens a pair; the training
questions whose document hashes even (half_of; about 10,000 from each multi-hop set and half of QASPER's). The other
half is for the gate over chains (chain_gate.py), so the gate learns from chains on questions the selector never saw.
The main arm is chain_auto, the chain as picked (nothing where it abstains); chain_top2 and chain_top3 give the
chain's order cut at 2 and 3 (the chain, then the first hop's scores), for comparison with the re-ranker at the same
count. The kill rule (docs/library_architecture.md):
at least 3 F1 points above the baseline's best arm on a set, at no more than twice its time.

    python experiments/gate/chain.py qasper --split train --out $G/qasper_train_items.jsonl          # network
    python experiments/gate/chain.py train --pools hotpotqa=$G/hotpotqa_train_items.jsonl \\
        musique=$G/musique_train_items.jsonl paper=$G/qasper_train_items.jsonl --docs even \\
        --reranker $CE --init $CE --out $P/models/chain_v1 --log results/expanse/chain_v1_train.json
    python experiments/gate/chain.py order --pools paper=$E/qasper_test_items.jsonl ... --per_set 400 \\
        --reranker $CE --chain $P/models/chain_v1 --out $G/orders_chain.jsonl
    python experiments/baseline/text_rag.py run ... --orders chain=$G/orders_chain.jsonl     # arms chain_auto, ...
"""
import argparse
import json
import math
import os
import random
import sys
import time
import zlib

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "baseline"))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from text_rag import Reranker, load_pool  # noqa: E402

STOP = ""                                      # the empty paragraph: stop, or abstain at the first hop


# ----------------------------------------------------------------------------------------------------------- groups
def cut_chars(text, n):
    """The first n characters of text, cut at a space when one is in the second half."""
    if len(text) <= n:
        return text
    c = text.rfind(" ", 0, n)
    return text[:c if c > n // 2 else n]


def hop_query(question, picked, cut=600):
    """The query for the next pick: the question, then each pick so far (its first `cut` characters)."""
    if not picked:
        return question
    return question + "\n\n" + "\n\n".join(cut_chars(t, cut) for t in picked)


def with_gold(cands, gold):
    """The candidates with every supporting paragraph in: a missing one replaces the lowest-ranked candidate that is
    not supporting. Training only."""
    out = list(cands)
    for g in sorted(gold):
        if g in out:
            continue
        for pos in range(len(out) - 1, -1, -1):
            if out[pos] not in gold:
                out[pos] = g
                break
    return out


def chain_groups(rows, rng, noise=0.2, max_hops=4, cut=600):
    """Hop groups for every question with supporting paragraphs: {query, texts, targets, hop, set, foreign}, where
    texts ends with the empty paragraph and targets index the right picks in texts."""
    groups = []
    for r in rows:
        gold = set(r["gold"])
        if not gold:
            continue
        cands = with_gold(r["cands"], gold)
        perm = [c for c in cands if c in gold]
        rng.shuffle(perm)
        wrong = next((c for c in cands if c not in gold), None)
        for t in range(min(len(perm), max_hops - 1) + 1):
            picked = perm[:t]
            if t and wrong is not None and rng.random() < noise:
                picked = list(picked)
                picked.insert(rng.randrange(len(picked) + 1), wrong)
            left = [c for c in cands if c not in picked]
            targets = [i for i, c in enumerate(left) if c in gold] or [len(left)]
            groups.append(dict(query=hop_query(r["query"], [r["paras"][c] for c in picked], cut),
                               texts=[r["paras"][c] for c in left] + [STOP], targets=targets, hop=t, set=r["set"],
                               foreign=False))
    return groups


def foreign_groups(rows, rng, share=0.25, n=5):
    """For `share` of the questions, another question's top n and the empty paragraph, the empty one the only right
    pick. The other question is never about the same document (QASPER's questions share papers)."""
    if share <= 0 or len({r.get("group", r["id"]) for r in rows}) < 2:
        return []
    out = []
    for i in rng.sample(range(len(rows)), int(share * len(rows))):
        j = rng.randrange(len(rows))
        while rows[j].get("group", rows[j]["id"]) == rows[i].get("group", rows[i]["id"]):
            j = rng.randrange(len(rows))
        texts = [rows[j]["paras"][c] for c in rows[j]["cands"][:n]] + [STOP]
        out.append(dict(query=rows[i]["query"], texts=texts, targets=[len(texts) - 1], hop=0, set=rows[i]["set"],
                        foreign=True))
    return out


def chain_loss(scores, targets):
    """Minus the log of the probability the scores' softmax gives to the right picks together."""
    s = scores.float()
    return torch.logsumexp(s, 0) - torch.logsumexp(s[torch.as_tensor(targets, device=s.device)], 0)


# ----------------------------------------------------------------------------------------------------------- decode
def decode_chains(score, questions, texts, max_hops=4, cut=600, starts=None):
    """Greedy chains for many questions at once. score(pairs) gives one score per (query, paragraph) pair; texts[i]
    are question i's candidates. Returns each question's chain (indices into its candidates, in the order picked; an
    empty chain abstains) and its first hop's scores ({candidate index: score}, the empty paragraph under None).
    starts[i], when given, is a chain question i is forced to begin with; the selector continues it."""
    n = len(questions)
    chains = [list(x) for x in starts] if starts else [[] for _ in range(n)]
    first = [dict() for _ in range(n)]
    active = [i for i in range(n) if not chains[i] or len(chains[i]) < min(max_hops, len(texts[i]))]
    for hop in range(max_hops):
        pairs, owner = [], []
        for i in active:
            q = hop_query(questions[i], [texts[i][j] for j in chains[i]], cut)
            for j in range(len(texts[i])):
                if j not in chains[i]:
                    pairs.append((q, texts[i][j]))
                    owner.append((i, j))
            pairs.append((q, STOP))
            owner.append((i, None))
        if not pairs:
            break
        s = score(pairs)
        fresh = {i for i in active if not chains[i]}
        best = {}
        for (i, j), v in zip(owner, s):
            v = float(v)
            if i in fresh:
                first[i][j] = v
            if i not in best or v > best[i][1]:            # ties: the earlier candidate; the empty paragraph is last
                best[i] = (j, v)
        nxt = []
        for i in active:
            j = best[i][0]
            if j is None:
                continue
            chains[i].append(j)
            if len(chains[i]) < min(max_hops, len(texts[i])):
                nxt.append(i)
        active = nxt
    return chains, first


def chain_order(chain, first, n):
    """A full order of n candidates: the chain, then the rest by the first hop's scores."""
    rest = sorted((j for j in range(n) if j not in chain), key=lambda j: (-first.get(j, -math.inf), j))
    return list(chain) + rest


def chain_metrics(rows, chains):
    """Set by set, on the questions whose supporting paragraphs are all among the candidates: how often the chain is
    exactly them, its recall, precision and length, and how often the re-ranker's top n is exactly them, where n is
    the true number (which the re-ranker is told and the chain is not)."""
    by = {}
    for r, ch in zip(rows, chains):
        gold, cands = set(r["gold"]), list(r["cands"])
        if not gold or not gold <= set(cands):
            continue
        picked = {cands[j] for j in ch}
        m = by.setdefault(r["set"], dict(n=0, exact=0.0, recall=0.0, precision=0.0, length=0.0, reranker_exact=0.0))
        m["n"] += 1
        m["exact"] += picked == gold
        m["recall"] += len(picked & gold) / len(gold)
        m["precision"] += len(picked & gold) / len(picked) if picked else 0.0
        m["length"] += len(picked)
        m["reranker_exact"] += set(cands[:len(gold)]) == gold
    return {s: dict(n=m["n"], **{k: round(m[k] / m["n"], 4) for k in m if k != "n"}) for s, m in sorted(by.items())}


# ------------------------------------------------------------------------------------------------------------ train
def backward_in_chunks(batch, logits, loss_of, micro):
    """Backpropagate the batch's mean loss `micro` groups at a time, so one forward pass never holds the whole batch
    (16 groups of 11 pairs of 512 tokens ran out of memory on an 80 GB H100); the gradients add up to the whole
    batch's. logits(pairs) scores (query, text) pairs; loss_of(scores, group) is one group's loss. Returns the mean."""
    total = 0.0
    for c in range(0, len(batch), max(1, micro)):
        chunk = batch[c:c + max(1, micro)]
        s = logits([(g["query"], t) for g in chunk for t in g["texts"]])
        loss, at = 0.0, 0
        for g in chunk:
            loss = loss + loss_of(s[at:at + len(g["texts"])], g)
            at += len(g["texts"])
        (loss / len(batch)).backward()
        total += float(loss.detach()) if torch.is_tensor(loss) else float(loss)
    return total / len(batch)


def rank(rows, dev, a):
    """Each row's re-ranker order (E5's top `top`, then the cross-encoder) and its top K as r["cands"]."""
    from gate import ranked
    return ranked(rows, dev, a.dense, a.reranker, a.top, a.k)


def load_cross_encoder(init, dev):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(init)
    model = AutoModelForSequenceClassification.from_pretrained(init, dtype=torch.float32).to(dev)
    return tok, model


def half_of(r):
    """"even" or "odd": the half of the training documents a question belongs to, from a hash of its document (a
    QASPER paper, or the question itself), so the selector and the gate over chains can learn from different halves."""
    return "odd" if zlib.crc32(f"{r['set']}:{r.get('group', r['id'])}".encode()) % 2 else "even"


def read_pools(a):
    rows = []
    for spec in a.pools:
        name, path = spec.split("=", 1)
        got = load_pool(name, path, a.per_set)
        if getattr(a, "docs", "all") != "all":
            got = [r for r in got if half_of(r) == a.docs]
        if a.limit:                                       # after the half, so --limit counts the half's questions
            kept, taken = [], {}
            for r in got:
                taken[r["set"]] = taken.get(r["set"], 0) + 1
                if taken[r["set"]] <= a.limit:
                    kept.append(r)
            got = kept
        rows += got
    return [r for r in rows if r["kind"] == "qa"]


def train(a):
    torch.manual_seed(0)
    rng = random.Random(0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    rows = read_pools(a)
    rank(rows, dev, a)
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    print(f"{len(rows)} questions ranked ({time.time() - t0:.0f}s)", flush=True)
    docs = sorted({(r["set"], r.get("group", r["id"])) for r in rows})
    rng.shuffle(docs)
    held = set(docs[:max(1, int(len(docs) * a.val))])               # held out by document, not by question
    val_rows = [r for r in rows if (r["set"], r.get("group", r["id"])) in held]
    tr_rows = [r for r in rows if (r["set"], r.get("group", r["id"])) not in held]
    groups = chain_groups(tr_rows, rng, a.noise, a.max_hops, a.cut) + foreign_groups(tr_rows, rng, a.negatives)
    val_foreign = foreign_groups(val_rows, rng, a.negatives)
    rng.shuffle(groups)
    print(f"groups: {len(groups)} training ({sum(g['foreign'] for g in groups)} foreign) from {len(tr_rows)} "
          f"questions; {len(val_rows)} held-out questions", flush=True)
    tok, model = load_cross_encoder(a.init, dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    steps = max(1, a.epochs * math.ceil(len(groups) / a.groups))
    warm = max(1, int(0.05 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm, max(0.0, (steps - s) / (steps - warm
                                                                                                         or 1))))
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if dev.type == "cuda" else torch.autocast("cpu", enabled=False)

    def logits(pairs):
        enc = tok([q for q, _ in pairs], [t for _, t in pairs], padding=True, truncation=True, max_length=a.max_len,
                  return_tensors="pt").to(dev)
        with amp:
            return model(**enc).logits.view(-1).float()

    @torch.no_grad()
    def score(pairs, bs=128):
        out = np.empty(len(pairs), dtype=np.float32)
        order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]) + len(pairs[i][1]))
        for b in range(0, len(order), bs):
            idx = order[b:b + bs]
            out[idx] = logits([pairs[i] for i in idx]).cpu().numpy()
        return out

    def evaluate():
        model.eval()
        chains, _ = decode_chains(score, [r["query"] for r in val_rows],
                                  [[r["paras"][c] for c in r["cands"]] for r in val_rows], a.max_hops, a.cut)
        out = dict(held_out=chain_metrics(val_rows, chains), abstains_own=round(float(np.mean(
            [not c for c in chains])), 4) if chains else None)
        if val_foreign:
            s = score([(g["query"], t) for g in val_foreign for t in g["texts"]])
            at, stops = 0, []
            for g in val_foreign:
                v = s[at:at + len(g["texts"])]
                at += len(g["texts"])
                stops.append(int(np.argmax(v)) == len(v) - 1)
            out["abstains_foreign"] = round(float(np.mean(stops)), 4)
        model.train()
        return out

    log = dict(groups=len(groups), foreign=sum(g["foreign"] for g in groups), questions=len(tr_rows),
               held_out_questions=len(val_rows), before=evaluate(), steps=[])
    print(f"before: {log['before']}", flush=True)
    model.train()
    t1, step, stopped = time.time(), 0, None
    for ep in range(a.epochs):
        for i in range(0, len(groups), a.groups):
            batch = groups[i:i + a.groups]
            opt.zero_grad()
            loss = backward_in_chunks(batch, logits, lambda sc, g: chain_loss(sc, g["targets"]), a.micro)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            if step % a.every == 0 or step == steps:
                ev = evaluate()
                log["steps"].append(dict(step=step, loss=round(float(loss), 4), **ev))
                print(f"step {step}/{steps}: loss {float(loss):.4f}, {ev} ({time.time() - t1:.0f}s)", flush=True)
            if a.max_hours and time.time() - t0 > 3600 * a.max_hours:
                stopped = step
                break
        if stopped:
            break
    log["after"] = evaluate()
    log["stopped_early_at"] = stopped
    log["steps_planned"] = steps
    log["seconds"] = round(time.time() - t0)
    os.makedirs(a.out, exist_ok=True)
    model.save_pretrained(a.out)
    tok.save_pretrained(a.out)
    meta = dict(init=a.init, lr=a.lr, epochs=a.epochs, groups_per_step=a.groups, max_len=a.max_len, k=a.k,
                max_hops=a.max_hops, cut=a.cut, noise=a.noise, negatives=a.negatives, pools=a.pools, limit=a.limit)
    json.dump(dict(log, **meta), open(os.path.join(a.out, "train_log.json"), "w"), indent=1)
    if a.log:
        os.makedirs(os.path.dirname(os.path.abspath(a.log)), exist_ok=True)
        json.dump(dict(log, **meta), open(a.log, "w"), indent=1)
    print(f"saved {a.out}: {log['after']}")


# ------------------------------------------------------------------------------------------------------------ order
def order(a):
    """{set, id, order, k, abstain, secs} lines for text_rag.py --orders: the chain first, then the rest of the
    re-ranker's top K by the first hop's scores, then the rest of the re-ranker's order. k is the chain's length;
    secs the selector's seconds a question in that set (the search and re-ranking are counted by text_rag.py)."""
    from exealm.train.pretrain import pick_device
    dev = pick_device(a.device)
    rows = read_pools(a)
    rank(rows, dev, a)
    sel = Reranker(a.chain, dev)
    out = []
    for s in sorted({r["set"] for r in rows}):
        rs = [r for r in rows if r["set"] == s]
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t = time.time()
        chains, first = decode_chains(sel, [r["query"] for r in rs], [[r["paras"][c] for c in r["cands"]] for r in rs],
                                      a.max_hops, a.cut)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        secs = (time.time() - t) / max(1, len(rs))
        for r, ch, f in zip(rs, chains, first):
            o = [r["cands"][j] for j in chain_order(ch, f, len(r["cands"]))]
            o += [i for i in r["order_ce"] if i not in set(o)]
            out.append(dict(set=s, id=r["id"], order=o, k=len(ch), abstain=not ch, secs=round(secs, 4)))
        lens = [len(c) for c in chains]
        print(f"{s}: {len(rs)} questions, chain length " + ", ".join(
            f"{n}: {lens.count(n)}" for n in range(a.max_hops + 1)) + f"; {secs * 1000:.1f} ms a question", flush=True)
        g = [(r, c) for r, c in zip(rs, chains) if r["gold"]]
        if g:
            print(f"   against the annotations: {chain_metrics([r for r, _ in g], [c for _, c in g])}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for o in out:
            f.write(json.dumps(o) + "\n")
    print(f"wrote {len(out)} orders to {a.out}")


def qasper(a):
    """QASPER's questions for the paper pool (text_rag.py load_pool "paper"): the paper's text, the first answerable
    annotator's answer and evidence. Needs the network."""
    sys.path.insert(0, os.path.join(HERE, "..", "external"))
    from indep_build import qasper_items
    got = qasper_items(a.split)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for it in got:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"wrote {len(got)} QASPER {a.split} questions to {a.out}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--pools", nargs="+", required=True, help="name=path, as text_rag.py takes them")
        p.add_argument("--per_set", type=int, default=0, help="at most this many questions a set (library pool)")
        p.add_argument("--limit", type=int, default=0, help="at most this many questions a set, every pool")
        p.add_argument("--dense", default="intfloat/e5-large-v2")
        p.add_argument("--reranker", default="BAAI/bge-reranker-v2-m3")
        p.add_argument("--top", type=int, default=50)
        p.add_argument("--k", type=int, default=10, help="the re-ranker's top k are the selector's candidates")
        p.add_argument("--max_hops", type=int, default=4)
        p.add_argument("--cut", type=int, default=600, help="characters of each pick read into the next query")
        p.add_argument("--docs", choices=["all", "even", "odd"], default="all", help="only the questions of this "
                       "half of the documents (half_of): the selector trains on one half, the gate over chains on the "
                       "other")

    tr = sub.add_parser("train")
    common(tr)
    tr.add_argument("--init", default="BAAI/bge-reranker-v2-m3")
    tr.add_argument("--lr", type=float, default=1e-5)
    tr.add_argument("--epochs", type=int, default=1)
    tr.add_argument("--groups", type=int, default=16, help="hop groups a step")
    tr.add_argument("--micro", type=int, default=4, help="groups a forward pass (gradients added over the step)")
    tr.add_argument("--max_len", type=int, default=512)
    tr.add_argument("--noise", type=float, default=0.2)
    tr.add_argument("--negatives", type=float, default=0.25)
    tr.add_argument("--val", type=float, default=0.05, help="share of documents held out")
    tr.add_argument("--every", type=int, default=1000, help="evaluate every this many steps")
    tr.add_argument("--max_hours", type=float, default=0.0, help="stop training and save after this many hours")
    tr.add_argument("--log", default=None, help="also write the training log here (in the repository)")
    tr.add_argument("--out", required=True)
    od = sub.add_parser("order")
    common(od)
    od.add_argument("--chain", required=True, help="the trained selector (a cross-encoder folder)")
    od.add_argument("--device", default="auto")
    od.add_argument("--out", required=True)
    qa = sub.add_parser("qasper")
    qa.add_argument("--split", default="train")
    qa.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    dict(train=train, order=order, qasper=qasper)[a.cmd](a)


if __name__ == "__main__":
    main()
