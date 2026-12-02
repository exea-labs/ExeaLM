"""The gate over chains (docs/library_architecture.md, order, step 3): the chain selector (chain.py) proposes a few
sets of paragraphs for a question, and the gate picks the set the reader answers best from, or nothing.

The selector learns which paragraphs the annotators marked; the reader's own loss says which evidence helps it answer.
The two disagree in a useful way (results/expanse/README.md, section 40): on HotpotQA the hindsight oracle's top 2,
chosen by the 0.5B reader's loss with the answer known, scores 49.0 F1 with the 3B reader against 47.9 for the two
annotated paragraphs. The first gate learned from that signal but ranked single paragraphs against the question alone,
which lost bridge paragraphs. Here it ranks whole sets that the selector built hop by hop, so a bridge paragraph
arrives already paired with the paragraph it leads to.

Candidates for each question, fixed before any score is seen:
    greedy    the selector's own chain (what chain.py's chain_auto gives), so the gate can always do what the selector
              alone does
    beam      the selector's best chains by beam search (width 3; a chain's score is the sum over its hops of the
              log-softmax of its pick among that hop's options, the stop included), until the greedy chain and these
              make 3 different sets
    explore   2 chains from outside those 3: each starts with the best first-hop paragraph that none of them holds,
              and the selector continues it greedily (the decisions table's 2 exploration slots of 5)
    none      the empty set: give nothing
Sets are compared as sets: a chain found twice, in either order, is kept once.

Labels are hindsight from the 0.5B reader (hf:ragpost_exealm_500m_v2): its bits on the known answer given each set,
packed and read exactly as text_rag.py gives evidence to the reader it scores (the set in pick order within the two
windows' budget, the first pick last, next to the question; read window by window). The gate is a cross-encoder over
(question, the set's paragraphs), started from the selector's weights and trained so the softmax of its scores over a
question's sets matches the softmax of minus the labels over 2 bits (the listwise distillation of the first gate, from
Atlas and REPLUG). Questions come from the half of the training documents the selector never trained on (chain.py
half_of: the selector takes "even", the gate "odd"), 5,000 from each multi-hop set and all of QASPER's half.

Arms for text_rag.py (each gives as many paragraphs as its set holds; nothing for the empty set):
    cgate_auto   the gate's pick: the main arm, chosen before the run
    csel_auto    the greedy chain, the selector without the gate (the same as chain_auto; a check on the orders)
    chind_auto   the set with the lowest label (the reader's loss with the answer known): this candidate list's ceiling
The kill rule: cgate_auto at least 3 F1 points above the baseline's best arm on a set, at no more than twice its time.
Its time is the search, the re-ranking, the selector's beam and exploration, and the gate, per question.

Stages:
    cands   rank each question's paragraphs (E5's top 50, then the re-ranker; the top 10 are the selector's
            candidates) and build its candidate sets with the selector
    label   the reader's bits on the answer given each set
    train   fine-tune the gate on labelled sets, with 5% of documents held out
    order   one order line per question, for text_rag.py --orders: by the gate, the beam, or the labels (--pick)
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
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "baseline"))
sys.path.insert(0, os.path.join(HERE, "..", "trm"))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
import chain as C  # noqa: E402
from gate import listwise_loss  # noqa: E402
from text_rag import Reranker, head, pack  # noqa: E402
from exealm import MemoryContext  # noqa: E402


# ----------------------------------------------------------------------------------------------------- candidates
def beam_chains(score, questions, texts, beam=3, max_hops=4, cut=600):
    """The selector's `beam` best finished chains for each question, best first, as [(chain, log-probability)], and
    each question's first-hop scores ({candidate index: score}, the stop under None). A chain ends by picking the
    stop, by reaching max_hops, or by using every candidate; chains holding the same set (in any order) count once,
    and the stop can be the first pick (the empty chain: abstain)."""
    n = len(questions)
    beams = [[((), 0.0, False)] for _ in range(n)]            # (chain, log-probability, finished)
    first = [dict() for _ in range(n)]
    for hop in range(max_hops):
        pairs, owner = [], []
        for i in range(n):
            for b, (ch, _, fin) in enumerate(beams[i]):
                if fin:
                    continue
                q = C.hop_query(questions[i], [texts[i][j] for j in ch], cut)
                for j in range(len(texts[i])):
                    if j not in ch:
                        pairs.append((q, texts[i][j]))
                        owner.append((i, b, j))
                pairs.append((q, C.STOP))
                owner.append((i, b, None))
        if not pairs:
            break
        s = np.asarray(score(pairs), dtype=np.float64)
        by = {}
        for k, (i, b, _) in enumerate(owner):
            by.setdefault((i, b), []).append(k)
        grown = [[x for x in beams[i] if x[2]] for i in range(n)]
        for (i, b), ks in by.items():
            v = s[ks]
            logp = v - (v.max() + math.log(float(np.exp(v - v.max()).sum())))
            ch, lp, _ = beams[i][b]
            for k, l in zip(ks, logp):
                j = owner[k][2]
                if hop == 0:
                    first[i][j] = float(s[k])
                if j is None:
                    grown[i].append((ch, lp + float(l), True))
                else:
                    longer = ch + (j,)
                    grown[i].append((longer, lp + float(l), len(longer) >= min(max_hops, len(texts[i]))))
        for i in range(n):
            best = {}
            for ch, lp, fin in grown[i]:
                key = (frozenset(ch), fin)
                if key not in best or lp > best[key][1]:
                    best[key] = (ch, lp, fin)
            beams[i] = sorted(best.values(), key=lambda x: -x[1])[:beam]
        if all(x[2] for bm in beams for x in bm):
            break
    return [[(list(ch), float(lp)) for ch, lp, fin in bm if fin] for bm in beams], first


def candidate_sets(score, questions, texts, beam=3, explore=2, max_hops=4, cut=600, spot=3):
    """Each question's candidate sets: [{chain, kind, logp}]. First the greedy chain (so the first set is the
    selector's own pick), then the beam's chains, best first, until there are `spot` different sets; then the
    exploration chains, then the empty set, each set once. The empty set's kind is "none" whichever source found it.
    A beam chain's log-probability ranks it; the greedy chain's is not computed (None)."""
    greedy, _ = C.decode_chains(score, questions, texts, max_hops, cut)
    beams, first = beam_chains(score, questions, texts, beam, max_hops, cut)
    spots = []
    for g, bm in zip(greedy, beams):
        sp, seen = [(g, "greedy", None)], {frozenset(g)}
        for ch, lp in bm:
            if len(sp) < spot and frozenset(ch) not in seen:
                seen.add(frozenset(ch))
                sp.append((ch, "beam", lp))
        spots.append(sp)
    starts, owner = [], []
    for i, sp in enumerate(spots):
        inside = {j for ch, _, _ in sp for j in ch}
        outside = [j for j in sorted((j for j in first[i] if j is not None), key=lambda j: (-first[i][j], j))
                   if j not in inside][:explore]
        for j in outside:
            starts.append([j])
            owner.append(i)
    explored, _ = C.decode_chains(score, [questions[i] for i in owner], [texts[i] for i in owner], max_hops, cut,
                                  starts=starts) if starts else ([], None)
    out = []
    for i, sp in enumerate(spots):
        seen, sets = set(), []

        def add(ch, kind, lp=None):
            key = frozenset(ch)
            if key not in seen:
                seen.add(key)
                sets.append(dict(chain=list(ch), kind=kind if ch else "none",
                                 logp=None if lp is None else round(lp, 4)))

        for ch, kind, lp in sp:
            add(ch, kind, lp)
        for k, o in enumerate(owner):
            if o == i:
                add(explored[k], "explore")
        add([], "none")
        out.append(sets)
    return out


def empty_index(r):
    return next(i for i, st in enumerate(r["sets"]) if not st["chain"])


def set_text(texts, chain, cut=600):
    """What the gate reads for a set: its paragraphs in pick order, each cut to `cut` characters."""
    return "\n\n".join(C.cut_chars(texts[j], cut) for j in chain)


# ---------------------------------------------------------------------------------------------------------- labels
def stream_job(tok, eot, head_text, prefix, target):
    """(ids, index of the first target token): <|endoftext|>, then the evidence, prefix and target, uncut."""
    enc = tok.encode(head_text + prefix + target)
    cut = len(head_text) + len(prefix)
    first = next(i for i, (s, e) in enumerate(enc.offsets) if e > cut)
    return [eot] + enc.ids, first + 1


@torch.no_grad()
def batch_bits_stream(model, jobs, eot, dev, window=512, bs=32):
    """Bits on the target tokens of each (ids, first target index) job, read window by window from the row's start
    (text_rag.score_text's reading, for many rows at once). Rows are padded on the right: each row's own tokens come
    before its padding, so the padding changes nothing in them."""
    out = [0.0] * len(jobs)
    order = sorted(range(len(jobs)), key=lambda i: len(jobs[i][0]))
    for b in range(0, len(order), bs):
        idx = order[b:b + bs]
        L = max(len(jobs[i][0]) for i in idx)
        x = torch.full((len(idx), L), eot, dtype=torch.long)
        for r, i in enumerate(idx):
            x[r, :len(jobs[i][0])] = torch.tensor(jobs[i][0])
        x = x.to(dev)
        state, logits = {}, []
        for s in range(0, L, window):
            logits.append(model(x[:, s:s + window], MemoryContext(stream=state))[0])
        lp = torch.cat(logits, 1).float().log_softmax(-1)
        for r, i in enumerate(idx):
            ids, first = jobs[i]
            t = x[r, first:len(ids)]
            out[i] = float(-lp[r, first - 1:len(ids) - 1].gather(1, t[:, None]).sum() / math.log(2))
    return out


# ------------------------------------------------------------------------------------------------------------ stages
def clock(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()
    return time.time()


def cands(a):
    from exealm.train.pretrain import pick_device
    dev = pick_device(a.device)
    t0 = time.time()
    rows = C.read_pools(a)
    C.rank(rows, dev, a)
    print(f"{len(rows)} questions ranked ({time.time() - t0:.0f}s)", flush=True)
    sel = Reranker(a.chain, dev)
    out = []
    for s in sorted({r["set"] for r in rows}):
        rs = [r for r in rows if r["set"] == s]
        texts = [[r["paras"][c] for c in r["cands"]] for r in rs]
        t = clock(dev)
        sets = candidate_sets(sel, [r["query"] for r in rs], texts, a.beam, a.explore, a.max_hops, a.cut, a.spot)
        secs = (clock(dev) - t) / max(1, len(rs))
        for r, tx, cs in zip(rs, texts, sets):
            out.append(dict(set=s, id=r["id"], group=r.get("group", r["id"]), query=r["query"], prefix=r["prefix"],
                            target=r["target"], bytes=r["bytes"], cands=r["cands"], texts=tx, gold=sorted(r["gold"]),
                            order_ce=r["order_ce"], sets=cs, secs=round(secs, 4)))
        n = [len(cs) for cs in sets]
        print(f"{s}: {len(rs)} questions, {np.mean(n):.2f} sets a question, {secs * 1000:.1f} ms a question "
              f"({time.time() - t0:.0f}s)", flush=True)
    write(a.out, out)


def label(a):
    from exealm.data.tokenizer import load as load_tokenizer
    from exealm.train.pretrain import pick_device
    from evidence_loop import load_ckpt
    dev = pick_device(a.device)
    t0 = time.time()
    rows = read(a.cands, a.limit)
    tok = load_tokenizer(a.tokenizer)
    tok.no_truncation()
    tok.no_padding()
    eot = tok.token_to_id("<|endoftext|>")
    counts = {}

    def ntok(text):
        if text not in counts:
            counts[text] = len(tok.encode(text).ids)
        return counts[text]

    jobs = []
    for r in rows:
        budget = 2 * a.window - 1 - ntok(r["prefix"]) - a.answer_room          # text_rag.py's budget
        for st in r["sets"]:
            kept = pack(r["texts"], st["chain"], ntok, budget, k=len(st["chain"])) if st["chain"] else []
            jobs.append(stream_job(tok, eot, head(kept), r["prefix"], r["target"]))
    model, name = load_ckpt(a.ckpt, dev)
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if dev.type == "cuda" else torch.autocast("cpu", enabled=False)
    with amp:
        got = batch_bits_stream(model, jobs, eot, dev, a.window, a.batch)
    at = 0
    for r in rows:
        r["bits"] = [round(x, 4) for x in got[at:at + len(r["sets"])]]
        r["reader"] = name
        at += len(r["sets"])
    write(a.out, rows)
    best = [r["sets"][int(np.argmin(r["bits"]))]["kind"] for r in rows]
    print(f"labelled {len(rows)} questions, {len(jobs)} sets ({time.time() - t0:.0f}s); the reader's best set is "
          + ", ".join(f"{k} {best.count(k) / len(best):.3f}" for k in ("greedy", "beam", "explore", "none")),
          flush=True)


def regret(rows, picks):
    """How often a pick is the set with the lowest label, and how many bits per byte of answer it costs against it."""
    if not rows:
        return dict(n=0)
    agree = [p == int(np.argmin(r["bits"])) for r, p in zip(rows, picks)]
    lost = sum(r["bits"][p] - min(r["bits"]) for r, p in zip(rows, picks))
    return dict(n=len(rows), best=round(float(np.mean(agree)), 4),
                regret_bpb=round(lost / max(1, sum(r["bytes"] for r in rows)), 4))


def train(a):
    torch.manual_seed(0)
    rng = random.Random(0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = [r for r in read(a.labels, 0) if len(r["sets"]) >= 2]
    docs = sorted({(r["set"], r["group"]) for r in rows})
    rng.shuffle(docs)
    held = set(docs[:max(1, int(len(docs) * a.val))])
    val = [r for r in rows if (r["set"], r["group"]) in held]
    tr = [r for r in rows if (r["set"], r["group"]) not in held]

    def group(r):
        return dict(query=r["query"], texts=[set_text(r["texts"], st["chain"], a.cut) for st in r["sets"]],
                    labels=r["bits"])

    groups = [group(r) for r in tr]
    print(f"{len(groups)} training questions, {len(val)} held out", flush=True)
    tok, model = C.load_cross_encoder(a.init, dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    steps = max(1, a.epochs * math.ceil(len(groups) / a.questions))
    warm = max(1, int(0.05 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm, max(0.0, (steps - s) /
                                                                                     (steps - warm or 1))))
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if dev.type == "cuda" else torch.autocast("cpu", enabled=False)

    def logits(pairs):
        enc = tok([q for q, _ in pairs], [t for _, t in pairs], padding=True, truncation=True, max_length=a.max_len,
                  return_tensors="pt").to(dev)
        with amp:
            return model(**enc).logits.view(-1).float()

    @torch.no_grad()
    def evaluate():
        model.eval()
        picks = []
        for i in range(0, len(val), a.questions):
            batch = [group(r) for r in val[i:i + a.questions]]
            s = logits([(g["query"], t) for g in batch for t in g["texts"]]).cpu().numpy()
            at = 0
            for g in batch:
                picks.append(int(np.argmax(s[at:at + len(g["texts"])])))
                at += len(g["texts"])
        model.train()
        nothing = [empty_index(r) for r in val]
        return dict(gate=regret(val, picks), selector=regret(val, [0] * len(val)), nothing=regret(val, nothing),
                    gate_abstains=round(float(np.mean([r["sets"][p]["kind"] == "none" for r, p in zip(val, picks)])),
                                        4) if val else None)

    log = dict(questions=len(groups), held_out=len(val), before=evaluate(), steps=[])
    print(f"before: {log['before']}", flush=True)
    model.train()
    step, t0 = 0, time.time()
    for ep in range(a.epochs):
        rng.shuffle(groups)
        for i in range(0, len(groups), a.questions):
            batch = groups[i:i + a.questions]
            s = logits([(g["query"], t) for g in batch for t in g["texts"]])
            loss, at = 0.0, 0
            for g in batch:
                loss = loss + listwise_loss(s[at:at + len(g["texts"])], g["labels"], a.temp)
                at += len(g["texts"])
            loss = loss / len(batch)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            if step % a.every == 0 or step == steps:
                ev = evaluate()
                log["steps"].append(dict(step=step, loss=round(float(loss), 4), **ev))
                print(f"step {step}/{steps}: loss {float(loss):.4f}, {ev} ({time.time() - t0:.0f}s)", flush=True)
    log["after"] = evaluate()
    log["seconds"] = round(time.time() - t0)
    os.makedirs(a.out, exist_ok=True)
    model.save_pretrained(a.out)
    tok.save_pretrained(a.out)
    meta = dict(init=a.init, lr=a.lr, temp=a.temp, epochs=a.epochs, questions_per_step=a.questions, max_len=a.max_len,
                cut=a.cut, labels=a.labels)
    json.dump(dict(log, **meta), open(os.path.join(a.out, "train_log.json"), "w"), indent=1)
    if a.log:
        os.makedirs(os.path.dirname(os.path.abspath(a.log)), exist_ok=True)
        json.dump(dict(log, **meta), open(a.log, "w"), indent=1)
    print(f"saved {a.out}: {log['after']}")


def order(a):
    """{set, id, order, k, abstain, kind, secs}: the picked set first (in pick order), then the rest of the
    re-ranker's order. secs: the selector's time a question (greedy, beam and exploration, from cands) plus, for the
    gate, its own."""
    from exealm.train.pretrain import pick_device
    rows = read(a.rows, 0)
    picks, extra = [], {}
    if a.pick == "labels":
        picks = [int(np.argmin(r["bits"])) for r in rows]
    elif a.pick == "selector":
        picks = [0] * len(rows)                           # the first set is the selector's greedy chain
    else:
        dev = pick_device(a.device)
        g = Reranker(a.gate, dev)
        for s in sorted({r["set"] for r in rows}):
            rs = [r for r in rows if r["set"] == s]
            t = clock(dev)
            sc = g([(r["query"], set_text(r["texts"], st["chain"], a.cut)) for r in rs for st in r["sets"]])
            extra[s] = (clock(dev) - t) / max(1, len(rs))
            at = 0
            for r in rs:
                r["_pick"] = int(np.argmax(sc[at:at + len(r["sets"])]))
                at += len(r["sets"])
        picks = [r.pop("_pick") for r in rows]
    out = []
    for r, p in zip(rows, picks):
        ch = [r["cands"][j] for j in r["sets"][p]["chain"]]
        o = ch + [i for i in r["order_ce"] if i not in set(ch)]
        out.append(dict(set=r["set"], id=r["id"], order=o, k=len(ch), abstain=not ch, kind=r["sets"][p]["kind"],
                        secs=round(r["secs"] + extra.get(r["set"], 0.0), 4)))
    write(a.out, out)
    kinds = [o["kind"] for o in out]
    print(f"wrote {len(out)} orders by {a.pick} to {a.out}; picked " +
          ", ".join(f"{k} {kinds.count(k)}" for k in ("greedy", "beam", "explore", "none")))


# ----------------------------------------------------------------------------------------------------------- files
def read(path, limit):
    rows, taken = [], {}
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        taken[r["set"]] = taken.get(r["set"], 0) + 1
        if not limit or taken[r["set"]] <= limit:
            rows.append(r)
    return rows


def write(path, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(path + ".tmp", path)
    print(f"wrote {len(rows)} lines to {path}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    cd = sub.add_parser("cands")
    cd.add_argument("--pools", nargs="+", required=True, help="name=path, as text_rag.py takes them")
    cd.add_argument("--per_set", type=int, default=0)
    cd.add_argument("--limit", type=int, default=0)
    cd.add_argument("--docs", choices=["all", "even", "odd"], default="all")
    cd.add_argument("--dense", default="intfloat/e5-large-v2")
    cd.add_argument("--reranker", default="BAAI/bge-reranker-v2-m3")
    cd.add_argument("--top", type=int, default=50)
    cd.add_argument("--k", type=int, default=10)
    cd.add_argument("--chain", required=True, help="the trained selector (chain.py train)")
    cd.add_argument("--beam", type=int, default=3)
    cd.add_argument("--explore", type=int, default=2)
    cd.add_argument("--spot", type=int, default=3, help="the greedy chain and the beam's chains, this many sets")
    cd.add_argument("--max_hops", type=int, default=4)
    cd.add_argument("--cut", type=int, default=600)
    cd.add_argument("--device", default="auto")
    cd.add_argument("--out", required=True)
    lb = sub.add_parser("label")
    lb.add_argument("--cands", required=True)
    lb.add_argument("--limit", type=int, default=0, help="at most this many questions a set")
    lb.add_argument("--ckpt", required=True)
    lb.add_argument("--tokenizer", default="data/exealm-pretrain/slice-30b-r2/tokenizer")
    lb.add_argument("--window", type=int, default=512)
    lb.add_argument("--answer_room", type=int, default=64)
    lb.add_argument("--batch", type=int, default=32)
    lb.add_argument("--device", default="auto")
    lb.add_argument("--out", required=True)
    tr = sub.add_parser("train")
    tr.add_argument("--labels", required=True)
    tr.add_argument("--init", required=True, help="the selector's folder (or any cross-encoder)")
    tr.add_argument("--lr", type=float, default=1e-5)
    tr.add_argument("--temp", type=float, default=2.0, help="bits: a set 2 bits worse is e times less likely")
    tr.add_argument("--epochs", type=int, default=2)
    tr.add_argument("--questions", type=int, default=16, help="questions a step (each with all its sets)")
    tr.add_argument("--max_len", type=int, default=512)
    tr.add_argument("--cut", type=int, default=600)
    tr.add_argument("--val", type=float, default=0.05)
    tr.add_argument("--every", type=int, default=200)
    tr.add_argument("--log", default=None)
    tr.add_argument("--out", required=True)
    od = sub.add_parser("order")
    od.add_argument("--rows", required=True, help="cands output (labels output for --pick labels)")
    od.add_argument("--pick", choices=["gate", "selector", "labels"], default="gate")
    od.add_argument("--gate", default=None)
    od.add_argument("--cut", type=int, default=600)
    od.add_argument("--device", default="auto")
    od.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    dict(cands=cands, label=label, train=train, order=order)[a.cmd](a)


if __name__ == "__main__":
    main()
