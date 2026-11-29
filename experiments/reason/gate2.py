"""Reasoning vectors built from the library's own answers: the gate of gate.py, done the way the bet means it.

gate.py drove its add-on with chains of the same reasoning type from unrelated topics, which tests whether a kind of
reasoning transfers, not whether reasoning grounded in the library helps; and its vector's path started switched off
(the scales start at zero and get gradients only once the add-on has grown). Here each question's vector comes from
the library: the frozen model reads the question with its facts (its source entry, the instruction, the context), and
that state picks the k solved library tasks nearest to it (train topics only, never its own topic) from a pool of
--pool training tasks. Each of those is read with its own entry, and the model's state over its answer is its
reasoning chain. The mean of the k chains drives a Specializer on layers 9-13 that now also adds an r-dependent shift
to each layer's output (zero at the start, with gradients from the first step), and whose scales are live from the
first step.

Arms (the same Specializer, steps, batches and seed; only r differs):
    generic     one learned vector for every question
    retrieved   the mean chain of the k library tasks nearest to the question and its facts
    shuffled    the retrieved chains of another question (trained the same way): does the match matter
Scored without training:
    none        no add-on
    text        the nearest library task itself (instruction, context, answer) read as text before the entry: do the
                retrieved chains help when the model simply reads them
Held-out library tasks (held-out topics), --per_type of each of seven types; 95% intervals from resampling topics.

Rule, fixed before any score is seen (bits per byte on the targets):
    retrieved at least 1% lower than both generic and shuffled, both intervals below 1: library-grounded reasoning
        vectors specialize the model; build the chain embedder and the diffusion model
    else text at least 1% lower than none, interval below 1: the retrieved chains help as text, not as vectors
    otherwise: drop the bet

    python experiments/reason/gate2.py --ckpt runs/ragpost_exealm_500m_v2_ctrl --out results/expanse/reason_gate2.json
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "library"))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from gate import TYPES, Specializer, batch_of, bits, build, paired  # noqa: E402


class Specializer2(Specializer):
    """gate.Specializer with live scales and an r-dependent shift added to each chosen layer's output."""

    def __init__(self, d, layers, n_types, rank=32):
        super().__init__(d, layers, n_types, rank)
        nn.init.normal_(self.to_s.weight, std=0.5 / math.sqrt(d))
        self.to_shift = nn.Linear(d, len(layers) * d, bias=False)
        nn.init.zeros_(self.to_shift.weight)
        self.shift = None

    def set(self, r):
        super().set(r)
        self.shift = self.to_shift(self.rnorm(r.float())).view(r.shape[0], len(self.layers), -1)

    def delta(self, j, x):
        return super().delta(j, x) + self.shift[:, j, None, :].to(x.dtype)


@torch.no_grad()
def pooled(model, seqs, layer, eot, dev, batch=32):
    """The input of `layer`, averaged over each sequence's prompt (after <|endoftext|>, before the target) and over its
    target: (prompt means, target means), each (N, d) on the CPU."""
    from exealm import MemoryContext
    got = {}
    h = model.mlps[layer - 1].register_forward_hook(lambda m, i, o: got.__setitem__("h", o))
    P, T = [], []
    try:
        for b in range(0, len(seqs), batch):
            ss = seqs[b:b + batch]
            x, _ = batch_of(ss, eot, dev)
            model(x, MemoryContext())
            H = got["h"].float()
            for r, s in enumerate(ss):
                P.append(H[r, 1:s["t0"]].mean(0).cpu())
                T.append(H[r, s["t0"]:len(s["ids"])].mean(0).cpu())
    finally:
        h.remove()
    return torch.stack(P), torch.stack(T)


def neighbours(keys, pool_keys, item_topics, pool_topics, k, dev, chunk=1024):
    """For each key, the k pool entries most similar (cosine) that are not from its own topic."""
    pk = torch.nn.functional.normalize(pool_keys.to(dev), dim=-1)
    pt = np.array(pool_topics)
    out = []
    for b in range(0, len(keys), chunk):
        q = torch.nn.functional.normalize(keys[b:b + chunk].to(dev), dim=-1)
        S = q @ pk.T
        top = torch.topk(S, min(k + 8, S.shape[1]), dim=1).indices.cpu().numpy()
        for r, row in enumerate(top):
            mine = item_topics[b + r]
            out.append([int(j) for j in row if pt[j] != mine][:k] or [int(row[0])])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--library", default="data/library_v2/v2")
    ap.add_argument("--layers", default="9,10,11,12,13")
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--pool", type=int, default=20000)
    ap.add_argument("--train_items", type=int, default=30000)
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--entry_max", type=int, default=320)
    ap.add_argument("--per_type", type=int, default=600)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows_out", default=None)
    a = ap.parse_args(argv)
    t0 = time.time()
    from exealm.data.loader import TokenShards
    from exealm.hub import build_model
    from score import checkpoint, load_items
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lib = TokenShards(a.library)
    raw, eot, sep = load_items(a.library, ["tasks"], "train")
    rng = np.random.default_rng(a.seed)
    raw = [raw[int(i)] for i in rng.permutation(len(raw))[:a.train_items + a.pool]]
    train = build(raw[:a.train_items], lib, eot, sep, a.seq, a.entry_max)
    pool, pool_text = [], []                                  # each library task with its entry, and without it
    for it in raw[a.train_items:]:
        w = build([it], lib, eot, sep, a.seq, a.entry_max)
        c = build([it], lib, eot, sep, a.seq, a.entry_max, with_entry=False)
        if w and c:
            pool.append(w[0])
            pool_text.append(c[0]["ids"][1:])
    held_raw, _, _ = load_items(a.library, ["tasks"], "heldout")
    held_all = build(held_raw, lib, eot, sep, a.seq, a.entry_max)
    held = []
    for t in range(len(TYPES)):
        of = [s for s in held_all if s["type"] == t]
        held += [of[i] for i in rng.permutation(len(of))[:a.per_type]]
    print(f"{len(train)} training items, {len(pool)} library tasks to retrieve from, {len(held)} held-out "
          f"({time.time() - t0:.0f}s)", flush=True)

    model = build_model(torch.load(checkpoint(a.ckpt), map_location="cpu", weights_only=False)).to(dev).eval()
    model.requires_grad_(False)
    layers = [int(x) for x in a.layers.split(",")]
    d = model.cfg.d
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if dev.type == "cuda" else torch.autocast("cpu", enabled=False)
    with amp:
        pool_keys, pool_chains = pooled(model, pool, layers[0], eot, dev)
        train_keys, _ = pooled(model, train, layers[0], eot, dev)
        held_keys, _ = pooled(model, held, layers[0], eot, dev)
    pool_topics = [s["topic"] for s in pool]
    nb_train = neighbours(train_keys, pool_keys, [s["topic"] for s in train], pool_topics, a.k, dev)
    nb_held = neighbours(held_keys, pool_keys, [s["topic"] for s in held], pool_topics, a.k, dev)
    r_train = torch.stack([pool_chains[n].mean(0) for n in nb_train])
    r_held = torch.stack([pool_chains[n].mean(0) for n in nb_held])
    same_type = np.mean([np.mean([pool[j]["type"] == s["type"] for j in n]) for s, n in zip(held, nb_held)])
    print(f"retrieved: {same_type:.3f} of the held-out questions' neighbours share their reasoning type "
          f"({time.time() - t0:.0f}s)", flush=True)

    def other(n, rng_):
        """Another item's index (for the shuffled arm), never the item itself."""
        j = int(rng_.integers(n - 1))
        return j

    @torch.no_grad()
    def evaluate(spec, arm):
        out = []
        er = np.random.default_rng(a.seed + 1)
        for b in range(0, len(held), a.batch):
            idx = list(range(b, min(b + a.batch, len(held))))
            seqs = [held[i] for i in idx]
            with amp:
                if spec is not None:
                    if arm == "generic":
                        r = spec.generic[None].expand(len(idx), -1)
                    else:
                        js = [i if arm == "retrieved" else (other(len(held), er) + i + 1) % len(held) for i in idx]
                        r = r_held[js].to(dev)
                    spec.set(r)
                out += bits(model, seqs, eot, dev).float().cpu().tolist()
        return np.array(out)

    per = {"none": evaluate(None, None)}
    text_seqs = []
    for s, n in zip(held, nb_held):                          # the nearest library task read as text first
        ex = pool_text[n[0]]
        room = a.seq - len(s["ids"]) - len(sep)
        ids = ([eot] + ex[:max(0, room)] + list(sep) + s["ids"][1:]) if room > 16 else s["ids"]
        text_seqs.append(dict(ids=ids, t0=len(ids) - (len(s["ids"]) - s["t0"])))
    with torch.no_grad(), amp:
        per["text"] = np.array([v for b in range(0, len(text_seqs), a.batch)
                                for v in bits(model, text_seqs[b:b + a.batch], eot, dev).float().cpu().tolist()])
    nbytes = np.array([s["bytes"] for s in held], dtype=float)
    print(f"none {per['none'].sum() / nbytes.sum():.4f}, text {per['text'].sum() / nbytes.sum():.4f} "
          f"({time.time() - t0:.0f}s)", flush=True)

    for arm in ("generic", "retrieved", "shuffled"):
        torch.manual_seed(a.seed)
        spec = Specializer2(d, layers, len(TYPES), a.rank).to(dev)
        hooks = spec.attach(model)
        opt = torch.optim.AdamW(spec.parameters(), lr=a.lr, weight_decay=0.0)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 50) *
                                                  0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps))))
        tr = np.random.default_rng(a.seed + 2)
        sr = np.random.default_rng(a.seed + 3)
        for step in range(a.steps):
            idx = tr.integers(0, len(train), a.batch)
            seqs = [train[int(i)] for i in idx]
            with amp:
                if arm == "generic":
                    r = spec.generic[None].expand(len(idx), -1)
                elif arm == "retrieved":
                    r = r_train[idx].to(dev)
                else:
                    r = r_train[(idx + 1 + sr.integers(0, len(train) - 1, len(idx))) % len(train)].to(dev)
                spec.set(r)
                loss = bits(model, seqs, eot, dev).sum() / sum(s["bytes"] for s in seqs)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            if step % 200 == 0 or step == a.steps - 1:
                print(f"{arm} step {step}: train bits per byte {loss.item():.4f} ({time.time() - t0:.0f}s)", flush=True)
        per[arm] = evaluate(spec, arm)
        for h in hooks:
            h.remove()
        print(f"{arm}: {per[arm].sum() / nbytes.sum():.4f} ({time.time() - t0:.0f}s)", flush=True)
        del spec, opt

    topics = np.array([s["topic"] for s in held])
    types = np.array([s["type"] for s in held])
    br = np.random.default_rng(0)
    res = dict(ckpt=a.ckpt, layers=layers, rank=a.rank, k=a.k, pool=len(pool), steps=a.steps, batch=a.batch, lr=a.lr,
               train_items=len(train), heldout=len(held), neighbours_same_type=round(float(same_type), 4),
               arms={}, compare={})
    for arm, v in per.items():
        res["arms"][arm] = dict(bpb=round(float(v.sum() / nbytes.sum()), 4),
                                by_type={TYPES[t]: round(float(v[types == t].sum() / nbytes[types == t].sum()), 4)
                                         for t in range(len(TYPES))})
    for x, y in (("retrieved", "generic"), ("retrieved", "shuffled"), ("shuffled", "generic"), ("generic", "none"),
                 ("text", "none")):
        res["compare"][f"{x}/{y}"] = paired(per[x], per[y], topics, br)
    win = lambda c: c["ratio"] <= 0.99 and c["ci95"][1] < 1        # noqa: E731
    c = res["compare"]
    res["verdict"] = ("library-grounded reasoning vectors specialize the model: build the chain embedder and the "
                      "diffusion model" if win(c["retrieved/generic"]) and win(c["retrieved/shuffled"]) else
                      "the retrieved chains help as text, not as vectors" if win(c["text/none"]) else
                      "drop the bet")
    for arm, m in res["arms"].items():
        print(f"   {arm:9s} bpb {m['bpb']:.4f}  " + "  ".join(f"{t} {v:.4f}" for t, v in m["by_type"].items()))
    for k_, v in c.items():
        print(f"   {k_:18s} {v['ratio']:.4f} [{v['ci95'][0]:.4f}, {v['ci95'][1]:.4f}]")
    print(f"   verdict: {res['verdict']}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    if a.rows_out:
        with open(a.rows_out, "w") as f:
            for i, s in enumerate(held):
                f.write(json.dumps(dict(topic=s["topic"], type=TYPES[s["type"]], target_bytes=s["bytes"],
                                        neighbours=[pool[j]["topic"] for j in nb_held[i]],
                                        bits={k_: round(float(v[i]), 3) for k_, v in per.items()})) + "\n")
    print(f"wrote {a.out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
