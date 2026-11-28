"""Does a reasoning vector specialize a frozen model? The gate for the reasoning-chain bet, before building a chain
embedder or a diffusion model over chains.

The bet: embed reasoning chains, generate the right chain vectors for a question and its facts, and let them specialize
a general part of the architecture. Its cheapest necessary step is this one: given a vector that carries a kind of
reasoning, can a small add-on turn it into a change of the model that helps? If a vector built from the right kind of
chain helps no more than a vector built from any chain, or than one fixed vector, the rest of the bet has nothing to
stand on.

Setup. The library post-trained 0.5B ExeaLM, frozen. The library's morph tasks are typed by the reasoning they ask for
(text: combine, audience, compute; code: rename, combine, edge, extend). Each item: <|endoftext|>, its source entry
(the facts, at most --entry_max tokens), a blank line, the instruction and context, then the target, scored on the
target. A Specializer adds a low-rank change to the output of the middle block (layers 9-13, where looping helped,
section 34): for layer l, delta = B_l (s_l(r) * A_l rmsnorm(h)), with the scales s(r) = 1 + tanh(W r) read from one
vector r. B starts at zero, so the model starts unchanged. Only the Specializer trains, the same steps, data order and
seed in every arm; only r differs:
    generic   one learned vector for every item: the add-on's capacity alone
    same      the mean of --k chains of the same reasoning type on other topics: the frozen model's own states at the
              block's input (layer 9), averaged over each chain's target, the chain being another solved task
              (instruction, context and answer, no entry)
    random    the same, with each chain's type drawn at random
    label     a learned vector for each type (the type given outright)
Held-out tasks (held-out topics), up to --per_type per type; also scored with no add-on ("none"). 95% intervals from
resampling topics.

Rule, fixed before any score is seen (bits per byte on the targets):
    same at least 1% lower than both generic and random, both intervals below 1: build the chain embedder and the
        diffusion model over chain vectors
    else label at least 1% lower than generic, interval below 1: a type helps, the model's own chain states do not
        carry it; train a chain embedder before anything else
    otherwise: a reasoning vector adds nothing over a plain add-on; drop the bet

    python experiments/reason/gate.py --ckpt runs/ragpost_exealm_500m_v2_ctrl --out results/expanse/reason_gate.json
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
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "library"))
sys.path.insert(0, os.path.join(HERE, "..", ".."))

TYPES = ("text/combine", "text/audience", "text/compute", "code/rename", "code/combine", "code/edge", "code/extend")
ARMS = ("generic", "same", "random", "label")


def rms(x, eps=1e-6):
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


class Specializer(nn.Module):
    """A low-rank change to the outputs of the chosen layers' MLPs, its per-rank scales read from one vector r."""

    def __init__(self, d, layers, n_types, rank=32):
        super().__init__()
        L = len(layers)
        self.layers, self.rank = list(layers), rank
        self.A = nn.Parameter(torch.randn(L, rank, d) / math.sqrt(d))
        self.B = nn.Parameter(torch.zeros(L, d, rank))
        self.rnorm = nn.LayerNorm(d)
        self.to_s = nn.Linear(d, L * rank)
        nn.init.zeros_(self.to_s.weight)
        nn.init.zeros_(self.to_s.bias)
        self.generic = nn.Parameter(torch.randn(d) * 0.02)
        self.label = nn.Embedding(n_types, d)
        nn.init.normal_(self.label.weight, std=0.02)
        self.s = None

    def set(self, r):
        self.s = 1 + torch.tanh(self.to_s(self.rnorm(r.float()))).view(r.shape[0], len(self.layers), self.rank)

    def delta(self, j, x):
        z = torch.einsum("btd,rd->btr", rms(x), self.A[j]) * self.s[:, j, None, :]
        return torch.einsum("btr,dr->btd", z, self.B[j]).to(x.dtype)

    def attach(self, model):
        return [model.mlps[i].register_forward_hook(lambda m, inp, out, j=j: out + self.delta(j, inp[0]))
                for j, i in enumerate(self.layers)]


def batch_of(seqs, eot, dev):
    L = max(len(s["ids"]) for s in seqs)
    x = torch.full((len(seqs), L), eot, dtype=torch.long)
    y = torch.full((len(seqs), L), -100, dtype=torch.long)
    for r, s in enumerate(seqs):
        ids = torch.tensor(s["ids"])
        x[r, :len(ids)] = ids
        y[r, s["t0"] - 1:len(ids) - 1] = ids[s["t0"]:]      # position t predicts token t + 1
    return x.to(dev), y.to(dev)


def bits(model, seqs, eot, dev):
    """Each sequence's bits on its target, (B,), with gradients if the caller wants them."""
    from exealm import MemoryContext
    x, y = batch_of(seqs, eot, dev)
    logits = model(x, MemoryContext())[0]
    ce = F.cross_entropy(logits.float().transpose(1, 2), y, ignore_index=-100, reduction="none")
    return ce.sum(1) / math.log(2)


@torch.no_grad()
def chain_vectors(model, chains, layer, eot, dev, batch=64):
    """The mean of the input to `layer` over each chain's target tokens: the frozen model's state for that chain."""
    got = {}
    h = model.mlps[layer - 1].register_forward_hook(lambda m, inp, out: got.__setitem__("h", out))
    out = []
    for b in range(0, len(chains), batch):
        seqs = chains[b:b + batch]
        x, _ = batch_of(seqs, eot, dev)
        from exealm import MemoryContext
        model(x, MemoryContext())
        H = got["h"].float()
        for r, s in enumerate(seqs):
            out.append(H[r, s["t0"]:len(s["ids"])].mean(0).cpu())
    h.remove()
    return torch.stack(out)


def draw(pool, items, arm, k, rng):
    """r for each item: the mean of k chain vectors, of its own type ("same") or of random types ("random"), never
    from its own topic."""
    rows = []
    kinds = sorted(t for t, (v, _) in pool.items() if len(v))
    for it in items:
        vs = []
        while len(vs) < k:
            t = it["type"] if arm == "same" else kinds[int(rng.integers(len(kinds)))]
            vecs, topics = pool[t]
            j = int(rng.integers(len(topics)))
            if topics[j] != it["topic"]:
                vs.append(vecs[j])
        rows.append(torch.stack(vs).mean(0))
    return torch.stack(rows)


def r_for(spec, arm, items, pool, k, rng, dev):
    if arm == "generic":
        return spec.generic[None].expand(len(items), -1)
    if arm == "label":
        return spec.label(torch.tensor([it["type"] for it in items], device=dev))
    return draw(pool, items, arm, k, rng).to(dev)


def paired(A, B, groups, rng, draws=2000):
    ug, inv = np.unique(groups, return_inverse=True)
    a, b = np.bincount(inv, A), np.bincount(inv, B)
    take = rng.integers(0, len(ug), size=(draws, len(ug)))
    rs = a[take].sum(1) / b[take].sum(1)
    lo, hi = np.percentile(rs, [2.5, 97.5])
    return dict(ratio=round(float(A.sum() / B.sum()), 4), ci95=[round(float(lo), 4), round(float(hi), 4)])


def verdict(c):
    win = lambda r: r["ratio"] <= 0.99 and r["ci95"][1] < 1      # noqa: E731
    if win(c["same/generic"]) and win(c["same/random"]):
        return "a reasoning vector specializes the model: build the chain embedder and the diffusion model"
    if win(c["label/generic"]):
        return "a type helps but the model's own chain states do not carry it: train a chain embedder first"
    return "a reasoning vector adds nothing over a plain add-on: drop the bet"


def build(items, lib, eot, sep, seq, entry_max, with_entry=True):
    from score import entry_ids
    out = []
    for it in items:
        key = f"{it['kind']}/{it['type']}"
        if key not in TYPES:
            continue
        pre, tgt = it["prefix"], it["target"]
        if with_entry:
            room = seq - 1 - len(sep) - len(pre) - len(tgt)
            if room < 64:
                continue
            ids = [eot] + entry_ids(lib, it["source_doc"])[:min(entry_max, room)] + list(sep) + pre + tgt
        else:
            if 1 + len(pre) + len(tgt) > seq:
                continue
            ids = [eot] + pre + tgt
        out.append(dict(ids=ids, t0=len(ids) - len(tgt), type=TYPES.index(key), topic=it["topic"],
                        bytes=it["target_bytes"]))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--library", default="data/library_v2/v2")
    ap.add_argument("--layers", default="9,10,11,12,13")
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--entry_max", type=int, default=320)
    ap.add_argument("--train_items", type=int, default=80000)
    ap.add_argument("--pool_per_type", type=int, default=1000)
    ap.add_argument("--per_type", type=int, default=600)
    ap.add_argument("--arms", default=",".join(ARMS))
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
    train_raw, eot, sep = load_items(a.library, ["tasks"], "train")
    rng = np.random.default_rng(a.seed)
    train_raw = [train_raw[int(i)] for i in rng.permutation(len(train_raw))[:a.train_items]]   # every type, not the
    held_raw, _, _ = load_items(a.library, ["tasks"], "heldout")                              # pack's first rows
    train = build(train_raw, lib, eot, sep, a.seq, a.entry_max)
    held_all = build(held_raw, lib, eot, sep, a.seq, a.entry_max)
    held = []
    for t in range(len(TYPES)):
        of = [s for s in held_all if s["type"] == t]
        held += [of[i] for i in rng.permutation(len(of))[:a.per_type]]
    chains_by_type = {t: [] for t in range(len(TYPES))}
    for s in rng.permutation(len(train_raw)):
        it = train_raw[int(s)]
        c = build([it], lib, eot, sep, a.seq, a.entry_max, with_entry=False)
        if c and len(chains_by_type[c[0]["type"]]) < a.pool_per_type:
            chains_by_type[c[0]["type"]].append(c[0])
    have = {t for t, cs in chains_by_type.items() if cs}       # a type with no chains cannot be drawn
    train = [s for s in train if s["type"] in have]
    held = [s for s in held if s["type"] in have]
    counts = ", ".join(f"{TYPES[t]} {sum(s['type'] == t for s in held)}" for t in range(len(TYPES)))
    print(f"{len(train)} training items, {len(held)} held-out ({counts}), "
          f"chains {[len(v) for v in chains_by_type.values()]} ({time.time() - t0:.0f}s)", flush=True)

    model = build_model(torch.load(checkpoint(a.ckpt), map_location="cpu", weights_only=False)).to(dev).eval()
    model.requires_grad_(False)
    layers = [int(x) for x in a.layers.split(",")]
    d = model.cfg.d
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if dev.type == "cuda" else torch.autocast("cpu", enabled=False)
    with amp:
        pool = {t: (chain_vectors(model, cs, layers[0], eot, dev), [c["topic"] for c in cs])
                for t, cs in chains_by_type.items() if cs}
    print(f"chain vectors ({time.time() - t0:.0f}s)", flush=True)

    @torch.no_grad()
    def evaluate(spec, arm):
        er = np.random.default_rng(a.seed + 1)               # the same draws for every arm that draws
        out = []
        for b in range(0, len(held), a.batch):
            seqs = held[b:b + a.batch]
            with amp:
                if spec is not None:
                    spec.set(r_for(spec, arm, seqs, pool, a.k, er, dev))
                out += bits(model, seqs, eot, dev).float().cpu().tolist()
        return np.array(out)

    res = dict(ckpt=a.ckpt, layers=layers, rank=a.rank, k=a.k, steps=a.steps, batch=a.batch, lr=a.lr,
               train_items=len(train), heldout=len(held), arms={}, compare={})
    per = {"none": evaluate(None, None)}
    print(f"none: {per['none'].sum() / sum(s['bytes'] for s in held):.4f} ({time.time() - t0:.0f}s)", flush=True)
    for arm in a.arms.split(","):
        torch.manual_seed(a.seed)
        spec = Specializer(d, layers, len(TYPES), a.rank).to(dev)
        hooks = spec.attach(model)
        opt = torch.optim.AdamW(spec.parameters(), lr=a.lr, weight_decay=0.0)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 50) *
                                                  0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps))))
        tr = np.random.default_rng(a.seed + 2)               # the same batches in every arm
        dr = np.random.default_rng(a.seed + 3)
        for step in range(a.steps):
            seqs = [train[int(i)] for i in tr.integers(0, len(train), a.batch)]
            with amp:
                spec.set(r_for(spec, arm, seqs, pool, a.k, dr, dev))
                b = bits(model, seqs, eot, dev)
                loss = b.sum() / sum(s["bytes"] for s in seqs)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            if step % 100 == 0 or step == a.steps - 1:
                print(f"{arm} step {step}: train bits per byte {loss.item():.4f} ({time.time() - t0:.0f}s)", flush=True)
        per[arm] = evaluate(spec, arm)
        for h in hooks:
            h.remove()
        print(f"{arm}: {per[arm].sum() / sum(s['bytes'] for s in held):.4f} ({time.time() - t0:.0f}s)", flush=True)
        del spec, opt

    nb = np.array([s["bytes"] for s in held], dtype=float)
    topics = np.array([s["topic"] for s in held])
    types = np.array([s["type"] for s in held])
    br = np.random.default_rng(0)
    for arm, v in per.items():
        res["arms"][arm] = dict(bpb=round(float(v.sum() / nb.sum()), 4),
                                by_type={TYPES[t]: round(float(v[types == t].sum() / nb[types == t].sum()), 4)
                                         for t in range(len(TYPES))})
    for x, y in (("same", "generic"), ("same", "random"), ("label", "generic"), ("same", "label"),
                 ("random", "generic"), ("generic", "none")):
        if x in per and y in per:
            res["compare"][f"{x}/{y}"] = paired(per[x], per[y], topics, br)
    if all(k in res["compare"] for k in ("same/generic", "same/random", "label/generic")):
        res["verdict"] = verdict(res["compare"])
    for arm, m in res["arms"].items():
        print(f"   {arm:8s} bpb {m['bpb']:.4f}  " + "  ".join(f"{t} {v:.4f}" for t, v in m["by_type"].items()))
    for k_, c in res["compare"].items():
        print(f"   {k_:16s} {c['ratio']:.4f} [{c['ci95'][0]:.4f}, {c['ci95'][1]:.4f}]")
    print(f"   verdict: {res.get('verdict')}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    if a.rows_out:
        with open(a.rows_out, "w") as f:
            for i, s in enumerate(held):
                f.write(json.dumps(dict(topic=s["topic"], type=TYPES[s["type"]], target_bytes=s["bytes"],
                                        bits={k_: round(float(v[i]), 3) for k_, v in per.items()})) + "\n")
    print(f"wrote {a.out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
