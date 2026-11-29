"""Does a condenser let a frozen model use more of the evidence the search finds?

The finding behind it (results/expanse/broad_probe.json): E5's top 20 paragraphs of a paper hold QASPER's evidence for
94.5% of questions; its top 3, what the model is given, for 54.9%. Our models keep little from more than a window or
two back (results/expanse/README.md, sections 26-27), so more raw text does not help. A condenser reads the top N
paragraphs and hands the model M vectors, placed before the raw top paragraphs in the same 512-token window.

The condenser. The frozen model reads each of the top N paragraphs (at most P tokens each) and the question on its
own; its final hidden states (the input of its last norm) are the condenser's input, with an embedding for each
paragraph's rank and one for the question. 64 latents read them by cross-attention, together with the 16 latents of
the level above; 16 latents read the 64 (a pyramid, 64 to 16). Both levels run --loops times with the same weights, the
lower one seeing the upper one each time (recursion, as in TRM). The 16 outputs are mapped into the model's input space
at the scale of its token embeddings and take the 16 positions after <|endoftext|>. Only the condenser trains: every
weight of the model stays as it is, so it drops into a finished checkpoint (the 3B) after training a condenser on it.

Arms, all in one 512-token window: <|endoftext|>, [16 vectors], the top 3 paragraphs (the best last, cut from the
front to fit), the question, the answer (scored):
    raw        no vectors; their 16 positions go to raw text
    cond       the condenser's vectors
    shuffled   cond's vectors from another paper's question (scored, not trained): does their content matter
    prompt     16 learned vectors, the same for every question, trained the same way: a tuned prefix alone
    gold       the annotators' evidence as the raw text (an upper bound)
Training: QASPER train (the paper's paragraphs ranked by E5-large-v2 for the question) and PubMedQA's automatically
labelled split (its abstract's sections among E5-picked sections of other abstracts; the expert-labelled questions are
excluded), half of each batch from each. Test: QASPER test, 1,372 questions on 415 papers, 95% intervals from
resampling papers.

Rule, fixed before any score is seen (bits per byte on the answers): cond at least 5% lower than raw and at least 3%
lower than prompt, both intervals below 1, and shuffled worse than cond with its interval above 1: build the condenser
into the search. Otherwise drop it.

    python experiments/condense/condenser.py --ckpt runs/ragpost_exealm_500m_v2 --out results/expanse/condenser.json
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
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "external"))
sys.path.insert(0, os.path.join(HERE, "..", "trm"))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from exealm import MemoryContext  # noqa: E402
from evidence_loop import head_of, paired, pick  # noqa: E402

E = "/expanse/lustre/projects/fli100/abhatia7/external"


class Block(nn.Module):
    def __init__(self, dc, heads):
        super().__init__()
        self.nq, self.nk, self.n2, self.n3 = (nn.LayerNorm(dc) for _ in range(4))
        self.ca = nn.MultiheadAttention(dc, heads, batch_first=True)
        self.sa = nn.MultiheadAttention(dc, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(dc, 4 * dc), nn.GELU(), nn.Linear(4 * dc, dc))

    def forward(self, z, ctx, pad=None):
        kv = self.nk(ctx)
        z = z + self.ca(self.nq(z), kv, kv, key_padding_mask=pad, need_weights=False)[0]
        h = self.n2(z)
        z = z + self.sa(h, h, h, need_weights=False)[0]
        return z + self.mlp(self.n3(z))


def at_scale(v, scale):
    """Vectors at the root-mean-square size of the model's token embeddings."""
    v = v.float()
    return scale * v * torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + 1e-6)


class Condenser(nn.Module):
    def __init__(self, d, dc=512, heads=8, n1=64, n2=16, n_par=16, loops=3):
        super().__init__()
        self.inp = nn.Linear(d, dc)
        self.kind = nn.Embedding(n_par + 1, dc)          # a paragraph's rank, or n_par for the question
        self.z1 = nn.Parameter(torch.randn(n1, dc) * 0.02)
        self.z2 = nn.Parameter(torch.randn(n2, dc) * 0.02)
        self.b1, self.b2 = Block(dc, heads), Block(dc, heads)
        self.out = nn.Linear(dc, d)
        self.gain = nn.Parameter(torch.ones(()))
        self.loops = loops

    def forward(self, ctx, kind, valid, scale):
        """ctx (B, T, d) the model's states, kind (B, T) ranks, valid (B, T) True where a token is. -> (B, n2, d)"""
        c = self.inp(ctx.float()) + self.kind(kind)
        B = c.shape[0]
        z1, z2 = self.z1.expand(B, -1, -1), self.z2.expand(B, -1, -1)
        pad = torch.cat([~valid, torch.zeros(B, z2.shape[1], dtype=torch.bool, device=c.device)], 1)
        for _ in range(self.loops):
            z1 = self.b1(z1, torch.cat([c, z2], 1), pad)  # the lower level reads the facts and the level above
            z2 = self.b2(z2, z1)
        return at_scale(self.out(z2), scale * self.gain)


class Prompt(nn.Module):
    def __init__(self, d, m=16):
        super().__init__()
        self.v = nn.Parameter(torch.randn(m, d))
        self.gain = nn.Parameter(torch.ones(()))

    def forward(self, B, scale):
        return at_scale(self.v, scale * self.gain)[None].expand(B, -1, -1)


class Injector:
    """Puts vectors in place of the token embeddings at positions 1..m (soft is None: no change)."""

    def __init__(self, model):
        self.soft = None
        self.handle = model.emb.register_forward_hook(self.hook)

    def hook(self, mod, inp, out):
        if self.soft is None or out.dim() != 3 or out.shape[0] != self.soft.shape[0]:
            return out
        out = out.clone()
        out[:, 1:1 + self.soft.shape[1]] = self.soft.to(out.dtype)
        return out


def batch_of(seqs, eot, dev):
    L = max(len(s["ids"]) for s in seqs)
    x = torch.full((len(seqs), L), eot, dtype=torch.long)
    y = torch.full((len(seqs), L), -100, dtype=torch.long)
    for r, s in enumerate(seqs):
        ids = torch.tensor(s["ids"])
        x[r, :len(ids)] = ids
        y[r, s["t0"] - 1:len(ids) - 1] = ids[s["t0"]:]
    return x.to(dev), y.to(dev)


def bits(model, seqs, eot, dev):
    x, y = batch_of(seqs, eot, dev)
    logits = model(x, MemoryContext())[0]
    return F.cross_entropy(logits.float().transpose(1, 2), y, ignore_index=-100, reduction="none").sum(1) / math.log(2)


@torch.no_grad()
def states(model, token_lists, eot, dev):
    """The input of the model's last norm for each token list: (B, T, d) and valid (B, T)."""
    L = max(len(t) for t in token_lists)
    x = torch.full((len(token_lists), L), eot, dtype=torch.long)
    valid = torch.zeros(len(token_lists), L, dtype=torch.bool)
    for r, t in enumerate(token_lists):
        x[r, :len(t)] = torch.tensor(t)
        valid[r, :len(t)] = True
    got = {}
    h = model.norm.register_forward_hook(lambda m, i, o: got.__setitem__("h", i[0]))
    try:
        model(x.to(dev), MemoryContext())
    finally:
        h.remove()
    return got["h"], valid.to(dev)


def context(model, items, eot, dev, n_par):
    """The condenser's input for a batch of items: each item's paragraphs and question, read by the frozen model."""
    lists, owner, kind = [], [], []
    for b, it in enumerate(items):
        for r, p in enumerate(it["par_ids"][:n_par]):
            lists.append([eot] + p)
            owner.append(b)
            kind.append(r)
        lists.append([eot] + it["pre_ids"])
        owner.append(b)
        kind.append(n_par)
    H, V = states(model, lists, eot, dev)
    per = [[] for _ in items]
    for j, b in enumerate(owner):
        n = int(V[j].sum())
        per[b].append((H[j, :n], kind[j]))
    T = max(sum(h.shape[0] for h, _ in p) for p in per)
    d = H.shape[-1]
    ctx = torch.zeros(len(items), T, d, device=dev, dtype=H.dtype)
    kd = torch.zeros(len(items), T, dtype=torch.long, device=dev)
    valid = torch.zeros(len(items), T, dtype=torch.bool, device=dev)
    for b, p in enumerate(per):
        o = 0
        for h, k in p:
            ctx[b, o:o + h.shape[0]] = h
            kd[b, o:o + h.shape[0]] = k
            valid[b, o:o + h.shape[0]] = True
            o += h.shape[0]
    return ctx, kd, valid


def assemble(it, raw_ids, m, eot, seq):
    """<|endoftext|>, m placeholders, the end of the raw text that fits, the question, the answer."""
    pre, tgt = it["pre_ids"], it["tgt_ids"]
    room = seq - 1 - m - len(pre) - len(tgt)
    r = raw_ids[len(raw_ids) - room:] if 0 < room < len(raw_ids) else (raw_ids if room >= len(raw_ids) else [])
    ids = [eot] + [eot] * m + r + pre + tgt
    return dict(ids=ids, t0=len(ids) - len(tgt))


def verdict(c):
    win = lambda r, x: r["ratio"] <= x and r["ci95"][1] < 1         # noqa: E731
    if win(c["cond/raw"], 0.95) and win(c["cond/prompt"], 0.97) and c["shuffled/cond"]["ci95"][0] > 1:
        return "the condenser helps: build it into the search"
    return "no gain worth building: drop the condenser"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--qasper_train", default=f"{E}/qasper_train_items.jsonl")
    ap.add_argument("--qasper_test", default=f"{E}/qasper_test_items.jsonl")
    ap.add_argument("--pubmedqa", default=f"{E}/pqa_artificial.parquet")
    ap.add_argument("--pubmedqa_items", type=int, default=20000)
    ap.add_argument("--dense", default="intfloat/e5-large-v2")
    ap.add_argument("--tokenizer", default="data/exealm-pretrain/slice-30b-r2/tokenizer")
    ap.add_argument("--n_par", type=int, default=16)
    ap.add_argument("--par_tokens", type=int, default=160)
    ap.add_argument("--m", type=int, default=16)
    ap.add_argument("--loops", type=int, default=3)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--micro", type=int, default=8)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--limit_test", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows_out", default=None)
    a = ap.parse_args(argv)
    t0 = time.time()
    from dense import Dense
    from exealm.data.tokenizer import load as load_tokenizer
    from exealm.train.pretrain import load_model
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = load_tokenizer(a.tokenizer)
    tok.no_truncation()
    tok.no_padding()
    eot = tok.token_to_id("<|endoftext|>")
    enc = lambda s: tok.encode(s).ids                                  # noqa: E731
    e5 = Dense(a.dense, dev)

    def qasper(path, limit=0):
        rows = [json.loads(line) for line in open(path, encoding="utf-8")]
        rows = rows[:limit] if limit else rows
        out, pv = [], {}
        for it in rows:
            paras = [p for p in it["source"].split("\n")[1:] if len(p) > 40]
            if not paras:
                continue
            paper = it["id"].split("/")[0]
            if paper not in pv:
                pv = {paper: e5.embed(paras)}
            q = it["prefix"].split("\n")[1][len("Question: "):]
            order = [int(i) for i in torch.argsort(pv[paper] @ e5.embed([q], query=True)[0], descending=True,
                                                   stable=True)]
            out.append(dict(id=it["id"], group=paper, paras=paras, order=order, prefix=it["prefix"],
                            target=it["target"], gold=it.get("pasted")))
        return out

    def pubmedqa(path, n):
        import pyarrow.parquet as pq
        from huggingface_hub import hf_hub_download             # not indep_build: its harness import needs lm_eval
        lab_path = hf_hub_download("qiaojin/PubMedQA", "pqa_labeled/train-00000-of-00001.parquet", repo_type="dataset")
        lab = {str(x) for x in pq.read_table(lab_path, columns=["pubid"]).column("pubid").to_pylist()}
        t = pq.read_table(path, columns=["pubid", "question", "context", "long_answer", "final_decision"]).to_pylist()
        t = [r for r in t if str(r["pubid"]) not in lab]
        random.Random(a.seed).shuffle(t)
        t = t[:n]
        own = [[c for c in r["context"]["contexts"] if len(c) > 40] for r in t]
        flat = [(i, c) for i, cs in enumerate(own) for c in cs]
        P = e5.embed([c for _, c in flat], bs=256).to(dev).half()
        src = torch.tensor([i for i, _ in flat], device=dev)
        Q = e5.embed([r["question"] for r in t], query=True, bs=256).to(dev).half()
        out = []
        for b in range(0, len(t), 512):
            S = Q[b:b + 512] @ P.T
            for j in range(S.shape[0]):
                i = b + j
                s = S[j].clone()
                mine = (src == i).nonzero().flatten()
                s[mine] = -2                                  # the others' sections first, then add its own
                others = torch.topk(s, a.n_par).indices.tolist()
                pool = [flat[k][1] for k in others] + own[i]
                sims = torch.cat([S[j, others], S[j, mine]]).float()
                order = [int(x) for x in torch.argsort(sims, descending=True, stable=True)]
                out.append(dict(id=str(t[i]["pubid"]), group=str(t[i]["pubid"]), paras=pool, order=order,
                                prefix=f"Question: {t[i]['question']}\nAnswer:",
                                target=f" {t[i]['final_decision'].capitalize()}. {t[i]['long_answer'].strip()}",
                                gold=None))
        return out

    def prep(items):
        for it in items:
            it["par_ids"] = [enc(it["paras"][i])[:a.par_tokens] for i in it["order"][:a.n_par]]
            it["raw_ids"] = enc(head_of(it["paras"], pick(it["paras"], it["order"])))
            it["gold_ids"] = enc(it["gold"] + "\n\n") if it.get("gold") else None
            it["pre_ids"] = enc(it["prefix"])[-160:]
            it["tgt_ids"] = enc(it["target"])[:160]
            it["bytes"] = len(tok.decode(it["tgt_ids"]).encode("utf-8"))
        return items

    train_q = prep(qasper(a.qasper_train))
    train_p = prep(pubmedqa(a.pubmedqa, a.pubmedqa_items))
    test = prep(qasper(a.qasper_test, a.limit_test))
    random.Random(a.seed + 1).shuffle(test)                   # neighbours in a batch are from different papers
    del e5
    torch.cuda.empty_cache() if dev.type == "cuda" else None
    print(f"train: {len(train_q)} QASPER, {len(train_p)} PubMedQA; test {len(test)} ({time.time() - t0:.0f}s)",
          flush=True)

    model, ck_ = load_model(os.path.join(a.ckpt, "model.pt") if os.path.isdir(a.ckpt) else a.ckpt, "cpu")
    del ck_
    model = model.to(dev).eval()
    model.requires_grad_(False)
    d = model.cfg.d
    scale = float(model.emb.weight.float().pow(2).mean().sqrt())
    inj = Injector(model)
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if dev.type == "cuda" else torch.autocast("cpu", enabled=False)

    @torch.no_grad()
    def score(arm, module=None):
        out = []
        for b in range(0, len(test), a.micro):
            its = test[b:b + a.micro]
            with amp:
                if arm in ("raw", "gold"):
                    inj.soft = None
                    seqs = [assemble(it, it["gold_ids"] if arm == "gold" and it["gold_ids"] else it["raw_ids"], 0,
                                     eot, a.seq) for it in its]
                else:
                    inj.soft = None                           # the model reads the paragraphs unchanged
                    if arm == "prompt":
                        inj.soft = module(len(its), scale)
                    else:
                        soft = module(*context(model, its, eot, dev, a.n_par), scale)
                        inj.soft = soft.roll(1, 0) if arm == "shuffled" else soft
                    seqs = [assemble(it, it["raw_ids"], a.m, eot, a.seq) for it in its]
                out += bits(model, seqs, eot, dev).float().cpu().tolist()
        inj.soft = None
        return np.array(out)

    per = {"raw": score("raw"), "gold": score("gold")}
    nb = np.array([it["bytes"] for it in test], dtype=float)
    print(f"raw {per['raw'].sum() / nb.sum():.4f}, gold {per['gold'].sum() / nb.sum():.4f} ({time.time() - t0:.0f}s)",
          flush=True)
    for arm in ("cond", "prompt"):
        torch.manual_seed(a.seed)
        module = (Condenser(d, n2=a.m, n_par=a.n_par, loops=a.loops) if arm == "cond" else Prompt(d, a.m)).to(dev)
        opt = torch.optim.AdamW(module.parameters(), lr=a.lr, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min(1.0, (s + 1) / 100) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps))))
        rng = random.Random(a.seed + 2)                       # the same batches for both arms
        for step in range(a.steps):
            opt.zero_grad(set_to_none=True)
            tot = 0.0
            for _ in range(a.accum):
                its = rng.sample(train_q, a.micro // 2) + rng.sample(train_p, a.micro - a.micro // 2)
                with amp:
                    inj.soft = None                           # the model reads the paragraphs unchanged
                    inj.soft = (module(len(its), scale) if arm == "prompt" else
                                module(*context(model, its, eot, dev, a.n_par), scale))
                    seqs = [assemble(it, it["raw_ids"], a.m, eot, a.seq) for it in its]
                    loss = bits(model, seqs, eot, dev).sum() / sum(it["bytes"] for it in its) / a.accum
                loss.backward()
                tot += loss.item()
            torch.nn.utils.clip_grad_norm_(module.parameters(), 1.0)
            opt.step()
            sched.step()
            inj.soft = None
            if step % 100 == 0 or step == a.steps - 1:
                print(f"{arm} step {step}: train bits per byte {tot:.4f} ({time.time() - t0:.0f}s)", flush=True)
        module.eval()
        per[arm] = score(arm, module)
        if arm == "cond":
            per["shuffled"] = score("shuffled", module)
        print(f"{arm}: {per[arm].sum() / nb.sum():.4f}" + (f", shuffled {per['shuffled'].sum() / nb.sum():.4f}"
              if arm == "cond" else "") + f" ({time.time() - t0:.0f}s)", flush=True)
        del module, opt

    groups = np.array([it["group"] for it in test])
    br = np.random.default_rng(0)
    res = dict(ckpt=a.ckpt, n_par=a.n_par, par_tokens=a.par_tokens, m=a.m, loops=a.loops, steps=a.steps,
               batch=a.micro * a.accum, lr=a.lr, seq=a.seq, train=dict(qasper=len(train_q), pubmedqa=len(train_p)),
               test=len(test), arms={k: round(float(v.sum() / nb.sum()), 4) for k, v in per.items()}, compare={})
    for x, y in (("cond", "raw"), ("cond", "prompt"), ("shuffled", "cond"), ("prompt", "raw"), ("gold", "raw")):
        res["compare"][f"{x}/{y}"] = paired(per[x], per[y], groups, br)
    res["verdict"] = verdict(res["compare"])
    for k, v in res["arms"].items():
        print(f"   {k:9s} bpb {v:.4f}")
    for k, c in res["compare"].items():
        print(f"   {k:14s} {c['ratio']:.4f} [{c['ci95'][0]:.4f}, {c['ci95'][1]:.4f}]  first better on {c['a_better']:.3f}")
    print(f"   verdict: {res['verdict']}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    if a.rows_out:
        with open(a.rows_out, "w") as f:
            for i, it in enumerate(test):
                f.write(json.dumps(dict(id=it["id"], target_bytes=it["bytes"],
                                        bits={k: round(float(v[i]), 3) for k, v in per.items()})) + "\n")
    print(f"wrote {a.out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
