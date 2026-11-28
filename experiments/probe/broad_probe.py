"""Is the search's probe too narrow? A training-free check, before building anything: how much of the evidence one
query vector finds at each depth, against a broad probe that expands the query into many vectors.

The probe today is one E5-large-v2 query vector for the question; the top 3 paragraphs go to the model. If the evidence
sits at depth 10-50 under that one vector, the facts are found but not passed on, and the fix is condensing more of them
into what the model reads. If it is not there at any depth, the probe is narrow, and a broad probe should find more.

Broad probes, all with E5's vectors and no training:
    anchors   1,000 research directions: k-means centroids of E5 vectors of the library's written entries (English
              ones, a sample). The question attends over them ("reverse attention": its similarity to each direction);
              the top m directions each tilt the question toward themselves, probe_i = normalize(q + beta * a_i).
              Every probe ranks the pool; reciprocal-rank fusion of all probes and q itself gives the broad ranking.
    mmr       maximal marginal relevance (Carbonell and Goldstein, 1998): each pick trades similarity to the question
              against similarity to the picks so far, so the top N covers more distinct facts.
Pools:
    paper     the paper's own paragraphs (QASPER, the paper in hand: qasper_select.py's setting, about 44 each)
    library   the general search's candidates for the question (general_search.py cands: keyword search over both
              tiers plus the paper opened by its title, split into paragraphs, about 137 each)
Metrics, on QASPER test questions whose evidence is among the pool's paragraphs: any@N (an evidence paragraph in the
top N) and all@N (the share of the question's evidence paragraphs in the top N), N = 1, 3, 5, 10, 20, 50.

    python experiments/probe/broad_probe.py --items $E/qasper_test_items.jsonl --cands $E/general_cands.jsonl \\
        --entries data/library_v2/entries.jsonl --out results/expanse/broad_probe.json
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "external"))

DEPTHS = (1, 3, 5, 10, 20, 50)


def rrf(ranks, k=60):
    """ranks: (P, n) tensor of paragraph indices, each row a ranking. Returns the fused ranking."""
    P, n = ranks.shape
    score = torch.zeros(n)
    w = 1.0 / (k + torch.arange(n, dtype=torch.float32) + 1)
    for r in ranks:
        score[r] += w
    return torch.argsort(score, descending=True, stable=True)


def mmr(q, P, n, lam=0.5):
    sim_q = P @ q
    picked, best = [], torch.full((P.shape[0],), -1e9)
    left = torch.ones(P.shape[0], dtype=torch.bool)
    for _ in range(min(n, P.shape[0])):
        score = lam * sim_q - (1 - lam) * (best.clamp(min=-1) if picked else torch.zeros_like(sim_q))
        score[~left] = -1e9
        i = int(score.argmax())
        picked.append(i)
        left[i] = False
        best = torch.maximum(best, P @ P[i])
    rest = [int(i) for i in torch.argsort(sim_q, descending=True) if left[i]]
    return torch.tensor(picked + rest)


def kmeans(X, k, iters=25, seed=0):
    g = torch.Generator().manual_seed(seed)
    C = X[torch.randperm(X.shape[0], generator=g)[:k]].clone()
    for _ in range(iters):
        a = (X @ C.T).argmax(1)
        for j in range(k):
            m = a == j
            if m.any():
                C[j] = X[m].mean(0)
        C = torch.nn.functional.normalize(C, dim=-1)
    return C


def anchor_rank(q, P, A, m, beta):
    top = torch.topk(A @ q, m).indices
    probes = torch.cat([q[None], torch.nn.functional.normalize(q[None] + beta * A[top], dim=-1)])
    return rrf(torch.argsort(probes @ P.T, dim=1, descending=True, stable=True))


def scores(order, gold):
    out = {}
    for n in DEPTHS:
        top = set(order[:n].tolist())
        out[f"any@{n}"] = float(bool(top & gold))
        out[f"all@{n}"] = len(top & gold) / len(gold)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--items", required=True)
    ap.add_argument("--cands", required=True)
    ap.add_argument("--entries", required=True)
    ap.add_argument("--n_entries", type=int, default=50000)
    ap.add_argument("--anchors", type=int, default=1000)
    ap.add_argument("--ms", default="4,16,64")
    ap.add_argument("--betas", default="0.3,0.6")
    ap.add_argument("--dense", default="intfloat/e5-large-v2")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    t0 = time.time()
    from dense import Dense
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    e5 = Dense(a.dense, dev)

    ents = []
    for line in open(a.entries, encoding="utf-8"):
        r = json.loads(line)
        t = r.get("entry") or ""
        if t and sum(c.isascii() for c in t) > 0.95 * len(t):    # E5-large-v2 reads English
            ents.append(t[:1500])
    random.Random(0).shuffle(ents)
    ents = ents[:a.n_entries]
    A = kmeans(e5.embed(ents, bs=128).to(dev), a.anchors).cpu()
    print(f"{len(ents)} English entries -> {a.anchors} research directions ({time.time() - t0:.0f}s)", flush=True)

    items = {}
    for line in open(a.items, encoding="utf-8"):
        it = json.loads(line)
        items[it["id"]] = it
    pools = {"paper": {}, "library": {}}
    for it in items.values():
        pools["paper"][it["id"]] = [p for p in it["source"].split("\n")[1:] if len(p) > 40]
    for line in open(a.cands, encoding="utf-8"):
        r = json.loads(line)
        if r["item"]["set"] == "qasper" and r["item"]["id"] in items:
            pools["library"][r["item"]["id"]] = r["paras"]

    ms, betas = [int(x) for x in a.ms.split(",")], [float(x) for x in a.betas.split(",")]
    res = dict(anchors=a.anchors, entries=len(ents), pools={})
    for pool, paras_of in pools.items():
        acc, n_items, n_gold_items, sizes = {}, 0, 0, []
        cache = {}
        for qid, paras in paras_of.items():
            it = items[qid]
            n_items += 1
            ev = [e for e in (it.get("pasted") or "").split("\n") if e]
            gold = {i for i, p in enumerate(paras) if any(e[:200] in p for e in ev)}
            if not gold or len(paras) < 2:
                continue
            n_gold_items += 1
            sizes.append(len(paras))
            key = (pool, qid.split("/")[0]) if pool == "paper" else (pool, qid)
            if key not in cache:
                cache = {key: e5.embed(paras, bs=128)}            # the paper's vectors serve its next questions
            P = cache[key]
            q = e5.embed([it["prefix"].split("\n")[1][len("Question: "):]], query=True)[0]
            orders = {"single": torch.argsort(P @ q, descending=True, stable=True), "mmr": mmr(q, P, 50)}
            for m in ms:
                for b in betas:
                    orders[f"anchors m{m} b{b}"] = anchor_rank(q, P, A, min(m, A.shape[0]), b)
            for name, o in orders.items():
                for k, v in scores(o, gold).items():
                    acc.setdefault(name, {}).setdefault(k, []).append(v)
        table = {name: {k: round(float(np.mean(v)), 4) for k, v in d.items()} for name, d in acc.items()}
        res["pools"][pool] = dict(questions=n_items, with_evidence_in_pool=n_gold_items,
                                  median_paragraphs=int(np.median(sizes)) if sizes else 0, methods=table)
        print(f"== {pool}: {n_gold_items} of {n_items} questions have evidence in the pool "
              f"(median {res['pools'][pool]['median_paragraphs']} paragraphs) ({time.time() - t0:.0f}s)", flush=True)
        for name, row in table.items():
            print(f"   {name:20s} " + "  ".join(f"any@{n} {row[f'any@{n}']:.3f}" for n in DEPTHS), flush=True)
            print(f"   {'':20s} " + "  ".join(f"all@{n} {row[f'all@{n}']:.3f}" for n in DEPTHS), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print(f"wrote {a.out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
