"""Paired tests for longctx_tasks.py: every target is scored by every model, so two models are compared on the targets
where exactly one of them is right (McNemar, exact two-sided binomial on those discordant targets).

Reads the --save_targets file (.npz, one boolean array per model, task and reading) and the matching .json (for the
pass key's depths). Tasks are pooled by kind: recall (all sets), code next line (all code sets), and the pass key at
each distance (0: in the window read last, 1: one window back).

    python experiments/longctx_paired.py results/expanse/longctx_20x.json \\
        --pairs exealm_500m_20x_s0/qwen_500m_20x_s0,exealm_500m_20x_s0/strongllama_500m_20x_s0 \\
        --out results/expanse/longctx_20x_paired.json
"""
import argparse
import json
from math import comb

import numpy as np


def binom_two_sided(k, n):
    """Exact two-sided p for k successes of n at p = 0.5."""
    if n == 0:
        return 1.0
    lo = min(k, n - k)
    p = sum(comb(n, i) for i in range(lo + 1)) / 2 ** n
    return min(1.0, 2 * p)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("json")
    ap.add_argument("--npz", default=None, help="default: the .json's name with .npz")
    ap.add_argument("--pairs", required=True, help="'a/b,...': run names, first against second")
    ap.add_argument("--reading", default="streamed", choices=["streamed", "alone"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    meta = json.load(open(a.json))
    z = np.load(a.npz or a.json[:-len(".json")] + ".npz")
    windows = meta["args"]["windows"]
    per_depth = meta["tasks"].get("passkey", 0) // windows if "passkey" in meta["tasks"] else 0

    def pooled(run, kind, dist=None):
        if kind == "passkey":
            x = z[f"{run}|passkey|{a.reading}"]
            d = windows - 1 - dist                              # the depth whose key is dist windows back
            return x[d * per_depth:(d + 1) * per_depth]
        keys = sorted(k for k in z.files if k.startswith(f"{run}|{kind}/") and k.endswith(f"|{a.reading}"))
        return np.concatenate([z[k] for k in keys])

    kinds = [("recall", None), ("code_line", None)] + ([("passkey", 0), ("passkey", 1)] if per_depth else [])
    out = dict(json=a.json, reading=a.reading, windows=windows, rates={}, pairs={})
    runs = sorted({r for p in a.pairs.split(",") for r in p.split("/")})
    for r in runs:
        out["rates"][r] = {f"{k}" + (f"@{d}" if d is not None else ""): round(float(pooled(r, k, d).mean()), 4)
                           for k, d in kinds}
    for p in a.pairs.split(","):
        x, y = p.split("/")
        row = {}
        for k, d in kinds:
            u, v = pooled(x, k, d), pooled(y, k, d)
            only_x, only_y = int((u & ~v).sum()), int((~u & v).sum())
            row[k + (f"@{d}" if d is not None else "")] = dict(
                first=round(float(u.mean()), 4), second=round(float(v.mean()), 4), targets=int(len(u)),
                only_first=only_x, only_second=only_y, p=float(f"{binom_two_sided(only_x, only_x + only_y):.3g}"))
        out["pairs"][p] = row
        print(p)
        for k, v in row.items():
            print(f"  {k:12s} {v['first']:.4f} against {v['second']:.4f} ({v['targets']} targets; only first "
                  f"{v['only_first']}, only second {v['only_second']}, p = {v['p']})")
    json.dump(out, open(a.out, "w"), indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
