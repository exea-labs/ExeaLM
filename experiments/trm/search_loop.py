"""Draft and search again beyond QASPER's paper: on the library's general search for all four sets, with a stopping rule
and a rule for not searching at all. The model's weights are never changed.

evidence_loop.py found, with the paper in hand, that the frozen 3B writing a draft answer and E5 searching again for
the question plus the draft lowers QASPER's bits by 4.5% at 3 rounds, then drifts back (results/expanse/README.md,
section 35). Three questions follow:
    1. Does it help where the evidence comes from the whole library (general_search.py's candidates: keyword search
       over both tiers plus a named paper, split into paragraphs), on PubMedQA and code as well as QASPER?
    2. Can the model say when to stop? Each draft's mean log-probability of its own tokens scores the evidence it was
       written from. halt_best keeps the evidence whose draft was most confident; halt_drop stops at the first round
       whose draft is less confident than the one before.
    3. The general search makes code worse (section 33). skip_*: give no passages when the best E5 score of the
       question's candidates is below a threshold, chosen on one half of the questions (a hash of the id) to lower the
       bits of that half, all sets together, and reported on the other half.

Arms: none; e5 (the general search as it is: E5's top 3); round1..roundN (the loop's evidence after each round);
fused3 (round 3's ranking fused with E5's by reciprocal rank); halt_best; halt_drop; gold (the annotators' evidence,
QASPER and PubMedQA). Bits per byte on the reference answer after the evidence (indep_build.bits_ours's reading).

Rules, fixed before any score is seen, each judged set by set:
    1. fused3 helps on a set if it is at least 1% lower than e5 there with its interval below 1.
    2. a stopping rule works on a set if it is at least 1% lower than e5 there (interval below 1) and no worse than
       round 3.
    3. the skip rule is adopted if, on the reporting half, skip_e5 is lower than e5 on both code sets (intervals below
       1) and at most 0.5% higher on each research set.

    python experiments/trm/search_loop.py --pool library --cands $E/general_cands.jsonl --per_set 600 \\
        --ckpts runs/ragpost_exealm_3b_v2 --out results/expanse/search_loop_3b.json
    python experiments/trm/search_loop.py --pool paper --items $E/qasper_test_items.jsonl --rounds 5 ...
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "external"))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from evidence_loop import bits_ours, drafts, head_of, load_ckpt, paired, pick, rrf  # noqa: E402

SETS = ("qasper", "pubmedqa", "bigcodebench", "ds1000")


def half(item_id):
    """0: the half that chooses the skip threshold; 1: the half it is reported on."""
    return hashlib.sha1(item_id.encode()).digest()[0] % 2


def halts(c):
    """c[j]: the confidence of the draft written from evidence j. (halt_best, halt_drop): the evidence whose draft was
    most confident, and the evidence before the first drop in confidence (the last one if it never drops)."""
    best = int(np.argmax(c))
    drop = next((j - 1 for j in range(1, len(c)) if c[j] < c[j - 1]), len(c) - 1)
    return best, drop


def query_of(prefix):
    p = prefix.rstrip()
    return p.rsplit("Answer:", 1)[0].strip() if p.endswith("Answer:") else prefix


def load(a):
    rows = []
    if a.pool == "library":
        taken = {s: 0 for s in SETS}
        for line in open(a.cands, encoding="utf-8"):
            c = json.loads(line)
            it = c["item"]
            s = it["set"]
            if not c["paras"] or (a.per_set and taken[s] >= a.per_set):
                continue
            taken[s] += 1
            rows.append(dict(id=it["id"], set=s, group=it["id"].split("/")[0] if s == "qasper" else it["id"],
                             paras=c["paras"], query=query_of(it["prefix"]), prefix=it["prefix"],
                             target=it["target"], gold=it.get("pasted"), key=it["id"]))
    else:
        for line in open(a.items, encoding="utf-8"):
            it = json.loads(line)
            paras = [p for p in it["source"].split("\n")[1:] if len(p) > 40]
            if paras:
                paper = it["id"].split("/")[0]
                rows.append(dict(id=it["id"], set="qasper", group=paper, paras=paras,
                                 query=it["prefix"].split("\n")[1][len("Question: "):], prefix=it["prefix"],
                                 target=it["target"], gold=it.get("pasted"), key=paper))
        if a.limit:
            rows = rows[:a.limit]
    for r in rows:
        r["bytes"] = len(r["target"].encode("utf-8"))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pool", choices=["library", "paper"], required=True)
    ap.add_argument("--cands", default=None)
    ap.add_argument("--items", default=None)
    ap.add_argument("--per_set", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--draft_tokens", type=int, default=32)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--dense", default="intfloat/e5-large-v2")
    ap.add_argument("--tokenizer", default="data/exealm-pretrain/slice-30b-r2/tokenizer")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows_out", default=None)
    a = ap.parse_args(argv)
    t0 = time.time()
    from dense import Dense
    from exealm.data.tokenizer import load as load_tokenizer
    from exealm.train.pretrain import pick_device
    dev = pick_device("auto")
    rows = load(a)
    sets = sorted({r["set"] for r in rows}, key=SETS.index)
    print(f"{len(rows)} questions: " + ", ".join(f"{s} {sum(r['set'] == s for r in rows)}" for s in sets) +
          f" ({time.time() - t0:.0f}s)", flush=True)

    e5 = Dense(a.dense, dev)
    vecs, last = {}, None
    for r in rows:
        if r["key"] != last:
            vecs = {r["key"]: e5.embed(r["paras"], bs=128)}
            last = r["key"]
        r["P"] = vecs[r["key"]]
        sims = r["P"] @ e5.embed([r["query"]], query=True)[0]
        r["order_e5"] = [int(i) for i in torch.argsort(sims, descending=True, stable=True)]
        r["top"] = float(sims.max())
    rank = lambda r, extra: [int(i) for i in torch.argsort(  # noqa: E731
        r["P"] @ e5.embed([r["query"] + " " + extra], query=True)[0], descending=True, stable=True)]
    print(f"E5 ranked ({time.time() - t0:.0f}s)", flush=True)

    tok = load_tokenizer(a.tokenizer)
    tok.no_truncation()
    tok.no_padding()
    eot = tok.token_to_id("<|endoftext|>")
    decode = lambda ids: tok.decode(ids, skip_special_tokens=True)   # noqa: E731
    rng = np.random.default_rng(0)
    res = dict(pool=a.pool, rounds=a.rounds, questions=len(rows), sets={s: sum(r["set"] == s for r in rows)
                                                                        for s in sets}, ckpts={})
    out_rows = {r["id"]: dict(id=r["id"], set=r["set"], target_bytes=r["bytes"], top=round(r["top"], 4),
                              half=half(r["id"]), runs={}) for r in rows}
    for ck in a.ckpts:
        model, name = load_ckpt(ck, dev)                      # a run folder, or hf:<run> (released checkpoints)
        amp = torch.autocast("cuda", dtype=torch.bfloat16) if dev.type == "cuda" else torch.autocast("cpu", enabled=False)
        R = a.rounds
        ev = {r["id"]: [pick(r["paras"], r["order_e5"])] for r in rows}      # evidence after rounds 0..R
        order = {r["id"]: r["order_e5"] for r in rows}
        conf = {r["id"]: [] for r in rows}                                    # conf[j] scores evidence j
        fused = {}
        with amp:
            live = list(rows)
            for t in range(1, R + 1):
                got = drafts(model, [[eot] + tok.encode(head_of(r["paras"], ev[r["id"]][-1]) + r["prefix"]).ids
                                     for r in live], eot, a.draft_tokens, a.batch, decode=decode, conf=True)
                nxt = []
                for r, (g, c) in zip(live, got):
                    conf[r["id"]].append(c)
                    o = rank(r, decode(g).split("\n")[0].strip())
                    p = pick(r["paras"], o)
                    if set(p) != set(ev[r["id"]][-1]):
                        nxt.append(r)
                    ev[r["id"]].append(p)
                    order[r["id"]] = o
                    if t == 3:
                        fused[r["id"]] = pick(r["paras"], rrf(r["order_e5"], o))
                print(f"{name}: round {t}, {len(live)} drafted, {len(nxt)} changed their evidence "
                      f"({time.time() - t0:.0f}s)", flush=True)
                live = nxt
                if not live:
                    break
            picks, nd = {}, {}
            for r in rows:
                e, c = ev[r["id"]], conf[r["id"]]
                nd[r["id"]] = len(c)                                   # drafts it took
                while len(e) < R + 1:                                  # settled: its evidence stays
                    e.append(e[-1])
                while len(c) < R:
                    c.append(c[-1])
                if r["id"] not in fused:                               # settled before round 3
                    fused[r["id"]] = pick(r["paras"], rrf(r["order_e5"], order[r["id"]]))
                best, drop = halts(c)                                 # c[j] scores e[j], j = 0..R-1
                p = dict(e5=e[0], fused3=fused[r["id"]], halt_best=e[best], halt_drop=e[drop])
                for t in range(1, R + 1):
                    p[f"round{t}"] = e[t]
                picks[r["id"]] = p
                out_rows[r["id"]]["runs"][name] = dict(conf=[round(x, 3) for x in c], best=best, drop=drop,
                                                       picks=p, bits={})
            arms = ["none", "e5"] + [f"round{t}" for t in range(1, R + 1)] + ["fused3", "halt_best", "halt_drop",
                                                                               "gold"]
            bits = {}
            for r in rows:
                seen, row = {}, {}
                for arm in arms:
                    if arm == "gold" and not r["gold"]:
                        continue
                    h = "" if arm == "none" else (r["gold"] + "\n\n" if arm == "gold" else
                                                  head_of(r["paras"], picks[r["id"]][arm]))
                    if h not in seen:
                        seen[h] = bits_ours(model, tok, eot, h + r["prefix"] + r["target"], len(h) + len(r["prefix"]),
                                            dev)
                    row[arm] = seen[h]
                bits[r["id"]] = row
                out_rows[r["id"]]["runs"][name]["bits"] = {k: round(v, 3) for k, v in row.items()}
        print(f"{name}: scored ({time.time() - t0:.0f}s)", flush=True)
        del model
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        # the skip threshold, chosen on half 0 (all sets together) to lower its bits with E5's evidence
        h0 = [r for r in rows if half(r["id"]) == 0]
        cands = sorted({r["top"] for r in h0})
        cost = lambda th: sum(bits[r["id"]]["none" if r["top"] < th else "e5"] for r in h0)   # noqa: E731
        tau = min([float("-inf")] + cands, key=cost)
        rec = dict(skip_threshold=None if tau == float("-inf") else round(tau, 4), by_set={})
        for s in sets:
            rs = [r for r in rows if r["set"] == s]
            nb = sum(r["bytes"] for r in rs)
            groups = np.array([r["group"] for r in rs])
            col = lambda arm, rr=rs: np.array([bits[r["id"]].get(arm, np.nan) for r in rr])   # noqa: E731
            nbytes = np.array([r["bytes"] for r in rs], dtype=float)
            m = {arm: round(float(np.nansum(col(arm)) / nbytes[~np.isnan(col(arm))].sum()), 4)   # over the items it has
                 for arm in arms if not np.isnan(col(arm)).all()}
            m["mean_drafts"] = round(float(np.mean([nd[r["id"]] for r in rs])), 2)
            cmp = {}
            for x in ["fused3", "halt_best", "halt_drop"] + [f"round{t}" for t in range(1, R + 1)]:
                cmp[f"{x}/e5"] = paired(col(x), col("e5"), groups, rng)
            for x in ("halt_best", "halt_drop"):
                if R >= 3:
                    cmp[f"{x}/round3"] = paired(col(x), col("round3"), groups, rng)
            r1 = [r for r in rs if half(r["id"]) == 1]                # the skip rule, on the reporting half
            if r1:
                g1 = np.array([r["group"] for r in r1])
                for x in ("e5", "fused3", "halt_best"):
                    sk = np.array([bits[r["id"]]["none" if r["top"] < tau else x] for r in r1])
                    cmp[f"skip_{x}/{x} (half 1)"] = paired(sk, np.array([bits[r["id"]][x] for r in r1]), g1, rng)
                m["skipped (half 1)"] = round(float(np.mean([r["top"] < tau for r in r1])), 4)
            rec["by_set"][s] = dict(bpb=m, compare=cmp)
        win = lambda c: c["ratio"] <= 0.99 and c["ci95"][1] < 1   # noqa: E731
        bs = rec["by_set"]
        code = [s for s in sets if s in ("bigcodebench", "ds1000")]
        rec["verdicts"] = dict(                                       # each rule, set by set (see the docstring)
            loop_helps_on=[s for s in sets if win(bs[s]["compare"]["fused3/e5"])],
            stopping_rule={s: [x for x in ("halt_best", "halt_drop") if win(bs[s]["compare"][f"{x}/e5"]) and
                               bs[s]["compare"].get(f"{x}/round3", {"ratio": 0})["ratio"] <= 1.0] for s in sets},
            skip_rule=None if not code else bool(tau != float("-inf")) and all(
                bs[s]["compare"]["skip_e5/e5 (half 1)"]["ci95"][1] < 1 for s in code)
            and all(bs[s]["compare"]["skip_e5/e5 (half 1)"]["ratio"] <= 1.005 for s in sets if s not in code))
        res["ckpts"][name] = rec
        print(f"== {name} (skip threshold {rec['skip_threshold']})", flush=True)
        for s, v in bs.items():
            print(f"  {s}: " + "  ".join(f"{k} {x}" for k, x in v["bpb"].items()), flush=True)
            for k, c in v["compare"].items():
                print(f"     {k:28s} {c['ratio']:.4f} [{c['ci95'][0]:.4f}, {c['ci95'][1]:.4f}]", flush=True)
        print(f"  verdicts: {rec['verdicts']}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    if a.rows_out:
        with open(a.rows_out, "w", encoding="utf-8") as f:
            for row in out_rows.values():
                f.write(json.dumps(row) + "\n")
    print(f"wrote {a.out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
