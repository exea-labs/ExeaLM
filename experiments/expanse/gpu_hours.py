"""GPU-hours the allocation used, from Slurm's own records: GPUs times elapsed time for every job of account fli100,
grouped into the paper's categories (paper/main.tex, appendix Compute; results/expanse/README.md, section 37).

    ssh expanse 'sacct -A fli100 -S 2026-11-01 -E now -X -n -P \\
        -o JobID,JobName%80,AllocTRES%100,ElapsedRaw,Start,End,State,User' > sacct.txt
    python experiments/expanse/gpu_hours.py sacct.txt --out results/expanse/gpu_hours.json

Runs on more than one GPU that started before the multi-GPU fix (26 November 2026, 08:15; section 17) are void,
failed starts included. Every job counts, finished, failed or cancelled: Slurm charges them all.
"""
import argparse
import collections
import json
import re

FIX = "2026-11-26T08:15:00"
TRAIN = re.compile(r"^(exealm|qwen|llama|strongllama)_(\d+[mb])_[\d.]+x_s\d$|^lr_")
CATS = [
    ("3b_exealm", "3B pair, ExeaLM (seed 0, one node of four GPUs)"),
    ("3b_qwen", "3B pair, Qwen3.5-style (seed 0, one node of four GPUs)"),
    ("500m_20x", "0.5B at 20 tokens per parameter, three designs"),
    ("500m_4x", "0.5B at 4.1 tokens per parameter, three designs, two seeds"),
    ("100m_111x", "0.1B at 111 tokens per parameter, two seeds, and the attention-only control"),
    ("curve_small", "0.1B and 0.25B curve, layouts, mixes and controls (one GPU each)"),
    ("lr", "Learning-rate checks (after the fix; 0.1B and 0.25B on one GPU)"),
    ("post", "Library post-training, 0.1B to 3B"),
    ("library", "Library writing, indexes and tiers"),
    ("eval", "Evaluation and scoring"),
    ("checks", "Speed and correctness checks, the 9B's speed on one node included"),
    ("void", "Multi-GPU runs before the fix of 26 November (void, failed starts included)"),
]


def category(name, gpus, start):
    n = name.replace("exealm-", "", 1)
    if TRAIN.search(n) and gpus > 1 and start not in ("None", "Unknown") and start < FIX:
        return "void"
    if n.startswith("lr_"):
        return "lr"
    m = re.search(r"^(\w+?)_3b_4\.1x_s0$", n)
    if m:
        return "3b_" + ("exealm" if m.group(1) == "exealm" else "qwen")
    if re.search(r"_500m_20x_", n):
        return "500m_20x"
    if re.search(r"_500m_4\.1x_", n):
        return "500m_4x"
    if re.search(r"_100m_111x_", n):
        return "100m_111x"
    if re.search(r"_(100m|250m)_4\.1x_", n):
        return "curve_small"
    if n in ("first", "compile", "ablate", "layout", "layout2", "fla", "speed", "9b", "resumecheck"):
        return "checks"
    if re.match(r"(ragpost|libpost|boardpost|ragpack|distill|loop)", n) and "score" not in n:
        return "post"
    if re.match(r"(library|index|tantivy|tiers|codes|compact|prune|merged|public$|public-ckpts|release|t0compress|"
                r"sci-tier|api-tier-build|v2check)", n):
        return "library"
    return "eval"


def jobs(path):
    out = []
    for line in open(path, encoding="utf-8"):
        if line.startswith("==="):
            break
        f = line.rstrip("\n").split("|")
        if len(f) < 8:
            continue
        jid, name, tres, el, start, end, state = f[:7]
        m = re.search(r"gres/gpu(?::[a-z0-9]+)?=(\d+)", tres)
        g = int(m.group(1)) if m else 0
        out.append(dict(id=jid, name=name, gpus=g, hours=g * int(el or 0) / 3600, start=start, end=end,
                        state=state.split()[0], cat=category(name, g, start)))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("sacct")
    ap.add_argument("--allocation", type=float, default=2000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    js = jobs(a.sacct)
    by = collections.defaultdict(lambda: dict(hours=0.0, jobs=0))
    for j in js:
        by[j["cat"]]["hours"] += j["hours"]
        by[j["cat"]]["jobs"] += 1
    total = sum(j["hours"] for j in js)
    ends = [j["end"] for j in js if j["end"] not in ("None", "Unknown")]
    rec = dict(source="sacct -A fli100 -X, GPUs (AllocTRES gres/gpu) times ElapsedRaw", fix=FIX,
               through=max(ends) if ends else None, jobs=len(js), states=dict(collections.Counter(j["state"] for j in js)),
               total=round(total, 1), allocation=a.allocation, left=round(a.allocation - total, 1),
               by_gpus={str(g): round(sum(j["hours"] for j in js if j["gpus"] == g), 1)
                        for g in sorted({j["gpus"] for j in js})},
               categories=[dict(key=k, label=lab, hours=round(by[k]["hours"], 1), jobs=by[k]["jobs"])
                           for k, lab in CATS if k in by],
               per_job=[dict(id=j["id"], name=j["name"], gpus=j["gpus"], hours=round(j["hours"], 2), state=j["state"],
                             cat=j["cat"]) for j in js])
    json.dump(rec, open(a.out, "w"), indent=1)
    for c in rec["categories"]:
        print(f"{c['hours']:8.1f}  {c['jobs']:4d}  {c['label']}")
    print(f"{rec['total']:8.1f}  {rec['jobs']:4d}  total; {rec['left']} left of {a.allocation:.0f}; through {rec['through']}")


if __name__ == "__main__":
    main()
