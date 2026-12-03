"""The 3B against released models: zero-shot accuracy on seven benchmarks against the training data each model saw.

Every model is scored the same way (lm-eval 0.4.13, zero-shot): ARC-Challenge, ARC-Easy, HellaSwag, LAMBADA, PIQA,
SciQ and Winogrande, each by acc_norm where the task has it and acc otherwise (the rule public_bench.py prints), and
the seven averaged with equal weight. The rule was fixed before the released models' scores were seen. No model reads
a library here: this is the model alone.

    ExeaLM 3B and the Qwen3.5-style 3B: results/expanse/bench_*_3b_4.1x_s0.json (section 41), 12.0B tokens each
    released models: results/expanse/pitch/public_bench_*.json (experiments/external/pitch_bench.sh). Pythia-2.8B
    after 6,000 steps (12.6B tokens) and OLMo-2-1B after 21B tokens are checkpoints from the middle of longer runs,
    whose learning rate had not been lowered as ours was at the end, so they read lower than a model trained to that
    many tokens would.

    python docs/figures/tokens_3b.py      # docs/figures/tokens_3b.png and docs/figures/tokens_3b.json
"""
import json
import os

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
TASKS = ["arc_challenge", "arc_easy", "hellaswag", "lambada_openai", "piqa", "sciq", "winogrande"]
MODELS = [  # name, file, training tokens (billions), parameters (billions), kind
    ("ExeaLM 3B", "results/expanse/bench_exealm_3b_4.1x_s0.json", 12.0, 3.0, "ours"),
    ("Qwen3.5-style 3B (our baseline)", "results/expanse/bench_qwen_3b_4.1x_s0.json", 12.0, 3.0, "baseline"),
    ("Pythia-2.8B at 12.6B tokens", "results/expanse/pitch/public_bench_pythia-2.8b-step6000.json", 12.6, 2.8, "same data"),
    ("OLMo-2-1B at 21B tokens", "results/expanse/pitch/public_bench_OLMo-2-1B-tokens21B.json", 21, 1.5, "same data"),
    ("Pythia-2.8B", "results/expanse/pitch/public_bench_pythia-2.8b.json", 300, 2.8, "released"),
    ("SmolLM3-3B", "results/expanse/pitch/public_bench_SmolLM3-3B-Base.json", 11200, 3.1, "released"),
    ("Qwen2.5-3B", "results/expanse/pitch/public_bench_Qwen2.5-3B.json", 18000, 3.1, "released"),
]


def score(res, task):
    r = res[task]
    return r.get("acc_norm,none", r.get("acc,none"))


def load():
    rows = []
    for name, path, tokens, params, kind in MODELS:
        full = os.path.join(ROOT, path)
        if not os.path.exists(full):
            print("missing", path)
            continue
        res = json.load(open(full))["results"]
        per = {t: round(score(res, t), 4) for t in TASKS}
        rows.append(dict(name=name, tokens_b=tokens, params_b=params, kind=kind, per_task=per,
                         mean=round(sum(per.values()) / len(per), 4), source=path))
    return rows


def main():
    rows = load()
    out = os.path.join(ROOT, "docs", "figures", "tokens_3b")
    json.dump(dict(tasks=TASKS, rule="acc_norm where the task has it, else acc; equal-weight mean", rows=rows),
              open(out + ".json", "w"), indent=1)
    print(f"{'model':34s} {'tokens':>8s} {'mean':>6s}  " + " ".join(f"{t[:9]:>9s}" for t in TASKS))
    for r in rows:
        print(f"{r['name']:34s} {r['tokens_b']:>7g}B {r['mean']:6.3f}  " +
              " ".join(f"{r['per_task'][t]:9.3f}" for t in TASKS))
    BLUE, ORANGE, GRAY = "#1f77b4", "#eb6834", "#777777"
    fig, ax = plt.subplots(figsize=(7, 5.2), dpi=200)
    for r in rows:
        c = BLUE if r["kind"] == "ours" else ORANGE if r["kind"] == "baseline" else GRAY
        mk = "o" if r["kind"] in ("ours", "baseline", "released") else "s"
        ax.plot(r["tokens_b"], r["mean"], mk, color=c, ms=11 if r["kind"] == "ours" else 7,
                mfc=c if r["kind"] != "same data" else "white", mew=1.6)
        dy = {"OLMo-2-1B at 21B tokens": 0.006, "Qwen3.5-style 3B (our baseline)": -0.005}.get(r["name"], 0.0)
        ax.text(r["tokens_b"] * 1.25, r["mean"] + dy, r["name"], va="center", fontsize=8.5,
                color=BLUE if r["kind"] == "ours" else "#333333", fontweight="bold" if r["kind"] == "ours" else None)
    ax.set_xscale("log")
    ax.set_xlim(5, 2e5)
    ax.xaxis.set_major_locator(FixedLocator([10, 100, 1000, 10000, 100000]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels(["10B", "100B", "1T", "10T", "100T"])
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel("Training data (tokens)")
    ax.set_ylabel("Mean zero-shot accuracy, 7 benchmarks")
    ax.set_title("3B-class models: accuracy against training data", fontsize=12, loc="left")
    ax.grid(True, color="#e5e5e5", lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.text(0.01, 0.01, "Open squares: checkpoints from the middle of longer runs (not cooled down). No model reads a "
             "library here.", fontsize=7, color=GRAY)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out + ".png", facecolor="white")
    print("wrote", out + ".png")


if __name__ == "__main__":
    main()
