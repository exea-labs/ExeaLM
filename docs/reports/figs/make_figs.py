"""Figures for the funding document and the white paper (docs/reports), drawn from the result files and the numbers in
results/expanse/README.md. Run from the repository root:  python docs/reports/figs/make_figs.py
Loads no model. The palette and type follow docs/funding_report/figs/make_figs.py: ExeaLM blue, the Qwen3.5-style
baseline orange (as in the funding report's figures), released models and references gray; every bar carries its value as a label, so color is never alone.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]
RES = ROOT / "results" / "expanse"
OUT = Path(__file__).resolve().parent

ORANGE = "#eb6834"   # the Qwen3.5-style baseline (as in docs/funding_report/figs), and the libraries
BLUE = "#2a78d6"     # ExeaLM (as in docs/funding_report/figs), and training
GRAY = "#78766f"     # released models, references, void runs
LIGHT = "#c9c7c1"
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e4e3df"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 9,
    "axes.edgecolor": INK2,
    "axes.labelcolor": INK,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
})


def bars(ax, labels, values, colors, texts=None, xmax=None, ref=None):
    """Horizontal bars, first label on top, each with its value written at its end."""
    y = list(range(len(labels)))[::-1]
    ax.barh(y, values, color=colors, height=0.62, edgecolor="white", linewidth=1.0)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, color=INK)
    ax.tick_params(axis="y", length=0)
    xmax = xmax or max(values) * 1.18
    ax.set_xlim(0, xmax)
    for yi, v, t in zip(y, values, texts or [None] * len(values)):
        ax.text(v + xmax * 0.012, yi, t if t is not None else f"{v:,.1f}", va="center", ha="left", color=INK,
                fontsize=8.5)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    if ref is not None:
        ax.axvline(ref, color=INK2, linewidth=0.8, linestyle=(0, (3, 2)))


def compute_used():
    d = json.loads((RES / "gpu_hours.json").read_text())
    short = {"3b_exealm": "3B ExeaLM", "3b_qwen": "3B Qwen3.5-style",
             "500m_20x": "0.5B, 20 tokens per parameter", "500m_4x": "0.5B, two seeds",
             "100m_111x": "0.1B, 111 tokens per parameter", "curve_small": "0.1B and 0.25B curve, controls",
             "lr": "Learning-rate checks", "post": "Library post-training", "library": "Library writing and search",
             "eval": "Evaluation", "checks": "Speed checks, the 9B timed", "void": "Lost to one bug (fixed)"}
    train = {"3b_exealm", "3b_qwen", "500m_20x", "500m_4x", "100m_111x", "curve_small", "lr", "checks"}
    cats = d["categories"]
    fig, ax = plt.subplots(figsize=(6.5, 2.9))
    bars(ax, [short[c["key"]] for c in cats], [c["hours"] for c in cats],
         [GRAY if c["key"] == "void" else BLUE if c["key"] in train else ORANGE for c in cats],
         texts=[f"{c['hours']:,.0f}" for c in cats], xmax=430)
    ax.set_xlabel(f"H100 GPU-hours (total {d['total']:,.0f} of {d['allocation']:,.0f}; Slurm's records)")
    fig.tight_layout()
    fig.savefig(OUT / "compute_used.pdf")
    plt.close(fig)


def library_gap():
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.5, 2.2), gridspec_kw=dict(width_ratios=[1.75, 1]))
    bars(a, ["Released Qwen3.5-9B, no library", "Qwen3.5-style 3B, with library", "ExeaLM 3B, with library",
             "Released Qwen3.5-9B, same library"],
         [0.700, 0.221, 0.199, 0.171], [GRAY, ORANGE, BLUE, LIGHT], texts=["0.700", "0.221", "0.199", "0.171"],
         xmax=0.85)
    a.set_xlabel("Bits per byte on held-out research questions (lower is better)")
    xs, ys = [0, 1, 2], [0.61, 0.72, 0.86]
    b.plot(xs, ys, color=BLUE, linewidth=2, marker="o", markersize=6)
    for x, v in zip(xs, ys):
        b.text(x, v + 0.025, f"{v:.2f}", ha="center", color=INK, fontsize=8.5)
    b.set_xticks(xs)
    b.set_xticklabels(["0.5B", "3B\nmid-run", "3B\nfinished"])
    b.set_ylim(0.5, 1.06)
    b.set_xlim(-0.4, 2.4)
    b.axhline(1.0, color=INK2, linewidth=0.8, linestyle=(0, (3, 2)))
    b.text(2.35, 1.012, "even", color=INK2, fontsize=8, ha="right", va="bottom")
    b.set_ylabel("9B's score over ExeaLM's", fontsize=8.5)
    b.grid(axis="y", color=GRID, linewidth=0.6)
    b.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(OUT / "library_gap.pdf")
    plt.close(fig)


def scicode_evidence():
    labels = ["Nothing (SciCode's standard setting)", "General library", "Science tier, one entry per method",
              "Function docs from numpy, scipy, sympy", "Formula cards, re-ranker gate",
              "The scientists' background, written for the step"]
    best = [28, 15, 21, 27, 24, 38]
    texts = ["28", "14 to 15", "19 to 21", "24 to 27", "20 to 24", "37 to 38"]
    fig, ax = plt.subplots(figsize=(6.5, 2.2))
    bars(ax, labels, best, [GRAY, ORANGE, ORANGE, ORANGE, ORANGE, BLUE], texts=texts, xmax=46, ref=28)
    ax.set_xlabel("SciCode test steps passed, of 288 (Qwen3.5-9B-Base)")
    fig.tight_layout()
    fig.savefig(OUT / "scicode_evidence.pdf")
    plt.close(fig)


if __name__ == "__main__":
    compute_used()
    library_gap()
    scicode_evidence()
    print("wrote", sorted(p.name for p in OUT.glob("*.pdf")))
