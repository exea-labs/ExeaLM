"""Figures for the funding report, drawn from the result files in results/expanse.

Run from the repository root:  python docs/funding_report/figs/make_figs.py
Reads only JSON; loads no model.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]
RES = ROOT / "results" / "expanse"
OUT = Path(__file__).resolve().parent

BLUE = "#2a78d6"    # long documents read as a stream
ORANGE = "#eb6834"  # windows read alone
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


def load(name):
    return json.loads((RES / name).read_text())


def stream_means(name, first=1, last=None):
    """Per group of seeds: per-window streamed bits per byte, averaged over seeds."""
    d = load(name)
    groups = {}
    for r in d["runs"]:
        g = Path(r["run"]).name.rsplit("_s", 1)[0]
        groups.setdefault(g, []).append(r)
    out = {}
    for g, rs in groups.items():
        n = len(rs[0]["streamed"])
        curve = [sum(r["streamed"][w] for r in rs) / len(rs) for w in range(n)]
        hi = n - 1 if last is None else last
        out[g] = {"curve": curve, "mean": sum(curve[first:hi + 1]) / (hi - first + 1), "seeds": len(rs)}
    return out


def pct(ours, theirs):
    return 100.0 * (theirs - ours) / theirs


# Figure 1: the lead over the Qwen3.5-style model by size, the 3B against what was predicted for it, and the 9B run.
alone = {
    0.1: (load("text_100m.json")["means"]["exealm_midstream_100m_4.1x"], load("text_100m.json")["means"]["qwen_100m_4.1x"]),
    0.25: (load("text_250m.json")["means"]["exealm_250m_4.1x"], load("text_250m.json")["means"]["qwen_250m_4.1x"]),
    0.5: (load("text_500m_all.json")["means"]["exealm_500m_4.1x"], load("text_500m_all.json")["means"]["qwen_500m_4.1x"]),
    3: (load("text_3b.json")["means"]["exealm_3b_4.1x"], load("text_3b.json")["means"]["qwen_3b_4.1x"]),
}
s100 = stream_means("stream8_100m.json")
s250 = stream_means("stream8_250m.json")
s500 = stream_means("stream8_500m_all.json")
s3b = stream_means("stream8_3b.json")
longdoc = {
    0.1: (s100["exealm_midstream_100m_4.1x"]["mean"], s100["qwen_100m_4.1x"]["mean"]),
    0.25: (s250["exealm_250m_4.1x"]["mean"], s250["qwen_250m_4.1x"]["mean"]),
    0.5: (s500["exealm_500m_4.1x"]["mean"], s500["qwen_500m_4.1x"]["mean"]),
    3: (s3b["exealm_3b_4.1x"]["mean"], s3b["qwen_3b_4.1x"]["mean"]),
}
sizes = [0.1, 0.25, 0.5, 3]
xpos = [0, 1, 2, 3]
la = [pct(*alone[s]) for s in sizes]
ll = [pct(*longdoc[s]) for s in sizes]
print("windows alone, lead %:", [round(v, 2) for v in la], "bits:", [round(alone[s][1] - alone[s][0], 4) for s in sizes])
print("long documents, lead %:", [round(v, 2) for v in ll], "bits:", [round(longdoc[s][1] - longdoc[s][0], 4) for s in sizes])
pred = load("prediction_3b/report.json")["lead_fit"]      # fitted to 0.1B to 0.5B on 28 November, before the 3B ended
now = load("report.json")["lead_fit"]                      # fitted to 0.1B to 3B
rng = lambda f, k: (min(f[k]["at_3b" if k == "at_3b" else k], 0), 0)  # noqa: E731,F841

fig, ax = plt.subplots(figsize=(5.2, 2.9))
ax.yaxis.grid(True, color=GRID, linewidth=0.6)
ax.set_axisbelow(True)
ax.axhline(0, color=INK2, linewidth=0.8)
ax.plot(xpos, ll, color=BLUE, linewidth=2, marker="o", markersize=6, label="Long documents, read as a stream")
ax.plot(xpos, la, color=ORANGE, linewidth=2, marker="s", markersize=6, label="Windows of 512 tokens, read alone")
for x, v in zip(xpos, ll):
    ax.annotate(f"{v:.1f}%", (x, v), textcoords="offset points", xytext=(0, 6), ha="center", color=INK, fontsize=8)
for x, v in zip(xpos, la):
    ax.annotate(f"{v:.1f}%", (x, v), textcoords="offset points", xytext=(0, -12), ha="center", color=INK, fontsize=8)
for kind, color, dx in (("long", BLUE, -0.16), ("short", ORANGE, 0.16)):
    lo, hi = sorted([pred[kind]["at_3b"], pred[kind]["power_at_3b"]])      # what was predicted for the 3B
    ax.plot([3 + dx, 3 + dx], [lo, hi], color=color, linewidth=5, alpha=0.3, solid_capstyle="butt")
    lo9, hi9 = sorted([now[kind]["at_nine_b"], now[kind]["power_at_nine_b"]])   # the 9B run, projected
    ax.plot([4, 4], [lo9, hi9], color=color, linewidth=5, alpha=0.55, solid_capstyle="butt")
    ax.plot([3, 4], [ll[-1] if kind == "long" else la[-1], (lo9 + hi9) / 2], color=color, linewidth=1.2,
            linestyle=(0, (3, 2)))
ax.text(3.0, 5.6, "shaded: predicted\nfor the 3B on 28 Nov", ha="center", color=INK2, fontsize=7)
ax.text(4.0, 4.3, "9B run,\nprojected", ha="center", color=INK2, fontsize=7)
ax.set_xticks([0, 1, 2, 3, 4])
ax.set_xticklabels(["0.1B\n3 seeds", "0.25B\n3 seeds", "0.5B\n2 seeds", "3B\n1 seed", "9B\n1T tokens"])
ax.set_xlim(-0.4, 4.45)
ax.set_ylim(-2.4, 6.6)
ax.set_ylabel("ExeaLM's lead over the\nQwen3.5-style model (%)")
ax.legend(loc="upper right", bbox_to_anchor=(0.62, 1.0), frameon=False, fontsize=7.5)
fig.tight_layout()
fig.savefig(OUT / "lead_by_size.pdf")
fig.savefig(OUT / "lead_by_size.png", dpi=200)
plt.close(fig)

# Figure 2: the lead by position in 16,384-token documents.
s32 = stream_means("stream32_100m.json")
fig, ax = plt.subplots(figsize=(4.6, 2.6))
ax.yaxis.grid(True, color=GRID, linewidth=0.6)
ax.set_axisbelow(True)
for ours, theirs, color, marker, label in [
    ("exealm_100m_4.1x", "qwen_100m_4.1x", BLUE, "o", "0.1B, 3 seeds"),
    ("exealm_250m_4.1x", "qwen_250m_4.1x", ORANGE, "s", "0.25B, 1 seed"),
]:
    a, b = s32[ours]["curve"], s32[theirs]["curve"]
    lead = [pct(x, y) for x, y in zip(a, b)]
    end_tokens = [(w + 1) * 512 / 1000 for w in range(len(lead))]
    ax.plot(end_tokens, lead, color=color, linewidth=2, marker=marker, markersize=3.5, label=label)
    print(label, "lead by window %:", [round(v, 2) for v in lead])
ax.axvline(2.048, color=INK2, linewidth=1, linestyle=(0, (3, 2)))
ax.text(2.35, 1.2, "length of the streams\nread in training (2,048 tokens)", color=INK2, fontsize=8, va="bottom")
ax.set_xlim(0, 16.6)
ax.set_ylim(0, 6.5)
ax.set_xlabel("Position in the document (thousands of tokens, end of each 512-token window)")
ax.set_ylabel("ExeaLM's lead over the\nQwen3.5-style model (%)")
ax.legend(loc="lower right", frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "lead_by_position.pdf")
plt.close(fig)
print("wrote", OUT / "lead_by_size.pdf", OUT / "lead_by_position.pdf")


# ---------------------------------------------------------------- long-context tasks (results section 26)
def longctx_means(name):
    """{(size, model): {"recall", "code", "pk0", "pk1"}} averaged over seeds, read as a stream."""
    d = load(name)
    groups = {}
    for r in d["runs"]:
        model, rest = r["run"].split("_", 1)
        size = rest.rsplit("_s", 1)[0]
        groups.setdefault((size, model), []).append(r)
    out = {}
    for k, rs in groups.items():
        pk = [r["tasks"]["passkey"]["streamed_by_distance"] for r in rs]
        out[k] = dict(recall=sum(r["recall_streamed"] for r in rs) / len(rs),
                      code=sum(r["code_line_streamed"] for r in rs) / len(rs),
                      pk0=sum(p["0"] for p in pk) / len(pk), pk1=sum(p["1"] for p in pk) / len(pk), seeds=len(rs))
    return out


lc = longctx_means("longctx_all.json")
lc.update(longctx_means("longctx_3b.json"))                # the finished 3B pair (results section 41)
sizes = [("100m_111x", "0.1B"), ("250m_4.1x", "0.25B"), ("500m_4.1x", "0.5B"), ("3b_4.1x", "3B")]
models = [("exealm", "ExeaLM", BLUE), ("strongllama", "Attention in place of TONN", "#8c8a84"),
          ("qwen", "Qwen3.5-style", ORANGE), ("llama", "Plain Llama", "#cfcdc6")]
fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.5))
for ax, key, title in ((axes[0], "recall", "Recall of text last seen over a window back"),
                       (axes[1], "pk1", "Pass key placed one window back")):
    width = 0.2
    for j, (m, label, color) in enumerate(models):
        xs, ys = [], []
        for i, (s, _) in enumerate(sizes):
            if (s, m) in lc:
                xs.append(i + (j - 1.5) * width)
                ys.append(lc[(s, m)][key])
        ax.bar(xs, ys, width=width, color=color, label=label, edgecolor="none")
    ax.set_xticks(range(len(sizes)))
    ax.set_xticklabels([n for _, n in sizes])
    ax.set_title(title, fontsize=9, color=INK)
    ax.set_ylabel("exact-match rate")
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
axes[0].legend(frameon=False, fontsize=7, loc="upper left", ncol=2, bbox_to_anchor=(0.0, -0.18))
fig.tight_layout()
fig.savefig(OUT / "longctx_tasks.pdf", bbox_inches="tight")
