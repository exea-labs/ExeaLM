"""Accuracy against training tokens, as a Pareto frontier: the best released model at each token count, and the 0.5B
ExeaLM with its library outside it. For social posts; dark, to match the blog.

Numbers from results/expanse/README.md, section 29: pooled zero-shot accuracy on the 4,548 SciQ, ARC-Easy and
ARC-Challenge questions (lm-eval 0.4.13). Released points: Pythia-410M and OLMo-2-1B public checkpoints at matched
tokens, and SmolLM2-360M (4T), Qwen2.5-0.5B (18T) and OLMo-2-1B (4T) as released. Ours: the 0.5B ExeaLM after library
post-training (2.3B tokens), reading its library (open book), 0.495; OLMo-2-1B at 21B tokens scores 0.493 (p = 0.83).

    python docs/figures/tokens_frontier.py        # writes docs/figures/tokens_frontier.png
"""
import os

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullLocator

BG, PANEL, INK, INK2, MUTED, GRID = "#141413", "#1f1f1d", "#f0efec", "#c3c2b7", "#898781", "#2c2c2a"
OURS, DOT, LINE = "#d95926", "#6f6e69", "#9a9993"

released = [  # tokens (billions), accuracy
    (2.1, 0.299), (4.2, 0.345), (8.4, 0.405), (16.8, 0.410), (33.6, 0.430), (67, 0.449), (134, 0.452),
    (300, 0.455),                                                  # Pythia-410M
    (1, 0.247), (21, 0.493), (42, 0.528), (105, 0.564), (210, 0.596), (4000, 0.703),   # OLMo-2-1B
    (4000, 0.646), (18000, 0.588),                                 # SmolLM2-360M, Qwen2.5-0.5B
]
ours = (2.3, 0.495)

# the frontier: the best released accuracy at or below each token count
front, best = [], 0.0
for x, y in sorted(released):
    if y > best:
        best = y
        front.append((x, y))
front.append((40000, best))

mono = "DejaVu Sans Mono"
plt.rcParams.update({"font.family": "DejaVu Sans"})
fig, ax = plt.subplots(figsize=(6, 6), dpi=200)
fig.patch.set_facecolor(BG)
ax.set_facecolor(BG)

fx, fy = zip(*front)
ax.fill_between(fx, 0.2, fy, step="post", color=PANEL, zorder=0)
ax.step(fx, fy, where="post", color=LINE, lw=1.6, zorder=2)
ax.scatter(*zip(*released), s=22, color=DOT, edgecolors=BG, linewidths=0.8, zorder=3)

ax.plot([ours[0], 21], [ours[1]] * 2, color=OURS, lw=1.2, ls=(0, (2, 2)), zorder=4)
ax.scatter(*ours, s=150, color=OURS, edgecolors=BG, linewidths=2, zorder=5)
ax.text(6.9, ours[1] + 0.012, "9× fewer tokens", ha="center", va="bottom", fontsize=10.5, color=OURS,
        fontweight="bold")
ax.text(0.62, ours[1] - 0.022, "ExeaLM 0.5B\nwith its library", ha="left", va="top", fontsize=10.5,
        color=INK, fontweight="bold", linespacing=1.3)
ax.text(300, 0.39, "released models\n(closed book)", ha="center", va="top", fontsize=9.5, color=MUTED,
        family=mono, linespacing=1.4)

ax.set_xscale("log")
ax.set_xlim(0.5, 40000)
ax.set_ylim(0.2, 0.76)
ax.xaxis.set_major_locator(FixedLocator([1, 10, 100, 1000, 10000]))
ax.xaxis.set_minor_locator(NullLocator())
ax.set_xticklabels(["1B", "10B", "100B", "1T", "10T"], family=mono)
for t in ax.get_yticklabels():
    t.set_family(mono)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
ax.set_xlabel("training tokens", color=INK2, family=mono, fontsize=10)
ax.set_ylabel("accuracy, SciQ + ARC", color=INK2, family=mono, fontsize=10)
ax.grid(True, color=GRID, lw=0.8)
ax.set_axisbelow(True)
for s in ax.spines.values():
    s.set_visible(False)
ax.tick_params(colors=INK2, length=0, labelsize=9.5)

ax.legend(handles=[Line2D([], [], color=OURS, marker="o", lw=0, ms=9, label="ExeaLM (ours)"),
                   Line2D([], [], color=LINE, lw=1.6, label="best released model at each token count")],
          loc="upper left", frameon=False, fontsize=9, labelcolor=INK2, prop={"family": mono, "size": 8.5})

fig.text(0.06, 0.955, "Same score, 9× fewer tokens", fontsize=19, fontweight="bold", color=INK, va="top",
         family="DejaVu Serif")
fig.text(0.06, 0.902, "Our 0.5B with its library, against every released model we scored", fontsize=10.5,
         color=INK2, va="top")
fig.text(0.06, 0.03, "zero-shot · 4,548 questions · lm-eval 0.4.13 · one seed · github.com/exea-labs/ExeaLM",
         fontsize=7.5, color=MUTED, va="bottom", family=mono)
fig.subplots_adjust(left=0.13, right=0.96, top=0.84, bottom=0.13)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tokens_frontier.png")
fig.savefig(out, facecolor=BG)
print("wrote", out)
