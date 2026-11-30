"""Accuracy against training tokens: the frontier of released models, and the 0.5B ExeaLM with its library above it.
Minimal on purpose, for social posts; the claim and its caveats go in the post's text.

Numbers from results/expanse/README.md, section 29: pooled zero-shot accuracy on the 4,548 SciQ, ARC-Easy and
ARC-Challenge questions (lm-eval 0.4.13). The frontier is the best released model at or below each token count
(Pythia-410M and OLMo-2-1B public checkpoints at matched tokens; SmolLM2-360M, Qwen2.5-0.5B and OLMo-2-1B as released),
drawn as a monotone curve through those points in log tokens. ExeaLM: the 0.5B after library post-training (2.3B
tokens), reading its library (open book), 0.495; every released point is closed book. OLMo-2-1B at 21B tokens: 0.493.

    python docs/figures/tokens_frontier.py        # writes docs/figures/tokens_frontier.png
"""
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, NullLocator
from scipy.interpolate import PchipInterpolator

BG, INK, INK2, GRID, AREA, CURVE = "#141413", "#f0efec", "#c3c2b7", "#262624", "#1d1d1b", "#9a9993"
OURS = "#d95926"

released = [(2.1, 0.299), (4.2, 0.345), (8.4, 0.405), (16.8, 0.410), (33.6, 0.430), (67, 0.449), (134, 0.452),
            (300, 0.455), (1, 0.247), (21, 0.493), (42, 0.528), (105, 0.564), (210, 0.596), (4000, 0.703),
            (4000, 0.646), (18000, 0.588)]
ours = (2.3, 0.495)

top = {}                                   # the best released accuracy at each token count
for x, y in released:
    top[x] = max(y, top.get(x, 0.0))
front, best = [], 0.0                      # and at or below each token count
for x, y in sorted(top.items()):
    if y > best:
        best = y
        front.append((x, y))
# Pythia's 16.8B checkpoint (0.410) sits on a plateau just before OLMo-2-1B's 21B point and bends the curve into an
# S. Leaving it out of the anchors draws the frontier at or above every released score in that range, so the
# smoothing can only flatter the released models, never ExeaLM.
front = [(x, y) for x, y in front if x != 16.8]
fx, fy = map(np.array, zip(*front))
curve = PchipInterpolator(np.log10(fx), fy)
xs = np.logspace(np.log10(fx[0]), np.log10(fx[-1]), 400)
ys = curve(np.log10(xs))
xs, ys = np.append(xs, 20000), np.append(ys, ys[-1])     # past 4T no released model scores higher
named = {"OLMo-2-1B (AI2)": (4000, 0.703), "Qwen2.5-0.5B (Alibaba)": (18000, 0.588)}

mono = "DejaVu Sans Mono"
fig, ax = plt.subplots(figsize=(6, 6), dpi=200)
fig.patch.set_facecolor(BG)
ax.set_facecolor(BG)
ax.fill_between(xs, 0.2, ys, color=AREA, zorder=0)
ax.plot(xs, ys, color=CURVE, lw=2.2, zorder=2)
ax.scatter(*ours, s=220, color=OURS, edgecolors=BG, linewidths=2.5, zorder=5)
ax.text(ours[0], ours[1] + 0.03, "ExeaLM", ha="center", va="bottom", fontsize=15, fontweight="bold", color=INK)
for name, (x, y) in named.items():
    ax.scatter(x, y, s=60, color=CURVE, edgecolors=BG, linewidths=2, zorder=4)
ax.text(4000 / 1.25, 0.703, "OLMo-2-1B (AI2)", ha="right", va="center", fontsize=10.5, color=INK2)
ax.text(18000, 0.588 - 0.025, "Qwen2.5-0.5B\n(Alibaba)", ha="center", va="top", fontsize=10.5, color=INK2,
        linespacing=1.3)
ax.text(25, 0.40, "best open models", ha="left", va="center", fontsize=11, color=CURVE, style="italic")

ax.set_xscale("log")
ax.set_xlim(0.7, 40000)
ax.set_ylim(0.2, 0.75)
ax.xaxis.set_major_locator(FixedLocator([1, 10, 100, 1000, 10000]))
ax.xaxis.set_minor_locator(NullLocator())
ax.set_xticklabels(["1B", "10B", "100B", "1T", "10T"], family=mono)
ax.yaxis.set_major_locator(FixedLocator([0.3, 0.4, 0.5, 0.6, 0.7]))
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
for t in ax.get_yticklabels():
    t.set_family(mono)
ax.set_xlabel("training data (tokens)", color=INK2, family=mono, fontsize=10.5, labelpad=10)
ax.set_ylabel("accuracy on science questions", color=INK2, family=mono, fontsize=10.5, labelpad=10)
ax.grid(True, color=GRID, lw=0.8)
ax.set_axisbelow(True)
for s in ax.spines.values():
    s.set_visible(False)
ax.tick_params(colors=INK2, length=0, labelsize=10)
fig.text(0.07, 0.955, "Accuracy vs. training data", fontsize=19, fontweight="bold", color=INK, va="top",
         family="DejaVu Serif")
fig.subplots_adjust(left=0.14, right=0.95, top=0.87, bottom=0.12)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tokens_frontier.png")
fig.savefig(out, facecolor=BG)
print("wrote", out)
