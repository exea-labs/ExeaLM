"""Training data against accuracy, for social posts in Exea Labs' brand: the frontier of released open models, and the
0.5B ExeaLM with its library above it (the same accuracy as OLMo-2-1B on 9x fewer tokens).

Numbers from results/expanse/README.md, section 29: pooled zero-shot accuracy on the 4,548 SciQ, ARC-Easy and
ARC-Challenge questions (lm-eval 0.4.13). The frontier is the best released model at or below each token count
(Pythia-410M and OLMo-2-1B public checkpoints at matched tokens; SmolLM2-360M, Qwen2.5-0.5B and OLMo-2-1B as released),
drawn as a monotone curve through those points in log tokens; Pythia's 16.8B checkpoint is left out of the anchors
so the curve runs at or above every released score (it can only flatter the released models). ExeaLM: the 0.5B after
library post-training (2.3B tokens), reading its library (open book), 0.495; every released point is closed book.

Axes are flipped on purpose: accuracy across, training data up the side with fewer tokens at the top, so a point
above the curve needed less data for its accuracy than any released model. The axis label says so.

Brand from Exeaweb (CLAUDE.md, frontier pass): near-black page, one blue accent, sans type, rounded cards, the /E/
mark, set as type with a soft glow.

    python docs/figures/tokens_frontier.py        # writes docs/figures/tokens_frontier.png (1080 x 1350)
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import matplotlib.patheffects as pe
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import FixedLocator, NullLocator
from scipy.interpolate import PchipInterpolator

PAGE, CARD, INK, INK2, MUTED, GRID = "#181817", "#1f1f1f", "#ffffff", "#c9c9c4", "#8a8a85", "#2b2b29"
AREA, CURVE, BLUE = "#242423", "#a3a39e", "#1a88ff"
SANS, MONO = "Helvetica Neue", "Menlo"

released = [(2.1, 0.299), (4.2, 0.345), (8.4, 0.405), (16.8, 0.410), (33.6, 0.430), (67, 0.449), (134, 0.452),
            (300, 0.455), (1, 0.247), (21, 0.493), (42, 0.528), (105, 0.564), (210, 0.596), (4000, 0.703),
            (4000, 0.646), (18000, 0.588)]
ours = (2.3, 0.495)                                    # tokens (billions), accuracy

top = {}
for x, y in released:
    top[x] = max(y, top.get(x, 0.0))
front, best = [], 0.0
for x, y in sorted(top.items()):
    if y > best:
        best = y
        front.append((x, y))
front = [(x, y) for x, y in front if x != 16.8]
fx, fy = map(np.array, zip(*front))
curve = PchipInterpolator(np.log10(fx), fy)
tok = np.logspace(np.log10(fx[0]), np.log10(fx[-1]), 400)
acc = curve(np.log10(tok))
need = 10 ** float(np.interp(ours[1], acc, np.log10(tok)))   # tokens the frontier needs for ExeaLM's accuracy

W, H = 5.4, 6.75                                        # 1080 x 1350 at 200 dpi
fig = plt.figure(figsize=(W, H), dpi=200)
fig.patch.set_facecolor(PAGE)

# brand row: the /E/ mark (set as type with a soft glow, as on exealabs.org) and the wordmark
mark = fig.text(0.065, 0.929, "/E/", fontsize=19, color=INK, family="Arial", fontweight="bold", va="center")
mark.set_path_effects([pe.withStroke(linewidth=9, foreground="#ffffff", alpha=0.035),
                       pe.withStroke(linewidth=4.5, foreground="#ffffff", alpha=0.07), pe.Normal()])
fig.text(0.155, 0.929, "EXEA LABS", fontsize=10.5, color=INK, family=MONO, fontweight="bold", va="center")
fig.text(0.935, 0.929, "ExeaLM", fontsize=10.5, color=MUTED, family=MONO, va="center", ha="right")

fig.text(0.065, 0.865, "Same accuracy.\n9× less training data.", fontsize=25, color=INK, family=SANS,
         fontweight="medium", va="top", linespacing=1.12)
fig.text(0.065, 0.745, "ExeaLM against the best open models on science questions", fontsize=10.5, color=MUTED,
         family=SANS, va="top")

card = FancyBboxPatch((0.045, 0.07), 0.91, 0.645, boxstyle="round,pad=0,rounding_size=0.035",
                      transform=fig.transFigure, facecolor=CARD, edgecolor="none", zorder=0)
fig.add_artist(card)

ax = fig.add_axes([0.17, 0.155, 0.75, 0.53])
ax.set_facecolor(CARD)
ax.fill_between(acc, tok, 1e6, color=AREA, zorder=0)
ax.plot(acc, tok, color=CURVE, lw=2.4, zorder=2, solid_capstyle="round")
for t, a in ((4000, 0.703), (18000, 0.588)):
    ax.scatter(a, t, s=55, color=CURVE, edgecolors=CARD, linewidths=2, zorder=4)
ax.text(0.703, 4000 * 1.9, "OLMo-2-1B\n(AI2)", ha="center", va="top", fontsize=9.5, color=INK2, family=SANS,
        linespacing=1.25)
ax.text(0.588 - 0.018, 18000, "Qwen2.5-0.5B\n(Alibaba)", ha="right", va="center", fontsize=9.5, color=INK2,
        family=SANS, linespacing=1.25)
ax.text(0.305, 150, "best open models", ha="left", va="center", fontsize=10.5, color=CURVE, family=SANS,
        style="italic")

# ExeaLM: a glowing blue point, the gap to the frontier, one word of label
for s, a in ((2600, 0.05), (1500, 0.08), (800, 0.14), (420, 0.25)):
    ax.scatter(ours[1], ours[0], s=s, color=BLUE, alpha=a, linewidths=0, zorder=4)
ax.scatter(ours[1], ours[0], s=230, color=BLUE, edgecolors="#ffffff", linewidths=1.6, zorder=6)
ax.plot([ours[1]] * 2, [ours[0] * 1.35, need / 1.12], color=BLUE, lw=1.4, ls=(0, (2, 2.2)), zorder=3)
ax.text(ours[1] + 0.014, (ours[0] * need) ** 0.5, f"{need / ours[0]:.0f}× less data", ha="left", va="center",
        fontsize=12, color=BLUE, family=SANS, fontweight="bold")
ax.text(ours[1], ours[0] / 1.75, "ExeaLM", ha="center", va="bottom", fontsize=15, color=INK, family=SANS,
        fontweight="bold")

ax.set_yscale("log")
ax.set_ylim(60000, 0.55)
ax.set_xlim(0.22, 0.76)
ax.yaxis.set_major_locator(FixedLocator([1, 10, 100, 1000, 10000]))
ax.yaxis.set_minor_locator(NullLocator())
ax.set_yticklabels(["1B", "10B", "100B", "1T", "10T"])
ax.xaxis.set_major_locator(FixedLocator([0.3, 0.4, 0.5, 0.6, 0.7]))
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
for t in ax.get_xticklabels() + ax.get_yticklabels():
    t.set_family(MONO)
ax.set_xlabel("accuracy", color=INK2, family=MONO, fontsize=9.5, labelpad=8)
ax.set_ylabel("training data  (fewer ↑)", color=INK2, family=MONO, fontsize=9.5, labelpad=8)
ax.grid(True, color=GRID, lw=0.8)
ax.set_axisbelow(True)
for s_ in ax.spines.values():
    s_.set_visible(False)
ax.tick_params(colors=MUTED, length=0, labelsize=9)

fig.text(0.065, 0.032, "SciQ + ARC · zero-shot · ExeaLM reads its library",
         fontsize=7.5, color=MUTED, family=MONO, va="center")
fig.text(0.935, 0.032, "exealabs.org", fontsize=8.5, color=INK2, family=MONO, va="center", ha="right")

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tokens_frontier.png")
fig.savefig(out, facecolor=PAGE)
print("wrote", out)
