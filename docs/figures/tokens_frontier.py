"""Training data against accuracy, plain, white on black: the frontier of released open models, and the 0.5B ExeaLM with its library
above it (the same accuracy as OLMo-2-1B on 9x fewer tokens).

Numbers from results/expanse/README.md, section 29: pooled zero-shot accuracy on the 4,548 SciQ, ARC-Easy and
ARC-Challenge questions (lm-eval 0.4.13). The frontier is the best released model at or below each token count
(Pythia-410M and OLMo-2-1B public checkpoints at matched tokens; SmolLM2-360M, Qwen2.5-0.5B and OLMo-2-1B as released),
drawn as a monotone curve through those points in log tokens; Pythia's 16.8B checkpoint is left out of the anchors
so the curve runs at or above every released score (it can only flatter the released models). ExeaLM: the 0.5B after
library post-training (2.3B tokens), reading its library (open book), 0.495; every released point is closed book.

Accuracy across, training data up: the curve is what the best released models needed to reach each accuracy, and
a point below it needed less data for that accuracy than any of them.

    python docs/figures/tokens_frontier.py        # writes docs/figures/tokens_frontier.png (1200 x 1200)
"""
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, NullLocator
from scipy.interpolate import PchipInterpolator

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

BLUE, GRAY = "#3d9bff", "#bbbbbb"
plt.style.use("dark_background")
fig, ax = plt.subplots(figsize=(6, 6), dpi=200)
fig.patch.set_facecolor("black")
ax.set_facecolor("black")
ax.plot(acc, tok, color=GRAY, lw=2, label="best open models")
for t, a, name in ((4000, 0.703, "OLMo-2-1B"), (18000, 0.588, "Qwen2.5-0.5B")):
    ax.plot(a, t, "o", color=GRAY, ms=5)
    ax.text(a - 0.012, t, name, ha="right", va="center", fontsize=10, color="#dddddd")
ax.annotate("", xy=(ours[1], ours[0] * 1.35), xytext=(ours[1], need / 1.1),
            arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.4, mutation_scale=14))
ax.text(ours[1] + 0.012, (ours[0] * need) ** 0.5, "9× less data", ha="left", va="center", fontsize=11, color=BLUE)
ax.plot(ours[1], ours[0], "o", color=BLUE, ms=11, label="ExeaLM")
ax.text(ours[1], ours[0] / 1.45, "ExeaLM", ha="center", va="top", fontsize=12, fontweight="bold", color=BLUE)

ax.set_yscale("log")
ax.set_ylim(0.4, 60000)
ax.set_xlim(0.22, 0.76)
ax.yaxis.set_major_locator(FixedLocator([1, 10, 100, 1000, 10000]))
ax.yaxis.set_minor_locator(NullLocator())
ax.set_yticklabels(["1B", "10B", "100B", "1T", "10T"])
ax.xaxis.set_major_locator(FixedLocator([0.3, 0.4, 0.5, 0.6, 0.7]))
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
ax.set_xlabel("Accuracy (SciQ + ARC)")
ax.set_ylabel("Training data used (tokens)")
ax.set_title("Same accuracy, 9× less training data", fontsize=13, loc="left")
ax.grid(True, color="#2a2a2a", lw=0.8)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(loc="upper left", frameon=False, fontsize=10)
fig.text(0.98, 0.015, "Exea Labs", ha="right", va="bottom", fontsize=9, color=GRAY)
fig.tight_layout()
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tokens_frontier.png")
fig.savefig(out, facecolor="black")
print("wrote", out)
