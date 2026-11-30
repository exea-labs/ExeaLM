"""Training tokens to reach the same accuracy: a one-look chart for social posts.

Numbers from results/expanse/README.md, section 29: pooled zero-shot accuracy on the 4,548 SciQ, ARC-Easy and
ARC-Challenge questions (lm-eval 0.4.13). ExeaLM 0.5B with library post-training reads its library (open book), 0.495
after 2.3B tokens; OLMo-2-1B's public checkpoint at 21B tokens, 0.493 (p = 0.83 against ours).

    python docs/figures/tokens_to_score.py        # writes docs/figures/tokens_to_score.png
"""
import os

import matplotlib.pyplot as plt

SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
OURS, OTHER = "#eb6834", "#b9b8b2"

rows = [  # label, detail, tokens (billions), accuracy, ours
    ("ExeaLM 0.5B", "with its library", 2.3, 0.495, True),
    ("OLMo-2-1B", "Allen Institute for AI", 21, 0.493, False),
]

plt.rcParams.update({"font.family": "DejaVu Sans"})
fig, ax = plt.subplots(figsize=(6, 6), dpi=200)
fig.patch.set_facecolor(SURFACE)
ax.set_facecolor(SURFACE)

ys = [1, 0]
for y, (name, detail, tok, acc, ours) in zip(ys, rows):
    ax.barh(y, tok, height=0.42, color=OURS if ours else OTHER, zorder=2)
    ax.text(-1.2, y + 0.04, name, ha="right", va="bottom", fontsize=13, fontweight="bold", color=INK)
    ax.text(-1.2, y - 0.04, detail, ha="right", va="top", fontsize=10, color=INK2)
    ax.text(tok + 0.9, y, f"{tok:g}B tokens  ·  {acc:.1%}", va="center", fontsize=12,
            color=INK if ours else INK2, fontweight="bold" if ours else "normal")

ax.set_xlim(0, 52)
ax.set_ylim(-0.55, 1.55)
ax.axis("off")

fig.text(0.06, 0.93, "Same score, 9× fewer tokens", fontsize=21, fontweight="bold", color=INK, va="top")
fig.text(0.06, 0.865, "Training tokens each model needed to reach\nabout 49% accuracy on SciQ and ARC", fontsize=12,
         color=INK2, va="top", linespacing=1.4)
fig.text(0.06, 0.05, "Zero-shot, 4,548 questions, lm-eval 0.4.13, one seed. Ours reads its library;\n"
         "OLMo-2-1B answers from memory. OLMo-2-1B has 1.5B parameters, 3× ours.",
         fontsize=8, color=MUTED, va="bottom", linespacing=1.5)
fig.subplots_adjust(left=0.36, right=0.97, top=0.74, bottom=0.26)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tokens_to_score.png")
fig.savefig(out, facecolor=SURFACE)
print("wrote", out)
