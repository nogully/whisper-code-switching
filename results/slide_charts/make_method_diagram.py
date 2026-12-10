"""Method diagram for the Dec 2 presentation (same look as the charts).
Run:  python results/slide_charts/make_method_diagram.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).parent
DARK, LIGHT, INK, SOFT = "#005088", "#11caa0", "#191919", "#666666"
DARK_TINT, LIGHT_TINT, GREY_TINT = "#e3edf5", "#ddf7f0", "#f1f2f4"

plt.rcParams.update({"font.family": "Helvetica"})
fig, ax = plt.subplots(figsize=(12, 6.2))
fig.subplots_adjust(0, 0, 1, 1)
ax.set_xlim(0, 120)
ax.set_ylim(-2, 62)
ax.axis("off")


def box(x, y, w, h, fill, edge, title, body, title_color=INK):
    """A rounded box with a bold-ish title and a few lines of body text."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=2",
                                facecolor=fill, edgecolor=edge, linewidth=2.5))
    ax.text(x + w / 2, y + h - 3.2, title, ha="center", va="top",
            fontsize=21, color=title_color, fontweight="bold")
    ax.text(x + w / 2, y + h - 9, body, ha="center", va="top",
            fontsize=16, color=INK, linespacing=1.45)


def pill(x, y, w, text, fill):
    ax.add_patch(FancyBboxPatch((x, y), w, 4.6, boxstyle="round,pad=0,rounding_size=2.3",
                                facecolor=fill, edgecolor="none"))
    ax.text(x + w / 2, y + 2.3, text, ha="center", va="center", fontsize=15, color="white")


def arrow(x1, y1, x2, y2, label=None, lx=0, ly=0):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=22,
                                 linewidth=2.2, color=SOFT, shrinkA=0, shrinkB=0))
    if label:
        ax.text((x1 + x2) / 2 + lx, (y1 + y2) / 2 + ly, label, ha="center",
                fontsize=15, color=SOFT, style="italic")


# Title
ax.text(3, 59, "How we tested it", fontsize=30, color=INK, va="top")

# 1. Data
box(3, 14, 28, 32, GREY_TINT, SOFT, "Data",
    "Bangor Miami corpus\n5 conversations\n5,784 utterances\n\nevery word tagged\nby language")

# 2a. Phase 1: transcribe three ways
box(42, 30, 36, 21, DARK_TINT, DARK, "Whisper transcribes",
    "language setting, three ways:", title_color=DARK)
pill(44, 33, 9.5, "auto", DARK)
pill(54.5, 33, 11, "English", DARK)
pill(66.5, 33, 10, "Spanish", DARK)

# 2b. Phase 2: teacher forcing
box(42, 1, 36, 27, LIGHT_TINT, LIGHT, "Teacher forcing",
    "617 mixed utterances only\nfeed in the correct transcript:\nhow surprised is Whisper\nby each word?\nreal vs mismatched audio",
    title_color="#0b7d63")

# 3. Compare
box(89, 14, 28, 32, "white", INK, "Compare",
    "words next to a switch\nvs other words\n\nsame utterances,\nwithin each language")

# Arrows
arrow(31, 34, 41.6, 40.5)
arrow(31, 26, 41.6, 15.5)
arrow(78.4, 40.5, 88.6, 34)
arrow(78.4, 15.5, 88.6, 26)

ax.text(83.5, 41.5, "errors", ha="center", fontsize=16, color=SOFT, style="italic")
ax.text(83.5, 12.5, "surprisal", ha="center", fontsize=16, color=SOFT, style="italic")
ax.text(103, 21, "checked: overlap, word class,\ntagging errors", ha="center", va="top",
        fontsize=13, color=SOFT, linespacing=1.4)

for ext in ("png", "pdf"):
    fig.savefig(OUT / f"0_method.{ext}", dpi=200, facecolor="white")
print("wrote 0_method")
