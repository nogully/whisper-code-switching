"""Report figure: how often auto-detect picks an utterance's majority language,
by clip length, for English-majority and Spanish-majority utterances.

Source: results/baseline_detection_by_majority.csv (aggregate counts only).
Error bars: 95% Wilson intervals (each utterance is one yes/no outcome).
The 10-30 s bin (8 and 6 utterances) is left out: too few to show a rate.
Run:  python results/figures/make_detection_chart.py
Writes baseline_detection_by_length.png and .pdf next to this script.
"""
import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

HERE = Path(__file__).parent
SRC = HERE.parent / "baseline_detection_by_majority.csv"
BINS = ["0-1 s", "1-2 s", "2-5 s", "5-10 s", "all lengths"]
LANGS = [("eng", "English-majority utterances", dict(color="#555555", hatch=None)),
         ("spa", "Spanish-majority utterances", dict(color="white", hatch="//"))]


def wilson(k: float, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


rows = {(r["length"], r["majority_lang"]): r for r in csv.DictReader(open(SRC))}

fig, ax = plt.subplots(figsize=(9, 4.6))
x = np.arange(len(BINS)) + np.array([0, 0, 0, 0, 0.5])   # gap before "all lengths"
width = 0.38
for i, (lang, label, style) in enumerate(LANGS):
    pos = x + (i - 0.5) * width
    for p, b in zip(pos, BINS):
        r = rows[(b, lang)]
        n, rate = int(r["n_utterances"]), float(r["picked_majority"])
        lo, hi = wilson(rate * n, n)
        ax.bar(p, rate, width, color=style["color"], hatch=style["hatch"],
               edgecolor="black", linewidth=0.8)
        ax.errorbar(p, rate, yerr=[[rate - lo], [hi - rate]], fmt="none",
                    ecolor="black", elinewidth=1.2, capsize=3)
        ax.text(p, hi + 0.02, f"{rate:.0%}", ha="center", va="bottom", fontsize=9.5)

ticks = [f"{b.replace('-', '–')}\nn = {int(rows[(b, 'eng')]['n_utterances']):,}"
         f" / {int(rows[(b, 'spa')]['n_utterances']):,}" for b in BINS]
ax.set_xticks(x, ticks)
ax.tick_params(axis="x", length=0, labelsize=10)
ax.set_ylim(0, 1.08)
ax.set_yticks(np.linspace(0, 1, 6), [f"{v:.0%}" for v in np.linspace(0, 1, 6)])
ax.set_ylabel("auto-detect picked the majority language")
ax.set_xlabel("clip length (n = English- / Spanish-majority utterances)", labelpad=8)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(handles=[Patch(facecolor=s["color"], hatch=s["hatch"], edgecolor="black", label=l)
                   for _, l, s in LANGS],
          loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=2, frameon=False, fontsize=10)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(HERE / f"baseline_detection_by_length.{ext}", dpi=200, facecolor="white")
print("wrote baseline_detection_by_length.png / .pdf")
