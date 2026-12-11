"""Report figures for Phase 2 (teacher-forced surprisal), greyscale to match
the other report figures. Source: results/surprisal_summary.csv (aggregates).

surprisal_position   mean surprisal (real audio) of other / before / after
                     words, per language, 95% bootstrap CIs, with the
                     after-vs-before probability ratio e^(after - before).
surprisal_audio      before / after words scored twice: with audio from
                     another clip (= real + delta) and with the real audio;
                     the drop (= mean delta) written above each pair.

Run:  python results/figures/make_surprisal_charts.py
"""
import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

HERE = Path(__file__).parent
SRC = HERE.parent / "surprisal_summary.csv"
LANGS = [("eng", "English words"), ("spa", "Spanish words")]

R = {(r["lang"], r["metric"], r["group"]): r for r in csv.DictReader(open(SRC))}
val = lambda l, m, g: float(R[(l, m, g)]["value"])
ci = lambda l, m, g: (float(R[(l, m, g)]["ci_low"]), float(R[(l, m, g)]["ci_high"]))
n_words = lambda l, g: int(float(R[(l, "surprisal_real", g)]["n_words"]))

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(HERE / f"{name}.{ext}", dpi=200, facecolor="white")
    plt.close(fig)
    print("wrote", name)


# --- 1. Surprisal by position ------------------------------------------------
GROUPS = [("other in mixed", "other words", dict(color="white", hatch=None)),
          ("before", "last word before a switch", dict(color="#bbbbbb", hatch=None)),
          ("after", "first word after a switch", dict(color="#555555", hatch=None))]
fig, ax = plt.subplots(figsize=(7, 4.4))
x = np.arange(len(LANGS))
width = 0.26
for i, (g, _, style) in enumerate(GROUPS):
    for xi, (lang, _) in zip(x, LANGS):
        p = xi + (i - 1) * width
        v, (lo, hi) = val(lang, "surprisal_real", g), ci(lang, "surprisal_real", g)
        ax.bar(p, v, width, color=style["color"], edgecolor="black", linewidth=0.8)
        ax.errorbar(p, v, yerr=[[v - lo], [hi - v]], fmt="none", ecolor="black",
                    elinewidth=1.1, capsize=3)
        ax.text(p, hi + 0.12, f"{v:.2f}", ha="center", va="bottom", fontsize=9)
for xi, (lang, _) in zip(x, LANGS):
    gap = val(lang, "surprisal_real", "after - before")
    lo, hi = ci(lang, "surprisal_real", "after - before")
    top = ci(lang, "surprisal_real", "after")[1] + 0.75
    x0, x1 = xi, xi + width
    ax.plot([x0, x0, x1, x1], [top - 0.15, top, top, top - 0.15], color="black", lw=1)
    ax.text((x0 + x1) / 2, top + 0.1,
            # one decimal, dropped when it's .0: 11.997 -> "12", 14.501 -> "14.5"
            f"≈{f'{math.exp(gap):.1f}'.removesuffix('.0')}× less likely\n"
            f"[{math.exp(lo):.0f}×, {math.exp(hi):.0f}×]",
            ha="center", va="bottom", fontsize=9.5)
ax.set_xticks(x, [f"{name}\nn = {n_words(l, 'other in mixed'):,} / {n_words(l, 'before')}"
                  f" / {n_words(l, 'after')}" for l, name in LANGS])
ax.tick_params(axis="x", length=0, labelsize=10)
ax.set_ylim(0, 7.2)
ax.set_ylabel("mean surprisal, real audio (nats)")
ax.legend(handles=[Patch(facecolor=s["color"], edgecolor="black", label=lab)
                   for _, lab, s in GROUPS],
          loc="upper left", frameon=False, fontsize=9)
fig.tight_layout()
save(fig, "surprisal_position")


# --- 2. How much the real audio helps ------------------------------------------
PAIRS = [(l, g) for l, _ in LANGS for g in ("before", "after")]
label = {("eng", "before"): "English\nbefore", ("eng", "after"): "English\nafter",
         ("spa", "before"): "Spanish\nbefore", ("spa", "after"): "Spanish\nafter"}
fig, ax = plt.subplots(figsize=(7, 4.2))
x = np.arange(len(PAIRS)) + np.array([0, 0, 0.4, 0.4])   # gap between languages
width = 0.36
for xi, (lang, g) in zip(x, PAIRS):
    real, delta = val(lang, "surprisal_real", g), val(lang, "delta", g)
    wrong = real + delta
    ax.bar(xi - width / 2, wrong, width, color="white", hatch="//",
           edgecolor="black", linewidth=0.8)
    ax.bar(xi + width / 2, real, width, color="#555555", edgecolor="black", linewidth=0.8)
    ax.text(xi - width / 2, wrong + 0.15, f"{wrong:.1f}", ha="center", va="bottom", fontsize=9)
    ax.text(xi + width / 2, real + 0.15, f"{real:.1f}", ha="center", va="bottom", fontsize=9)
    ax.text(xi, 11.6, f"real audio:\n−{delta:.1f}", ha="center", va="bottom", fontsize=9.5)
ax.set_xticks(x, [label[p] for p in PAIRS])
ax.tick_params(axis="x", length=0, labelsize=10)
ax.set_ylim(0, 13.2)
ax.set_ylabel("mean surprisal (nats)")
ax.legend(handles=[Patch(facecolor="white", hatch="//", edgecolor="black",
                         label="audio from another clip"),
                   Patch(facecolor="#555555", edgecolor="black", label="real audio")],
          loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False, fontsize=9)
fig.tight_layout()
save(fig, "surprisal_audio")
