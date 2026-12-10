"""Charts for the Dec 2 presentation.

Numbers are aggregates copied from the CSVs in results/ (source CSV
listed per chart). No corpus text.
Run:  python results/slide_charts/make_slide_charts.py
Writes a .png (for slides) and a .pdf next to this script for each chart.

Colour scheme: English = shades of dark blue, Spanish = shades of teal,
"other words" = grey everywhere.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

OUT = Path(__file__).parent

ENG, ENG_LIGHT = "#005088", "#8db4d3"
SPA, SPA_LIGHT = "#11caa0", "#a3eadb"
GREY = "#b9bec6"
INK, SOFT = "#191919", "#666666"
OTHER_LABEL = "other words in the same utterances"

plt.rcParams.update({
    "font.family": "Helvetica",
    "font.size": 22,
    "axes.edgecolor": SOFT,
    "axes.labelcolor": SOFT,
    "ytick.color": SOFT,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.color": "#e8e8e8",
    "axes.axisbelow": True,
})


def chart(name, title, subtitle, groups, series, colors, fmt, ylabel, ymax,
          bar_labels=None, legend=None, notes=None, note_y=None, xlabel=None):
    """Grouped bars.

    series[i][g]  value of bar i in group g
    colors[i][g]  its colour (so each group can have its own language colour)
    bar_labels    optional short label under each bar, e.g. "other" / "at switch"
    legend        list of (colour, text) pairs
    notes         optional big text above each group (the key number)
    """
    fig, ax = plt.subplots(figsize=(12, 7.5))
    fig.subplots_adjust(left=0.10, right=0.97, top=0.72,
                        bottom=0.19 if (bar_labels or xlabel) else 0.12)
    x = np.arange(len(groups))
    n = len(series)
    width = 0.8 / n
    for i, vals in enumerate(series):
        pos = x + (i - (n - 1) / 2) * width
        ax.bar(pos, vals, width, color=colors[i], edgecolor="white", linewidth=2)
        for p, v in zip(pos, vals):
            ax.text(p, v + ymax * 0.012, fmt(v), ha="center", va="bottom",
                    fontsize=22, color=INK)
            if bar_labels:
                ax.text(p, -ymax * 0.035, bar_labels[i], ha="center", va="top",
                        fontsize=17, color=SOFT)
    if notes:
        for xi, note in zip(x, notes):
            ax.text(xi, note_y, note, ha="center", fontsize=26, color=INK)
    ax.set_ylim(0, ymax)
    ax.set_ylabel(ylabel)
    ax.set_xticks(x, groups)
    ax.tick_params(axis="x", length=0, labelsize=24, colors=INK,
                   pad=34 if bar_labels else 6)
    if xlabel:
        ax.set_xlabel(xlabel, labelpad=8)
    fig.text(0.04, 0.96, title, fontsize=32, color=INK, va="top")
    fig.text(0.04, 0.895, subtitle, fontsize=18, color=SOFT, va="top")
    if legend:
        handles = [Patch(color=c, label=t) for c, t in legend]
        fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.03, 0.85),
                   ncol=len(handles), fontsize=20, frameon=False)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200, facecolor="white")
    plt.close(fig)
    print("wrote", name)


two_dp = lambda v: f"{v + 1e-9:.2f}"   # round half up (0.565 -> 0.57)
LANGS = ["English words", "Spanish words"]

# 1. Error rate, auto-detect. Source: baseline_summary.csv (Phase 1 items 2, 4).
#    Gaps are computed from unrounded rates (0.565 - 0.362 = 0.20).
chart("1_switch_gap",
      "Words next to a switch get more errors",
      "Auto-detect. 95% CI: 15–25 and 12–20 points. Gaps use unrounded rates.",
      LANGS,
      [[0.362, 0.53], [0.565, 0.69]],
      [[GREY, GREY], [ENG, SPA]], two_dp,
      ylabel="error rate", ymax=0.85,
      bar_labels=["other", "at switch"],
      legend=[(GREY, OTHER_LABEL)],
      notes=["+20 points", "+16 points"], note_y=0.78)

# 2. Wrong-language words, auto-detect. Source: baseline_error_types.csv (item 11).
chart("2_wrong_language",
      "Twice as many wrong-language words at a switch",
      "Auto-detect. Language of Whisper’s word guessed with wordfreq (a heuristic).",
      LANGS,
      [[7.4, 14.6], [14.3, 25.7]],
      [[GREY, GREY], [ENG, SPA]], lambda v: f"{v:.1f}%",
      ylabel="% written in the wrong language", ymax=32,
      bar_labels=["other", "at switch"],
      legend=[(GREY, OTHER_LABEL)],
      notes=["about 2×", "about 1.8×"], note_y=29.3)

# 3. Language detection by clip length. Source: baseline_detection_by_majority.csv (item 8).
chart("3_language_detection",
      "Auto-detect gets Spanish wrong on short clips",
      "Share of utterances where auto-detect picked the majority language. n = English / Spanish.",
      ["0–1 s\nn = 701 / 609", "1–2 s\nn = 1,208 / 1,102",
       "2–5 s\nn = 943 / 947", "5–10 s\nn = 128 / 132"],
      [[86, 90, 93, 92], [23, 56, 78, 84]],
      [[ENG] * 4, [SPA] * 4], lambda v: f"{v}%",
      ylabel="% language guessed right", ymax=110, xlabel="clip length",
      legend=[(ENG, "English-majority utterances"), (SPA, "Spanish-majority utterances")])

# 4. Surprisal by position. Source: surprisal_summary.csv (Phase 2 item 1).
chart("4_surprisal",
      "The word after a switch surprises Whisper",
      "Teacher forcing, 617 mixed utterances. Still 5–7× when the language token matches.",
      LANGS,
      [[0.98, 1.54], [1.61, 2.00], [4.09, 4.68]],
      [[GREY, GREY], [ENG_LIGHT, SPA_LIGHT], [ENG, SPA]], two_dp,
      ylabel="how surprised Whisper was (nats)", ymax=6.2,
      bar_labels=["other", "before", "after"],
      legend=[(GREY, OTHER_LABEL)],
      notes=["after vs before: ≈12×", "after vs before: ≈14×"], note_y=5.6)

# 5. Did the audio matter? Real vs mismatched audio, before vs after a switch.
#    Source: surprisal_summary.csv (Phase 2 item 3). Mismatched = real + delta.
#    Drops are computed from rounded means, so they differ from the
#    reported delta gaps (+0.97, +1.23) by a few hundredths.
real = {"eng before": 1.61, "eng after": 4.09, "spa before": 2.00, "spa after": 4.68}
shuf = {"eng before": 7.2, "eng after": 10.6, "spa before": 5.7, "spa after": 9.6}
keys = list(real)
chart("5_audio_contribution",
      "The audio helps more after a switch, not less",
      "We predicted the opposite. Light bars: audio from another clip. Dark bars: the real audio.\n"
      "Extra help after vs before: +0.97 nats [0.27, 1.68] English, +1.23 [0.64, 1.80] Spanish.",
      ["English\nbefore", "English\nafter", "Spanish\nbefore", "Spanish\nafter"],
      [[shuf[k] for k in keys], [real[k] for k in keys]],
      [[ENG_LIGHT, ENG_LIGHT, SPA_LIGHT, SPA_LIGHT], [ENG, ENG, SPA, SPA]],
      lambda v: f"{v:.1f}",
      ylabel="how surprised Whisper was (nats)", ymax=13,
      bar_labels=["other clip", "real"],
      notes=[f"audio: −{shuf[k] - real[k]:.1f}" for k in keys], note_y=12)
