"""Phase 1: score Whisper's transcripts against the reference words.

Main idea: align each Whisper transcript to its reference (the minimum-edit
alignment from jiwer), then give EVERY REFERENCE WORD one outcome:
    correct   -- Whisper wrote this exact word
    sub       -- Whisper wrote a different word in its place (substitution)
    deletion  -- Whisper wrote nothing for it
Insertions (extra words Whisper added) don't belong to any reference word,
so they're counted per utterance instead.

Because every reference word keeps its language tag and switch-adjacent
flag from Phase 0, we can then ask: are switch-adjacent words wrong more
often than other words? Under which language condition?

The flow (see notebooks/01_baseline.ipynb):
    score_condition()       -- transcripts -> one row per word + one row per utterance
    summarize()             -- error rates per group, with bootstrap confidence intervals
    switch_side_summary()   -- before vs after the switch, and the forced-language interaction
    plot_switch_gap()       -- the bar chart
    export_switch_errors()  -- sample of switch-point errors for hand-coding (Drive only)
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from src.normalize import normalize

N_BOOT = 1000   # bootstrap resamples
SEED = 42


# ---------------------------------------------------------------------------
# Guessing the language of a word Whisper wrote (a HEURISTIC)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=None)   # remember answers: the same words come up again and again
def guess_lang(word: str) -> str:
    """Guess whether a word is English or Spanish from how common it is in each.

    wordfreq's zipf_frequency is log-scaled word frequency: about 7 for
    "the", 3 for a word seen once per million words, 0 for unknown words.
    Returns:
      "eng" / "spa"  -- clearly more common in one language (gap >= 1.0,
                        i.e. at least 10x more frequent)
      "both"         -- common in both, e.g. "no", "a", "me"
      "unknown"      -- rare in both (names, typos, made-up words)
    This is a heuristic, not a language ID, and gets reported as such.
    Note wordfreq's Spanish data contains some English ("the" scores 5.4
    in Spanish), which is why we look at the GAP, not just presence.
    """
    from wordfreq import zipf_frequency

    en, es = zipf_frequency(word, "en"), zipf_frequency(word, "es")
    if max(en, es) < 1.5:
        return "unknown"
    if abs(en - es) < 1.0:
        return "both"
    return "eng" if en > es else "spa"


# ---------------------------------------------------------------------------
# Aligning one utterance
# ---------------------------------------------------------------------------

def align_utterance(ref_words: list[str], hyp_norm: str) -> tuple[list[str], list[str], int]:
    """Align one transcript to its reference words.

    Returns (outcomes, hyp_for_ref, n_insertions):
      outcomes      one of "correct" / "sub" / "deletion" per reference word
      hyp_for_ref   the Whisper word aligned to each reference word ("" if deleted)
      n_insertions  extra Whisper words with no reference word

    jiwer.process_words finds the alignment with the fewest edits and
    describes it as chunks: "equal", "substitute", "delete", "insert", each
    covering a span of reference positions and/or hypothesis positions.
    """
    import jiwer

    hyp_words = hyp_norm.split()
    if not hyp_words:   # Whisper wrote nothing: every reference word is deleted
        return ["deletion"] * len(ref_words), [""] * len(ref_words), 0

    out = jiwer.process_words(" ".join(ref_words), " ".join(hyp_words))
    outcomes, hyp_for_ref, n_ins = [""] * len(ref_words), [""] * len(ref_words), 0
    for chunk in out.alignments[0]:
        if chunk.type == "insert":
            n_ins += chunk.hyp_end_idx - chunk.hyp_start_idx
            continue
        label = {"equal": "correct", "substitute": "sub", "delete": "deletion"}[chunk.type]
        for k, i in enumerate(range(chunk.ref_start_idx, chunk.ref_end_idx)):
            outcomes[i] = label
            if chunk.type != "delete":   # equal/substitute spans pair up word for word
                hyp_for_ref[i] = hyp_words[chunk.hyp_start_idx + k]
    return outcomes, hyp_for_ref, n_ins


def _sub_type(ref_lang: str, hyp_word: str) -> str:
    """Split a substitution by the (guessed) language of Whisper's word:
    within_sub (same language), confusion (the other language), or
    sub_unknown (can't tell, or the reference word is indeterminate)."""
    if ref_lang not in ("eng", "spa"):
        return "sub_unknown"
    g = guess_lang(hyp_word)
    if g not in ("eng", "spa"):
        return "sub_unknown"
    return "within_sub" if g == ref_lang else "confusion"


# ---------------------------------------------------------------------------
# Scoring a whole condition
# ---------------------------------------------------------------------------

def score_condition(utt_df: pd.DataFrame, hyps: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score one condition. Returns (words, utts).

    words: one row per reference word --
        filename, utterance_id, condition, word_idx, ref_word, lang,
        switch_adjacent, switch_side, outcome, hyp_word, sub_type, word_before,
        word_after, overlap, is_mixed
    utts: one row per utterance --
        filename, utterance_id, condition, n_ref, n_hyp, n_sub, n_del, n_ins,
        is_mixed, overlap, hallucination, hit_token_cap, hyp_one_language,
        hyp_has_digits, detected_lang

    `overlap` is copied from Phase 0 (the utterance shares >= 500 ms with
    another one), so every result can also be computed without overlapping
    speech: another speaker's voice in the clip shows up as insertions and
    substitutions that have nothing to do with code-switching.

    Only included utterances that have a transcript are scored.
    """
    from src.transcribe import MAX_NEW_TOKENS

    inc = utt_df[utt_df["excluded"] == ""]
    if "overlap" not in inc.columns:          # e.g. tiny test tables
        inc = inc.assign(overlap=False)
    if "switch_side" not in inc.columns:
        raise ValueError("The utterance table has no switch_side column: it was built "
                         "before Nov 27. Re-run notebook 00 (cells 15-19) to rebuild it; "
                         "clips are cached, so it's fast.")
    merged = inc.merge(hyps, on=["filename", "utterance_id"], how="inner")

    word_rows, utt_rows = [], []
    for r in merged.itertuples(index=False):
        hyp_norm = normalize(r.hyp_raw)
        outcomes, hyp_for_ref, n_ins = align_utterance(r.ref_words, hyp_norm)
        n_ref, n_hyp = len(r.ref_words), len(hyp_norm.split())

        for i, (w, lang, adj, side, oc, hw) in enumerate(
                zip(r.ref_words, r.ref_langs, r.switch_adjacent, r.switch_side,
                    outcomes, hyp_for_ref)):
            word_rows.append({
                "filename": r.filename, "utterance_id": r.utterance_id,
                "condition": r.condition, "word_idx": i, "ref_word": w,
                "lang": lang, "switch_adjacent": bool(adj),
                "switch_side": side,   # "before" / "after" / "both" / ""
                "outcome": oc,
                "overlap": bool(r.overlap),
                # Is this word's utterance mixed (has both eng and spa words)?
                # Needed for the "other words in mixed utterances" comparison.
                "is_mixed": bool(r.is_mixed),
                "hyp_word": hw,
                "sub_type": _sub_type(lang, hw) if oc == "sub" else "",
                # one word of context on each side (for hand-coding later)
                "word_before": r.ref_words[i - 1] if i > 0 else "",
                "word_after": r.ref_words[i + 1] if i + 1 < n_ref else "",
            })

        # "Did Whisper write only one language for a mixed utterance?" --
        # a sign it translated instead of transcribing. Needs at least 3
        # hypothesis words whose language we can guess confidently.
        hyp_langs = {guess_lang(w) for w in hyp_norm.split()} & {"eng", "spa"}
        n_confident = sum(guess_lang(w) in ("eng", "spa") for w in hyp_norm.split())
        utt_rows.append({
            "filename": r.filename, "utterance_id": r.utterance_id,
            "condition": r.condition, "n_ref": n_ref, "n_hyp": n_hyp,
            "n_sub": outcomes.count("sub"), "n_del": outcomes.count("deletion"),
            "n_ins": n_ins, "is_mixed": bool(r.is_mixed), "overlap": bool(r.overlap),
            # Hallucination flag: transcript > 2x the reference length
            "hallucination": n_hyp > 2 * n_ref,
            "hit_token_cap": r.n_text_tokens >= MAX_NEW_TOKENS - 5,
            "hyp_one_language": bool(r.is_mixed) and n_confident >= 3 and len(hyp_langs) == 1,
            # Whisper writes numbers as digits ("3304"), the transcripts spell
            # them out ("tres tres cero cuatro"), so these always count as
            # errors. Flagged so their effect can be checked.
            "hyp_has_digits": any(ch.isdigit() for ch in r.hyp_raw),
            "detected_lang": r.detected_lang,
        })
    return pd.DataFrame(word_rows), pd.DataFrame(utt_rows)


# ---------------------------------------------------------------------------
# Error rates with bootstrap confidence intervals
# ---------------------------------------------------------------------------

# Word groups to report. Each maps a name to a True/False mask over the
# word table. "other" = NOT switch-adjacent, eng/spa words only (so the
# comparison is like for like: indeterminate words are never switch-adjacent).
#
# "other in mixed" = the same, but only words from MIXED utterances. Why:
# switch-adjacent words can only come from mixed utterances, while plain
# "other" words come mostly from one-language utterances, which may differ
# in length, topic and speaking style. If the gap also holds against
# "other in mixed", it isn't just "mixed utterances are harder overall".
def _groups(w: pd.DataFrame) -> dict[str, np.ndarray]:
    core = w["lang"].isin(["eng", "spa"]).to_numpy()
    adj = w["switch_adjacent"].to_numpy(bool)
    mixed = w["is_mixed"].to_numpy(bool)
    eng, spa = (w["lang"] == "eng").to_numpy(), (w["lang"] == "spa").to_numpy()
    return {
        "all words": np.ones(len(w), bool),
        "eng": eng,
        "spa": spa,
        "indeterminate": (w["lang"] == "eng&spa").to_numpy(),
        "switch-adjacent": adj,
        "other (eng/spa)": core & ~adj,
        "other in mixed (eng/spa)": core & ~adj & mixed,
        "switch-adjacent eng": adj & eng,
        "other eng": eng & ~adj,
        "other in mixed eng": eng & ~adj & mixed,
        "switch-adjacent spa": adj & spa,
        "other spa": spa & ~adj,
        "other in mixed spa": spa & ~adj & mixed,
    }


# The key comparisons: switch-adjacent minus other, overall and per language,
# against all other words and against other words in mixed utterances only.
GAPS = {
    "GAP switch-adjacent - other": ("switch-adjacent", "other (eng/spa)"),
    "GAP eng: switch-adjacent - other": ("switch-adjacent eng", "other eng"),
    "GAP spa: switch-adjacent - other": ("switch-adjacent spa", "other spa"),
    "GAP switch-adjacent - other in mixed": ("switch-adjacent", "other in mixed (eng/spa)"),
    "GAP eng: switch-adjacent - other in mixed": ("switch-adjacent eng", "other in mixed eng"),
    "GAP spa: switch-adjacent - other in mixed": ("switch-adjacent spa", "other in mixed spa"),
}


def _ci(samples: np.ndarray) -> tuple[float, float]:
    """95% confidence interval = the 2.5th and 97.5th percentiles of the resamples.

    Resamples where a group happens to have 0 words give NaN (0/0) and are
    ignored; a group with no words at all gets NaN for its interval.
    """
    samples = samples[~np.isnan(samples)]
    if len(samples) == 0:
        return float("nan"), float("nan")
    return float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))


def summarize(words: pd.DataFrame, utts: pd.DataFrame,
              n_boot: int = N_BOOT, seed: int = SEED) -> pd.DataFrame:
    """Error rates per condition and word group, each with a 95% bootstrap CI.

    Word-group error rate = (sub + deletion) / words in the group.
    WER = (sub + deletion + insertion) / all reference words (the standard
    corpus-level WER, so insertions count there but not in word groups).

    Bootstrap: we resample whole UTTERANCES with replacement (not single
    words, since words in one utterance aren't independent), recompute every
    rate, repeat n_boot times, and take the middle 95% of the results. The
    SAME resamples are used for a group and its comparison group, so the
    GAP rows get a proper interval on the difference. A gap whose CI
    excludes 0 is a difference we can trust at roughly the 95% level.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for cond, w in words.groupby("condition", sort=False):
        u = utts[utts["condition"] == cond]
        # Number each utterance 0..n-1, so per-utterance sums are fast.
        key_w = w["filename"] + "#" + w["utterance_id"].astype(str)
        key_u = u["filename"] + "#" + u["utterance_id"].astype(str)
        codes_u, uniq = pd.factorize(key_u)
        code_of = dict(zip(uniq, range(len(uniq))))
        codes_w = key_w.map(code_of).to_numpy()
        n_utt = len(uniq)
        is_err = (w["outcome"] != "correct").to_numpy()

        # Each bootstrap resample = n_utt utterance indices drawn with replacement.
        idx = rng.integers(0, n_utt, size=(n_boot, n_utt))

        def rate_and_boot(err_per_utt, n_per_utt):
            rate = err_per_utt.sum() / n_per_utt.sum()
            boot = err_per_utt[idx].sum(axis=1) / n_per_utt[idx].sum(axis=1)
            return rate, boot

        # Overall WER, including insertions.
        edits = np.zeros(n_utt); n_ref = np.zeros(n_utt)
        edits[codes_u] = (u["n_sub"] + u["n_del"] + u["n_ins"]).to_numpy()
        n_ref[codes_u] = u["n_ref"].to_numpy()
        rate, boot = rate_and_boot(edits, n_ref)
        rows.append({"condition": cond, "group": "WER (incl. insertions)",
                     "n_words": int(n_ref.sum()), "n_errors": int(edits.sum()),
                     "rate": rate, "ci_low": _ci(boot)[0], "ci_high": _ci(boot)[1]})

        # Per word group (sub + deletion only).
        boots = {}
        for name, mask in _groups(w).items():
            err = np.bincount(codes_w, weights=(mask & is_err).astype(float), minlength=n_utt)
            n = np.bincount(codes_w, weights=mask.astype(float), minlength=n_utt)
            with np.errstate(invalid="ignore", divide="ignore"):
                rate, boot = rate_and_boot(err, n)
            boots[name] = (rate, boot)
            rows.append({"condition": cond, "group": name, "n_words": int(n.sum()),
                         "n_errors": int(err.sum()), "rate": rate,
                         "ci_low": _ci(boot)[0], "ci_high": _ci(boot)[1]})

        # Differences (gap = group A rate - group B rate), same resamples.
        for name, (a, b) in GAPS.items():
            diff = boots[a][1] - boots[b][1]
            rows.append({"condition": cond, "group": name, "n_words": np.nan,
                         "n_errors": np.nan, "rate": boots[a][0] - boots[b][0],
                         "ci_low": _ci(diff)[0], "ci_high": _ci(diff)[1]})
    return pd.DataFrame(rows)


KEY_ROWS = ["WER (incl. insertions)", "switch-adjacent", "other (eng/spa)",
            "other in mixed (eng/spa)", *GAPS]


def overlap_robustness(words: pd.DataFrame, utts: pd.DataFrame,
                       n_boot: int = N_BOOT, seed: int = SEED) -> pd.DataFrame:
    """The key rates computed twice: on ALL utterances, and on utterances
    WITHOUT overlapping speech (overlap == False). Returns one table with a
    `subset` column, so the two can be compared row by row.

    Why: an overlapping clip can contain the other speaker's voice, which
    shows up as errors unrelated to code-switching. If the switch-point gap
    holds in both subsets, overlap isn't what's driving it -- a stronger
    finding. If it shrinks a lot without overlap, say so.
    """
    full = summarize(words, utts, n_boot, seed).assign(subset="all utterances")
    clean = summarize(words[~words["overlap"]], utts[~utts["overlap"]],
                      n_boot, seed).assign(subset="no overlap")
    both = pd.concat([full, clean], ignore_index=True)
    return both[both["group"].isin(KEY_ROWS)]


# ---------------------------------------------------------------------------
# Which side of the switch? (switch_side) + the interaction test
# ---------------------------------------------------------------------------
#
# Reminder of what switch_side means (set in Phase 0, src/data.py):
#   "before"  the last eng/spa word BEFORE a switch     e.g. "tengo" in  tengo | the ticket
#   "after"   the first eng/spa word AFTER a switch     e.g. "the"   in  tengo | the ticket
#   "both"    a one-word stretch between two switches   e.g. "the"   in  spa | the | spa
#   ""        not next to a switch ("other" words)
#
# The hypothesis (recorded before seeing results): Whisper's decoder
# predicts each word from the words it already wrote. Right after a switch,
# that history is in the OLD language, so it pulls the wrong way -> "after"
# words should be worse than "before" words. If switch points are just
# acoustically harder (accent shift, words blurring together), errors
# should be about the same on both sides.

SIDES = ["before", "after", "both"]

# Which words to pool: each language separately (the real comparison, since
# English and Spanish words differ in difficulty), plus both pooled.
SIDE_LANGS = ["eng", "spa", "eng/spa"]

# Gaps to compute, as (name, group A, group B): rate of A minus rate of B.
# "both" is reported on its own and never folded into before/after.
SIDE_GAPS = [
    ("switch-adjacent - other", "switch-adjacent", "other"),
    ("before - other", "before", "other"),
    ("after - other", "after", "other"),
    ("after - before", "after", "before"),
    # the stricter comparison group (see _groups): other words, mixed utterances only
    ("switch-adjacent - other in mixed", "switch-adjacent", "other in mixed"),
    ("before - other in mixed", "before", "other in mixed"),
    ("after - other in mixed", "after", "other in mixed"),
]

# Ceiling check for the interaction test. Under a WRONG forced token Whisper
# often translates, so almost every word of that language is an error,
# switch-adjacent or not. If both rates are already near 100%, the gap
# CAN'T grow, and a "no change" would be a ceiling, not evidence against
# the hypothesis. Rows where either rate under the forced token is at or
# above this are flagged `ceiling = True`.
CEILING = 0.80


def _side_masks(w: pd.DataFrame) -> dict[tuple[str, str], np.ndarray]:
    """True/False masks over the word table, one per (language, position).

    position is "before" / "after" / "both" (from switch_side), "switch-adjacent"
    (any of the three), "other" (eng/spa words not next to a switch), or
    "other in mixed" (the same, only from mixed utterances).
    Indeterminate words (eng&spa) are never in these groups: they are never
    switch-adjacent, so they'd only dilute "other".
    """
    side = w["switch_side"].to_numpy()
    lang = w["lang"].to_numpy()
    mixed = w["is_mixed"].to_numpy(bool)
    lang_masks = {"eng": lang == "eng", "spa": lang == "spa",
                  "eng/spa": np.isin(lang, ["eng", "spa"])}
    masks = {}
    for L, in_lang in lang_masks.items():
        for s in SIDES:
            masks[(L, s)] = in_lang & (side == s)
        masks[(L, "switch-adjacent")] = in_lang & (side != "")
        masks[(L, "other")] = in_lang & (side == "")
        masks[(L, "other in mixed")] = in_lang & (side == "") & mixed
    return masks


def switch_side_summary(words: pd.DataFrame, utts: pd.DataFrame,
                        n_boot: int = N_BOOT, seed: int = SEED
                        ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Error rates split by switch_side, and the forced-language interaction.

    Returns two tables:

    sides -- per condition and language (eng, spa, eng/spa pooled):
        rate rows:  before, after, both, switch-adjacent, other
                    (each with n_words, n_errors, rate, 95% CI)
        gap rows:   switch-adjacent - other, before - other, after - other,
                    after - before  (rate of A minus rate of B, with a CI on
                    the difference)

    interaction -- the KEY TEST of the hypothesis: does forcing a language
        token change the gap? change = gap under the forced condition -
        gap under a baseline, where `baseline` is
          "right token": the forced run in the word's own language. The
              MAIN test, e.g. Spanish words: gap under <|en|> - gap under <|es|>.
          "auto": auto-detect (secondary; noisier, see the code comment).
        `token` says whether the forced token is the word's own language
        ("right") or the other one ("wrong"). The prediction: under the
        WRONG token, the gap grows (change > 0, CI above 0).
        rate_a_forced / rate_b_forced are the two rates behind the forced
        gap, and `ceiling` is True when either is >= 80% (CEILING): then
        the gap has no room to grow, so a small change says nothing
        either way. Check this BEFORE reading `change`.

    Error rate = (sub + deletion) / words, as in summarize().

    The bootstrap: resample whole utterances with replacement, 1,000 times
    (see summarize() for why utterances, not words). Here ONE set of
    resamples is shared by all three conditions. That's what makes the
    interaction CI valid: every condition transcribed the same utterances,
    so "gap under en minus gap under auto" is computed on the same
    resampled utterances each time (a "paired" bootstrap). Because the
    resamples differ from summarize()'s, the switch-adjacent - other CIs
    can differ slightly in the last digit from the GAP rows there; the
    rates themselves are identical.
    """
    rng = np.random.default_rng(seed)

    # --- Number every utterance 0..n-1, the SAME numbering for all conditions.
    # A "key" is just "filename#utterance_id", a unique name per utterance.
    def keys(df):
        return df["filename"] + "#" + df["utterance_id"].astype(str)

    uniq = pd.unique(keys(utts))
    code_of = dict(zip(uniq, range(len(uniq))))
    n_utt = len(uniq)

    # Each bootstrap resample = n_utt utterance numbers drawn with replacement.
    # Shape (n_boot, n_utt): one row per resample.
    idx = rng.integers(0, n_utt, size=(n_boot, n_utt))

    # --- For each condition and group: errors and words PER UTTERANCE.
    # np.bincount(codes, weights) adds up the weights per utterance number,
    # e.g. weights = 1 for each wrong "after" word -> wrong "after" words
    # per utterance. Then any resample's rate is just two sums.
    counts = {}   # (condition, lang, position) -> (errors per utt, words per utt)
    conditions = list(dict.fromkeys(words["condition"]))   # keeps the order auto, en, es
    for cond in conditions:
        w = words[words["condition"] == cond]
        codes = keys(w).map(code_of).to_numpy()
        is_err = (w["outcome"] != "correct").to_numpy()
        for (L, pos), mask in _side_masks(w).items():
            err = np.bincount(codes, weights=(mask & is_err).astype(float), minlength=n_utt)
            n = np.bincount(codes, weights=mask.astype(float), minlength=n_utt)
            counts[(cond, L, pos)] = (err, n)

    # rate on the real data, and the n_boot resampled rates (an array).
    # A group with 0 words gives 0/0 = NaN; errstate just silences the warning.
    def rate_and_boot(err, n):
        with np.errstate(invalid="ignore", divide="ignore"):
            return err.sum() / n.sum(), err[idx].sum(axis=1) / n[idx].sum(axis=1)

    rates = {k: rate_and_boot(*v) for k, v in counts.items()}

    # --- Table 1: rates and gaps per condition and language.
    side_rows = []
    for cond in conditions:
        for L in SIDE_LANGS:
            for pos in [*SIDES, "switch-adjacent", "other", "other in mixed"]:
                err, n = counts[(cond, L, pos)]
                rate, boot = rates[(cond, L, pos)]
                lo, hi = _ci(boot)
                side_rows.append({"condition": cond, "lang": L, "group": pos, "kind": "rate",
                                  "n_words": int(n.sum()), "n_errors": int(err.sum()),
                                  "rate": rate, "ci_low": lo, "ci_high": hi})
            for name, a, b in SIDE_GAPS:
                (ra, ba), (rb, bb) = rates[(cond, L, a)], rates[(cond, L, b)]
                lo, hi = _ci(ba - bb)   # same resamples for A and B -> CI on the difference
                side_rows.append({"condition": cond, "lang": L, "group": name, "kind": "gap",
                                  "n_words": np.nan, "n_errors": np.nan,
                                  "rate": ra - rb, "ci_low": lo, "ci_high": hi})

    # --- Table 2: the interaction. gap(forced) - gap(auto), same resamples.
    def gap(cond, L, a, b):
        (ra, ba), (rb, bb) = rates[(cond, L, a)], rates[(cond, L, b)]
        return ra - rb, ba - bb   # the gap, and its n_boot resampled values

    # Two baselines to compare a forced condition against:
    #   "right token"  the forced run in the word's OWN language (Spanish
    #                  words: <|es|>). The cleaner baseline and the main test:
    #                  both runs force a token, so the only thing that
    #                  differs is WHICH token. (Only for eng and spa.)
    #   "auto"         auto-detect. Noisier: auto picks neither en nor es for
    #                  about 12% of utterances (Portuguese, Korean, ...), and
    #                  those come out as near-total errors.
    own_token = {"eng": "en", "spa": "es"}   # word tag -> its language token
    inter_rows = []

    def add_row(cond, baseline_cond, baseline, L, token):
        for name, a, b in SIDE_GAPS:
            g_base, boot_base = gap(baseline_cond, L, a, b)
            g_forced, boot_forced = gap(cond, L, a, b)
            lo, hi = _ci(boot_forced - boot_base)   # same resamples -> CI on the change
            # The two raw rates under the forced token, for the ceiling check.
            rate_a, rate_b = rates[(cond, L, a)][0], rates[(cond, L, b)][0]
            inter_rows.append({
                "condition": cond, "baseline": baseline, "lang": L, "token": token,
                "gap": name, "gap_baseline": g_base, "gap_forced": g_forced,
                "change": g_forced - g_base, "ci_low": lo, "ci_high": hi,
                "rate_a_forced": rate_a, "rate_b_forced": rate_b,
                # nan_to_num: an empty group's rate is NaN; treat it as 0 here
                "ceiling": bool(max(np.nan_to_num(rate_a), np.nan_to_num(rate_b)) >= CEILING),
            })

    # Main test: wrong token vs right token, per language.
    for L, right in own_token.items():
        wrong = {"en": "es", "es": "en"}[right]
        if right in conditions and wrong in conditions:
            add_row(wrong, right, "right token", L, "wrong")

    # Secondary: each forced condition vs auto.
    if "auto" in conditions:
        for cond in [c for c in conditions if c != "auto"]:
            for L in SIDE_LANGS:
                # Is the forced token this word's own language? (pooled: neither)
                token = "" if L == "eng/spa" else ("right" if own_token[L] == cond else "wrong")
                add_row(cond, "auto", "auto", L, token)

    return pd.DataFrame(side_rows), pd.DataFrame(inter_rows)


def error_type_table(words: pd.DataFrame) -> pd.DataFrame:
    """Counts of each outcome (with substitutions split by sub_type), per
    condition, language and position:
        switch-adjacent
        other in mixed          non-switch words from mixed utterances (the
                                stricter comparison: same utterances)
        other, single-language  non-switch words from one-language utterances
    Add the two "other" rows together to get all other words."""
    w = words[words["lang"].isin(["eng", "spa"])].copy()
    w["kind"] = np.where(w["outcome"] == "sub", w["sub_type"], w["outcome"])
    w["position"] = np.where(w["switch_adjacent"], "switch-adjacent",
                             np.where(w["is_mixed"], "other in mixed", "other, single-language"))
    return (w.groupby(["condition", "lang", "position"])["kind"]
             .value_counts().unstack(fill_value=0))


def error_type_shares(table: pd.DataFrame) -> pd.DataFrame:
    """The error_type_table as SHARES of all words in each row (each count
    divided by the row total), so groups of different sizes can be compared.
    E.g. confusion = 0.14 means 14% of those words were replaced by an
    other-language word."""
    return table.div(table.sum(axis=1), axis=0)


def flag_table(utts: pd.DataFrame) -> pd.DataFrame:
    """Per condition: how many utterances overlap, were flagged as
    hallucinations, hit the token cap, came out in one language despite a
    mixed reference, or contain digits (numbers Whisper wrote as "3304")."""
    return utts.groupby("condition", sort=False).agg(
        n_utterances=("utterance_id", "count"),
        overlap=("overlap", "sum"),
        hallucination=("hallucination", "sum"),
        hit_token_cap=("hit_token_cap", "sum"),
        mixed_utterances=("is_mixed", "sum"),
        mixed_but_hyp_one_language=("hyp_one_language", "sum"),
        hyp_has_digits=("hyp_has_digits", "sum"),
    )


# Clip-length bins (seconds) for misdetection_table. Short clips give
# Whisper's language detection little to go on, so length has to be held
# fixed before comparing mixed and single-language utterances.
DURATION_BINS = [0, 1, 2, 5, 10, 30]


def misdetection_table(utts: pd.DataFrame, utt_df: pd.DataFrame) -> pd.DataFrame:
    """How often does AUTO pick a language that is neither English nor
    Spanish (Portuguese, Korean, ...)? Split by mixed vs single-language
    utterances, and by clip length.

    Why: mixed utterances tend to be longer (they need room for two
    languages), and longer clips are easier to identify. So "mixed vs
    single" alone could hide a length effect. Within each length bin, if
    MIXED utterances are misdetected more often, that's evidence that
    code-switching itself confuses the language detection, not just
    short clips.

    Returns one row per (length bin, mixed or single) plus an "all lengths"
    row per type: n_utterances, n_other_lang, rate.
    """
    auto = utts[utts["condition"] == "auto"].merge(
        utt_df[["filename", "utterance_id", "start_ms", "end_ms"]],
        on=["filename", "utterance_id"])
    seconds = (auto["end_ms"] - auto["start_ms"]).astype(float) / 1000
    auto = auto.assign(
        other_lang=~auto["detected_lang"].isin(["en", "es"]),
        utt_type=np.where(auto["is_mixed"], "mixed", "single-language"),
        # pd.cut puts each clip in a bin, e.g. 1.5 s -> "1-2 s"
        length=pd.cut(seconds, DURATION_BINS, include_lowest=True,
                      labels=[f"{a}-{b} s" for a, b in zip(DURATION_BINS, DURATION_BINS[1:])]),
    )

    # count = utterances, sum = how many are True (other language), mean = the rate.
    # observed=False keeps empty bins (count 0, rate NaN) so the table is complete.
    stats = dict(n_utterances="count", n_other_lang="sum", rate="mean")
    by_bin = auto.groupby(["length", "utt_type"], observed=False)["other_lang"].agg(**stats)
    overall = auto.groupby("utt_type")["other_lang"].agg(**stats)
    out = pd.concat([by_bin.reset_index(),
                     overall.reset_index().assign(length="all lengths")], ignore_index=True)
    out[["n_utterances", "n_other_lang"]] = out[["n_utterances", "n_other_lang"]].fillna(0).astype(int)
    return out[["length", "utt_type", "n_utterances", "n_other_lang", "rate"]]


def detection_by_majority(utts: pd.DataFrame, utt_df: pd.DataFrame) -> pd.DataFrame:
    """Which language does AUTO pick, by the utterance's majority language
    AND clip length? Shares of en / es / other, and how often auto picked
    the majority language.

    Why: overall, auto picks English for 90% of English-majority utterances
    but Spanish for only 58% of Spanish-majority ones. If Spanish-majority
    utterances are SHORTER, part of that is just length (short clips are
    hard to identify; see misdetection_table). Comparing within the same
    length bins removes that explanation. Ties (majority_tie) count as
    English-majority, as everywhere else; they are few.

    Returns one row per (length bin, majority language) plus an
    "all lengths" row per language.
    """
    auto = utts[utts["condition"] == "auto"].merge(
        utt_df[["filename", "utterance_id", "start_ms", "end_ms", "majority_lang"]],
        on=["filename", "utterance_id"])
    seconds = (auto["end_ms"] - auto["start_ms"]).astype(float) / 1000
    picked = auto["detected_lang"].where(auto["detected_lang"].isin(["en", "es"]), "other")
    auto = auto.assign(
        length=pd.cut(seconds, DURATION_BINS, include_lowest=True,
                      labels=[f"{a}-{b} s" for a, b in zip(DURATION_BINS, DURATION_BINS[1:])]),
        picked_en=(picked == "en"), picked_es=(picked == "es"), picked_other=(picked == "other"),
        # did auto pick the utterance's majority language? ("eng" -> "en", "spa" -> "es")
        picked_majority=(picked == auto["majority_lang"].map({"eng": "en", "spa": "es"})),
    )
    stats = dict(n_utterances=("picked_en", "size"), share_en=("picked_en", "mean"),
                 share_es=("picked_es", "mean"), share_other=("picked_other", "mean"),
                 picked_majority=("picked_majority", "mean"))
    by_bin = auto.groupby(["length", "majority_lang"], observed=False).agg(**stats).reset_index()
    overall = auto.groupby("majority_lang").agg(**stats).reset_index().assign(length="all lengths")
    out = pd.concat([by_bin, overall], ignore_index=True)
    out["n_utterances"] = out["n_utterances"].fillna(0).astype(int)
    return out[["length", "majority_lang", "n_utterances", "picked_majority",
                "share_en", "share_es", "share_other"]]


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------

def plot_switch_gap(summary: pd.DataFrame, out_stem, by_language: bool = False):
    """Grouped bar chart: x = condition, three bars per condition:
        switch-adjacent words              (dark, diagonal stripes)
        other words                        (white)
        other words, same mixed utterances (white, dots) -- the stricter control
    with 95% CI error bars. Readable in black and white: the bars differ by
    hatching (stripes / dots), not only by shade.

    Word counts are the same in every condition (same words, scored three
    times), so each count is shown once, in the legend, not above each bar.
    The legend sits BELOW each panel so it never covers a bar.

    by_language=True draws one panel per language (eng, spa) -- the version
    for the paper. The pooled version mixes the two languages, which have
    very different error rates, so use it only as an overview.
    Saves out_stem.pdf and out_stem.png; returns the figure.
    """
    import matplotlib.pyplot as plt

    # (panel title, group-name suffix used in the summary table)
    panels = [("eng", " eng"), ("spa", " spa")] if by_language else [("all", "")]
    conds = list(dict.fromkeys(summary["condition"]))
    fig, axes = plt.subplots(1, len(panels), figsize=(4.6 * len(panels), 4.4),
                             sharey=True, squeeze=False)
    # (legend label, how to build the group name from the suffix, bar style)
    bars = [
        ("switch-adjacent", lambda sfx: "switch-adjacent" + sfx,
         dict(color="0.35", hatch="///", edgecolor="black")),
        ("other", lambda sfx: "other" + sfx if sfx else "other (eng/spa)",
         dict(color="white", hatch="", edgecolor="black")),
        ("other, same mixed utterances",
         lambda sfx: "other in mixed" + sfx if sfx else "other in mixed (eng/spa)",
         dict(color="white", hatch="...", edgecolor="black")),
    ]
    width = 0.27
    for ax, (title, suffix) in zip(axes[0], panels):
        for j, (label, group_of, style) in enumerate(bars):
            s = summary[summary["group"] == group_of(suffix)].set_index("condition").loc[conds]
            x = np.arange(len(conds)) + (j - 1) * width     # j-1: centre bar on the tick
            err = [s["rate"] - s["ci_low"], s["ci_high"] - s["rate"]]
            n = int(s["n_words"].iloc[0])                   # same in every condition
            ax.bar(x, s["rate"], width, yerr=err, capsize=3, linewidth=0.8,
                   label=f"{label} (n={n:,})", **style)
        ax.set_xticks(np.arange(len(conds)))
        ax.set_xticklabels({"auto": "auto-detect", "en": "forced <|en|>",
                            "es": "forced <|es|>"}.get(c, c) for c in conds)
        ax.set_ylim(0, 1)
        ax.set_title({"all": "all eng/spa words", "eng": "English words",
                      "spa": "Spanish words"}[title], fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        # Legend under the panel (counts differ between panels, so one each)
        ax.legend(frameon=False, fontsize=8, loc="upper center",
                  bbox_to_anchor=(0.5, -0.1), ncol=1)
    axes[0][0].set_ylabel("word error rate (sub + del)")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(f"{out_stem}.{ext}", dpi=200, bbox_inches="tight")
    return fig


# ---------------------------------------------------------------------------
# Sample for hand-coding (Drive only -- contains transcript words)
# ---------------------------------------------------------------------------

def export_switch_errors(words: pd.DataFrame, n: int = 50, seed: int = SEED,
                         hyps: dict[str, pd.DataFrame] | None = None) -> pd.DataFrame:
    """A random sample of switch-adjacent words Whisper got WRONG in the
    auto-detect condition, with what the forced conditions did on the same
    word, plus empty switch_type / notes columns for hand-coding with
    Muysken's typology (insertion / alternation / congruent lexicalization).

    Context for the coders (one word either side isn't enough to tell an
    insertion from an alternation):
      ref_utterance   the whole reference utterance, word-tagged, with the
                      target word in [brackets], e.g.
                      "ya(spa) tengo(spa) un(spa) [ticket(eng)]" (invented)
      hyp_full_auto / _en / _es   Whisper's whole transcript in each
                      condition (only if `hyps` is given, as in notebook 01)

    The sample itself doesn't depend on `hyps`: same seed, same 50 words.
    Contains transcript words: save it to Drive only, never to the repo.
    """
    key = ["filename", "utterance_id", "word_idx"]
    utt_key = ["filename", "utterance_id"]
    auto_words = words[words["condition"] == "auto"]
    auto = auto_words[auto_words["switch_adjacent"] & (auto_words["outcome"] != "correct")]
    sample = auto.sample(min(n, len(auto)), random_state=seed)
    out = sample[key + ["word_before", "ref_word", "word_after", "lang",
                        "outcome", "hyp_word", "sub_type"]].rename(
        columns={"outcome": "outcome_auto", "hyp_word": "hyp_auto", "sub_type": "sub_type_auto"})
    for cond in ("en", "es"):
        other = words[words["condition"] == cond][key + ["outcome", "hyp_word"]].rename(
            columns={"outcome": f"outcome_{cond}", "hyp_word": f"hyp_{cond}"})
        out = out.merge(other, on=key, how="left")

    # Whole reference utterance, each word with its language tag, target in [ ].
    # Built from the word table (auto rows: every condition has the same words).
    utt_words = auto_words.merge(out[utt_key].drop_duplicates(), on=utt_key)
    by_utt = {k: g.sort_values("word_idx") for k, g in utt_words.groupby(utt_key)}

    def ref_context(r):
        g = by_utt[(r.filename, r.utterance_id)]
        tagged = [f"{w}({lang})" for w, lang in zip(g["ref_word"], g["lang"])]
        tagged[int(r.word_idx)] = f"[{tagged[int(r.word_idx)]}]"   # mark the target word
        return " ".join(tagged)

    out["ref_utterance"] = [ref_context(r) for r in out.itertuples(index=False)]

    # Whisper's full transcript (raw, before normalizing) in each condition.
    if hyps is not None:
        for cond, h in hyps.items():
            full = h[utt_key + ["hyp_raw"]].rename(columns={"hyp_raw": f"hyp_full_{cond}"})
            out = out.merge(full, on=utt_key, how="left")

    out["switch_type"] = ""
    out["notes"] = ""
    return out.sort_values(key).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Is the switch-point gap just "short, frequent (function) words are hard"?
# ---------------------------------------------------------------------------
#
# The hand-coding sample showed many errors on short Spanish function words
# next to English (que, es, un, a, de, ...). Such words are hard to hear
# anyway: short, unstressed, run together with neighbours. If switch-adjacent
# words are MORE OFTEN function words than other words are, part of the gap
# could be about word type, not about the switch.
#
# Proxy for "function word": very frequent in its own language. wordfreq's
# zipf >= 6 means at least 1 in every 1,000 words, roughly the top 100-200
# words of a language, which are almost all function words (que, de, the,
# and, I, you, ...). A heuristic, like the language guess for hypothesis words.

FREQUENT_ZIPF = 6.0


@lru_cache(maxsize=None)
def _zipf_own(word: str, lang: str) -> float:
    """Zipf frequency of a reference word in ITS OWN language (eng -> English
    list, spa -> Spanish list). Indeterminate words: the higher of the two."""
    from wordfreq import zipf_frequency

    if lang == "eng":
        return zipf_frequency(word, "en")
    if lang == "spa":
        return zipf_frequency(word, "es")
    return max(zipf_frequency(word, "en"), zipf_frequency(word, "es"))


def add_word_class(words: pd.DataFrame) -> pd.DataFrame:
    """Add three columns to the word table:
        n_chars   word length in characters
        zipf      frequency in its own language (see _zipf_own)
        frequent  True if zipf >= FREQUENT_ZIPF ("function word" proxy)
    """
    zipf = [_zipf_own(w, lang) for w, lang in zip(words["ref_word"], words["lang"])]
    return words.assign(n_chars=words["ref_word"].str.len(), zipf=zipf,
                        frequent=np.array(zipf) >= FREQUENT_ZIPF)


def word_property_table(words: pd.DataFrame) -> pd.DataFrame:
    """Are switch-adjacent words shorter / more often function words than
    the comparison groups? Per language (eng, spa) and position
    (switch-adjacent, other, other in mixed): number of words, mean length
    in characters, and share of frequent ("function") words.

    Uses the auto rows only: the reference words are identical in every
    condition, so this is a property of the DATA, not of Whisper.
    Expects add_word_class() to have been applied.
    """
    w = words[(words["condition"] == "auto") & words["lang"].isin(["eng", "spa"])]
    position = np.where(w["switch_adjacent"], "switch-adjacent",
                        np.where(w["is_mixed"], "other in mixed", "other, single-language"))
    rows = []
    for (lang, pos), g in w.assign(position=position).groupby(["lang", "position"]):
        rows.append({"lang": lang, "position": pos, "n_words": len(g),
                     "mean_chars": g["n_chars"].mean(), "share_frequent": g["frequent"].mean()})
    out = pd.DataFrame(rows)
    # "other" (all non-switch words) as well, to match the summary table
    other = w[~w["switch_adjacent"]].groupby("lang").agg(
        n_words=("ref_word", "size"), mean_chars=("n_chars", "mean"),
        share_frequent=("frequent", "mean")).reset_index().assign(position="other (all)")
    return pd.concat([out, other], ignore_index=True).sort_values(["lang", "position"]) \
             .reset_index(drop=True)


def gap_by_word_class(words: pd.DataFrame, utts: pd.DataFrame,
                      n_boot: int = N_BOOT, seed: int = SEED) -> pd.DataFrame:
    """The switch-point gap computed separately for frequent ("function")
    words and for the rest ("content" words), per condition and language,
    with bootstrap CIs.

    If the gap holds WITHIN content words and WITHIN function words, word
    type isn't what's producing it. This just runs summarize() on each half
    of the word table and keeps the relevant rows (the WER row is dropped:
    it's per utterance and doesn't split by word class).
    Expects add_word_class() to have been applied.
    """
    keep = ["switch-adjacent eng", "other eng", "other in mixed eng",
            "switch-adjacent spa", "other spa", "other in mixed spa",
            "GAP eng: switch-adjacent - other", "GAP spa: switch-adjacent - other",
            "GAP eng: switch-adjacent - other in mixed",
            "GAP spa: switch-adjacent - other in mixed"]
    parts = []
    for label, mask in [("function (frequent)", words["frequent"]),
                        ("content (less frequent)", ~words["frequent"])]:
        s = summarize(words[mask], utts, n_boot, seed)
        parts.append(s[s["group"].isin(keep)].assign(word_class=label))
    return pd.concat(parts, ignore_index=True)


# ---------------------------------------------------------------------------
# Robustness: fake switches created by word-tag errors
# ---------------------------------------------------------------------------
#
# The language tags come from the Bangor Autoglosser, an automatic tagger, and
# the hand-coding sample showed some wrong ones: Spanish "que" or "se" tagged
# English inside an all-Spanish stretch, spelled-out letters (acronyms) tagged
# English, and proper names tagged with one language (sometimes
# inconsistently). A wrong tag creates a FAKE switch, and the words around it
# get counted as switch-adjacent. So: fix or neutralize the suspicious tags,
# recompute switch adjacency, and see whether the gap holds.
#
# What counts as suspicious (all heuristics, reported as such):
#   function word in the wrong language  a common Spanish function word tagged
#       eng (or English one tagged spa). Only words that are NOT also words
#       of the other language ("no", "me", "a", "he" are left alone). These
#       get the CORRECT tag, so they stay in the analysis as Spanish/English.
#   letter    a spelled-out letter: marked @l in CHAT, or a one-letter word
#             that isn't a real one-letter word of its language (eng: a, i;
#             spa: a, y, o, e, u).
#   name      a capitalized word in the raw transcript. CHAT capitalizes only
#             proper names (and the pronoun I), not sentence starts.
#   Letters and names get the indeterminate tag (eng&spa): their language is
#   genuinely unclear, so, like other indeterminate words, they are skipped
#   when finding switches and left out of every eng/spa group.

SPA_FUNCTION_WORDS = frozenset(
    "que se de y el la los las en es un una lo le les por con para pero del al "
    "mi su sus tu yo ya muy porque como cuando esta este eso esa ese".split())
ENG_FUNCTION_WORDS = frozenset(
    "the and of to is it that you in my with for but what this was are they we have".split())
REAL_ONE_LETTER_WORDS = {"eng": {"a", "i"}, "spa": {"a", "y", "o", "e", "u"}}

SUSPECT_FIXED_LANG = {"spa function word tagged eng": "spa",
                      "eng function word tagged spa": "eng"}


def suspect_reason(word: str, lang: str, surface: str) -> str:
    """Why this word's language tag is suspicious ("" if it isn't).

    word = normalized reference word, lang = its tag, surface = the raw
    word-tag surface (keeps capitals and the @l letter marker).
    """
    if lang not in ("eng", "spa"):
        return ""
    if lang == "eng" and word in SPA_FUNCTION_WORDS:
        return "spa function word tagged eng"
    if lang == "spa" and word in ENG_FUNCTION_WORDS:
        return "eng function word tagged spa"
    if "@l" in surface.lower() or (len(word) == 1 and word not in REAL_ONE_LETTER_WORDS[lang]):
        return "letter"
    # The pronoun I and every contraction of it (I'm, I'll, I'd've, I’m with
    # a curly apostrophe...) is always capitalized but is not a name. Checked
    # on the normalized word, where apostrophes are always straight.
    is_pronoun_i = word == "i" or word.startswith("i'")
    if surface[:1].isupper() and not is_pronoun_i:
        return "name"
    return ""


def retag_suspects(words: pd.DataFrame,
                   surfaces: dict[tuple[str, int], list[tuple[str, int]]]) -> pd.DataFrame:
    """The word table with suspicious tags fixed (function words) or set to
    indeterminate (letters, names), and switch_side / switch_adjacent /
    is_mixed RECOMPUTED from the new tags, with the same rules as Phase 0.

    surfaces: from data.ref_word_surfaces(): (raw surface, word_no) per
    reference word. As in Phase 0, switches are found on WORD-TAG words (the
    two pieces of "Old_Navy" count as one word), then every piece gets its
    word's label. A word is suspicious if any of its pieces is.
    Adds `lang_tagged` (the original tag) and `tag_suspect` (the reason, or "").

    Two checks, so a mistake here can't pass silently:
      - every reference word must come from its raw surface (alignment);
      - recomputing switch_side from the ORIGINAL tags must give back
        exactly the Phase 0 switch_side.
    """
    from src.data import mark_switch_side

    key = ["filename", "utterance_id", "word_idx"]
    # Reference words are the same in every condition: work on one, copy to all.
    base = words[words["condition"] == words["condition"].iloc[0]].sort_values(key)

    surf, word_no, bad = [], [], 0
    for f, u, i, w in zip(base["filename"], base["utterance_id"], base["word_idx"], base["ref_word"]):
        s, n = surfaces[(f, u)][i]
        bad += w not in normalize(s).split()
        surf.append(s); word_no.append(n)
    if bad:
        raise ValueError(f"{bad} reference words don't match their word-tag surface: "
                         "surfaces and word table are out of line.")
    reason = [suspect_reason(w, lang, s) for w, lang, s in zip(base["ref_word"], base["lang"], surf)]
    base = base.assign(word_no=word_no, piece_reason=reason)

    tag_suspect, new_lang, new_side, new_mixed, mismatch = [], [], [], [], 0
    for _, g in base.groupby(["filename", "utterance_id"], sort=False):
        # One entry per word-tag word: its tag, Phase 0 side, and reason
        # (the first suspicious piece's, if any).
        words_g = list(g.groupby("word_no", sort=True))
        old_langs = [wg["lang"].iloc[0] for _, wg in words_g]
        old_sides = [wg["switch_side"].iloc[0] for _, wg in words_g]
        reasons = [next((r for r in wg["piece_reason"] if r), "") for _, wg in words_g]
        langs = [SUSPECT_FIXED_LANG.get(r, "eng&spa") if r else L
                 for r, L in zip(reasons, old_langs)]
        mismatch += mark_switch_side(old_langs) != old_sides
        sides = mark_switch_side(langs)
        sizes = [len(wg) for _, wg in words_g]
        for values, out_list in [(reasons, tag_suspect), (langs, new_lang), (sides, new_side)]:
            out_list += [v for v, k in zip(values, sizes) for _ in range(k)]
        new_mixed += [("eng" in langs) and ("spa" in langs)] * len(g)
    if mismatch:
        raise ValueError(f"{mismatch} utterances: switch_side recomputed from the original "
                         "tags differs from Phase 0. Don't trust the retagged table.")

    fixed = base[key].assign(lang_new=new_lang, side_new=new_side,
                             mixed_new=new_mixed, tag_suspect=tag_suspect)
    out = words.merge(fixed, on=key, how="left", validate="many_to_one")
    out["lang_tagged"] = out["lang"]
    out["lang"] = out.pop("lang_new")
    out["switch_side"] = out.pop("side_new")
    out["switch_adjacent"] = out["switch_side"] != ""
    out["is_mixed"] = out.pop("mixed_new").astype(bool)
    return out


def retag_report(words: pd.DataFrame, retagged: pd.DataFrame) -> pd.DataFrame:
    """Counts only (one condition; the words are the same in all three):
    how many words were flagged, by reason and original tag, how many of
    them were switch-adjacent, and how the switch-adjacent and mixed counts
    change."""
    c = words["condition"].iloc[0]
    old, new = words[words["condition"] == c], retagged[retagged["condition"] == c]
    rows = []
    flagged = new[new["tag_suspect"] != ""]
    for (reason, lang), g in flagged.groupby(["tag_suspect", "lang_tagged"]):
        was_adj = g[["filename", "utterance_id", "word_idx"]].merge(
            old[["filename", "utterance_id", "word_idx", "switch_adjacent"]],
            on=["filename", "utterance_id", "word_idx"])["switch_adjacent"]
        rows.append({"what": f"flagged: {reason}", "lang": lang, "n_words": len(g),
                     "n_were_switch_adjacent": int(was_adj.sum())})
    for lang in ("eng", "spa"):
        rows.append({"what": "switch-adjacent words", "lang": lang,
                     "n_words": int((old["switch_adjacent"] & (old["lang"] == lang)).sum()),
                     "n_after_fix": int((new["switch_adjacent"] & (new["lang"] == lang)).sum())})
    n_mixed = lambda d: d.groupby(["filename", "utterance_id"])["is_mixed"].first().sum()
    rows.append({"what": "mixed utterances", "lang": "", "n_words": int(n_mixed(old)),
                 "n_after_fix": int(n_mixed(new))})
    return pd.DataFrame(rows)


def tag_robustness(words: pd.DataFrame, utts: pd.DataFrame,
                   surfaces: dict[tuple[str, int], list[tuple[str, int]]],
                   n_boot: int = N_BOOT, seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The main gaps with the tags as they are vs with suspicious tags fixed
    (retag_suspects). Same bootstrap as the main tables. Returns
      summary -- summarize() key rows + per-language rates, column `tags`
      sides   -- switch_side_summary() gap rows (incl. after - before), `tags`
    If the gaps hold after the fix, fake switches aren't producing them.
    """
    fixed = retag_suspects(words, surfaces)
    keep = KEY_ROWS + ["switch-adjacent eng", "other in mixed eng",
                       "switch-adjacent spa", "other in mixed spa"]
    summ, sides = [], []
    for label, w in [("as tagged", words), ("suspect tags fixed", fixed)]:
        s = summarize(w, utts, n_boot, seed)
        summ.append(s[s["group"].isin(keep)].assign(tags=label))
        sd, _ = switch_side_summary(w, utts, n_boot, seed)
        sides.append(sd[sd["kind"] == "gap"].assign(tags=label))
    return pd.concat(summ, ignore_index=True), pd.concat(sides, ignore_index=True)


# ---------------------------------------------------------------------------
# Hyphens: would joining them (instead of splitting) change the scores?
# ---------------------------------------------------------------------------

def hyphen_check(hyps: dict[str, pd.DataFrame], utt_df: pd.DataFrame) -> pd.DataFrame:
    """The normalizer turns "-" into a space, so Whisper's "e-mail" becomes
    "e mail". If the reference has "email", that's 1 sub + 1 insertion. But
    if the reference has two words (CHAT writes compounds as "ice+cream",
    which also normalizes to two words), splitting is what makes it match.

    Counts per condition, for every hyphenated word Whisper wrote:
      n_hyphenated   hyphenated words in the transcripts
      join_matches   the joined form ("email") is a word of that reference
      split_matches  every piece ("e", "mail") is a word of that reference
    If join_matches is small, the hyphen rule barely matters.
    """
    import re

    refs = {(r.filename, r.utterance_id): set(r.ref_words)
            for r in utt_df[utt_df["excluded"] == ""].itertuples(index=False)}
    rows = []
    for cond, h in hyps.items():
        n = join = split = 0
        for f, u, raw in zip(h["filename"], h["utterance_id"], h["hyp_raw"].fillna("")):
            ref = refs.get((f, u))
            if ref is None:
                continue
            for tok in re.findall(r"\w+(?:-\w+)+", str(raw).lower()):
                n += 1
                join += tok.replace("-", "") in ref
                split += all(p in ref for p in tok.split("-"))
        rows.append({"condition": cond, "n_hyphenated": n,
                     "join_matches": join, "split_matches": split})
    return pd.DataFrame(rows)
