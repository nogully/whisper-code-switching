"""Phase 2: teacher-forced surprisal at switch points, real vs shuffled audio.

The question: at a code-switch, is Whisper's decoder SURPRISED by the
correct word (its language-model prior fighting the audio), and how much
does the audio help?

Two ideas, in plain words:

TEACHER FORCING. Normally Whisper writes a transcript word by word, each
word conditioned on the words it already wrote (its own guesses, right or
wrong). Here we instead hand the decoder the CORRECT transcript and ask, at
each position: how likely did you think the correct next token was? One
forward pass per utterance, no generation. So the history is always right,
and in the right language, which is what the "the history pulls toward the
old language" idea needs.

SURPRISAL. s = -log p(token | previous tokens, audio), in nats (natural
log). 0 = completely expected; higher = more surprising. A word's surprisal
is the sum over its tokens. (Probability 0.5 -> 0.69 nats; 0.1 -> 2.3;
0.01 -> 4.6.)

AUDIO CONTRIBUTION (delta). Run the same transcript twice: once with the
utterance's REAL audio, once with SHUFFLED audio (a clip of similar length
from a different recording). Delta = shuffled surprisal - real surprisal.
Positive delta = the real audio made the word more expected; a small delta
means the decoder is mostly going on its prior, not on what it hears.

Scope (Phase 2): the 617 usable mixed utterances. Every
switch-adjacent word is in a mixed utterance, and the comparison group is
"other in mixed": non-switch words from the same utterances.

The flow (see notebooks/02_surprisal.ipynb):
    word_tokens()        -- reference words -> token IDs, word by word, checked
    pick_donors()        -- a shuffled-audio clip for each utterance
    run_surprisal()      -- the forward passes, cached to Drive
    surprisal_summary()  -- means and gaps with bootstrap CIs
    plot_surprisal()     -- the figure
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
N_BOOT = 1000

# Whisper's decoder can't take more than 448 tokens in total (prefix included).
MAX_DECODER_TOKENS = 448

# word tag -> Whisper language code, for the prefix token
LANG_CODE = {"eng": "en", "spa": "es"}


# ---------------------------------------------------------------------------
# Tokens
# ---------------------------------------------------------------------------

def prefix_ids(tokenizer, lang_code: str) -> list[int]:
    """The 4 tokens every transcript starts with:
    <|startoftranscript|> <|en|> or <|es|> <|transcribe|> <|notimestamps|>.
    Same prefix Whisper uses itself when transcribing in that language."""
    toks = ["<|startoftranscript|>", f"<|{lang_code}|>", "<|transcribe|>", "<|notimestamps|>"]
    return [tokenizer.convert_tokens_to_ids(t) for t in toks]


def word_tokens(tokenizer, words: list[str]) -> tuple[list[list[int]], bool]:
    """Token IDs for each reference word, plus a check.

    Each word is tokenized on its own WITH its leading space (" " + word),
    because in Whisper's vocabulary a word's first token includes the space
    before it (" know" is one token, "know" a different one).

    The check: gluing the per-word tokens together must give exactly the
    tokens of the whole sentence " word1 word2 ...". If it does, we know
    which tokens belong to which word. If not (rare), the utterance is
    reported and left out rather than risk giving a token to the wrong word.
    Returns (per_word_ids, ok).
    """
    per_word = [tokenizer.encode(" " + w, add_special_tokens=False) for w in words]
    full = tokenizer.encode(" " + " ".join(words), add_special_tokens=False)
    return per_word, sum(per_word, []) == full


def tokenization_check(tokenizer, targets: pd.DataFrame) -> pd.DataFrame:
    """Run word_tokens on every target utterance. One row per utterance:
    filename, utterance_id, n_words, n_tokens, ok (tokens line up), too_long
    (prefix + tokens over the decoder's 448-token limit)."""
    rows = []
    for r in targets.itertuples(index=False):
        per_word, ok = word_tokens(tokenizer, list(r.ref_words))
        n_tok = sum(len(t) for t in per_word)
        rows.append({"filename": r.filename, "utterance_id": r.utterance_id,
                     "n_words": len(r.ref_words), "n_tokens": n_tok, "ok": ok,
                     "too_long": 4 + n_tok > MAX_DECODER_TOKENS})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Shuffled audio
# ---------------------------------------------------------------------------

def pick_donors(targets: pd.DataFrame, pool: pd.DataFrame, k: int = 10,
                seed: int = SEED) -> pd.DataFrame:
    """For each target utterance, pick a "donor" clip for the shuffled-audio
    condition: an utterance of similar duration from a DIFFERENT recording
    (so different speakers and a different conversation).

    How: among usable utterances from other recordings, take the k closest
    in duration and pick one of them at random (seeded, so the same donors
    every run). Picking among the k closest rather than always THE closest
    spreads the donors out, so one popular clip doesn't serve everyone.

    Returns one row per target: filename, utterance_id, donor_filename,
    donor_utterance_id, donor_audio_path, target_s, donor_s (durations).
    """
    rng = np.random.default_rng(seed)
    pool = pool.assign(dur=(pool["end_ms"] - pool["start_ms"]).astype(float) / 1000)
    rows = []
    for t in targets.itertuples(index=False):
        dur = (t.end_ms - t.start_ms) / 1000
        cand = pool[pool["filename"] != t.filename]
        nearest = np.argsort(np.abs(cand["dur"].to_numpy() - dur), kind="stable")[:k]
        d = cand.iloc[int(rng.choice(nearest))]
        rows.append({"filename": t.filename, "utterance_id": t.utterance_id,
                     "donor_filename": d["filename"], "donor_utterance_id": d["utterance_id"],
                     "donor_audio_path": d["audio_path"], "target_s": dur, "donor_s": d["dur"]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# The forward pass
# ---------------------------------------------------------------------------

def token_logprobs(model, feats, prefixes: list[list[int]],
                   seqs: list[list[int]], pad_id: int) -> list[np.ndarray]:
    """Teacher forcing for a batch: log p of each reference token given the
    audio and all the CORRECT tokens before it.

    feats:    Whisper's audio input, one per utterance (batch, 80, 3000)
    prefixes: the 4-token prefix per utterance (its language token can differ)
    seqs:     the reference transcript's token IDs per utterance
    pad_id:   filler after short transcripts (end-of-text); harmless,
              because the decoder only looks BACKWARDS, so tokens after a
              position can't affect it.

    How it lines up: the decoder's output at position i is its prediction
    for the token at position i+1. With a 4-token prefix, the first text
    token sits at position 4 and is predicted by the output at position 3.
    log_softmax turns raw scores into log-probabilities; it's done in
    float32 so the half-precision model doesn't lose accuracy there.
    Returns one array of log-probabilities (natural log) per utterance.
    """
    import torch

    P = len(prefixes[0])
    L = max(len(s) for s in seqs)
    dec = torch.full((len(seqs), P + L), pad_id, dtype=torch.long)
    for i, (pre, s) in enumerate(zip(prefixes, seqs)):
        dec[i, :P] = torch.tensor(pre)
        dec[i, P:P + len(s)] = torch.tensor(s)
    dec = dec.to(feats.device)

    logits = model(input_features=feats, decoder_input_ids=dec).logits
    logp = torch.log_softmax(logits.float(), dim=-1)
    out = []
    for i, s in enumerate(seqs):
        pos = torch.arange(P - 1, P - 1 + len(s), device=logp.device)  # outputs that predict s
        tok = torch.tensor(s, device=logp.device)
        out.append(logp[i, pos, tok].cpu().numpy())
    return out


def _word_sums(token_values: np.ndarray, per_word: list[list[int]]) -> np.ndarray:
    """Add up per-token values into per-word values (a word's surprisal is
    the sum of its tokens' surprisals)."""
    bounds = np.cumsum([0] + [len(t) for t in per_word])
    return np.array([token_values[a:b].sum() for a, b in zip(bounds[:-1], bounds[1:])])


def cache_path(cache_dir: Path) -> Path:
    """Where the per-word results are cached on Drive."""
    return Path(cache_dir) / "surprisal_words.pkl"


def run_surprisal(targets: pd.DataFrame, donors: pd.DataFrame, processor, model,
                  cache_dir: Path | None = None, batch_size: int = 8) -> pd.DataFrame:
    """Surprisal for every word of every target utterance, with real and
    with shuffled audio. One row per word:

        filename, utterance_id, word_idx, ref_word, lang, switch_side,
        prefix_lang (the language token used: the utterance's majority),
        utt_initial (first word of the utterance; excluded from the analysis),
        against_prefix (word's language differs from the prefix),
        n_tokens, surprisal_real, surprisal_shuf (nats),
        delta (= shuf - real; positive = the real audio helped),
        donor_filename, donor_utterance_id

    Utterances whose tokens don't line up with their words (see
    word_tokens) or that are too long are skipped: check those first with
    tokenization_check. With cache_dir, results are saved after every batch
    (contains transcript words: Drive only) and finished utterances are
    skipped next time, so a disconnect loses at most one batch.
    """
    from tqdm.auto import tqdm

    from src.transcribe import audio_features, load_clips

    tok = processor.tokenizer
    path = cache_path(cache_dir) if cache_dir is not None else None
    done = pd.read_pickle(path) if path is not None and path.exists() else pd.DataFrame()
    done_keys = set(zip(done["filename"], done["utterance_id"])) if len(done) else set()

    todo = targets.merge(donors, on=["filename", "utterance_id"])
    todo = todo[[(f, u) not in done_keys for f, u in zip(todo["filename"], todo["utterance_id"])]]
    print(f"{len(done_keys)} utterances cached, {len(todo)} to score")

    results = [done] if len(done) else []
    for start in tqdm(range(0, len(todo), batch_size), desc="surprisal"):
        batch = todo.iloc[start:start + batch_size]
        prefixes, seqs, splits, keep = [], [], [], []
        for r in batch.itertuples(index=False):
            per_word, ok = word_tokens(tok, list(r.ref_words))
            n_tok = sum(len(t) for t in per_word)
            if not ok or 4 + n_tok > MAX_DECODER_TOKENS:
                continue                       # reported by tokenization_check
            prefixes.append(prefix_ids(tok, LANG_CODE[r.majority_lang]))
            seqs.append(sum(per_word, []))
            splits.append(per_word)
            keep.append(r)
        if not keep:
            continue

        # The same transcripts, scored with two different audio inputs.
        real, _ = audio_features(processor, model, load_clips([r.audio_path for r in keep]))
        shuf, _ = audio_features(processor, model, load_clips([r.donor_audio_path for r in keep]))
        lp_real = token_logprobs(model, real, prefixes, seqs, tok.eos_token_id)
        lp_shuf = token_logprobs(model, shuf, prefixes, seqs, tok.eos_token_id)

        rows = []
        for r, per_word, a, b in zip(keep, splits, lp_real, lp_shuf):
            s_real = -_word_sums(a, per_word)    # surprisal = -log p
            s_shuf = -_word_sums(b, per_word)
            prefix_lang = LANG_CODE[r.majority_lang]
            for i, (w, lang, side) in enumerate(zip(r.ref_words, r.ref_langs, r.switch_side)):
                rows.append({
                    "filename": r.filename, "utterance_id": r.utterance_id, "word_idx": i,
                    "ref_word": w, "lang": lang, "switch_side": side,
                    "prefix_lang": prefix_lang,
                    "against_prefix": lang in LANG_CODE and LANG_CODE[lang] != prefix_lang,
                    # First word of the utterance: Whisper expects a capital
                    # letter there and our references are lowercase, so its
                    # surprisal is inflated. Left out of the analysis.
                    "utt_initial": i == 0,
                    "n_tokens": len(per_word[i]),
                    "surprisal_real": float(s_real[i]), "surprisal_shuf": float(s_shuf[i]),
                    "delta": float(s_shuf[i] - s_real[i]),
                    "donor_filename": r.donor_filename, "donor_utterance_id": r.donor_utterance_id,
                })
        results.append(pd.DataFrame(rows))
        if path is not None:
            pd.concat(results, ignore_index=True).to_pickle(path)

    return pd.concat(results, ignore_index=True) if results else pd.DataFrame()


def sanity_summary(sw: pd.DataFrame) -> pd.DataFrame:
    """The sanity test: mean surprisal PER TOKEN with real vs shuffled audio,
    per utterance and overall. Real must be clearly lower than shuffled; if
    not, something is wrong (prefix, token alignment, or audio)."""
    g = sw.groupby(["filename", "utterance_id"]).agg(
        n_tokens=("n_tokens", "sum"), real=("surprisal_real", "sum"), shuf=("surprisal_shuf", "sum"))
    g["real_per_token"] = g["real"] / g["n_tokens"]
    g["shuf_per_token"] = g["shuf"] / g["n_tokens"]
    total = pd.DataFrame([{"n_tokens": g["n_tokens"].sum(),
                           "real_per_token": g["real"].sum() / g["n_tokens"].sum(),
                           "shuf_per_token": g["shuf"].sum() / g["n_tokens"].sum()}],
                         index=pd.MultiIndex.from_tuples([("ALL", "")]))
    return pd.concat([g[["n_tokens", "real_per_token", "shuf_per_token"]], total])


# ---------------------------------------------------------------------------
# Analysis: means and gaps with bootstrap CIs
# ---------------------------------------------------------------------------

# Positions compared (Phase 2 analysis). "other in mixed" = eng/spa
# words not next to a switch -- all words here come from mixed utterances.
POSITIONS = ["before", "after", "both", "other in mixed"]
GAPS = [("after - before", "after", "before"),
        ("before - other in mixed", "before", "other in mixed"),
        ("after - other in mixed", "after", "other in mixed")]
METRICS = {"surprisal_real": "surprisal (nats)", "delta": "delta (nats)"}


def surprisal_summary(sw: pd.DataFrame, split_by_prefix: bool = False,
                      n_boot: int = N_BOOT, seed: int = SEED) -> pd.DataFrame:
    """Mean word surprisal (real audio) and mean delta, per language and
    position, with 95% bootstrap CIs, plus the gaps after - before,
    before - other in mixed, after - other in mixed.

    Bootstrap as in Phase 1: resample whole utterances with replacement
    n_boot times; a mean = (sum over words) / (number of words) in each
    resample. Gaps use the same resamples, so their CIs are on the
    difference itself.

    split_by_prefix=True also splits by whether the word's language matches
    the prefix token (the utterance's majority language). Needed because a
    word against the prefix is "fighting" the token from the start, and
    switch-adjacent words are more often minority-language words.

    Utterance-initial words are left out (column utt_initial): the
    reference is lowercase, Whisper expects a capital letter there, so the
    first word's surprisal is inflated (about 6 nats in a synthetic test,
    vs near 0 for other words). "after" words can never be first, but
    "before" and "other" words often are, so keeping them would bias the
    comparison.

    Columns: lang, [split], metric, group, kind ("mean"/"gap"),
    n_words, value, ci_low, ci_high. Everything in nats.
    """
    rng = np.random.default_rng(seed)
    w = sw[sw["lang"].isin(["eng", "spa"])].copy()
    if "utt_initial" in w.columns:
        w = w[~w["utt_initial"]]
    w["position"] = np.where(w["switch_side"] == "", "other in mixed", w["switch_side"])

    keys = w["filename"] + "#" + w["utterance_id"].astype(str)
    codes, uniq = pd.factorize(keys)
    n_utt = len(uniq)
    idx = rng.integers(0, n_utt, size=(n_boot, n_utt))

    def mean_and_boot(mask, values):
        s = np.bincount(codes, weights=np.where(mask, values, 0.0), minlength=n_utt)
        n = np.bincount(codes, weights=mask.astype(float), minlength=n_utt)
        with np.errstate(invalid="ignore", divide="ignore"):
            return s.sum() / n.sum(), s[idx].sum(axis=1) / n[idx].sum(axis=1), int(n.sum())

    def ci(b):
        b = b[~np.isnan(b)]
        return (float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))) if len(b) else (np.nan, np.nan)

    splits = [("all", np.ones(len(w), bool))]
    if split_by_prefix:
        ap = w["against_prefix"].to_numpy(bool)
        splits = [("matches prefix", ~ap), ("against prefix", ap)]

    rows = []
    for lang in ["eng", "spa"]:
        in_lang = (w["lang"] == lang).to_numpy()
        for split_name, in_split in splits:
            for metric in METRICS:
                vals = w[metric].to_numpy(float)
                res = {}
                for pos in POSITIONS:
                    mask = in_lang & in_split & (w["position"] == pos).to_numpy()
                    m, b, n = mean_and_boot(mask, vals)
                    res[pos] = (m, b)
                    lo, hi = ci(b)
                    rows.append({"lang": lang, "split": split_name, "metric": metric,
                                 "group": pos, "kind": "mean", "n_words": n,
                                 "value": m, "ci_low": lo, "ci_high": hi})
                for name, a, b_ in GAPS:
                    lo, hi = ci(res[a][1] - res[b_][1])
                    rows.append({"lang": lang, "split": split_name, "metric": metric,
                                 "group": name, "kind": "gap", "n_words": np.nan,
                                 "value": res[a][0] - res[b_][0], "ci_low": lo, "ci_high": hi})
    out = pd.DataFrame(rows)
    return out if split_by_prefix else out.drop(columns="split")


# ---------------------------------------------------------------------------
# Robustness checks (run on the saved results; no model needed)
# ---------------------------------------------------------------------------

def is_pronoun_i(word: str) -> bool:
    """Lowercase "i" and its contractions (i'm, i'll...). Whisper only ever
    saw these capitalized, so in our lowercase references they are
    surprising anywhere, not just at a switch."""
    return word == "i" or word.startswith("i'")


def _after_punct(sw: pd.DataFrame, punct_before: dict[tuple[str, int], list[bool]]) -> np.ndarray:
    """The punct_before flag for every row of sw. Raises if an utterance's
    flag list doesn't have exactly one entry per word (out of line)."""
    n_words = sw.groupby(["filename", "utterance_id"])["word_idx"].max() + 1
    bad = [k for k, n in n_words.items() if len(punct_before.get(k, [])) != n]
    if bad:
        raise ValueError(f"{len(bad)} utterances: punctuation flags don't line up with "
                         f"the words (e.g. {bad[:3]}).")
    return np.array([punct_before[(f, u)][i] for f, u, i in
                     zip(sw["filename"], sw["utterance_id"], sw["word_idx"])], bool)


def retag_surprisal(sw: pd.DataFrame, surfaces: dict) -> pd.DataFrame:
    """The Phase 1 tag fix (metrics.retag_suspects) applied to the surprisal
    words: mistagged function words get the right tag, letters and names
    become indeterminate, and switch_side is recomputed. The surprisal
    values don't change (the decoder saw the same words); only which group
    each word belongs to does.

    Also, for consistency with Phase 1's "other in mixed": utterances that
    are no longer mixed after the fix are dropped, and against_prefix is
    recomputed from the new tags (the prefix token itself stays what the
    run used).
    surfaces: data.ref_word_surfaces(word_tags).
    """
    from src.metrics import retag_suspects

    fixed = retag_suspects(sw.assign(condition="surprisal",
                                     switch_adjacent=sw["switch_side"] != "",
                                     is_mixed=True), surfaces)
    fixed = fixed[fixed["is_mixed"]].drop(columns=["condition"])
    code = fixed["lang"].map(LANG_CODE)
    fixed["against_prefix"] = code.notna() & (code != fixed["prefix_lang"])
    return fixed


def surprisal_robustness(sw: pd.DataFrame, punct_before: dict[tuple[str, int], list[bool]],
                         surfaces: dict | None = None,
                         n_boot: int = N_BOOT, seed: int = SEED) -> pd.DataFrame:
    """surprisal_summary() four ways, stacked with a `check` column:
        all words          the main table again (for comparison)
        without i          lowercase "i" / "i'm"... left out
        per token          surprisal and delta divided by the word's token
                           count (longer words have more tokens to sum over)
        without after-punct  words that follow a punctuation mark in the
                           transcript left out (data.ref_word_punct_before)
        suspect tags fixed   the Phase 1 tag fix (retag_surprisal), only if
                           `surfaces` is given
    If after - before holds in every row, none of these explains it.
    """
    after_punct = _after_punct(sw, punct_before)
    per_token = sw.assign(surprisal_real=sw["surprisal_real"] / sw["n_tokens"],
                          delta=sw["delta"] / sw["n_tokens"])
    variants = [("all words", sw),
                ("without i", sw[~sw["ref_word"].map(is_pronoun_i)]),
                ("per token", per_token),
                ("without after-punct", sw[~after_punct])]
    if surfaces is not None:
        variants.append(("suspect tags fixed", retag_surprisal(sw, surfaces)))
    return pd.concat([surprisal_summary(w, n_boot=n_boot, seed=seed).assign(check=name)
                      for name, w in variants], ignore_index=True)


def robustness_counts(sw: pd.DataFrame, punct_before: dict[tuple[str, int], list[bool]]) -> pd.DataFrame:
    """How many words each check removes, by language and position (counts
    only; utterance-initial words left out, as in the analysis)."""
    after_punct = _after_punct(sw, punct_before)
    w = sw.assign(after_punct=after_punct, is_i=sw["ref_word"].map(is_pronoun_i))
    w = w[w["lang"].isin(["eng", "spa"]) & ~w["utt_initial"]]
    w = w.assign(position=np.where(w["switch_side"] == "", "other in mixed", w["switch_side"]))
    return w.groupby(["lang", "position"]).agg(
        n_words=("ref_word", "size"), n_i=("is_i", "sum"),
        n_after_punct=("after_punct", "sum"),
        mean_tokens=("n_tokens", "mean")).reset_index()


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------

def plot_surprisal(summary: pd.DataFrame, out_stem):
    """2 x 2 bar chart: rows = mean surprisal (real audio) and mean delta;
    columns = English and Spanish words; bars = before / after / both /
    other in mixed, with 95% CIs. Word counts under each bar label.
    Black-and-white readable: each position has its own hatching.
    Saves out_stem.pdf and out_stem.png; returns the figure.
    """
    import matplotlib.pyplot as plt

    style = {"before": dict(color="white", hatch="\\\\\\"),
             "after": dict(color="0.35", hatch="///"),
             "both": dict(color="0.75", hatch="xx"),
             "other in mixed": dict(color="white", hatch="...")}
    # sharey="row": English and Spanish on the same scale, so they compare by eye.
    # sharex="col", NOT sharex=True: shared x-axes share their tick labels, so
    # with True the last labels set (Spanish counts) also replaced the English
    # ones. Per column, each language keeps its own word counts.
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 6.4), sharex="col", sharey="row")
    for row, (metric, ylabel) in enumerate(METRICS.items()):
        for col, (lang, title) in enumerate([("eng", "English words"), ("spa", "Spanish words")]):
            ax = axes[row][col]
            s = summary[(summary["lang"] == lang) & (summary["metric"] == metric)
                        & (summary["kind"] == "mean")].set_index("group").loc[POSITIONS]
            x = np.arange(len(POSITIONS))
            for xi, pos in zip(x, POSITIONS):
                r = s.loc[pos]
                ax.bar(xi, r["value"], 0.7, yerr=[[r["value"] - r["ci_low"]], [r["ci_high"] - r["value"]]],
                       capsize=3, edgecolor="black", linewidth=0.8, **style[pos])
            ax.set_xticks(x)
            ax.set_xticklabels([f"{p}\nn={int(s.loc[p, 'n_words']):,}" for p in POSITIONS], fontsize=8)
            ax.axhline(0, color="black", linewidth=0.6)
            ax.spines[["top", "right"]].set_visible(False)
            if row == 0:
                ax.set_title(title, fontsize=10)
            if col == 0:
                ax.set_ylabel(ylabel)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(f"{out_stem}.{ext}", dpi=200, bbox_inches="tight")
    return fig
