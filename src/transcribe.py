"""Phase 1: run Whisper on every utterance clip, in 3 language conditions.

The three conditions (Phase 1):
    auto  -- Whisper detects the language itself, then transcribes
    en    -- we FORCE the language token <|en|> (English)
    es    -- we FORCE the language token <|es|> (Spanish)

Why force a language? Whisper's decoder starts every transcript with a
language token, and everything after it is predicted conditioned on that
token. Forcing <|en|> on a Spanish word tests how much committing to one
language up front costs. That's the experiment, not a bug.

Results are cached: each finished batch is appended to a CSV on Drive, and
already-finished utterances are skipped on the next run. So if Colab
disconnects halfway, just re-run and it picks up where it stopped.

The flow (see notebooks/01_baseline.ipynb):
    load_whisper()      -- download the model once, put it on the GPU
    transcribe_batch()  -- a handful of clips -> Whisper's text for each
    run_condition()     -- every clip, one condition, with caching
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

MODEL_ID = "openai/whisper-small"   # Hugging Face name of the model
MODEL_NAME = "whisper-small"        # short name, used in cache file names

# condition name -> language code passed to Whisper (None = let it detect)
CONDITIONS = {"auto": None, "en": "en", "es": "es"}

# Upper limit on how many text tokens Whisper may write for one utterance.
# Our clips are at most 30 s; real speech that long is well under 225
# tokens. Hitting the limit almost always means Whisper got stuck repeating
# itself (a "hallucination loop"), which we flag in metrics.
MAX_NEW_TOKENS = 225

SAMPLE_RATE = 16000


def load_whisper(device: str):
    """Download (first time only) and load Whisper-small. Returns (processor, model).

    - processor: turns audio into the log-mel spectrogram Whisper reads,
      and turns Whisper's output token IDs back into text.
    - model: the neural network itself.
    On a GPU we use half precision (float16): about twice as fast and half
    the memory, with no meaningful change in output.
    """
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    processor = WhisperProcessor.from_pretrained(MODEL_ID)
    model = WhisperForConditionalGeneration.from_pretrained(MODEL_ID).to(device)
    if device == "cuda":
        model = model.half()
    model.eval()            # inference mode: turns off training-only behaviour
    torch.set_grad_enabled(False)   # we never train, so skip gradient bookkeeping
    return processor, model


def load_clips(paths: list[str]) -> list[np.ndarray]:
    """Read .wav clips into arrays of samples (16 kHz mono, float32)."""
    import soundfile as sf

    audios = []
    for p in paths:
        audio, sr = sf.read(p, dtype="float32")
        if sr != SAMPLE_RATE:
            raise ValueError(f"{p}: expected {SAMPLE_RATE} Hz, got {sr}")
        audios.append(audio)
    return audios


def audio_features(processor, model, audios: list[np.ndarray]):
    """Audio -> Whisper's input: log-mel spectrograms padded to 30 s.

    Returns (features, attention_mask). features has shape (batch, 80, 3000):
    80 frequency bands x 3000 time frames (100 frames per second).
    """
    out = processor.feature_extractor(audios, sampling_rate=SAMPLE_RATE,
                                      return_tensors="pt", return_attention_mask=True)
    feats = out.input_features.to(model.device, dtype=model.dtype)
    return feats, out.attention_mask.to(model.device)


def detect_languages(model, feats) -> list[str]:
    """Which language would Whisper pick for each clip? ("en", "es", ...)

    This is exactly the step Whisper's auto mode runs before transcribing:
    give the decoder only <|startoftranscript|>, look at its prediction for
    the NEXT token, and take the most likely of the ~100 language tokens.
    We run it ourselves because this version of transformers strips the
    language token from generate()'s output, so we can't read it back there.
    """
    import torch

    lang_to_id = model.generation_config.lang_to_id      # {"<|en|>": 50259, ...}
    codes = [tok.strip("<|>") for tok in lang_to_id]     # "<|en|>" -> "en"
    lang_ids = torch.tensor(list(lang_to_id.values()), device=feats.device)
    sot = model.generation_config.decoder_start_token_id  # <|startoftranscript|>
    decoder_in = torch.full((feats.shape[0], 1), sot, dtype=torch.long, device=feats.device)
    logits = model(input_features=feats, decoder_input_ids=decoder_in).logits[:, -1, :]
    best = logits[:, lang_ids].argmax(dim=-1).tolist()   # best language token per clip
    return [codes[b] for b in best]


def transcribe_batch(processor, model, audios: list[np.ndarray],
                     language: str | None) -> list[dict]:
    """Run Whisper on a few clips at once. One result dict per clip:

        hyp_raw         Whisper's transcript (plain text, before normalizing)
        language_token  the language token the transcript was decoded with:
                        the forced one ("en"/"es"), or in auto mode the one
                        Whisper detected
        detected_lang   auto mode only: the detected language ("" if forced)
        n_text_tokens   how many ordinary text tokens it wrote (to spot loops)

    Decoding is greedy (num_beams=1, no sampling): at each step Whisper
    picks its single most likely next token. Deterministic and fast.
    """
    feats, attention_mask = audio_features(processor, model, audios)

    kwargs = dict(task="transcribe", max_new_tokens=MAX_NEW_TOKENS,
                  do_sample=False, num_beams=1, attention_mask=attention_mask)
    if language is not None:
        kwargs["language"] = language       # force <|en|> or <|es|>
        detected = [""] * len(audios)
    else:
        detected = detect_languages(model, feats)   # what auto mode will pick
    ids = model.generate(feats, **kwargs)   # token IDs, shape (batch, length)

    # Token IDs -> text, without special tokens like <|endoftext|>.
    # clean_up_tokenization_spaces=False: Whisper's tokenizer already spaces
    # words correctly; the "cleanup" would only damage it (and warn about it).
    text = processor.batch_decode(ids, skip_special_tokens=True,
                                  clean_up_tokenization_spaces=False)

    # Ordinary text tokens have IDs below the end-of-text token; everything
    # from there up is special (<|en|>, <|transcribe|>, ...) or padding.
    eot = processor.tokenizer.eos_token_id
    return [{
        "hyp_raw": t.strip(),
        "language_token": language if language is not None else d,
        "detected_lang": d,
        "n_text_tokens": int((seq < eot).sum()),
    } for t, d, seq in zip(text, detected, ids)]


def cache_path(cache_dir: Path, condition: str) -> Path:
    """Where one condition's transcripts are cached, e.g. hyps_whisper-small_auto.csv."""
    return Path(cache_dir) / f"hyps_{MODEL_NAME}_{condition}.csv"


def load_hyps(cache_dir: Path, condition: str) -> pd.DataFrame:
    """Read a condition's cached transcripts (empty table if none yet).

    keep_default_na=False: otherwise pandas turns an empty transcript ""
    (and words like "NA") into NaN.
    """
    path = cache_path(cache_dir, condition)
    if not path.exists():
        return pd.DataFrame(columns=["filename", "utterance_id", "condition", "hyp_raw",
                                     "language_token", "detected_lang", "n_text_tokens"])
    df = pd.read_csv(path, keep_default_na=False)
    # Files started by the first (pre-Nov 27 evening) code have a "prefix"
    # column where newer rows hold the language token (same position).
    return df.rename(columns={"prefix": "language_token"})


def _drop_old_auto_rows(cache_dir: Path) -> None:
    """Remove auto-condition rows written by the first version of this code.

    That version couldn't record which language auto mode detected (the
    field is empty), and it decoded slightly differently (no attention
    mask; a text "cleanup" step that can change spacing around apostrophes).
    So those rows are deleted from the cache file, and run_condition then
    transcribes them again with the current code, like any missing row.
    The file is rewritten with the current column names.
    """
    path = cache_path(cache_dir, "auto")
    if not path.exists():
        return
    df = load_hyps(cache_dir, "auto")
    old = df["detected_lang"] == ""
    if old.any():
        print(f"[auto] {old.sum()} rows from the old code (no detected language): "
              "removing them so they get transcribed again")
        df[~old].to_csv(path, index=False)


def token_consistency(hyps: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Check, on EVERY utterance, that forcing a language token works as we think.

    Logic: in auto mode Whisper first picks a language, then decodes exactly
    as if that language had been forced. So wherever auto detected English,
    its transcript should be IDENTICAL to the forced-<|en|> transcript of the
    same clip, and wherever it detected Spanish, identical to forced <|es|>.
    (The smoke test checked this on 5 synthetic clips; this checks all of ours.)

    hyps: {"auto": table, "en": table, "es": table} as returned by run_condition.
    Returns one row per detected language: how many utterances, how many
    have an identical forced transcript, and the match rate. Utterances where
    auto picked some other language (e.g. Portuguese) have nothing to
    compare with; they're counted in their own row with match_rate NaN.

    A match rate near 100% = forcing does what we say it does. A few
    mismatches can be harmless: half-precision (fp16) arithmetic on the GPU
    can differ in the last decimal depending on which clips share a batch,
    and very rarely that flips a word. Many mismatches = something's wrong.
    """
    key = ["filename", "utterance_id"]
    auto = hyps["auto"][key + ["detected_lang", "hyp_raw"]]
    rows = []
    for lang, g in auto.groupby("detected_lang"):
        row = {"detected_lang": lang, "n_utterances": len(g)}
        if lang in hyps:   # a forced run with this language exists
            forced = hyps[lang][key + ["hyp_raw"]].rename(columns={"hyp_raw": "hyp_forced"})
            m = g.merge(forced, on=key, how="inner")
            same = (m["hyp_raw"] == m["hyp_forced"])
            row.update(n_compared=len(m), n_identical=int(same.sum()),
                       match_rate=same.mean() if len(m) else float("nan"))
        else:
            row.update(n_compared=0, n_identical=0, match_rate=float("nan"))
        rows.append(row)
    return pd.DataFrame(rows).sort_values("n_utterances", ascending=False).reset_index(drop=True)


def run_condition(utt_df: pd.DataFrame, condition: str, processor, model,
                  cache_dir: Path, batch_size: int = 16) -> pd.DataFrame:
    """Transcribe every included utterance under one condition, with caching.

    Skips utterances already in the cache file, transcribes the rest in
    batches, and appends each finished batch to the cache right away (so a
    disconnect loses at most one batch). Returns the full cached table.
    """
    from tqdm.auto import tqdm

    language = CONDITIONS[condition]
    path = cache_path(cache_dir, condition)
    if condition == "auto":
        _drop_old_auto_rows(cache_dir)   # leftovers from the first, interrupted run

    todo = utt_df.loc[utt_df["excluded"] == "", ["filename", "utterance_id", "audio_path"]]
    done = load_hyps(cache_dir, condition)
    done_keys = set(zip(done["filename"], done["utterance_id"].astype(int)))
    is_done = [(f, int(u)) in done_keys for f, u in zip(todo["filename"], todo["utterance_id"])]
    todo = todo[~np.array(is_done, dtype=bool)]
    print(f"[{condition}] {len(done_keys)} cached, {len(todo)} to transcribe")

    for start in tqdm(range(0, len(todo), batch_size), desc=f"whisper {condition}"):
        batch = todo.iloc[start:start + batch_size]
        results = transcribe_batch(processor, model, load_clips(list(batch["audio_path"])), language)
        out = pd.DataFrame(results)
        out.insert(0, "condition", condition)
        out.insert(0, "utterance_id", batch["utterance_id"].to_numpy())
        out.insert(0, "filename", batch["filename"].to_numpy())
        out.to_csv(path, mode="a", header=not path.exists(), index=False)

    return load_hyps(cache_dir, condition)
