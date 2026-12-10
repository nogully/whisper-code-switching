"""Phase 0: load the Bangor Miami corpus into one table, one row per utterance.

Kept deliberately plain (plain pandas loops, no classes) so it's easy to
read top to bottom in the notebook. Each function does one step of the
pipeline, in the same order as the notebook.

The overall flow (see notebooks/00_setup_and_data.ipynb):
    -  download_corpus()           -- get the files from BangorTalk if they aren't there yet
    0. rank_recordings()           -- pick the 3-5 most switch-heavy recordings
    1. inspect_cha()               -- eyeball one real file before trusting anything
    2. parse_cha() / load_word_tags()-- read the transcripts and word-level tags
    3. check_utterance_alignment() -- confirm both sources number utterances the same way
    4. build_utterance_table()     -- one row per utterance: normalized words,
                                      language tags, switch adjacency, exclusions
    5. cut_clips()                 -- cut each included utterance's audio clip
    6. summarize_phase0()          -- the Phase 0 report (counts per recording)
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.normalize import normalize

# langid values that mean "indeterminate" -- in both the English and Spanish
# dictionaries (eng&spa), or mixed at the morpheme level, e.g. a Spanish name
# plus an English possessive "'s" (eng&spa+eng). Both are folded into
# "eng&spa" for word-level analysis; the raw langid stays in the word-tag data.
INDETERMINATE_TAGS = {"eng&spa", "eng&spa+eng"}

# langid used for punctuation rows (every word-tag file has one row per word
# INCLUDING punctuation). These get dropped from reference word lists.
PUNCTUATION_TAG = "999"

# Whisper can only see at most 30 seconds of audio at once.
MAX_UTTERANCE_SECONDS = 30.0
SAMPLE_RATE = 16000

# CHAT media bullet: \x15<start_ms>_<end_ms>\x15 at the end of a main tier.
BULLET_RE = re.compile(r"\x15(\d+)_(\d+)\x15")


# ---------------------------------------------------------------------------
# Getting the corpus (free download from BangorTalk, GPLv3)
# ---------------------------------------------------------------------------

# Transcripts and word-tag files come as two archives covering all 56 Miami
# recordings (about 2-3 MB each); audio is one mp3 per recording (24-31 MB).
CHATS_URL = "https://bangortalk.org.uk/downloads/miami_chats.tar.gz"
WORD_TAGS_URL = "https://bangortalk.org.uk/downloads/miami_tsvs.tar.gz"
AUDIO_URL = "https://bangortalk.bangor.ac.uk/{name}.mp3"


def extract_named(archive: Path, dest: Path, keep) -> list[str]:
    """Copy the files in a .tar.gz archive whose file name passes keep(name)
    into dest, without the archive's folders (miami/sastre9.cha ->
    dest/sastre9.cha). Files already in dest are left alone.

    Reads each file's bytes and writes them under its bare name, instead of
    tar.extract(), so an odd path inside the archive (like ../x) can't write
    outside dest. Returns the names written.
    """
    import tarfile

    dest.mkdir(parents=True, exist_ok=True)
    written = []
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar.getmembers():
            name = Path(member.name).name
            if not member.isfile() or not keep(name) or (dest / name).exists():
                continue
            (dest / name).write_bytes(tar.extractfile(member).read())
            written.append(name)
    return written


def download_corpus(data_dir: Path, recordings: list[str]) -> pd.DataFrame:
    """Download whatever is missing of the corpus files we need into data_dir:

        chat/<name>.cha          transcript, for each recording
        word_level_tsvs/         ALL word-tag files (*_cgwords.tsv): the
                                 ranking in notebook 00 compares every recording
        audios/<name>.mp3        audio, for each recording

    Anything already there is skipped, so running it again costs nothing.
    Returns one row per recording saying, for each file, "downloaded" or
    "already there".
    """
    import tempfile
    import urllib.request

    chat_dir = data_dir / "chat"
    tags_dir = data_dir / "word_level_tsvs"
    audio_dir = data_dir / "audios"
    new: set[str] = set()

    def fetch_archive(url: str, dest: Path, keep) -> None:
        # Download to a temporary folder, copy out the wanted files, and let
        # the temporary folder (with the archive) be deleted.
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "archive.tar.gz"
            urllib.request.urlretrieve(url, archive)
            new.update(extract_named(archive, dest, keep))

    wanted_cha = {f"{r}.cha" for r in recordings}
    if any(not (chat_dir / n).exists() for n in wanted_cha):
        fetch_archive(CHATS_URL, chat_dir, lambda n: n in wanted_cha)
    if any(not (tags_dir / f"{r}_cgwords.tsv").exists() for r in recordings):
        fetch_archive(WORD_TAGS_URL, tags_dir, lambda n: n.endswith("_cgwords.tsv"))

    audio_dir.mkdir(parents=True, exist_ok=True)
    for r in recordings:
        target = audio_dir / f"{r}.mp3"
        if not target.exists():
            # Save under a temporary name first, so an interrupted download
            # doesn't leave a half file that looks finished next time.
            part = target.with_suffix(".mp3.part")
            urllib.request.urlretrieve(AUDIO_URL.format(name=r), part)
            part.rename(target)
            new.add(target.name)

    def status(name: str) -> str:
        return "downloaded" if name in new else "already there"

    return pd.DataFrame([
        {"recording": r, "chat": status(f"{r}.cha"),
         "word_tags": status(f"{r}_cgwords.tsv"), "audio": status(f"{r}.mp3")}
        for r in recordings
    ])


# ---------------------------------------------------------------------------
# Word-tag files (`*_cgwords.tsv`: one row per word, language tag + gloss)
# ---------------------------------------------------------------------------

def load_word_tags(path: Path) -> pd.DataFrame:
    """Load one `*_cgwords.tsv` file.

    dtype=str + keep_default_na=False + quoting=3 (QUOTE_NONE): without
    these, pandas parses langid "999" as a number and turns empty strings
    into NaN, which breaks the filtering below.
    """
    df = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False, quoting=3)

    # Some word-tag exports end with a trailing summary line like
    # "(7590 rows)" that has every column blank except one. Drop any row
    # whose utterance_id isn't actually a number.
    df = df[df["utterance_id"].str.isdigit()].copy()

    df["utterance_id"] = df["utterance_id"].astype(int)
    df["location"] = df["location"].astype(int)
    return df


def load_all_word_tags(word_tags_dir: Path, filenames: list[str] | None = None) -> pd.DataFrame:
    """Load and concatenate `*_cgwords.tsv` files (all of them, or just `filenames`)."""
    paths = sorted(Path(word_tags_dir).glob("*_cgwords.tsv"))
    if filenames is not None:
        paths = [p for p in paths if p.name[: -len("_cgwords.tsv")] in set(filenames)]
    return pd.concat([load_word_tags(p) for p in paths], ignore_index=True)


# ---------------------------------------------------------------------------
# Step 0: choose recordings
# ---------------------------------------------------------------------------

def rank_recordings(words_df: pd.DataFrame) -> pd.DataFrame:
    """One row per recording, sorted by number of mixed utterances (most first).

    Uses the word-tag files only, so it can run before any audio is
    downloaded. "Mixed" = the utterance has at least one eng AND one spa word
    (indeterminate words don't count either way).
    """
    n_utt = words_df.groupby("filename")["utterance_id"].nunique().rename("n_utterances")

    w = words_df[words_df["langid"].isin(["eng", "spa"])]
    per_utt = (
        w.groupby(["filename", "utterance_id"])["langid"]
        .value_counts().unstack(fill_value=0)
        .reindex(columns=["eng", "spa"], fill_value=0)
    )
    per_utt["is_mixed"] = (per_utt["eng"] > 0) & (per_utt["spa"] > 0)

    per_rec = per_utt.groupby("filename").agg(
        n_mixed=("is_mixed", "sum"), n_eng_words=("eng", "sum"), n_spa_words=("spa", "sum"),
    )
    out = per_rec.join(n_utt, how="right").fillna(0)
    out["pct_mixed"] = out["n_mixed"] / out["n_utterances"]
    out["pct_spa_words"] = out["n_spa_words"] / (out["n_eng_words"] + out["n_spa_words"])
    return out.sort_values("n_mixed", ascending=False).reset_index()


# ---------------------------------------------------------------------------
# Steps 1-2: CHAT transcripts (utterance-level text, speaker, time marks)
# ---------------------------------------------------------------------------

def read_main_tiers(path: Path) -> pd.DataFrame:
    """Read the main tiers (lines starting with `*SPK:`) straight from the file.

    Our own small CHAT reader. (pylangacq's newer versions refuse a whole
    file if any line breaks the current CHAT standard -- e.g. the old
    `@Font:` header in the Miami files -- so we don't use it.)

    What it does:
      - keeps only main tiers `*SPK:\\t...`; skips headers (`@...`) and
        dependent tiers (`%...`)
      - joins continuation lines (lines starting with a tab) onto their tier
      - pulls the time marks out of the \\x15start_end\\x15 media bullet
    Columns: speaker, start_ms, end_ms, raw (the tier text, bullet removed).
    The raw text still has CHAT markup; normalize() strips it later.
    """
    tiers, current = [], None
    # utf-8-sig: also strips a byte-order mark at the start of the file, if any
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        if line.startswith("*"):
            tiers.append(line)
            current = "main"
        elif line.startswith(("%", "@")):
            current = "other"
        elif line.startswith("\t") and current == "main":
            tiers[-1] += " " + line.strip()

    rows = []
    for tier in tiers:
        speaker, _, text = tier[1:].partition(":")
        m = BULLET_RE.search(text)
        rows.append({
            "speaker": speaker.strip(),
            "start_ms": int(m.group(1)) if m else None,
            "end_ms": int(m.group(2)) if m else None,
            "raw": BULLET_RE.sub(" ", text).strip(),
        })
    return pd.DataFrame(rows)


def inspect_cha(path: Path, n: int = 5) -> None:
    """Print a short check of one .cha file: does it have time bullets?

    The plan was to verify the CHAT format on the first file before
    trusting anything downstream -- this is that check. Prints the number of
    main tiers, how many carry a time bullet, the speaker codes, and the
    first n tiers with their time marks.
    """
    raw = read_main_tiers(path)
    n_bullets = raw["start_ms"].notna().sum()
    print(f"{Path(path).name}: {len(raw)} main tiers, {n_bullets} with a time bullet "
          f"({n_bullets / max(len(raw), 1):.0%})")
    print("speakers:", raw["speaker"].value_counts().to_dict(), "\n")

    for i, r in raw.head(n).iterrows():
        marks = (int(r.start_ms), int(r.end_ms)) if pd.notna(r.start_ms) else None
        print(f"  {i + 1}. speaker={r.speaker!r}  time_marks={marks}  text={r.raw!r}")


def parse_cha(path: Path) -> pd.DataFrame:
    """Parse one .cha file into one row per utterance.

    Columns: filename, utterance_id, speaker, start_ms, end_ms, text.

    `utterance_id` is the 1-based position of the main tier in the file.
    check_utterance_alignment() tests whether that matches the word-tag
    files' own utterance_id -- confirm it does before relying on the join.
    `text` still contains CHAT markup; it's only used for that check (after
    normalize()). The scored reference words come from the word-tag file.
    """
    raw = read_main_tiers(path)
    df = pd.DataFrame({
        "filename": Path(path).stem,
        "utterance_id": range(1, len(raw) + 1),
        "speaker": raw["speaker"],
        "start_ms": pd.to_numeric(raw["start_ms"]).astype("Int64"),
        "end_ms": pd.to_numeric(raw["end_ms"]).astype("Int64"),
        "text": raw["raw"],
    })
    return df


def parse_all_cha(chat_dir: Path, filenames: list[str]) -> pd.DataFrame:
    """Parse and concatenate the .cha files for the chosen recordings."""
    return pd.concat([parse_cha(Path(chat_dir) / f"{f}.cha") for f in filenames],
                     ignore_index=True)


# ---------------------------------------------------------------------------
# Step 3: confirm the two sources agree on utterance numbering
# ---------------------------------------------------------------------------

def _word_tags_text(words_df: pd.DataFrame) -> pd.Series:
    """Normalized word string per (filename, utterance_id) from word-tag rows."""
    w = words_df[words_df["langid"] != PUNCTUATION_TAG]
    w = w.sort_values(["filename", "utterance_id", "location"])
    return w.groupby(["filename", "utterance_id"])["surface"].apply(
        lambda s: normalize(" ".join(s)))


def check_utterance_alignment(cha_df: pd.DataFrame, words_df: pd.DataFrame) -> pd.DataFrame:
    """Per recording, compare .cha utterance numbering to the word-tag files' utterance_id.

    Two checks, because matching ID sets alone would pass an off-by-one shift:
      - ids_match: the same set of utterance numbers on both sides
                   (the word-tag file may legitimately lack utterances with no words)
      - text_match_rate: among utterances numbered on both sides, the
                   fraction whose normalized words are identical. Near 1 is
                   good; near 0 means the numbering is shifted.
    Returns a report table rather than raising, so every recording is checked.
    """
    cha_text = cha_df.set_index(["filename", "utterance_id"])["text"].map(normalize)
    cg_text = _word_tags_text(words_df)

    rows = []
    for filename in sorted(set(cha_df["filename"]) | set(words_df["filename"])):
        c = cha_text[cha_text.index.get_level_values(0) == filename]
        g = cg_text[cg_text.index.get_level_values(0) == filename]
        shared = c.index.intersection(g.index)
        rows.append({
            "filename": filename,
            "n_cha_utterances": len(c),
            "n_tagged_utterances": len(g),
            "tagged_ids_missing_from_cha": len(g.index.difference(c.index)),
            "text_match_rate": (c.loc[shared] == g.loc[shared]).mean() if len(shared) else np.nan,
        })
    return pd.DataFrame(rows)


def alignment_mismatches(cha_df: pd.DataFrame, words_df: pd.DataFrame,
                         filename: str, n: int = 5) -> pd.DataFrame:
    """First n utterances of one recording whose .cha and word-tag words differ.

    For debugging a low text_match_rate. Prints transcript text, so keep n
    small and don't share the output.
    """
    c = cha_df[cha_df["filename"] == filename].set_index("utterance_id")["text"].map(normalize)
    g = _word_tags_text(words_df[words_df["filename"] == filename]).droplevel(0)
    both = pd.DataFrame({"cha": c, "word_tags": g}).dropna()
    return both[both["cha"] != both["word_tags"]].head(n)


# ---------------------------------------------------------------------------
# Step 4: one row per utterance
# ---------------------------------------------------------------------------

def mark_switch_adjacent(langs: list[str]) -> list[bool]:
    """For one utterance's word tags, flag the switch-adjacent words.

    Switch-adjacent: an eng or spa word whose NEAREST eng/spa neighbour (on
    either side) carries the OTHER tag. Indeterminate words are skipped when
    looking for neighbours, so "eng eng&spa spa" flags the eng and the spa,
    and indeterminate words themselves are never flagged.
    """
    flags = [False] * len(langs)
    idx = [i for i, lang in enumerate(langs) if lang in ("eng", "spa")]
    for a, b in zip(idx, idx[1:]):
        if langs[a] != langs[b]:
            flags[a] = flags[b] = True
    return flags


def mark_switch_side(langs: list[str]) -> list[str]:
    """For one utterance's word tags, say WHICH SIDE of a switch each word is on.

        "before"  the last eng/spa word before a switch
        "after"   the first eng/spa word after a switch
        "both"    a word that is both, i.e. a one-word stretch between two
                  switches (the eng in "spa eng spa")
        ""        not next to a switch

    Same rules as mark_switch_adjacent (indeterminate words skipped, never
    labelled), so a word is switch-adjacent exactly when its side isn't "".
    Why it matters: if Whisper's decoder is pulled toward the language it was
    just writing, "after" words should be harder than "before" words.
    """
    sides = [""] * len(langs)
    idx = [i for i, lang in enumerate(langs) if lang in ("eng", "spa")]
    # Walk the eng/spa words left to right; each switch is between a and b.
    for a, b in zip(idx, idx[1:]):
        if langs[a] != langs[b]:
            # a ends the old language. If a also STARTED a stretch (it was
            # the "after" of the previous switch), it's both.
            sides[a] = "both" if sides[a] == "after" else "before"
            sides[b] = "after"
    return sides


def _exclusion_reason(start_ms, end_ms, n_words: int) -> str:
    """Why an utterance can't be scored ("" if it can). Reasons: see the README."""
    if pd.isna(start_ms) or pd.isna(end_ms):
        return "no_time_marks"
    if end_ms <= start_ms:
        return "bad_time_marks"
    if (end_ms - start_ms) / 1000.0 > MAX_UTTERANCE_SECONDS:
        return "too_long"
    if n_words == 0:
        return "empty_reference"
    return ""


MIN_OVERLAP_MS = 500


def add_overlap_flag(utt: pd.DataFrame, min_overlap_ms: int = MIN_OVERLAP_MS) -> pd.DataFrame:
    """Add `overlap`: True if the utterance shares at least `min_overlap_ms`
    of time with any other utterance in the same recording (any speaker).

    Why a minimum: transcribers' time marks for consecutive lines often
    touch by a few tens of ms (in sastre9, 28 ms and 99 ms), which is
    boundary jitter, not two people talking at once. 500 ms of shared time
    is real crosstalk. Kept, not dropped, so it can be filtered later.
    """
    utt = utt.copy()
    utt["overlap"] = False
    timed = utt.dropna(subset=["start_ms", "end_ms"])
    for _, g in timed.groupby("filename"):
        s = g["start_ms"].to_numpy(float)
        e = g["end_ms"].to_numpy(float)
        # shared time between every pair: min(ends) - max(starts)
        shared = np.minimum(e[:, None], e[None, :]) - np.maximum(s[:, None], s[None, :])
        ov = shared >= min_overlap_ms
        np.fill_diagonal(ov, False)
        utt.loc[g.index, "overlap"] = ov.any(axis=1)
    return utt


def _kept_words(g: pd.DataFrame) -> list[tuple[list[str], str, str]]:
    """One utterance's word-tag rows (punctuation already dropped) ->
    (normalized pieces, tag, raw surface) per word, leaving out words that
    normalize to nothing (fillers, xxx). Shared by build_utterance_table and
    ref_word_surfaces so the two always line up."""
    out = [(normalize(s).split(), lang, s) for s, lang in zip(g["surface"], g["lang"])]
    return [(pieces, lang, s) for pieces, lang, s in out if pieces]


def ref_word_surfaces(words_df: pd.DataFrame) -> dict[tuple[str, int], list[tuple[str, int]]]:
    """For every utterance, the RAW word-tag surface behind each reference
    word, in the same order as `ref_words` in the utterance table, as
    (surface, word_no) pairs. word_no numbers the word-tag words 0, 1, 2...
    within the utterance, so the two pieces of a split name like "Old_Navy"
    share one surface AND one word_no: switches are found on word-tag
    words, before names are split (Phase 0 step 4), so a recompute has to
    group the pieces back together.

    Why surfaces: normalizing lowercases everything, but the raw surface
    keeps information the robustness checks need: CHAT capitalizes proper
    names ("Miami"), and marks spelled-out letters with @l ("d@l").
    """
    words = words_df[words_df["langid"] != PUNCTUATION_TAG].copy()
    words["lang"] = words["langid"].where(~words["langid"].isin(INDETERMINATE_TAGS), "eng&spa")
    words = words.sort_values(["filename", "utterance_id", "location"])
    out = {}
    for key, g in words.groupby(["filename", "utterance_id"], sort=False):
        out[key] = [(s, n) for n, (pieces, _, s) in enumerate(_kept_words(g)) for _ in pieces]
    return out


def ref_word_punct_before(words_df: pd.DataFrame) -> dict[tuple[str, int], list[bool]]:
    """For every utterance, one True/False per reference word (same order as
    `ref_words`): was there a punctuation mark (a langid-999 row, e.g. a
    comma) in the transcript between the previous reference word and this one?

    Why: our references have no punctuation, but Whisper was trained on
    punctuated text. At a clause boundary it expects ", " or ". " plus a
    capital letter, so the word right after the boundary looks surprising
    for reasons that have nothing to do with language. This flag lets the
    surprisal analysis check results without those words.
    Words that normalize away (fillers) don't reset the flag, so
    "bueno , um so" marks "so". The second piece of a split name is False.
    """
    rows = words_df.sort_values(["filename", "utterance_id", "location"])
    out = {}
    for key, g in rows.groupby(["filename", "utterance_id"], sort=False):
        flags, seen = [], False
        for surface, langid in zip(g["surface"], g["langid"]):
            if langid == PUNCTUATION_TAG:
                seen = True
                continue
            pieces = normalize(surface).split()
            if not pieces:
                continue
            flags += [seen] + [False] * (len(pieces) - 1)
            seen = False
        out[key] = flags
    return out


def build_utterance_table(cha_df: pd.DataFrame, words_df: pd.DataFrame) -> pd.DataFrame:
    """Build the one-row-per-utterance table (Phase 0's main output).

    Every .cha utterance gets a row (excluded ones too, with a reason in
    `excluded`). The reference words come from the word-tag file, normalized ONE WORD
    AT A TIME, so each normalized word keeps its own language tag:
      - a word that normalizes to nothing (filler "um", "xxx") is dropped
      - a multiword name ("Old_Navy") becomes 2 words with the same tag
    Switch adjacency is computed after dropping the empty words and before
    splitting names (see mark_switch_adjacent).

    Only use this AFTER check_utterance_alignment() looks right.
    """
    words = words_df[words_df["langid"] != PUNCTUATION_TAG].copy()
    words["lang"] = words["langid"].where(~words["langid"].isin(INDETERMINATE_TAGS), "eng&spa")
    words = words.sort_values(["filename", "utterance_id", "location"])

    per_utt = {}
    for key, g in words.groupby(["filename", "utterance_id"], sort=False):
        # (normalized pieces, tag) per word-tag word, dropping words that vanish
        kept = [(pieces, lang) for pieces, lang, _ in _kept_words(g)]
        word_langs = [lang for _, lang in kept]  # one per word-tag word
        adj = mark_switch_adjacent(word_langs)
        side = mark_switch_side(word_langs)

        # Expand to normalized words: each piece inherits its word's labels.
        ref_words, ref_langs, switch_adjacent, switch_side = [], [], [], []
        for (pieces, lang), flag, sd in zip(kept, adj, side):
            ref_words += pieces
            ref_langs += [lang] * len(pieces)
            switch_adjacent += [flag] * len(pieces)
            switch_side += [sd] * len(pieces)
        per_utt[key] = (ref_words, ref_langs, switch_adjacent, switch_side, word_langs)

    rows = []
    for r in cha_df.itertuples(index=False):
        ref_words, ref_langs, switch_adjacent, switch_side, word_langs = per_utt.get(
            (r.filename, r.utterance_id), ([], [], [], [], []))
        # Counts are per word-tag word, so "Old_Navy" counts once, not twice.
        n_eng, n_spa = word_langs.count("eng"), word_langs.count("spa")
        rows.append({
            "filename": r.filename,
            "utterance_id": r.utterance_id,
            "speaker": r.speaker,
            "start_ms": r.start_ms,
            "end_ms": r.end_ms,
            "ref_words": ref_words,
            "ref_langs": ref_langs,
            "switch_adjacent": switch_adjacent,
            "switch_side": switch_side,
            "n_eng": n_eng,
            "n_spa": n_spa,
            "n_indet": word_langs.count("eng&spa"),
            "majority_lang": "spa" if n_spa > n_eng else "eng",
            "majority_tie": n_eng == n_spa,
            "is_mixed": n_eng > 0 and n_spa > 0,
            "excluded": _exclusion_reason(r.start_ms, r.end_ms, len(ref_words)),
        })
    utt = pd.DataFrame(rows)
    for col in ("start_ms", "end_ms"):
        utt[col] = utt[col].astype("Int64")
    return add_overlap_flag(utt)


# ---------------------------------------------------------------------------
# Step 5: cut audio clips
# ---------------------------------------------------------------------------

def clip_path(clip_dir: Path, filename: str, utterance_id: int) -> Path:
    """Where one utterance's clip lives, e.g. clips/maria1_0042.wav."""
    return Path(clip_dir) / f"{filename}_{utterance_id:04d}.wav"


def cut_clips(rec_df: pd.DataFrame, audio_path: Path, clip_dir: Path) -> pd.DataFrame:
    """Cut every included utterance of ONE recording into a 16 kHz mono wav.

    The mp3 is decoded once (not once per utterance -- that would be very
    slow) and only if some clip is missing; existing clips are reused.
    Returns a copy of rec_df with `audio_path` filled in for included rows.
    Utterances whose time marks run past the end of the audio get
    excluded = "beyond_audio" instead of a clip.
    """
    import librosa
    import soundfile as sf

    out = rec_df.copy()
    out["audio_path"] = None
    included = out[out["excluded"] == ""]
    missing = [i for i, r in included.iterrows()
               if not clip_path(clip_dir, r.filename, r.utterance_id).exists()]

    audio = None
    if missing:
        audio, _ = librosa.load(str(audio_path), sr=SAMPLE_RATE, mono=True)
        Path(clip_dir).mkdir(parents=True, exist_ok=True)

    for i, r in included.iterrows():
        p = clip_path(clip_dir, r.filename, r.utterance_id)
        if i in missing:
            a = int(r.start_ms) * SAMPLE_RATE // 1000
            b = int(r.end_ms) * SAMPLE_RATE // 1000
            if b > len(audio):
                out.at[i, "excluded"] = "beyond_audio"
                continue
            sf.write(str(p), audio[a:b], SAMPLE_RATE)
        out.at[i, "audio_path"] = str(p)
    return out


# ---------------------------------------------------------------------------
# Step 6: the Phase 0 report
# ---------------------------------------------------------------------------

def summarize_phase0(utt: pd.DataFrame) -> pd.DataFrame:
    """Print the phase 0 report and return per-recording counts as a table.

    Everything counts INCLUDED utterances only. The tag-by-switch table
    counts normalized words (Old_Navy = 2); the per-recording n_eng/n_spa
    count word-tag words (Old_Navy = 1).
    """
    inc = utt[utt["excluded"] == ""]
    print(f"Recordings: {utt['filename'].nunique()}")
    print(f"Utterances: {len(utt)} total, {len(inc)} included")
    print(f"Mixed utterances (included): {int(inc['is_mixed'].sum())} ({inc['is_mixed'].mean():.1%})")
    print(f"Majority-language ties (included, counted as eng): {int(inc['majority_tie'].sum())}")
    print(f"Overlapping utterances (included, kept): {int(inc['overlap'].sum())}")
    print()

    print("Excluded utterances by reason:")
    reasons = utt.loc[utt["excluded"] != "", "excluded"].value_counts()
    print(reasons.to_string() if len(reasons) else "  none")
    print()

    words = inc[["ref_langs", "switch_adjacent"]].explode(["ref_langs", "switch_adjacent"]).dropna()
    print("Words by tag (included), with switch-adjacent counts:")
    print(pd.crosstab(words["ref_langs"], words["switch_adjacent"].astype(bool),
                      margins=True).rename(columns={True: "switch_adj", False: "other"}).to_string())
    print()

    per_rec = inc.groupby("filename").agg(
        n_utterances=("utterance_id", "count"),
        n_mixed=("is_mixed", "sum"),
        n_eng=("n_eng", "sum"), n_spa=("n_spa", "sum"), n_indet=("n_indet", "sum"),
    )
    return per_rec
