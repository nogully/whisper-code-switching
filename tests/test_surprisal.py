"""Unit tests for src/surprisal.py, with a fake tokenizer and a fake model
(no Whisper download needed). Sentences are invented, not from the corpus.

Run with:  pytest tests/
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.surprisal import (_word_sums, pick_donors, surprisal_summary,
                           token_logprobs, word_tokens)

torch = pytest.importorskip("torch")


class FakeTokenizer:
    """Each word becomes one token per letter (IDs = letter codes), like a
    tiny sub-word tokenizer. The word "glue" is tokenized differently when
    it follows another word, to imitate a tokenization mismatch."""

    def encode(self, text, add_special_tokens=False):
        ids, words = [], text.split()
        for i, w in enumerate(words):
            if w == "glue" and i > 0:
                ids.append(999)           # merged differently in context
            else:
                ids.extend(ord(c) for c in w)
        return ids


def test_word_tokens_ok_and_mismatch():
    per_word, ok = word_tokens(FakeTokenizer(), ["ya", "tengo"])
    assert ok and per_word == [[ord("y"), ord("a")], [ord(c) for c in "tengo"]]
    _, ok = word_tokens(FakeTokenizer(), ["super", "glue"])
    assert not ok                      # reported and skipped, never mis-assigned


def test_word_sums():
    # tokens: [1, 2] [3] [4, 5, 6] -> word sums 3, 3, 15
    assert _word_sums(np.array([1., 2, 3, 4, 5, 6]), [[0, 0], [0], [0, 0, 0]]).tolist() == [3, 3, 15]


class FakeModel:
    """Predicts the NEXT decoder input token with high confidence: output at
    position i puts a big score on the token at position i+1. If our
    alignment of outputs to tokens were off by one, the correct tokens would
    get low probability."""
    V = 1000

    def __call__(self, input_features, decoder_input_ids):
        B, T = decoder_input_ids.shape
        logits = torch.zeros(B, T, self.V)
        for b in range(B):
            for i in range(T - 1):
                logits[b, i, decoder_input_ids[b, i + 1]] = 20.0
        return type("Out", (), {"logits": logits})()


def test_token_logprobs_alignment_and_padding():
    feats = torch.zeros(2, 80, 3000)
    prefixes = [[1, 2, 3, 4], [1, 5, 3, 4]]           # different language token
    seqs = [[10, 11, 12], [20]]                       # second one is padded
    lp = token_logprobs(FakeModel(), feats, prefixes, seqs, pad_id=0)
    assert [len(x) for x in lp] == [3, 1]
    # every reference token was the predicted one -> log p close to 0
    assert all((x > -0.01).all() for x in lp)


def test_pick_donors_other_recording_similar_length():
    targets = pd.DataFrame({"filename": ["a", "a"], "utterance_id": [1, 2],
                            "start_ms": [0, 0], "end_ms": [2000, 9000]})
    pool = pd.DataFrame({
        "filename": ["a", "b", "b", "c"], "utterance_id": [5, 1, 2, 1],
        "start_ms": [0, 0, 0, 0], "end_ms": [2000, 2100, 8800, 30000],
        "audio_path": ["a5", "b1", "b2", "c1"]})
    d = pick_donors(targets, pool, k=1)
    assert (d["donor_filename"] != "a").all()          # never the same recording
    assert d["donor_audio_path"].tolist() == ["b1", "b2"]   # closest durations
    assert d.equals(pick_donors(targets, pool, k=1))   # deterministic


def _toy_sw():
    """Two utterances; switch side and made-up surprisal/delta values."""
    return pd.DataFrame({
        "filename": ["r"] * 6, "utterance_id": [1, 1, 1, 2, 2, 2],
        "lang": ["eng", "eng", "spa", "spa", "spa", "eng"],
        "switch_side": ["", "before", "after", "", "before", "after"],
        "against_prefix": [False, False, True, False, False, True],
        "surprisal_real": [1.0, 2.0, 6.0, 1.0, 3.0, 5.0],
        "delta": [4.0, 3.0, 1.0, 4.0, 2.0, 1.0],
    })


def test_surprisal_summary_means_and_gaps():
    s = surprisal_summary(_toy_sw(), n_boot=50).set_index(["lang", "metric", "group"])
    # Spanish: after = 6, before = 3, other = 1
    assert s.loc[("spa", "surprisal_real", "after"), "value"] == 6.0
    assert s.loc[("spa", "surprisal_real", "after - before"), "value"] == 3.0
    assert s.loc[("spa", "delta", "after - other in mixed"), "value"] == -3.0
    # English: after = 5, before = 2 -> gap 3; 'both' has no words -> NaN
    assert s.loc[("eng", "surprisal_real", "after - before"), "value"] == 3.0
    assert s.loc[("eng", "surprisal_real", "both"), "n_words"] == 0
    assert np.isnan(s.loc[("eng", "surprisal_real", "both"), "value"])


def test_surprisal_summary_split_by_prefix():
    s = surprisal_summary(_toy_sw(), split_by_prefix=True, n_boot=50)
    s = s.set_index(["lang", "split", "metric", "group"])
    # the two "after" words are against the prefix; none match it
    assert s.loc[("spa", "against prefix", "surprisal_real", "after"), "n_words"] == 1
    assert s.loc[("spa", "matches prefix", "surprisal_real", "after"), "n_words"] == 0


def test_surprisal_summary_drops_utterance_initial_words():
    sw = _toy_sw().assign(utt_initial=[True, False, False, True, False, False])
    s = surprisal_summary(sw, n_boot=20).set_index(["lang", "metric", "group"])
    # the two "other" words were both utterance-initial -> no "other" words left
    assert s.loc[("eng", "surprisal_real", "other in mixed"), "n_words"] == 0
    assert s.loc[("spa", "surprisal_real", "other in mixed"), "n_words"] == 0
    assert s.loc[("spa", "surprisal_real", "after"), "n_words"] == 1


def _toy_sw_full():
    sw = _toy_sw()
    return sw.assign(word_idx=[0, 1, 2, 0, 1, 2], utt_initial=False,
                     ref_word=["we", "went", "pues", "y", "dije", "i"],
                     n_tokens=[1, 1, 2, 1, 1, 1])


def test_surprisal_robustness_variants():
    from src.surprisal import surprisal_robustness, robustness_counts
    sw = _toy_sw_full()
    punct = {("r", 1): [False, False, True], ("r", 2): [False, False, False]}
    r = surprisal_robustness(sw, punct, n_boot=20).set_index(["check", "lang", "metric", "group"])
    assert set(r.index.get_level_values("check")) == {
        "all words", "without i", "per token", "without after-punct"}
    # per token: "pues" has 2 tokens -> 6.0 / 2
    assert r.loc[("per token", "spa", "surprisal_real", "after"), "value"] == 3.0
    # without i: the only English "after" word was "i"
    assert r.loc[("without i", "eng", "surprisal_real", "after"), "n_words"] == 0
    # without after-punct: the only Spanish "after" word followed a comma
    assert r.loc[("without after-punct", "spa", "surprisal_real", "after"), "n_words"] == 0
    c = robustness_counts(sw, punct).set_index(["lang", "position"])
    assert c.loc[("eng", "after"), "n_i"] == 1 and c.loc[("spa", "after"), "n_after_punct"] == 1


def test_surprisal_robustness_catches_misaligned_flags():
    from src.surprisal import surprisal_robustness
    punct = {("r", 1): [False, False], ("r", 2): [False, False, False]}   # one short
    with pytest.raises(ValueError):
        surprisal_robustness(_toy_sw_full(), punct, n_boot=5)


def test_retag_surprisal_removes_fake_switch():
    # Invented: "pues que bueno" with "que" mistagged eng (prefix es), plus
    # a real switch in utterance 2.
    from src.surprisal import retag_surprisal, surprisal_robustness
    sw = pd.DataFrame({
        "filename": ["r"] * 6, "utterance_id": [1, 1, 1, 2, 2, 2], "word_idx": [0, 1, 2, 0, 1, 2],
        "ref_word": ["pues", "que", "bueno", "dije", "the", "thing"],
        "lang": ["spa", "eng", "spa", "spa", "eng", "eng"],
        "switch_side": ["before", "both", "after", "before", "after", ""],
        "prefix_lang": ["es"] * 6, "against_prefix": [False, True, False, False, True, True],
        "utt_initial": [True, False, False, True, False, False], "n_tokens": [1] * 6,
        "surprisal_real": [1.0, 5.0, 4.0, 1.0, 6.0, 2.0], "delta": [1.0] * 6})
    surfaces = {("r", 1): [("pues", 0), ("que", 1), ("bueno", 2)],
                ("r", 2): [("dije", 0), ("the", 1), ("thing", 2)]}
    fixed = retag_surprisal(sw, surfaces)
    # utterance 1 is no longer mixed -> dropped; utterance 2 untouched
    assert set(fixed.utterance_id) == {2}
    assert list(fixed.switch_side) == ["before", "after", ""]
    assert list(fixed.against_prefix) == [False, True, True]
    punct = {("r", 1): [False] * 3, ("r", 2): [False] * 3}
    r = surprisal_robustness(sw, punct, surfaces=surfaces, n_boot=10)
    assert "suspect tags fixed" in set(r.check)
