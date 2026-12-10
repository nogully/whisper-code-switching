"""Unit tests for src/metrics.py, on tiny made-up utterances (no Whisper needed).

Run with:  pytest tests/
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.metrics import align_utterance, guess_lang, score_condition, summarize


def test_align_correct_sub_deletion_insertion():
    # ref:  fuimos a la tienda
    # hyp:  fuimos to la tienda ayer   -> a=sub(to), +1 insertion (ayer)
    out, hyp, n_ins = align_utterance(["fuimos", "a", "la", "tienda"], "fuimos to la tienda ayer")
    assert out == ["correct", "sub", "correct", "correct"]
    assert hyp == ["fuimos", "to", "la", "tienda"]
    assert n_ins == 1


def test_align_deletion():
    out, hyp, n_ins = align_utterance(["the", "blue", "car"], "the car")
    assert out == ["correct", "deletion", "correct"]
    assert hyp == ["the", "", "car"]
    assert n_ins == 0


def test_align_empty_hypothesis_all_deleted():
    out, hyp, n_ins = align_utterance(["hola", "amigo"], "")
    assert out == ["deletion", "deletion"] and hyp == ["", ""] and n_ins == 0


def test_guess_lang():
    assert guess_lang("the") == "eng"
    assert guess_lang("tienda") == "spa"
    assert guess_lang("no") == "both"          # common in both languages
    assert guess_lang("zxqvw") == "unknown"


def _toy():
    """Two made-up utterances (NOT from the corpus -- no real transcript text
    in the repo), one mixed. Words: ref_langs + switch flags as in Phase 0."""
    utt = pd.DataFrame([
        {"filename": "rec", "utterance_id": 1, "excluded": "", "is_mixed": True,
         "ref_words": ["well", "ya", "tengo", "un", "ticket"],
         "ref_langs": ["eng", "spa", "spa", "spa", "eng"],
         "switch_adjacent": [True, True, False, True, True],
         "switch_side": ["before", "after", "", "before", "after"]},
        {"filename": "rec", "utterance_id": 2, "excluded": "", "is_mixed": False,
         "ref_words": ["we", "like", "the", "new", "park"],
         "ref_langs": ["eng"] * 5, "switch_adjacent": [False] * 5, "switch_side": [""] * 5},
        {"filename": "rec", "utterance_id": 3, "excluded": "empty_reference", "is_mixed": False,
         "ref_words": [], "ref_langs": [], "switch_adjacent": [], "switch_side": []},
    ])
    hyps = pd.DataFrame([
        # "ticket" -> "boleto" (a Spanish word for an English one = confusion)
        {"filename": "rec", "utterance_id": 1, "condition": "auto",
         "hyp_raw": "Well, ya tengo un boleto.", "language_token": "es", "detected_lang": "es", "n_text_tokens": 8},
        {"filename": "rec", "utterance_id": 2, "condition": "auto",
         "hyp_raw": "We like the new park.", "language_token": "en", "detected_lang": "en", "n_text_tokens": 6},
    ])
    return utt, hyps


def test_score_condition_outcomes_and_sub_type():
    utt, hyps = _toy()
    words, utts = score_condition(utt, hyps)
    assert len(utts) == 2                      # the excluded utterance isn't scored
    w1 = words[words.utterance_id == 1]
    assert list(w1.outcome) == ["correct"] * 4 + ["sub"]
    assert w1.iloc[4].hyp_word == "boleto" and w1.iloc[4].sub_type == "confusion"
    assert w1.iloc[4].word_before == "un" and w1.iloc[4].word_after == ""
    assert (words[words.utterance_id == 2].outcome == "correct").all()
    assert list(w1.switch_side) == ["before", "after", "", "before", "after"]


def test_summarize_rates_and_gap():
    utt, hyps = _toy()
    words, utts = score_condition(utt, hyps)
    s = summarize(words, utts, n_boot=200).set_index("group")
    # 1 error out of 10 words, no insertions
    assert np.isclose(s.loc["WER (incl. insertions)", "rate"], 0.1)
    # switch-adjacent: well, ya, un, ticket -> 1 error / 4
    assert np.isclose(s.loc["switch-adjacent", "rate"], 0.25)
    assert s.loc["switch-adjacent", "n_words"] == 4
    # other eng/spa words: tengo + 5 English -> 0 / 6
    assert np.isclose(s.loc["other (eng/spa)", "rate"], 0.0)
    assert np.isclose(s.loc["GAP switch-adjacent - other", "rate"], 0.25)
    assert s.loc["switch-adjacent", "ci_low"] <= 0.25 <= s.loc["switch-adjacent", "ci_high"]


def test_overlap_robustness_drops_overlapping_utterances():
    from src.metrics import overlap_robustness
    utt, hyps = _toy()
    utt["overlap"] = [True, False, False]     # the mixed utterance (with the error) overlaps
    words, utts = score_condition(utt, hyps)
    assert words[words.utterance_id == 1].overlap.all()
    r = overlap_robustness(words, utts, n_boot=100).set_index(["subset", "group"])
    assert np.isclose(r.loc[("all utterances", "WER (incl. insertions)"), "rate"], 0.1)
    # without utterance 1, only the 5 correct English words remain
    assert np.isclose(r.loc[("no overlap", "WER (incl. insertions)"), "rate"], 0.0)
    assert r.loc[("no overlap", "WER (incl. insertions)"), "n_words"] == 5


def test_score_condition_needs_switch_side():
    # An utterance table built before switch_side existed must fail loudly.
    import pytest
    utt, hyps = _toy()
    with pytest.raises(ValueError, match="switch_side"):
        score_condition(utt.drop(columns="switch_side"), hyps)


def test_switch_side_summary_rates_and_gaps():
    # Toy utterance 1: well(eng,before) ya(spa,after) tengo(spa,"") un(spa,before) ticket(eng,after)
    # Only "ticket" is wrong (-> "boleto"): an English "after" word.
    from src.metrics import switch_side_summary
    utt, hyps = _toy()
    words, utts = score_condition(utt, hyps)
    sides, inter = switch_side_summary(words, utts, n_boot=100)
    s = sides.set_index(["condition", "lang", "group"])
    # English: after = ticket (1/1 wrong), before = well (0/1)
    assert np.isclose(s.loc[("auto", "eng", "after"), "rate"], 1.0)
    assert np.isclose(s.loc[("auto", "eng", "before"), "rate"], 0.0)
    assert np.isclose(s.loc[("auto", "eng", "after - before"), "rate"], 1.0)
    # English "other" = the 5 words of utterance 2, all correct
    assert s.loc[("auto", "eng", "other"), "n_words"] == 5
    # Pooled eng/spa: after = ya, ticket (1/2); before = well, un (0/2)
    assert np.isclose(s.loc[("auto", "eng/spa", "after"), "rate"], 0.5)
    assert np.isclose(s.loc[("auto", "eng/spa", "after - before"), "rate"], 0.5)
    # No one-word stretches here: "both" has no words, so its rate is NaN
    assert s.loc[("auto", "eng/spa", "both"), "n_words"] == 0
    assert np.isnan(s.loc[("auto", "eng/spa", "both"), "rate"])
    # Only one condition -> no interaction rows
    assert len(inter) == 0


def test_switch_side_interaction_wrong_token_widens_gap():
    # Add a forced-English run where the Spanish "after" word "ya" also goes
    # wrong (-> "yeah"). The Spanish after - other gap goes from 0 (auto) to
    # 1 (en), and <|en|> is the WRONG token for Spanish words.
    from src.metrics import switch_side_summary
    utt, hyps = _toy()
    en = hyps.assign(condition="en", language_token="en", detected_lang="")
    en.loc[en.utterance_id == 1, "hyp_raw"] = "Well, yeah tengo un boleto."
    # score each condition separately, as the notebook does
    parts = [score_condition(utt, h) for h in (hyps, en)]
    words = pd.concat([p[0] for p in parts], ignore_index=True)
    utts = pd.concat([p[1] for p in parts], ignore_index=True)
    sides, inter = switch_side_summary(words, utts, n_boot=100)
    i = inter[inter.baseline == "auto"].set_index(["condition", "lang", "gap"])
    row = i.loc[("en", "spa", "after - other")]
    assert row.token == "wrong"
    assert np.isclose(row.gap_baseline, 0.0) and np.isclose(row.gap_forced, 1.0)
    assert np.isclose(row.change, 1.0)
    # English words under <|en|>: the right token, and nothing changed
    assert i.loc[("en", "eng", "after - other")].token == "right"
    assert np.isclose(i.loc[("en", "eng", "after - other")].change, 0.0)


def test_switch_side_token_right_wrong_labels():
    # Each forced token is "right" for its own language, "wrong" for the other.
    from src.metrics import switch_side_summary
    utt, hyps = _toy()
    parts = [score_condition(utt, hyps.assign(condition=c)) for c in ("auto", "en", "es")]
    words = pd.concat([p[0] for p in parts], ignore_index=True)
    utts = pd.concat([p[1] for p in parts], ignore_index=True)
    _, inter = switch_side_summary(words, utts, n_boot=50)
    labels = inter[(inter.lang != "eng/spa") & (inter.baseline == "auto")].groupby(["condition", "lang"]).token.first().to_dict()
    assert labels == {("en", "eng"): "right", ("en", "spa"): "wrong",
                      ("es", "eng"): "wrong", ("es", "spa"): "right"}


def test_other_in_mixed_group():
    # Only utterance 1 is mixed; its only non-switch word is "tengo" (spa).
    utt, hyps = _toy()
    words, utts = score_condition(utt, hyps)
    s = summarize(words, utts, n_boot=50).set_index("group")
    assert s.loc["other in mixed (eng/spa)", "n_words"] == 1
    assert s.loc["other in mixed spa", "n_words"] == 1
    assert s.loc["other in mixed eng", "n_words"] == 0
    # switch-adjacent 1/4 wrong, "tengo" correct -> gap 0.25
    assert np.isclose(s.loc["GAP switch-adjacent - other in mixed", "rate"], 0.25)


def test_interaction_ceiling_flag():
    # Forced <|en|> "translates" everything in utterance 1 -> every Spanish
    # word wrong -> Spanish rates are 100% under en: ceiling.
    from src.metrics import switch_side_summary
    utt, hyps = _toy()
    en = hyps.assign(condition="en")
    en.loc[en.utterance_id == 1, "hyp_raw"] = "Well, I already have a boleto."
    parts = [score_condition(utt, h) for h in (hyps, en)]
    words = pd.concat([p[0] for p in parts], ignore_index=True)
    utts = pd.concat([p[1] for p in parts], ignore_index=True)
    _, inter = switch_side_summary(words, utts, n_boot=50)
    row = inter[inter.baseline == "auto"].set_index(["condition", "lang", "gap"]).loc[("en", "spa", "after - other")]
    assert row.rate_a_forced == 1.0 and row.rate_b_forced == 1.0
    assert row.ceiling and np.isclose(row.change, 0.0)   # no change, because of the ceiling
    # English words under en: correct words, no ceiling
    assert not inter[inter.baseline == "auto"].set_index(["condition", "lang", "gap"]).loc[("en", "eng", "before - other")].ceiling


def test_token_consistency():
    from src.transcribe import token_consistency
    def t(cond, rows):
        return pd.DataFrame([{"filename": "rec", "utterance_id": u, "condition": cond,
                              "hyp_raw": h, "detected_lang": d} for u, h, d in rows])
    hyps = {
        "auto": t("auto", [(1, "hello there", "en"), (2, "hola amigo", "es"),
                           (3, "hola amiga", "es"), (4, "ola", "pt")]),
        "en": t("en", [(1, "hello there", ""), (2, "hi friend", ""), (3, "hi", ""), (4, "wave", "")]),
        "es": t("es", [(1, "hola", ""), (2, "hola amigo", ""), (3, "hola amigos", ""), (4, "ola", "")]),
    }
    c = token_consistency(hyps).set_index("detected_lang")
    assert c.loc["en", "match_rate"] == 1.0                     # 1 of 1
    assert c.loc["es", "n_identical"] == 1 and c.loc["es", "match_rate"] == 0.5
    assert np.isnan(c.loc["pt", "match_rate"])                  # no forced pt run


def test_interaction_right_token_baseline():
    # es: everything correct. en: "ya" (Spanish, after a switch) -> "yeah".
    # Spanish words: wrong token = en, right token = es. The Spanish
    # after - other gap is 1 under en and 0 under es -> change +1.
    from src.metrics import switch_side_summary
    utt, hyps = _toy()
    es = hyps.assign(condition="es")
    en = hyps.assign(condition="en")
    en.loc[en.utterance_id == 1, "hyp_raw"] = "Well, yeah tengo un boleto."
    parts = [score_condition(utt, h) for h in (es, en)]   # no auto run at all
    words = pd.concat([p[0] for p in parts], ignore_index=True)
    utts = pd.concat([p[1] for p in parts], ignore_index=True)
    _, inter = switch_side_summary(words, utts, n_boot=50)
    assert set(inter.baseline) == {"right token"}          # no auto -> only this baseline
    r = inter.set_index(["lang", "gap"]).loc[("spa", "after - other")]
    assert r.condition == "en" and r.token == "wrong"
    assert np.isclose(r.gap_baseline, 0.0) and np.isclose(r.change, 1.0)
    # English words: wrong token = es, compared with en
    assert inter.set_index(["lang", "gap"]).loc[("eng", "after - other")].condition == "es"


def test_misdetection_table():
    from src.metrics import misdetection_table
    utts = pd.DataFrame({
        "filename": ["rec"] * 4, "utterance_id": [1, 2, 3, 4], "condition": ["auto"] * 4,
        "is_mixed": [True, True, False, False],
        "detected_lang": ["pt", "es", "en", "ko"],
    })
    utt_df = pd.DataFrame({"filename": ["rec"] * 4, "utterance_id": [1, 2, 3, 4],
                           "start_ms": [0, 0, 0, 0], "end_ms": [3000, 3000, 500, 3000]})
    t = misdetection_table(utts, utt_df).set_index(["length", "utt_type"])
    assert t.loc[("2-5 s", "mixed"), "n_utterances"] == 2
    assert t.loc[("2-5 s", "mixed"), "rate"] == 0.5          # pt out of pt, es
    assert t.loc[("2-5 s", "single-language"), "rate"] == 1.0  # ko
    assert t.loc[("0-1 s", "single-language"), "rate"] == 0.0  # en
    assert t.loc[("all lengths", "single-language"), "n_other_lang"] == 1


def test_export_switch_errors_context():
    # The toy's only auto error is "ticket" (switch-adjacent, last word).
    from src.metrics import export_switch_errors
    utt, hyps = _toy()
    words, utts = score_condition(utt, hyps)
    out = export_switch_errors(words, n=50, hyps={"auto": hyps})
    assert len(out) == 1
    r = out.iloc[0]
    assert r.ref_utterance == "well(eng) ya(spa) tengo(spa) un(spa) [ticket(eng)]"
    assert r.hyp_full_auto == "Well, ya tengo un boleto."
    assert r.switch_type == "" and r.notes == ""
    # without hyps: same sample, just no full-transcript columns
    plain = export_switch_errors(words, n=50)
    assert "hyp_full_auto" not in plain.columns and plain.ref_word.tolist() == ["ticket"]


def test_word_class_tables():
    from src.metrics import add_word_class, word_property_table, gap_by_word_class
    utt, hyps = _toy()
    words, utts = score_condition(utt, hyps)
    words = add_word_class(words)
    # "the" and "un" are very frequent in their languages; "park", "ticket" are not
    f = dict(zip(words.ref_word, words.frequent))
    assert f["the"] and f["un"] and not f["park"] and not f["ticket"]
    assert words.loc[words.ref_word == "ticket", "n_chars"].item() == 6
    props = word_property_table(words).set_index(["lang", "position"])
    assert props.loc[("eng", "switch-adjacent"), "n_words"] == 2      # well, ticket
    assert props.loc[("spa", "other in mixed"), "n_words"] == 1       # tengo
    g = gap_by_word_class(words, utts, n_boot=50)
    assert set(g.word_class) == {"function (frequent)", "content (less frequent)"}
    # the one error ("ticket") is a content word: content switch-adjacent eng = 1 error
    c = g[(g.word_class == "content (less frequent)") & (g.group == "switch-adjacent eng")]
    assert c.n_errors.item() == 1


def test_error_type_table_positions_and_shares():
    from src.metrics import error_type_table, error_type_shares
    utt, hyps = _toy()
    words, _ = score_condition(utt, hyps)
    t = error_type_table(words)
    # tengo (spa) is the only non-switch word in the mixed utterance
    assert ("auto", "spa", "other in mixed") in t.index
    assert ("auto", "eng", "other, single-language") in t.index
    assert t.loc[("auto", "eng", "switch-adjacent"), "confusion"] == 1     # ticket -> boleto
    s = error_type_shares(t)
    assert np.isclose(s.loc[("auto", "eng", "switch-adjacent"), "confusion"], 0.5)  # 1 of 2
    assert np.allclose(s.sum(axis=1), 1.0)


def test_detection_by_majority():
    from src.metrics import detection_by_majority
    utts = pd.DataFrame({"filename": ["rec"] * 4, "utterance_id": [1, 2, 3, 4],
                         "condition": ["auto"] * 4, "detected_lang": ["en", "en", "es", "pt"]})
    utt_df = pd.DataFrame({"filename": ["rec"] * 4, "utterance_id": [1, 2, 3, 4],
                           "start_ms": [0] * 4, "end_ms": [3000, 3000, 3000, 500],
                           "majority_lang": ["eng", "spa", "spa", "spa"]})
    t = detection_by_majority(utts, utt_df).set_index(["length", "majority_lang"])
    assert t.loc[("2-5 s", "eng"), "picked_majority"] == 1.0
    assert t.loc[("2-5 s", "spa"), "picked_majority"] == 0.5          # en, es
    assert t.loc[("0-1 s", "spa"), "share_other"] == 1.0              # pt
    assert t.loc[("all lengths", "spa"), "n_utterances"] == 3
    assert np.isclose(t.loc[("all lengths", "spa"), "picked_majority"], 1 / 3)


def test_suspect_reason():
    from src.metrics import suspect_reason
    assert suspect_reason("que", "eng", "que") == "spa function word tagged eng"
    assert suspect_reason("the", "spa", "the") == "eng function word tagged spa"
    assert suspect_reason("me", "eng", "me") == ""         # also an English word: left alone
    assert suspect_reason("d", "eng", "d@l") == "letter"
    assert suspect_reason("b", "eng", "b") == "letter"     # one letter, not a word
    assert suspect_reason("a", "eng", "a") == ""           # a real one-letter word
    # The pronoun I and its contractions: capitalized, but not names
    for word, surface in [("i", "I"), ("i'm", "I'm"), ("i'm", "I’m"), ("i'll", "I'll"),
                          ("i'd've", "I'd've")]:
        assert suspect_reason(word, "eng", surface) == "", surface
    assert suspect_reason("miami", "eng", "Miami") == "name"
    assert suspect_reason("casa", "spa", "casa") == ""
    assert suspect_reason("no", "eng&spa", "no") == ""     # already indeterminate


def test_retag_suspects_removes_fake_switch():
    # Invented: "pues que bueno" with "que" mistagged eng -> two fake switches.
    from src.metrics import retag_suspects, retag_report, tag_robustness
    utt = pd.DataFrame([
        {"filename": "rec", "utterance_id": 1, "excluded": "", "is_mixed": True,
         "ref_words": ["pues", "que", "bueno"], "ref_langs": ["spa", "eng", "spa"],
         "switch_adjacent": [True, True, True], "switch_side": ["before", "both", "after"]},
        {"filename": "rec", "utterance_id": 2, "excluded": "", "is_mixed": True,
         "ref_words": ["we", "went", "a", "la", "tienda"],
         "ref_langs": ["eng", "eng", "spa", "spa", "spa"],
         "switch_adjacent": [False, True, True, False, False],
         "switch_side": ["", "before", "after", "", ""]},
    ])
    hyps = pd.DataFrame([
        {"filename": "rec", "utterance_id": 1, "condition": "auto", "hyp_raw": "pues que bueno",
         "language_token": "es", "detected_lang": "es", "n_text_tokens": 3},
        {"filename": "rec", "utterance_id": 2, "condition": "auto", "hyp_raw": "we went to la tienda",
         "language_token": "en", "detected_lang": "en", "n_text_tokens": 5},
    ])
    words, utts = score_condition(utt, hyps)
    surfaces = {("rec", 1): [("pues", 0), ("que", 1), ("bueno", 2)],
                ("rec", 2): [("we", 0), ("went", 1), ("a", 2), ("la", 3), ("tienda", 4)]}
    fixed = retag_suspects(words, surfaces)
    u1 = fixed[fixed.utterance_id == 1]
    assert list(u1.lang) == ["spa", "spa", "spa"]           # que fixed to spa
    assert list(u1.switch_side) == ["", "", ""] and not u1.is_mixed.any()
    assert list(u1.lang_tagged) == ["spa", "eng", "spa"]
    u2 = fixed[fixed.utterance_id == 2]                     # a real switch: untouched
    assert list(u2.switch_side) == ["", "before", "after", "", ""]
    rep = retag_report(words, fixed).set_index("what")
    assert rep.loc["mixed utterances", "n_after_fix"] == 1
    summ, sides = tag_robustness(words, utts, surfaces, n_boot=50)
    assert set(summ.tags) == {"as tagged", "suspect tags fixed"}


def test_retag_suspects_catches_misaligned_surfaces():
    import pytest
    from src.metrics import retag_suspects
    utt, hyps = _toy()
    words, _ = score_condition(utt, hyps)
    surfaces = {("rec", 1): [(w, i) for i, w in enumerate(["well", "ya", "tengo", "un", "boleto"])],
                ("rec", 2): [(w, i) for i, w in enumerate(["we", "like", "the", "new", "park"])]}
    with pytest.raises(ValueError):
        retag_suspects(words, surfaces)


def test_hyphen_check():
    from src.metrics import hyphen_check
    utt = pd.DataFrame([
        {"filename": "rec", "utterance_id": 1, "excluded": "", "ref_words": ["send", "an", "email"]},
        {"filename": "rec", "utterance_id": 2, "excluded": "", "ref_words": ["ice", "cream"]},
    ])
    hyps = {"auto": pd.DataFrame([
        {"filename": "rec", "utterance_id": 1, "hyp_raw": "Send an e-mail."},
        {"filename": "rec", "utterance_id": 2, "hyp_raw": "Ice-cream!"},
    ])}
    r = hyphen_check(hyps, utt).iloc[0]
    assert (r.n_hyphenated, r.join_matches, r.split_matches) == (2, 1, 1)


def test_retag_suspects_multiword_name_counts_as_one_word():
    # Invented: "vamos a Old_Navy mañana", the name tagged eng. Phase 0 finds
    # switches on word-tag words, so BOTH pieces are "both" (a one-word
    # stretch between two switches). The recompute must agree (no error),
    # and the capitalized name becomes indeterminate -> no switch left.
    from src.metrics import retag_suspects
    utt = pd.DataFrame([{
        "filename": "rec", "utterance_id": 1, "excluded": "", "is_mixed": True,
        "ref_words": ["vamos", "a", "old", "navy", "mañana"],
        "ref_langs": ["spa", "spa", "eng", "eng", "spa"],
        "switch_adjacent": [False, True, True, True, True],
        "switch_side": ["", "before", "both", "both", "after"]}])
    hyps = pd.DataFrame([{"filename": "rec", "utterance_id": 1, "condition": "auto",
                          "hyp_raw": "vamos a old navy mañana", "language_token": "es",
                          "detected_lang": "es", "n_text_tokens": 5}])
    words, _ = score_condition(utt, hyps)
    surfaces = {("rec", 1): [("vamos", 0), ("a", 1), ("Old_Navy", 2), ("Old_Navy", 2),
                             ("mañana", 3)]}
    fixed = retag_suspects(words, surfaces)
    assert list(fixed.tag_suspect) == ["", "", "name", "name", ""]
    assert list(fixed.lang) == ["spa", "spa", "eng&spa", "eng&spa", "spa"]
    assert list(fixed.switch_side) == [""] * 5 and not fixed.is_mixed.any()
