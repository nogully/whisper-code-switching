"""Unit tests for src/data.py, on tiny hand-made inputs (no corpus files needed).

Run with:  pytest tests/
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import build_utterance_table, extract_named, mark_switch_adjacent, mark_switch_side


def test_extract_named_keeps_wanted_files_flat_and_skips_existing(tmp_path):
    # A tiny fake archive shaped like BangorTalk's (files inside a miami/
    # folder), plus a file whose path tries to climb out of the target folder.
    import io
    import tarfile

    archive = tmp_path / "fake.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for name, text in [("miami/a.cha", "new a"), ("miami/b.cha", "new b"),
                           ("miami/a_cgwords.tsv", "tags"), ("../evil.cha", "x")]:
            data = text.encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))

    dest = tmp_path / "out" / "chat"
    dest.mkdir(parents=True)
    (dest / "b.cha").write_text("old b")   # already there: must not be overwritten

    written = extract_named(archive, dest, lambda n: n.endswith(".cha"))

    assert sorted(written) == ["a.cha", "evil.cha"]
    assert (dest / "a.cha").read_text() == "new a"      # folder dropped
    assert (dest / "b.cha").read_text() == "old b"      # existing file kept
    assert not (dest / "a_cgwords.tsv").exists()         # not wanted
    assert (dest / "evil.cha").exists()                  # written inside dest...
    assert not (tmp_path / "out" / "evil.cha").exists()  # ...not outside it


def test_switch_adjacent_simple():
    assert mark_switch_adjacent(["eng", "eng", "spa"]) == [False, True, True]


def test_switch_adjacent_skips_indeterminate():
    # eng&spa is skipped when finding neighbours, and never flagged itself.
    assert mark_switch_adjacent(["eng", "eng&spa", "spa"]) == [True, False, True]


def test_switch_adjacent_monolingual():
    assert mark_switch_adjacent(["spa", "spa", "eng&spa"]) == [False, False, False]


def test_switch_side_before_and_after():
    assert mark_switch_side(["eng", "eng", "spa", "spa"]) == ["", "before", "after", ""]


def test_switch_side_skips_indeterminate():
    # eng&spa is skipped when finding the switch, and never labelled itself.
    assert mark_switch_side(["eng", "eng&spa", "spa"]) == ["before", "", "after"]


def test_switch_side_one_word_stretch_is_both():
    # The eng word is the first word after one switch AND the last before the next.
    assert mark_switch_side(["spa", "eng", "spa"]) == ["before", "both", "after"]


def test_switch_side_matches_switch_adjacent():
    for langs in (["eng", "spa", "eng&spa", "eng", "eng", "spa"], ["spa"] * 4, ["eng", "spa"] * 3):
        assert [s != "" for s in mark_switch_side(langs)] == mark_switch_adjacent(langs)


def _word_tags(rows):
    cols = ["filename", "utterance_id", "location", "surface", "langid"]
    return pd.DataFrame(rows, columns=cols)


def _cha(rows):
    return pd.DataFrame(rows, columns=["filename", "utterance_id", "speaker", "start_ms", "end_ms", "text"])


def test_utterance_table_filler_does_not_create_switch():
    # "um" is tagged eng but normalizes away -> the spa words around it
    # must NOT become switch-adjacent.
    words = _word_tags([
        ("rec", 1, 1, "pues", "spa"),
        ("rec", 1, 2, "um", "eng"),
        ("rec", 1, 3, "vamos", "spa"),
        ("rec", 1, 4, ".", "999"),
    ])
    cha = _cha([("rec", 1, "AAA", 0, 1000, "pues um vamos .")])
    row = build_utterance_table(cha, words).iloc[0]
    assert row.ref_words == ["pues", "vamos"]
    assert row.switch_adjacent == [False, False]
    assert not row.is_mixed
    assert row.excluded == ""


def test_utterance_table_multiword_name_keeps_tag_and_flag():
    words = _word_tags([
        ("rec", 1, 1, "fuimos", "spa"),
        ("rec", 1, 2, "a", "spa"),
        ("rec", 1, 3, "Old_Navy", "eng"),
    ])
    cha = _cha([("rec", 1, "AAA", 0, 1000, "fuimos a Old_Navy")])
    row = build_utterance_table(cha, words).iloc[0]
    assert row.ref_words == ["fuimos", "a", "old", "navy"]
    assert row.ref_langs == ["spa", "spa", "eng", "eng"]
    assert row.switch_adjacent == [False, True, True, True]
    # both halves of the name are the first word after the switch
    assert row.switch_side == ["", "before", "after", "after"]
    assert row.majority_lang == "spa" and row.is_mixed


def test_utterance_table_exclusions_and_overlap():
    words = _word_tags([
        ("rec", 1, 1, "hi", "eng"),
        ("rec", 2, 1, "hola", "spa"),
        ("rec", 3, 1, "okay", "eng"),
        ("rec", 4, 1, "xxx", "eng"),
    ])
    cha = _cha([
        ("rec", 1, "AAA", 0, 1000, "hi"),
        ("rec", 2, "BBB", 500, 1500, "hola"),      # overlaps utterance 1
        ("rec", 3, "AAA", 2000, 40000, "okay"),    # 38 s, too long
        ("rec", 4, "BBB", None, None, "xxx"),      # no time marks
        ("rec", 5, "AAA", 50000, 51000, "."),      # no word-tag words
    ])
    utt = build_utterance_table(cha, words).set_index("utterance_id")
    assert list(utt.excluded) == ["", "", "too_long", "no_time_marks", "empty_reference"]
    assert list(utt.overlap) == [True, True, False, False, False]   # 500 ms shared


def test_overlap_ignores_boundary_jitter():
    # Consecutive lines touching by 99 ms (boundary jitter) are NOT overlap.
    words = _word_tags([("rec", 1, 1, "hi", "eng"), ("rec", 2, 1, "okay", "eng")])
    cha = _cha([
        ("rec", 1, "AAA", 4293, 7486, "hi"),
        ("rec", 2, "AAA", 7387, 8618, "okay"),
    ])
    utt = build_utterance_table(cha, words)
    assert list(utt.overlap) == [False, False]


def test_parse_cha_handles_old_headers_and_messy_tiers(tmp_path):
    # The real Miami files have an old @Font: header and lone "&" on main
    # tiers -- pylangacq rejects them; our reader must not care.
    cha = tmp_path / "rec.cha"
    cha.write_text(
        "﻿@UTF8\n@Begin\n@Font:\tWin95:Arial Unicode MS:-16:0\n"
        "@Participants:\tAAA Ana Adult, BBB Bea Adult\n"
        "*AAA:\tI was goin(g) to the tienda@s:spa . \x150_1500\x15\n"
        "%com:\ta dependent tier, not an utterance\n"
        "*BBB:\tah [/] ah sí &\n\tclaro . \x151400_3000\x15\n"
        "*AAA:\tokay .\n"                       # no time bullet
        "@End\n",
        encoding="utf-8",
    )
    from src.data import parse_cha
    from src.normalize import normalize

    df = parse_cha(cha)
    assert list(df.utterance_id) == [1, 2, 3]
    assert list(df.speaker) == ["AAA", "BBB", "AAA"]
    assert list(df.start_ms.astype(object)) == [0, 1400, pd.NA]
    assert df.end_ms.iloc[1] == 3000
    assert normalize(df.text.iloc[0]) == "i was going to the tienda"
    assert normalize(df.text.iloc[1]) == "ah ah sí claro"   # continuation line joined


def test_ref_word_surfaces_line_up_with_ref_words():
    # Filler dropped, multiword name split: surfaces must follow ref_words.
    from src.data import ref_word_surfaces
    words = _word_tags([
        ("rec", 1, 1, "fuimos", "spa"),
        ("rec", 1, 2, "um", "eng"),
        ("rec", 1, 3, "a", "spa"),
        ("rec", 1, 4, "Old_Navy", "eng"),
        ("rec", 1, 5, ".", "999"),
    ])
    cha = _cha([("rec", 1, "AAA", 0, 1000, "fuimos um a Old_Navy .")])
    row = build_utterance_table(cha, words).iloc[0]
    surf = ref_word_surfaces(words)[("rec", 1)]
    assert row.ref_words == ["fuimos", "a", "old", "navy"]
    assert surf == [("fuimos", 0), ("a", 1), ("Old_Navy", 2), ("Old_Navy", 2)]


def test_ref_word_punct_before():
    # Invented: "bueno , um so we went" -> "so" follows a comma (the filler
    # between doesn't reset it); a split name's second piece is False.
    from src.data import ref_word_punct_before
    words = _word_tags([
        ("rec", 1, 1, "bueno", "spa"),
        ("rec", 1, 2, ",", "999"),
        ("rec", 1, 3, "um", "eng"),
        ("rec", 1, 4, "so", "eng"),
        ("rec", 1, 5, "Old_Navy", "eng"),
        ("rec", 1, 6, ".", "999"),
    ])
    cha = _cha([("rec", 1, "AAA", 0, 1000, "bueno , um so Old_Navy .")])
    row = build_utterance_table(cha, words).iloc[0]
    flags = ref_word_punct_before(words)[("rec", 1)]
    assert row.ref_words == ["bueno", "so", "old", "navy"]
    assert flags == [False, True, False, False]
