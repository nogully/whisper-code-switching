"""Unit tests for the caching logic in src/transcribe.py (no Whisper needed).

Run with:  pytest tests/
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.transcribe import _drop_old_auto_rows, cache_path, load_hyps


def test_old_auto_rows_are_dropped_and_header_fixed(tmp_path):
    # An auto cache file started by the old code: "prefix" column, and the
    # old rows have an empty detected_lang. Newer rows (appended later)
    # hold the language token in the "prefix" position.
    old = pd.DataFrame({
        "filename": ["rec"] * 3, "utterance_id": [1, 2, 3], "condition": ["auto"] * 3,
        "hyp_raw": ["a", "b", "c"], "prefix": ["", "", "es"],
        "detected_lang": ["", "", "es"], "n_text_tokens": [1, 1, 1],
    })
    old.to_csv(cache_path(tmp_path, "auto"), index=False)

    assert "language_token" in load_hyps(tmp_path, "auto").columns   # renamed on load
    _drop_old_auto_rows(tmp_path)
    left = load_hyps(tmp_path, "auto")
    assert list(left.utterance_id) == [3]           # rows 1, 2 will be redone
    assert left.language_token.tolist() == ["es"]
    # the file itself now has the current header
    assert "prefix" not in pd.read_csv(cache_path(tmp_path, "auto")).columns


def test_drop_old_auto_rows_no_file_is_fine(tmp_path):
    _drop_old_auto_rows(tmp_path)   # nothing cached yet: does nothing
