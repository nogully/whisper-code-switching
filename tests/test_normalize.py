"""Unit tests for src/normalize.py.

Run with:  pytest tests/test_normalize.py

The project plan asks for examples with accents, CHAT codes, and fillers -- each
gets its own small test below so a failure points straight at which rule
broke.
"""
import sys
from pathlib import Path

# Let this test find src/ without needing the package installed.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.normalize import normalize


def test_keeps_diacritics():
    # á, ñ should survive -- they distinguish Spanish words.
    assert normalize("Está aquí, mañana.") == "está aquí mañana"


def test_strips_retracing_codes():
    # [/] is a CHAT retracing code: speaker repeated "el".
    assert normalize("el [/] el perro corrió") == "el el perro corrió"


def test_strips_double_retracing():
    assert normalize("quiero [//] quiero ir") == "quiero quiero ir"


def test_strips_unintelligible():
    # xxx marks speech the transcriber couldn't make out.
    assert normalize("dijo xxx algo") == "dijo algo"


def test_strips_ampersand_fragment():
    # &-uh is a false-start fragment, not a real word.
    assert normalize("&-uh pues vamos") == "pues vamos"


def test_strips_language_tag():
    # @s:eng is glued onto the word with no space.
    assert normalize("vamos@s:spa to the store") == "vamos to the store"


def test_multiword_name_underscore_to_space():
    assert normalize("fuimos a Old_Navy ayer") == "fuimos a old navy ayer"


def test_removes_fillers_both_sides():
    # um/uh should be gone, but real words around them stay.
    assert normalize("um so like uh yeah") == "so like yeah"


def test_removes_backchannels_any_spelling():
    for b in ["mmhm", "mhm", "mm", "mmm", "hmm", "hm", "mmhmm", "uhhuh"]:
        assert normalize(f"{b} okay") == "okay", b


def test_removes_hyphenated_backchannels():
    # Whisper writes "Mm-hmm." and "Uh-huh."; CHAT may too.
    assert normalize("Mm-hmm. Uh-huh, sí.") == "sí"


def test_keeps_lexical_backchannel_like_words():
    # These are real words (often indeterminate or at a switch): never dropped.
    for w in ["yeah", "okay", "ok", "sí", "ajá", "huh", "ah", "oh", "ay", "no"]:
        assert normalize(w) == w, w


def test_keeps_huh_and_real_words_with_m_h():
    # "huh" alone is a question word; "ahí", "mi", "hombre" are real words.
    assert normalize("huh? mi hombre ahí") == "huh mi hombre ahí"


def test_strips_punctuation_keeps_words():
    assert normalize("¿Qué más, güey?") == "qué más güey"


def test_keeps_word_internal_apostrophes():
    # cgwords has "don't" as ONE word with ONE tag -- must stay one word.
    assert normalize("I don't know, I'm tired") == "i don't know i'm tired"


def test_curly_apostrophe_matches_straight():
    assert normalize("don’t") == "don't"


def test_strips_quote_marks_at_word_edges():
    assert normalize("she said 'no' to me") == "she said no to me"


def test_chat_parens_inside_word_keep_letters():
    # goin(g) = speaker said "goin"; standard spelling is what Whisper writes.
    assert normalize("I'm goin(g) (be)cause") == "i'm going because"


def test_standalone_parens_removed():
    # (.) is a CHAT pause; (laughs) is a Whisper annotation. Neither is a word.
    assert normalize("okay (.) so (laughs) yeah") == "okay so yeah"


def test_strips_omitted_word_code():
    # 0is = "is" was NOT said; it isn't in the audio.
    assert normalize("he 0is going") == "he going"


def test_strips_untranscribed_www():
    assert normalize("www pues sí") == "pues sí"


def test_whisper_music_tag_removed():
    assert normalize("[Music] hola") == "hola"


def test_empty_and_none():
    assert normalize("") == ""
    assert normalize(None) == ""
