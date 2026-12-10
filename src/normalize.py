"""The ONE text normalizer, used everywhere (references AND hypotheses).

Why one function for both sides: if we clean up the reference transcript
differently than we clean up Whisper's output, we'd be comparing apples to
oranges and WER would be measuring our cleanup choices instead of Whisper's
actual errors. So every rule below is applied identically no matter which
side the text came from.

Decisions made here (also listed in the README, "Key decisions"):
  - Diacritics (á, ñ, ü) are KEPT, because they distinguish Spanish words.
    Do NOT run Whisper's built-in EnglishTextNormalizer -- it strips them.
  - Word-internal apostrophes are KEPT ("don't" stays one word), because
    cgwords gives "don't" one row and one language tag. Splitting it into
    "don t" would break the word <-> tag alignment.
  - Fillers (uh, um, er, eh) and backchannels (mmhm, mhm, hmm, mm,
    uh-huh, ...) ARE removed, from both reference and hypothesis.
    This is a decision, not an accident -- see the README.
"""
import re

# Fillers we drop from both sides. Written out explicitly (not inferred)
# so it's obvious at a glance what's being thrown away.
FILLERS = {"uh", "um", "er", "eh"}

# Backchannels ("I'm listening" noises). Their spelling varies a lot
# (mm, mmm, hmm, hm, mhm, mmhm, mmhmm, ...), so instead of listing every
# spelling we drop any word made only of m's and h's in these shapes. No
# real English or Spanish word looks like this. Plus "uhhuh" as one word.
BACKCHANNEL_RE = re.compile(r"m+|h+m+|m+h+m*|uhhuh")

# Two-word spellings, which only exist after punctuation is stripped:
# "uh-huh" -> "uh huh", "mm-hmm" -> "mm hmm". Removed as a pair, so that
# "huh" on its own (a real question word) is kept.
BACKCHANNEL_PAIRS = re.compile(r"(?<!\S)(uh huh|m+ h+m+)(?!\S)")


def is_filler(word: str) -> bool:
    """True if a normalized word is a filler or backchannel (dropped everywhere)."""
    return word in FILLERS or BACKCHANNEL_RE.fullmatch(word) is not None


def normalize(text: str) -> str:
    """Lowercase, de-punctuate, and strip CHAT transcription markup.

    Safe to call on both a CHAT reference utterance and a raw Whisper
    hypothesis string -- the CHAT-specific regexes below simply won't match
    anything in a Whisper hypothesis, so they're a no-op on that side.
    """
    if not text:
        return ""

    t = text

    # --- CHAT transcription markup (mostly only present in references) ---

    # Anything in square brackets: retracing/repair codes like [/] [//] [///],
    # explanatory codes like [: correction], etc. Also catches Whisper's
    # occasional "[Music]" on the hypothesis side.
    t = re.sub(r"\[.*?\]", " ", t)

    # "&" markers: CHAT uses a leading & for fragments/false starts (&uh,
    # &-um) and paralinguistic events (&=laughs). We drop the whole token.
    # (?<!\S) makes sure we're at the start of a token, not e.g. mid-word.
    t = re.sub(r"(?<!\S)&\S*", " ", t)

    # "0word": CHAT's code for a word that was NOT actually said (the
    # transcriber is noting an omission). It isn't in the audio, so drop it.
    t = re.sub(r"(?<!\S)0[^\W\d]\S*", " ", t)

    # xxx / yyy / www: CHAT's codes for unintelligible or untranscribed
    # speech. Whole-word only, case-insensitive.
    t = re.sub(r"(?i)(?<!\S)(xxx|yyy|www)(?!\S)", " ", t)

    # @s:eng / @s:spa / @s:eng&spa etc.: language-ID tags glued onto the end
    # of a word (e.g. "Oprah@s:eng&spa"). These are attached with no space,
    # so we strip the "@..." suffix rather than treating it as its own word.
    t = re.sub(r"@\S+", "", t)

    # Parentheses. Two different things use them:
    #  1. Inside a word, CHAT marks sounds the speaker didn't pronounce:
    #     "goin(g)", "(be)cause". Keep the letters, drop the parens, so the
    #     word is spelled the standard way -- which is what Whisper writes.
    #  2. A parenthesized group standing on its own, like CHAT's "(.)" pause
    #     or Whisper's "(laughs)", is not a spoken word: remove it entirely.
    # Order matters: handle case 1 first, then anything left is case 2.
    t = re.sub(r"(?<=\w)\((\w+)\)|\((\w+)\)(?=\w)",
               lambda m: m.group(1) or m.group(2), t)
    t = re.sub(r"\([^)]*\)", " ", t)

    # --- shared cleanup (applies to both references and hypotheses) ---

    # Multiword names in cgwords are joined with "_" (e.g. "Old_Navy").
    # Turn that back into a space so it reads/aligns as two words.
    t = t.replace("_", " ")

    t = t.lower()

    # Curly apostrophes -> straight, so "don’t" and "don't" match.
    t = t.replace("’", "'").replace("‘", "'")

    # Strip punctuation but KEEP letters with diacritics (á, ñ, ü, ...),
    # digits, and apostrophes for now. \w in Python's re module is
    # Unicode-aware by default, so it already matches accented letters.
    t = re.sub(r"[^\w\s']", " ", t)

    # Now drop any apostrophe that ISN'T between two letters -- those are
    # quote marks ('hello') or leading/trailing elisions, not part of a word.
    t = re.sub(r"(?<!\w)'|'(?!\w)", " ", t)

    # Collapse any run of whitespace left behind by the steps above down to
    # single spaces, and trim the ends.
    t = re.sub(r"\s+", " ", t).strip()

    # Drop two-word backchannels first ("uh huh"), then single filler and
    # backchannel words, now that everything is lowercased plain words.
    t = BACKCHANNEL_PAIRS.sub(" ", t)
    t = " ".join(word for word in t.split() if not is_filler(word))

    return t
