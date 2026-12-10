# Code tour

A walk through the experiment, following one made-up utterance
through the whole pipeline. There are five stops, one per file in
[`src/`](../src/). The notebooks only call these functions.

**Our example utterance:** *"yo quiero ir al mall tomorrow"*, tagged
`spa spa spa spa eng eng`.

If you only read three functions, read `mark_switch_side`,
`align_utterance` and `token_logprobs`. Those three are the whole
experiment, and everything else feeds into them or counts their output.

---

## Stop 1: Cleaning text ([normalize.py](../src/normalize.py))

One function does the cleaning: [`normalize()`](../src/normalize.py#L42). It
lowercases, strips punctuation, removes CHAT codes (`[/]`, `xxx`, `&uh`),
turns `goin(g)` into `going`, and drops fillers like *um* and *mmhm*. It
keeps accents and apostrophes.

The important part is that the **same function** cleans both the reference
transcript and Whisper's output. Otherwise we'd be scoring formatting
differences instead of real errors.

## Stop 2: Building the data ([data.py](../src/data.py))

This is Phase 0. It turns the corpus into one table with one row per
utterance.

0. [`download_corpus()`](../src/data.py#L80) gets the
   transcripts, word-tag files and audio from BangorTalk, skipping any
   file that's already there.
1. [`read_main_tiers()`](../src/data.py#L200) reads the `.cha` file: who
   spoke, what they said, and the start and end times (the `\x15` bullets).
2. [`check_utterance_alignment()`](../src/data.py#L299) makes sure utterance
   #42 in the `.cha` really is utterance #42 in the word-tag file. It
   compares the words, not just the numbers, so an off-by-one shift can't
   slip through.
3. **The key idea:** [`mark_switch_side()`](../src/data.py#L361) walks along
   the eng/spa tags. Wherever the tag changes, the word before the change is
   `before` and the word after it is `after`. In our example, *al* is
   `before` and *mall* is `after`. A single word between two switches (the
   *eng* in `spa eng spa`) is `both`. Indeterminate words are skipped. It's
   only about 10 lines, so it's worth reading.
4. [`build_utterance_table()`](../src/data.py#L487) puts everything together:
   the words, their tags, switch sides, majority language, `is_mixed`, and
   the reason if an utterance is excluded.
5. [`add_overlap_flag()`](../src/data.py#L403) marks utterances that share at
   least 500 ms with someone else's speech.
6. [`cut_clips()`](../src/data.py#L560) decodes each mp3 once and cuts it into
   one short wav clip per utterance (16 kHz mono).

## Stop 3: Running Whisper ([transcribe.py](../src/transcribe.py))

This is Phase 1, part one.

- [`transcribe_batch()`](../src/transcribe.py#L111) runs Whisper on 16 clips
  at a time. `language=None` means auto-detect, and `"en"` or `"es"` forces
  that language token. Decoding is greedy: Whisper always takes its single
  most likely next token.
- [`detect_languages()`](../src/transcribe.py#L90) shows which language auto
  mode picks. It gives the decoder only `<|startoftranscript|>` and asks
  which language token it predicts next. This step produced the finding
  that Whisper favours English.
- [`run_condition()`](../src/transcribe.py#L232) loops over all the clips and
  saves each batch to Drive right away, so a Colab disconnect costs at most
  one batch.
- [`token_consistency()`](../src/transcribe.py#L195) is a check: auto's
  transcript should match the forced run in the language auto detected. It
  matched for 99.9% of utterances.

## Stop 4: Scoring ([metrics.py](../src/metrics.py))

This is Phase 1, part two. It's the biggest file, but the core is three
functions.

- [`align_utterance()`](../src/metrics.py#L68) uses jiwer to line up the
  reference with Whisper's output. Each reference word gets one label:
  `correct`, `sub` or `deletion`. Insertions are counted separately.
- [`_sub_type()`](../src/metrics.py#L100) splits each `sub` into
  same-language (`within_sub`) and other-language (`confusion`), using
  wordfreq to guess the language of Whisper's word.
- [`score_condition()`](../src/metrics.py#L116) builds the big word table: one
  row per word per condition, with its outcome and switch side.
- [`_groups()`](../src/metrics.py#L208) defines the comparisons:
  switch-adjacent vs other, and the stricter **"other in mixed"**
  (non-switch words from the same mixed utterances).
- [`summarize()`](../src/metrics.py#L254) computes the error rates and the
  **bootstrap**. It resamples whole utterances 1,000 times and takes the
  middle 95% of the results as the confidence interval. Each group and its
  comparison group use the same resamples, so the gaps get a fair interval
  too.

Everything after that in the file is a robustness check: overlap, word
class, tag errors ([`retag_suspects()`](../src/metrics.py#L953)), hyphens.
Each one asks "does the gap survive if we remove X?"

## Stop 5: Surprisal ([surprisal.py](../src/surprisal.py))

This is Phase 2. The docstring at the top of the file explains the whole
idea in plain words, so start there.

- **Teacher forcing:** instead of letting Whisper write its own transcript,
  we give it the *correct* one. At each position we ask how likely it
  thought the right next token was.
- [`word_tokens()`](../src/surprisal.py#L68) splits each word into tokens and
  checks that the per-word tokens add up to the tokens of the whole
  sentence. That way we know which tokens belong to which word.
- [`pick_donors()`](../src/surprisal.py#L104) finds the "shuffled" audio for
  each utterance: a clip of similar length from a different recording.
- [`token_logprobs()`](../src/surprisal.py#L136) is the core of Phase 2. It
  does one forward pass and reads off log p(correct token). The tricky bit
  is that the output at position *i* predicts the token at *i+1*, which is
  why it uses `P - 1`.
- [`run_surprisal()`](../src/surprisal.py#L187) runs each utterance twice,
  with real and shuffled audio. **Surprisal** = −log p (in nats).
  **Δ** = shuffled surprisal − real surprisal, which measures how much the
  real audio helped.
- [`surprisal_summary()`](../src/surprisal.py#L296) gives the means and the
  after − before gaps, with bootstrap intervals, the same way as in Stop 4.

**Result in one line:** with the history always correct, words right
after a switch (like *mall*) are on average about 2.5 nats more surprising
than words right before one (like *al*). That fits the idea that the
decoder's history pulls toward the old language.

---

## Tests

[`tests/`](../tests/) uses tiny made-up inputs to check each piece. For
example, [`test_data.py`](../tests/test_data.py) checks that `spa eng spa`
gives `before / both / after`. Run them with `pytest tests/`.
