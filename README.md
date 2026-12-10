# Where Whisper stumbles on code-switched speech

**Course project, CSCI 4922/5922 (Neural Networks and Deep Learning), Fall 2026.**

Whisper's decoder starts every utterance with a single language token, and it
predicts each word from the audio *and* from the words it has already written.
We asked whether that makes it fail where bilingual speakers switch languages
mid-sentence, and whether the failure comes from committing to one language.

We ran `openai/whisper-small` zero-shot (nothing trained) on five
Spanish–English conversations from the Bangor Miami corpus: 5,784 utterances
and 34,638 words, each word tagged with its language. 617 utterances mix the
two languages, and 1,625 words sit right next to a switch.

**Contents:** [Checking this work](#checking-this-work) ·
[Repository layout](#repository-layout) · [Results](#results) ·
[Key decisions](#key-decisions) · [Limitations](#limitations) ·
[Ethics and license](#ethics-and-license) · [AI use](#ai-use) ·
[References](#references)

---

## Checking this work

There are three levels; each takes more time than the one before. Two things make this simpler than usual:

**Nothing is trained**, so there are no weights to produce or download beyond whisper-small itself (fetched automatically, about 1 GB). And **the corpus isn't included** in this repository: it's a free download, and to respect the recorded speakers we don't republish their audio or transcripts (see
[Ethics and license](#ethics-and-license)). Notebook 00 downloads it for you.

### 1. Run the tests (no corpus, no GPU; the tests take seconds)

```bash
git clone https://github.com/nogully/whisper-code-switching.git
cd whisper-code-switching
pip install -r requirements.txt      # Python 3.9 or newer
pytest tests/                        # 74 tests
```

The tests use small made-up inputs, so they need no corpus files. For a
lighter install, `pip install pandas numpy jiwer wordfreq pytest` runs 64 of
the 74; the 10 surprisal tests need `torch` and skip themselves without it.

### 2. Look at the results (nothing to run)

Every number in the paper comes from a CSV in [`results/`](results/). They
hold only counts, rates and confidence intervals, with no corpus text.

| File | What it holds |
|---|---|
| `phase0_counts.csv` | utterances, mixed utterances and words by language, per recording |
| `baseline_summary.csv` | **main table**: WER and error rates per condition, word group and language, switch-point gaps, 95% CIs |
| `baseline_switch_side.csv` | error rates for words before / after / both sides of a switch, and their gaps |
| `baseline_interaction.csv` | the language-token test: how each gap changes under the wrong vs right token (with ceiling flags) |
| `baseline_overlap_robustness.csv` | main rates and gaps with and without overlapping speech |
| `baseline_gap_by_word_class.csv`, `baseline_word_properties.csv` | the gap within frequent vs less frequent words, and how the word groups differ |
| `baseline_tag_robustness.csv`, `..._sides.csv`, `baseline_tag_fix_report.csv` | gaps after fixing likely language-tag errors, and what was fixed |
| `baseline_error_types.csv` | counts of correct / within-language substitution / other-language substitution / deletion |
| `baseline_flags.csv` | hallucinations, repetition loops, digits, mixed speech transcribed in one language |
| `baseline_token_consistency.csv` | check that auto mode = forced decoding in the language it detected |
| `baseline_detection_by_majority.csv`, `baseline_misdetection.csv` | which language auto-detect picked, by clip length |
| `surprisal_summary.csv` | **Phase 2 table**: mean surprisal and Δ by switch position, with gaps and CIs |
| `surprisal_summary_by_prefix.csv` | the same, split by whether the word's language matches the prefix token |
| `surprisal_robustness.csv` | after − before under four alternative explanations |

Figures are in [`results/figures/`](results/figures/) (PDF and PNG, readable in
black and white). `results/slide_charts/` has the presentation charts and the
script that draws them.

### 3. Rerun everything in Google Colab

Run the notebooks in order. Each one opens straight from GitHub:

| Notebook | What it does | Hardware and our run times |
|---|---|---|
| [00 Setup and data](https://colab.research.google.com/github/nogully/whisper-code-switching/blob/main/notebooks/00_setup_and_data.ipynb) | downloads the corpus, checks the files, builds the utterance table, cuts one clip per utterance | CPU is fine |
| [01 Baseline](https://colab.research.google.com/github/nogully/whisper-code-switching/blob/main/notebooks/01_baseline.ipynb) | Whisper in 3 conditions, scoring, error rates, robustness checks, figures | T4 GPU: about 50 min for auto-detect, about 11 min for each forced run |
| [02 Surprisal](https://colab.research.google.com/github/nogully/whisper-code-switching/blob/main/notebooks/02_surprisal.ipynb) | teacher-forced surprisal, real vs shuffled audio | about 3 hours on a Colab CPU; a GPU is much faster |

- **Getting the corpus.** Notebook 00's step 0 downloads it from
  [BangorTalk](https://bangortalk.org.uk/) into your Google Drive, about
  140 MB: the transcripts of the five recordings, the word-tag files of all
  56 Miami recordings (used to rank them), and five mp3s. To get it by hand
  instead: [`miami_chats.tar.gz`](https://bangortalk.org.uk/downloads/miami_chats.tar.gz),
  [`miami_tsvs.tar.gz`](https://bangortalk.org.uk/downloads/miami_tsvs.tar.gz),
  and `https://bangortalk.bangor.ac.uk/<name>.mp3` for `sastre1`, `sastre3`,
  `sastre9`, `zeledon8` and `zeledon14`.
- **Where files go.** The notebooks use *your* Google Drive (whoever runs
  them). Everything goes into one new folder,
  **`MyDrive/Whisper-ASR-Project-Temp-CSCI4922/`**: `miami/` for the corpus,
  `cache/` for clips, transcripts and word tables, `results/` for the CSVs
  and figures. **Delete that folder when you're done.** (If your Drive has a
  `CSCI_4922` folder with a `miami/` folder inside, as ours does, the
  notebooks use that instead; see `PROJECT` in each setup cell.)
- **Order.** 00 first. 01 and 02 both read 00's output, and 02 doesn't need 01.
- **Interruptions.** Every expensive step is saved to Drive as it goes and
  skipped when it's already done, so after a disconnect just run the notebook
  again from the top. After pulling new code, use Runtime → Restart session.
- **Expect tiny differences.** Our transcripts were decoded in half precision
  on a T4 (256 auto-detect utterances were redone in full precision on a CPU),
  so a rerun can differ in a handful of words.

## Repository layout

```
src/                 all the logic, with docstrings (the notebooks only call these functions)
  data.py            Phase 0: corpus download, CHAT + word-tag parsing, utterance table, audio clips
  normalize.py       the one text normalizer, used for references and Whisper's output alike
  transcribe.py      Phase 1: Whisper inference in 3 conditions, cached and resumable
  metrics.py         Phase 1: scoring, error rates, bootstrap CIs, robustness checks, figures
  surprisal.py       Phase 2: teacher-forced surprisal with real vs shuffled audio
tests/               unit tests on small made-up inputs (no corpus needed)
notebooks/           00 -> 01 -> 02, run in Google Colab (outputs stripped)
results/             every aggregate CSV behind the paper, plus figures/ and slide_charts/
docs/code_tour.md    a walk through the code, following one made-up utterance
requirements.txt
```

---

## Results

The hypothesis and its four tests were written down before any results were
seen. Rates are (substitutions + deletions) / words; brackets are 95%
bootstrap confidence intervals over utterances.

**1. Words next to a switch are harder: supported.** Under auto-detect,
compared with non-switch words *from the same mixed utterances*:

| | at a switch | same utterances, not at a switch | gap |
|---|---|---|---|
| English words | 56% | 36% | +20 points [15, 25] |
| Spanish words | 69% | 53% | +16 points [12, 20] |

The gap holds without overlapping speech, within both frequent and less
frequent words, and after fixing likely tagging errors. At switch points
Whisper is about twice as likely to write the word in the *other* language
(English 14% vs 7%; Spanish 26% vs 15%; a heuristic, word-frequency label).

**2. Does forcing the wrong language token widen the gap? Couldn't test.**
Under the wrong token Whisper translates, so 85–95% of those words are wrong
whether or not they're at a switch, and the gap has no room to grow (a
ceiling). Forcing the *right* token helps every English word in a mixed
utterance about equally; for Spanish it partly shrinks the switch gap
(+16 → +8 points [4, 12]).

**3. Is the word after a switch worse than the word before it? Partly.**
Under auto-detect there's no reliable difference (English +7 points [−1, 15],
Spanish −4 [−10, 2]). With the right token forced, English words after a
switch are worse: +12 points [5, 20], +10 [3, 17] after the tag fix. The
Spanish difference doesn't hold up after the tag fix.

**4. Teacher-forced surprisal: the first half confirmed, the second not.**
Given the correct transcript, the decoder finds the first word after a switch
far more surprising than the last word before it: +2.48 nats [1.95, 3.01] for
English and +2.67 [2.14, 3.28] for Spanish, about 12-14 times less likely. This
holds when the word's language matches the prefix token (+2.00 and +1.67), so
it isn't just the up-front token. The second prediction, that the audio helps
*less* after a switch (smaller Δ), failed: Δ is *larger* after a switch
(English +0.97 nats [0.27, 1.68], Spanish +1.23 [0.64, 1.80]).

**Exploratory, not predicted: auto-detect favours English on short clips.**
How often auto-detect picked the utterance's majority language:

| Clip length | English-majority | Spanish-majority |
|---|---|---|
| 0–1 s | 86% (n=701) | 23% (n=609) |
| 1–2 s | 90% (n=1,208) | 56% (n=1,102) |
| 2–5 s | 92% (n=943) | 78% (n=947) |
| 5–10 s | 92% (n=128) | 84% (n=132) |

The two groups have nearly the same length distribution. On the shortest
clips, Spanish speech was labelled English 47% of the time.

**Verdict: partial support.** Errors concentrate at switch points, and the
surprisal results point to the decoder's own history resisting the switch.
One test hit a ceiling, and one prediction failed.

---

## Key decisions

**Data**
- **Five recordings** (`sastre1`, `sastre3`, `sastre9`, `zeledon8`,
  `zeledon14`): the five with the most mixed utterances, ranked from the
  word-tag files. `herring1` was skipped (about 93% English). No speaker
  appears in more than one of them.
- **Language tags** come from the corpus's word-tag files (`*_cgwords.tsv`),
  made by an automatic tagger (the Bangor Autoglosser). Words in both
  dictionaries (`eng&spa`, `eng&spa+eng`) are **indeterminate**: kept
  separate, never merged into either language.
- **Switch-adjacent** = an English or Spanish word whose nearest English or
  Spanish neighbour in the same utterance has the other tag (indeterminate
  words are skipped). **Before / after / both**: the last word before a
  switch, the first word after it, or a one-word stretch between two
  switches. Computed after dropping words that normalize to nothing (so a
  removed filler can't create a switch) and before splitting multiword names
  (both halves of `Old_Navy` get the same flag).
- **Majority language** = the language with more words; ties go to English.
- **Overlap** = sharing at least 500 ms with another utterance (smaller
  overlaps are time-mark jitter). 2,123 utterances (37%) overlap; they're
  kept and checked separately.
- **Exclusions.** Utterances over 30 s, without time marks, or beyond the end
  of the audio would be excluded, not truncated; none were. Of 6,147
  utterances, 363 were excluded because nothing was left after normalization
  (only fillers, backchannels or unintelligible speech), leaving 5,784.
- **No train/dev/test split**: nothing is trained, so every usable utterance
  is evaluated.

**Normalization** ([`src/normalize.py`](src/normalize.py)): one function,
applied word by word to the references (so every word keeps its tag) and to
Whisper's output.
- Lowercase, strip punctuation; **keep diacritics** (á, ñ, ü distinguish
  Spanish words, so Whisper's `EnglishTextNormalizer` isn't used) and
  **word-internal apostrophes** (`don't` stays one word).
- Remove CHAT markup: retracings, `&` fragments, `xxx`/`yyy`/`www`, anything
  in `[...]`, `0word` (not said). Spell out omissions: `goin(g)` → `going`.
- **Fillers and backchannels are removed from both sides**: `uh`, `um`, `er`,
  `eh`, and any word made only of m's and h's (`mm`, `hmm`, `mhm`, `mmhm`...),
  plus `uh huh` / `mm hmm`. Kept as real words: `yeah`, `okay`, `sí`, `ajá`,
  `huh`, `ah`, `oh`, `ay`, `no`.
- Hyphens become spaces. We checked: joining hyphenated words instead would
  match the reference only 1–2 times per condition.
- **Numbers aren't normalized**: Whisper's `20` vs the transcript's `twenty`
  counts as an error (about 3% of utterances have digits).

**Whisper** ([`src/transcribe.py`](src/transcribe.py))
- `openai/whisper-small`, Hugging Face `transformers`, greedy decoding,
  at most 225 new tokens, batches of 16.
- Three conditions: **auto-detect**, **forced `<|en|>`**, **forced `<|es|>`**.
  Forcing a token is the experiment, not a bug.
- **Checking the token.** `transformers` strips the language token from the
  output, so we run Whisper's own language-detection step separately. Where
  auto-detect chose English or Spanish, its transcript matched the forced run
  in that language for 5,031 of 5,035 utterances (99.9%). For 749 utterances
  (12.9%), auto picked neither.

**Scoring** ([`src/metrics.py`](src/metrics.py))
- Each reference word gets one label from the `jiwer` alignment: `correct`,
  `sub` or `deletion`. Error rate = (sub + del) / words; WER adds insertions.
- Gaps are always computed **within one language**, and against **"other in
  mixed"**: non-switch words from the same mixed utterances (same speakers,
  same style), not just all other words.
- 95% CIs: bootstrap, resampling whole utterances 1,000 times (seed 42); a
  difference is computed on the same resamples as its two groups.
- Heuristics, labelled as such: a substitution counts as **other-language**
  when `wordfreq` puts Whisper's word at least 1 zipf point higher in the
  other language; a word is **frequent** (mostly function words) at zipf ≥ 6
  in its own language.
- Flags: hallucination (transcript > 2× the reference), repetition loops
  (hit the token limit), digits.

**Surprisal** ([`src/surprisal.py`](src/surprisal.py))
- The 617 mixed utterances only (every switch-adjacent word is in one).
- **Teacher forcing**: the decoder gets the correct transcript after the
  prefix `<|startoftranscript|><|majority language|><|transcribe|><|notimestamps|>`;
  one forward pass, no generation. Surprisal = −log p of each correct token,
  in nats, summed over a word's tokens. The code checks that per-word tokens
  add up to the whole sentence's tokens.
- **Shuffled audio** = a clip of similar length from a *different recording*
  (random among the 10 closest in length, seed 42). Δ = shuffled − real
  surprisal: how much the real audio helped.
- **Each utterance's first word is left out.** References are lowercase, so
  the first word is very surprising (Whisper expects a capital), and an
  "after" word can never be first.
- Robustness: without lowercase *i*, per token instead of per word, and with
  the tag fix: after − before stays positive in every check. A check for
  clause-boundary punctuation removed no words, because the transcripts mark
  only utterance-final punctuation; we didn't test that explanation another
  way.

## Limitations

- Five conversations from one community, and one model size: the results
  are about Miami Spanish–English conversational speech and whisper-small.
- Language tags are automatic. About 6% of switch-adjacent words (94 of
  1,625) sit next to switches likely created by tagging errors; fixing them
  leaves the main gaps essentially unchanged.
- References are lowercase with no punctuation, unlike Whisper's training
  text, so all surprisal values are inflated. The comparisons are relative,
  which matters less.
- Shuffled audio is an imperfect stand-in for "no audio": it's real speech,
  just the wrong speech.
- Many comparisons: a few intervals barely clear zero, so we lean on the
  large effects.

## Ethics and license

- **The corpus** is the Bangor Miami corpus, free to download from
  [BangorTalk](https://bangortalk.org.uk/) under GPLv3. BangorTalk asks users
  to follow the TalkBank Code of Ethics and to acknowledge the corpus (see
  [References](#references)). Its terms don't allow training a large
  language model on it unless all of that model's training data is public.
  **We train nothing**: Whisper is used zero-shot. We did not train, fine-tune or modify any model with the corpus; BangorTalk's local-device condition applies to fine-tuning, which this project does not do.
- **This repository holds no corpus content**: no audio, no transcripts, and
  no Whisper transcripts of the corpus audio. `results/` holds only counts,
  rates and confidence intervals; the tests use made-up sentences; notebook
  outputs are stripped before commit (`nbstripout`), because they would show
  transcript text. The notebooks keep corpus files and everything derived
  from them in one folder on your own Google Drive, to delete when you're
  done.
- This public repository was created fresh from the final state of our
  private working repository, whose early history contained a few corpus
  fragments.
- The language-detection result matters for fairness: short Spanish turns
  are often labelled English, so off-the-shelf transcription can quietly fail
  Spanish speakers.

## AI use

Claude Code (Anthropic) wrote most of the code in `src/`, the unit tests and
the notebook cells, from a written plan of the hypotheses, methods and
scope. We reviewed, iterated on, and ran everything cell-by-cell, checked the outputs (including listening to clips), and made the analysis decisions. We had Claude produce this public repo version in order to not post corpus content. 

## References

- **Corpus:** M. Deuchar, P. Davies, J. R. Herring, M. C. Parafita Couto and
  D. Carter, "Building bilingual corpora," in E. M. Thomas and I. Mennen
  (Eds.), *Advances in the Study of Bilingualism*, Multilingual Matters, 2014,
  pp. 93–110. Bangor Miami corpus, [bangortalk.org.uk](https://bangortalk.org.uk/).
- **Whisper:** A. Radford, J. W. Kim, T. Xu, G. Brockman, C. McLeavey and
  I. Sutskever, "Robust speech recognition via large-scale weak supervision,"
  ICML 2023.
