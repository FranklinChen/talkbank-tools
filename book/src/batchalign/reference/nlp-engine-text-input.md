# NLP Engine Text Input Expectations

**Status:** Current
**Last updated:** 2026-11-25 17:19 EST

Comprehensive reference for what text format each NLP engine/tool in batchalign3
expects as input, what preprocessing is applied, and what would break if raw
CHAT structural markers leaked through.

## Architecture Summary

Batchalign3 enforces a strict ownership boundary:

- **Rust** owns all CHAT parsing, text extraction, normalization, cache keying,
  and result injection.
- **Python** is a stateless ML inference server -- it receives structured data
  (word lists, audio paths, joined text) and returns raw model output.

NLP engines never see raw CHAT text. Every engine receives text that has
already passed through Rust's `Word::cleaned_text()` extraction, which strips
all CHAT markers at parse time.

### The `cleaned_text()` Contract

`Word::cleaned_text()` (defined in `../chatter/crates/talkbank-model/src/model/content/word/word_type.rs:190`)
concatenates only two `WordContent` variants:

- `WordContent::Text` -- base graphemes
- `WordContent::Shortening` -- elided material restored (e.g., `(be)cause` becomes `because`)

All other variants are excluded:

| Excluded variant | CHAT surface form | Example |
|---|---|---|
| `OverlapPoint` | overlap markers | `word` (with embedded overlap points removed) |
| `CAElement` | prosodic markers | removed |
| `CADelimiter` | paired prosodic markers | removed |
| `StressMarker` | primary/secondary stress | removed |
| `Lengthening` | syllable lengthening `:` | removed |
| `SyllablePause` | syllable pause `^` | removed |
| `UnderlineBegin/End` | underline control chars | removed |
| `CompoundMarker` | compound `+` | removed |

Additionally, the extraction layer (`extract.rs`) uses `ChatCleanedText` -- a
provenance newtype wrapping the output of `cleaned_text()`. The parallel
`ChatRawText` newtype preserves the original CHAT surface form for roundtrip
serialization but is never sent to NLP engines.

CHAT category prefixes (`&-`, `&~`, `&+`, `0`) and form-type markers (`@c`,
`@b`, `@s`, etc.) are also stripped by the parser before `cleaned_text()`
returns.

### The underscore `_`

In CHAT, `_` writes one word in several parts: a linkage (`Santa_Claus`,
`Green_Eggs_and_Ham`), an irregular combination (`how_about`), a spelled-out
acronym (`c_d`), or a multiword filler (`&-you_know`). It is not a compound
marker: `+` is (`WordContent::CompoundMarker`). The parser keeps `_` inside
the word's `WordContent::Text`, so **`cleaned_text()` keeps it**:
`Santa_Claus` is cleaned to `Santa_Claus`, while `ice+cream` is cleaned to
`icecream`. (Chatter v0.34.3, `talkbank-model`
`model/content/word/lexical.rs`: `Text` contributes its letters,
`CompoundMarker` contributes nothing.)

No single function decides what happens to `_` after that. Each consumer
makes its own choice:

| Consumer | What the engine receives for `Santa_Claus` | Where |
| --- | --- | --- |
| Stanza morphotag | `Santa_Claus`, one boundary of the space-joined text; the realigner holds Stanza to it, so it stays one token | `batchalign/inference/morphosyntax.py` (`StanzaInput.text`) |
| `%mor` stem written back | the UD lemma with every `_` and `+` deleted: `SantaClaus` | `crates/batchalign-transform/src/morphosyntax/mor_word.rs` (`clean_lemma`) |
| Stanza utseg | `Santa_Claus`, one word of the space-joined text | `crates/batchalign-transform/src/utseg.rs` (batch item text) |
| Wave2Vec FA (default) | the word `Santa_Claus`; `_` is not in the MMS alphabet, so it becomes the `*` wildcard | `batchalign/inference/fa_ctc_resources.py` (`MmsTargetSequence.from_words`) |
| Whisper FA | the joined text with every `_` replaced by a space: `Santa Claus` | `crates/batchalign-pyo3/src/worker_fa_exec.rs` (`join_fa_words`) |
| Whisper FA, mapping back | letters and digits only, so `santaclaus` is matched across Whisper's tokens | `crates/batchalign/src/chat_ops/fa/alignment/token_map.rs` (`normalize_fa_alignment_unit`) |
| FA, filler (`&-you_know`) | split at `_` into `you`, `know`, and the timings folded back into one word | `crates/batchalign/src/chat_ops/fa/mod.rs` (`model_word_parts`), merged in `chat_ops/fa/injection.rs` |
| UTR (space-delimited languages) | one unit per CHAT word, `Santa_Claus`, against the recognizer's separate `Santa` and `Claus` | `crates/batchalign/src/chat_ops/fa/utr/token_text.rs` (`project_words`) |
| Translation | `Santa_Claus`, unchanged | `crates/batchalign-transform/src/translate.rs` (`TranslatableWord`) |
| WER conformance (benchmark) | split at `_` into `Santa`, `Claus` | `crates/batchalign-transform/src/wer_conform.rs` |

**Observed output.** BA3 0.8.8 `morphotag` on a five-utterance authored file
(2026-11-25):

```text
*MOT:   Santa_Claus is coming .
%mor:   propn|SantaClaus aux|be-Fin-Ind-Pres-S3 verb|come-Part-Pres .
*MOT:   how_about we read Green_Eggs_and_Ham ?
%mor:   noun|howabout pron|we-Prs-Nom-P1 verb|read-Fin-Ind-Pres-P1 propn|GreenEggsandHam ?
%gra:   1|0|ROOT 2|3|NSUBJ 3|1|ACL-RELCL 4|3|OBJ 5|1|PUNCT
*CHI:   I want a c_d &-you_know .
%mor:   pron|I-Prs-Nom-S1 verb|want-Fin-Ind-Pres-S1 det|a-Ind-Art noun|cd .
*MOT:   we went to New_York for ice_cream .
%mor:   ... propn|NewYork adp|for noun|icecream .
*MOT:   we went for ice+cream .
%mor:   ... adp|for noun|icecream .
```

Each linkage gets exactly one `%mor` item, so the `%mor` alignment count
holds. A filler gets none, as for every filler.

**Findings.** These are recorded here and have not been fixed:

1. **The `%mor` stem loses the linkage.** `clean_lemma` deletes `_`, so
   `ice_cream`, `ice+cream` and `icecream` all write `noun|icecream`, and
   `Santa_Claus` writes `propn|SantaClaus`. Chatter accepts `_` in a UD
   `%mor` stem (`propn|Santa_Claus` validates), so the deletion is not needed
   for validity. The deletion came with the Python port and nothing records a
   reason for it.
   CLAN MOR keeps the parts: it sends a capitalized word containing `_` to its
   proper-noun path, and splits a compound's stem at `+`, `_` and `-` on
   `%mor` (CLAN source, `mor/mor.cpp`). Keeping `_` in the stem would follow CHAT more closely. One
   catch: `sanitize_mor_text` (`morphosyntax/ud_types.rs`) already uses `_`
   to replace `|`, `#`, `-`, `&`, `$` and `~` in stems, so a stem `_` would
   then have two meanings.
2. **Stanza analyzes a linkage as one unknown token.** POS for a proper-noun
   linkage comes out right (`propn`). An irregular combination gets a guess,
   and the guess can distort the dependency parse: `how_about` became `noun`
   and the utterance's `ROOT`, with `read` attached to it as a relative
   clause. Sending the parts as separate tokens and folding their analysis
   back into one `%mor` item would need the same word-to-token mapping the
   MWT realigner already does.
3. **The engines disagree with one another.** Whisper FA turns `_` into a
   space; Wave2Vec FA turns it into a wildcard. FA splits fillers but not
   linkages, UTR splits neither, and translation and WER handle it
   differently again. For a linkage UTR's exact fast path cannot match
   `Santa_Claus` against the recognizer's `Santa` `Claus`, so the word is
   left to the fuzzy aligner or to its neighbours. That last point is read
   from the code and has not been measured. One shared, typed "parts of a
   word" projection (a `_`-joined word as a non-empty list of parts),
   consumed by every engine adapter, would replace these local choices.


---

## Engine-by-Engine Reference

### 1. Whisper (OpenAI) -- ASR

**Task:** Automatic speech recognition (audio to text).

**Input:** Audio waveform (numpy array or file path). No text input.

**Output:** Raw text chunks with timestamps. Whisper produces its own text --
batchalign3 does not send any text to Whisper for ASR.

**Preprocessing by Rust:** None for ASR input (audio only). The control plane
converts the language from ISO 639-3 to Whisper's own token (`eng` -> `en`,
`jav` -> `jw`) and sends it to the worker at spawn as
`WhisperDecodeLanguageV2`; see
[Whisper ASR: language support](whisper-asr.md#language-support).

**Post-processing by Rust (`asr_postprocess/`):** The raw Whisper output goes
through a multi-stage Rust pipeline before becoming CHAT:

1. Compound merging (3,584 known compound pairs after dedup; see
   `crates/batchalign-transform/src/asr_postprocess/compounds.rs`)
2. Han-script normalization (simplified to Hong Kong traditional + domain
   replacements for `yue`; simplified to Taiwan traditional for `nan`), once per
   monologue, before any splitting
3. Multi-word splitting (space-separated tokens get timestamp interpolation)
4. Number expansion via chatter's `talkbank_transform::num_words`
   (cardinal tables plus CJK numerals); Batchalign's `num2text.rs`
   adds only Portuguese indicator ordinals in front of it. See
   [Number Expansion](../architecture/number-expansion.md).
5. Long turn splitting (>300 words)
6. Retokenization (split into utterances by punctuation)
7. Disfluency replacement (`um` -> `&-um`, `'cause` -> `(be)cause`)
8. N-gram retrace detection (repeated n-grams wrapped in `<...> [/]`)

**CHAT markers in output:** Not applicable -- Whisper produces raw natural
language text. CHAT structural notation is synthesized by Rust during CHAT
assembly.

**Unicode:** Whisper handles Unicode natively (multilingual model). Output
contains Unicode text for all supported languages.

**Source files:**
- `batchalign/inference/asr.py` (Python: `infer_whisper_prepared_audio()`, `_infer_whisper()`)
- `crates/batchalign/src/runner/dispatch/transcribe_pipeline.rs` (Rust: orchestration)
- `crates/batchalign-transform/src/asr_postprocess/` (Rust: post-processing pipeline)

---

### 2. Rev.AI -- ASR

**Task:** Cloud ASR (audio to text with speaker diarization).

**Input:** Audio file uploaded via HTTP multipart. No text input.

**Output:** JSON transcript with speaker-attributed monologues containing
timed word elements.

**Preprocessing by Rust:** The Rust `batchalign::revai` module
(`crates/batchalign/src/revai/`) handles:
- Byte-owned multipart upload from a verified `PreparedRevProviderMedia`
  artifact, with retry logic
- Language specification (ISO 639-1 code or `"auto"` for auto-detection)
- Speaker count hint for diarization
- `skip_postprocessing` option

**Post-processing by Rust:** Rev.AI transcript words go through
`extract_timed_words()` in `client.rs` which:
- Sorts elements by start timestamp
- Trims whitespace from word values
- Filters empty values
- Converts seconds to milliseconds

The resulting timed words then enter the same Rust ASR post-processing
pipeline as Whisper output (compound merging, number expansion, etc.).

**CHAT markers in output:** Not applicable -- Rev.AI produces raw natural
language text.

**Unicode:** Rev.AI handles Unicode natively.

**Source files:**
- `crates/batchalign/src/revai/client.rs` (Rust: HTTP client, transcript extraction)
- `crates/batchalign/src/revai/types.rs` (Rust: API types)
- `crates/batchalign/src/transcribe/infer.rs` (Rust: dispatch)

---

### 3. Stanza (Stanford NLP) -- Morphosyntax

**Task:** POS tagging, lemmatization, dependency parsing.

**Input:** Space-joined cleaned words followed by the utterance terminator,
one utterance per "sentence", multiple sentences separated by `\n\n`.

**What Stanza receives:**

```text
cleaned_word1 cleaned_word2 cleaned_word3 .\n\ncleaned_word4 cleaned_word5 ?
```

The terminator is evidence for the model, never data: `StanzaInput` in
`batchalign/inference/morphosyntax.py` appends it to the text and to the
realigner's boundaries and strips it by position on the way back, so it never
becomes a `%mor` item. It is sent for every language. Italian needs it
(`dammela` does not MWT-expand without a period; see `stanza-limitations.md`),
and English was measured on 2026-09-10 (100 CHILDES files, 14,347 utterances,
same input and Stanza 1.14.0 with and without it): withholding it changed
6.9% of `%mor` lines and lost more structural analyses (copulas,
demonstratives, verb/gerund) than it gained, so it stays. The lexical
misreadings it causes on closed-class words (`whoops` as a plural noun,
`byebye` as a noun, `ssh` as a verb) are corrected by the lexicon constraint,
Defect 9; `doggy` as an adjective is not, because MOR itself could derive that
reading (`dog` + `-y`). A tag or response the lexicon leaves ambiguous
(`... (.) okay ?`) is settled by evidence Stanza never receives at all: the
CHAT pauses and separators, read off the AST per utterance and applied
after the parse (Defect 11). CHAT contractions the MWT expander does not
know (`hafta`, `gimme`, `dunno`) are sent as written and expanded after the
parse into the shape Stanza gives the expanded words (Defect 10).

This is constructed in `batchalign/inference/morphosyntax.py:273`:

```python
text = " ".join(words).strip()
```

Then multiple utterances are joined:

```python
combined = "\n\n".join(texts)
```

**Preprocessing pipeline (Rust -> Python):**

1. **Rust admits CHAT** through `ParsedFile::parse()`, binding the selected
   analysis replacement plan to the same source parse and validating retained input
2. **Rust extracts words** via `collect_utterance_content()` using `TierDomain::Mor`
3. Each word's `cleaned_text()` is collected -- this strips all CHAT markers
4. Word texts are sent as `Vec<String>` in the `MorphosyntaxBatchItem`
5. **Python joins** words with spaces: `" ".join(words).strip()`

Note: The `morphosyntax/preprocess.rs` file defines `prepare_text()` which
also strips parentheses, but this is used only in certain Rust-side paths.
The Python `morphosyntax.py` explicitly avoids stripping parentheses (line
268-271 comment: "Do NOT strip parentheses here -- Rust cleaned_text() already
handles CHAT notation").

**Stanza pipeline configuration (`batchalign/worker/_stanza_loading.py`):**
Per-language MWT eligibility is **capability-driven**: the loader reads
the language's catalog entry (`language_capability(lang)`); languages
where the cached catalog reports
`has("mwt")` get the postprocessor and `tokenize_no_ssplit=True`,
others fall back to `tokenize_pretokenized=True`. No allowlist of MWT
languages exists.

| Language class | `tokenize_pretokenized` | `tokenize_no_ssplit` | `tokenize_postprocessor` | MWT |
|---|---|---|---|---|
| entry without `mwt` (e.g. Japanese, Chinese, Korean, Swedish today) | `True` | `True` | None | No |
| entry with `mwt` (e.g. English, French, German, Italian, Hebrew, Greek) | (model decides) | `True` | Custom realigner | Yes (English uses `gum`) |

**Key Stanza behaviors:**

- **`tokenize_pretokenized=True`**: Stanza preserves the input word boundaries
  exactly. "ice-cream" stays as one token. "don't" stays as one token.
  Stanza does not re-tokenize.

- **`tokenize_no_ssplit=True`**: Stanza treats `\n\n` as sentence boundaries
  (matching batchalign's one-utterance-per-sentence convention) but does not
  attempt automatic sentence splitting within a sentence.

- **MWT languages with `tokenize_postprocessor`**: Stanza's neural tokenizer
  runs but a custom realignment callback (`_tokenizer_realign.py`) merges
  any spurious splits back to match the original CHAT words. English
  contractions (e.g., "don't") are flagged as MWT candidates so Stanza's
  MWT processor can expand them (do + n't). Words like "o'clock" are
  suppressed from MWT expansion.

- **Mandarin retokenize mode** (`--retokenize` with `cmn`/`zho`): A separate
  Stanza pipeline with `tokenize_pretokenized=False` is loaded. Words are
  joined without spaces (`"".join(words)`) and Stanza's neural tokenizer
  segments them.

- **Cantonese retokenize mode** (`--retokenize` with `yue`): PyCantonese's
  `segment()` function re-segments per-character tokens before Stanza
  processes them. Only runs when all CJK tokens are single characters
  (per-character ASR output).

**What would break with CHAT markers:**

- Stanza's tokenizer would split on structural markers (e.g., `word` containing
  embedded overlap points, or form-type suffixes like `@c`), producing
  incorrect token counts that would cause word-count mismatches in the
  injection layer.
- POS tagging would be severely degraded -- unknown tokens containing `@`, `+`,
  Unicode prosodic markers would all get `X` (unknown) POS tags.
- Lemmatization would fail to find dictionary entries.
- Dependency parsing would produce garbage structures.

**Unicode:** Stanza handles Unicode correctly. All text is already Unicode
(CHAT is UTF-8).

**Source files:**
- `batchalign/inference/morphosyntax.py` (Python: `batch_infer_morphosyntax()`)
- `batchalign/inference/_tokenizer_realign.py` (Python: MWT realignment)
- `batchalign/worker/_stanza_loading.py` (Python: pipeline configuration)
- `crates/batchalign-transform/src/morphosyntax/payload.rs` (Rust: payload collection)
- `../chatter/crates/talkbank-transform/src/extract.rs` (Rust: word extraction)

---

### 4. Stanza -- Utterance Segmentation (Constituency Parsing)

**Task:** Constituency parsing to determine utterance boundaries.

**Input:** Space-joined cleaned words, one utterance per call.

**What Stanza receives:**

```python
doc = nlp(" ".join(item.words))
```

(call site in `batchalign/inference/utseg.py::batch_infer_utseg`)

**Preprocessing:** Same as morphosyntax -- words arrive as `Vec<String>` of
cleaned text from Rust extraction, joined with spaces in Python.

**Stanza pipeline:** Configured with `tokenize_pretokenized=True` (preserves
word boundaries) and constituency parsing enabled. It is built once per worker
and language by `load_utseg_pipeline()` in `_stanza_loading.py`, through the
shared pipeline cache (key `{lang}:utseg`), and every batch calls it through
that entry's guard.

**Output:** Constituency tree bracket notation strings. Rust parses the tree
strings and computes word-to-utterance assignments.

**Source files:**
- `batchalign/inference/utseg.py` (Python: `batch_infer_utseg()`)
- `batchalign/worker/_stanza_loading.py` (Python: `load_utseg_pipeline()`)
- `crates/batchalign/src/utseg.rs` (Rust: assignment computation)

---

### 5. Stanza -- Coreference Resolution

**Task:** Coreference chain detection (English only).

**Input:** Pre-tokenized sentences (list of word lists) joined as:

```python
text = "\n\n".join(" ".join(s) for s in item.sentences)
```

(call site in `batchalign/inference/coref.py::batch_infer_coref`)

**Stanza pipeline:** Configured with `tokenize_pretokenized=True` and
processors `"tokenize, coref"` with the
`ontonotes-singletons_roberta-large-lora` package.

**Preprocessing:** Words arrive from Rust as `list[list[str]]` (sentences of
cleaned words). Python joins them and Stanza preserves the tokenization.

**Output:** Per-word coreference chain annotations with chain IDs and
start/end flags. Rust builds CHAT `%xcoref` bracket notation from these.

**Source files:**
- `batchalign/inference/coref.py` (Python: `prepare_coref()` at the coref
  task load; `batch_infer_coref()` builds, runs and releases the pipeline)
- `crates/batchalign/src/coref.rs` (Rust: injection)

---

### 6. Whisper / Wave2Vec -- Forced Alignment

**Task:** Align known words to audio to produce word-level timestamps.

**Input (Whisper FA):** Audio chunk (tensor) + one string, the words joined by `join_fa_words`
(`crates/batchalign-pyo3/src/worker_fa_exec.rs`), which also replaces every
`_` with a space (see [the underscore](#the-underscore-_)).

Whisper FA uses `handle.processor()` which tokenizes the text internally. The
text is fed through as a "forced" transcription target.

**Input (Wave2Vec FA):** Audio chunk (tensor) + word list. Wave2Vec
operates at the character level:

First each word is READ (`MmsReader`, `batchalign/inference/mms_reading.py`):
a word with no letter outside the Latin script passes through as written; a
Han word becomes pinyin (`zho`, `cmn`) or jyutping (`yue`), or is left
unheard for any other worker language; kana, Hangul and other scripts are
romanized with uroman. See
[What the MMS aligners hear](forced-alignment.md#what-the-mms-aligners-hear).

The reading is turned into labels by the model's alphabet
(`MmsAlphabet`, `batchalign/inference/fa_ctc_resources.py`), the only
code that mints a reading: each lowercased character is looked up, and a
character the alphabet lacks is the `*` wildcard in text read as written
(`_` included) and dropped from a romanizer's output. A word left with no
real letter is unheard: it keeps one wildcard slot and gets no timing.

**Preprocessing by Rust:** Words are extracted from the CHAT AST using
`TierDomain::Wor` (the %wor alignment domain). `cleaned_text()` is used.
Rust groups words by audio time windows before sending to Python.

**What would break with CHAT markers:**
- Whisper FA: The text would not match the audio content, producing garbage
  alignments or alignment failures.
- Wave2Vec FA: CHAT markers like `@`, `+`, Unicode prosodic markers would
  map to `*` (wildcard), corrupting the character-level CTC alignment.

**Source files:**
- `batchalign/inference/fa.py` (Python: `infer_whisper_fa()`, `infer_wave2vec_fa()`)
- `crates/batchalign/src/chat_ops/fa/extraction.rs` (Rust: word extraction for FA)
- `crates/batchalign/src/chat_ops/fa/` (Rust: grouping, injection, postprocess)

---

### 7. Cantonese FA (Wave2Vec + PyCantonese Jyutping)

**Task:** Forced alignment for Cantonese, with hanzi-to-jyutping preprocessing.

**Input:** Audio chunk + word list. Before alignment, hanzi characters are
converted to Jyutping romanization (tone-stripped, syllables joined with
apostrophes) via PyCantonese's `characters_to_jyutping()`, by the `yue`
worker's MMS reader; other words are read as for any MMS worker (Latin as
written, other scripts through uroman).

**Preprocessing:** Same Rust extraction as standard FA (`TierDomain::Wor`,
`cleaned_text()`), then Python-side jyutping conversion.

**Source files:**
- `batchalign/inference/languages/cantonese/_cantonese_fa.py` (Python: jyutping)
- `batchalign/inference/mms_reading.py` (Python: the reader that calls it)

---

### 8. Tencent Cloud ASR -- Cantonese/Mandarin ASR

**Task:** Cloud ASR for Cantonese and Mandarin.

**Input:** Audio file path. No text input -- this is pure ASR.

**Output:** Speaker-attributed monologues with timed word elements. The
`TencentRecognizer` uploads audio to Tencent COS, submits an ASR task,
polls for completion, and returns raw results.

**Post-processing:** Raw Tencent output is returned as `MonologueAsrResponse`
to Rust. Rust then applies the standard ASR post-processing pipeline
(compound merging, number expansion, Cantonese normalization via `ferrous-opencc`, etc.).

**Cantonese normalization:** Tencent returns simplified Chinese characters.
They cross the provider bridge unchanged; the server's post-processing
normalizes the whole monologue once, in `han_script.rs`:
1. `ferrous-opencc` crate: simplified to traditional Chinese conversion
2. 31-entry Aho-Corasick domain replacement table for Cantonese-specific
   character corrections

**Source files:**
- `batchalign/inference/languages/cantonese/_tencent_asr.py` (Python: transport)
- `batchalign/inference/languages/cantonese/_tencent_api.py` (Python: Tencent SDK wrapper)
- `crates/batchalign-transform/src/asr_postprocess/han_script.rs` (Rust: normalization)

---

### 9. Aliyun NLS -- Cantonese ASR

**Task:** Cloud ASR for Cantonese via Aliyun's streaming websocket API.

**Input:** WAV audio streamed over websocket. No text input.

**Output:** Sentence-level results with per-word timestamps. The websocket
`SentenceEnd` callbacks return `AliyunSentenceResult` objects containing
words and sentence text.

**Post-processing:** Raw Aliyun sentences are projected to the standard
monologue format via `batchalign_core.aliyun_sentences_to_asr()` (a Rust
function exposed to Python). Rust owns the sentence-only fallback
tokenization plus the monologue/timed-word projection. Standard ASR
post-processing (including Cantonese normalization) follows.

**Source files:**
- `batchalign/inference/languages/cantonese/_aliyun_asr.py` (Python: websocket transport)

---

### 10. FunASR (SenseVoice) -- Cantonese/Multilingual ASR

**Task:** Local ASR using the FunASR/SenseVoice model.

**Input:** Audio file path. No text input.

**Output:** Speaker-attributed monologues with timed elements, returned as
`MonologueAsrResponse`. The `FunAudioRecognizer` wraps the FunASR `AutoModel`
with VAD (voice activity detection) and timestamp output.

**Post-processing:** Same as other ASR engines -- Rust applies compound
merging, number expansion, Cantonese normalization, etc.

**Source files:**
- `batchalign/inference/languages/cantonese/_funaudio_asr.py` (Python: provider)
- `batchalign/inference/languages/cantonese/_funaudio_common.py` (Python: FunASR model wrapper)

---

### 11. PyCantonese -- Cantonese Word Segmentation and POS

**Task:** (a) CJK word segmentation for Cantonese; (b) POS tag override for
Cantonese.

**Input (segmentation):** Joined string of per-character tokens:

```python
text = "".join(words)
return pycantonese.segment(text)
```

(from `morphosyntax.py` line 119)

Only runs when `--retokenize` is requested for `lang=yue` AND all CJK tokens
are single characters (indicating per-character ASR output). Multi-character
CJK tokens are preserved as-is.

**Input (POS override):** List of word texts extracted from Stanza's UD output:

```python
texts = [w.get("text", "") for w in ud_words]
tagged = pycantonese.pos_tag(texts)
```

(from `morphosyntax.py` lines 136-140)

This runs for ALL Cantonese morphotag operations (not just retokenize),
replacing Stanza's `upos` tags with PyCantonese's POS tags. Stanza's
Mandarin-trained model scores ~50% on Cantonese vocabulary; PyCantonese
scores ~94%.

**What would break with CHAT markers:** PyCantonese's segmenter would produce
incorrect word boundaries if CHAT markers were embedded in the input string.
The POS tagger would assign incorrect tags to tokens containing `@`, `+`, etc.

**Source files:**
- `batchalign/inference/morphosyntax.py` (Python: `_segment_cantonese()`, `_override_pos_with_pycantonese()`)

---

### 12. Google Translate / Seamless M4T -- Translation

**Task:** Translate utterance text to English.

**Input:** what the speaker produced, as a single string:

```python
translated = _translate(item.text, src_lang)
```

(from `translate.py` line 72)

The `text` field is rendered by Rust and arrives ready to send. Rust collects a
typed `TranslationSource` per utterance (`collect_translate_payloads()` in
`batchalign-transform/src/translate.rs`): every word the speaker produced, in
transcript order, with retraced words and filled pauses included and each word
as its cleaned text, followed by the utterance's terminator.
`TranslationSource::render()` is the one place that text is built. It joins
words with spaces and attaches punctuation, except in Han script (`zho`, `cmn`,
`yue`, `wuu`, `nan`, `hak`), where words are joined without spaces and a period
is written as the ideographic full stop. Words that were not produced are left
out: `0`-prefixed omissions, `&~` nonwords, `&+` fragments and the
untranscribed markers `xxx` / `yyy` / `www`. So is CHAT-only notation: only the
comma travels among separators, and only a period, question mark or exclamation
mark among terminators (`+...`, `+/.` and the other CHAT tokens send nothing).

**What would break with CHAT markers:** Translation quality would degrade --
the model would attempt to translate CHAT notation as natural language. CHAT
markers like `&-um`, `(be)cause`, `@s:eng` would produce nonsense translations,
which is why a filled pause arrives as `um` rather than `&-um`.

**Source files:**
- `batchalign/inference/translate.py` (Python: `batch_infer_translate()`)
- `crates/batchalign/src/translate/mod.rs` (Rust: payload collection and injection)

---

### 13. Pyannote / pyannoteAI -- Speaker Diarization

**Task:** Identify speaker turns from audio.

**Input:** Audio waveform (numpy array) + sample rate. No text input.

**Output:** Timestamped speaker segments with speaker IDs.

**Source files:**
- `batchalign/inference/speaker.py` (Python: `infer_speaker_prepared_audio()`)

---

## Summary Table

| Engine | Task | Input Type | Text Format | Pre-tokenized? | CHAT Markers Safe? |
|---|---|---|---|---|---|
| Whisper ASR | ASR | Audio only | N/A | N/A | N/A |
| Rev.AI | ASR | Audio only | N/A | N/A | N/A |
| Stanza (morphosyntax) | POS/lemma/dep | Space-joined words | `cleaned_text()` | Yes (most langs) | No |
| Stanza (utseg) | Constituency | Space-joined words | `cleaned_text()` | Yes | No |
| Stanza (coref) | Coreference | Space-joined sentences | `cleaned_text()` | Yes | No |
| Whisper FA | Alignment | Space-joined words + audio | `cleaned_text()` | N/A (decoder input) | No |
| Wave2Vec FA | Alignment | Word list + audio | `cleaned_text()`, lowercased | N/A (char-level CTC) | No |
| Cantonese FA | Alignment | Word list + audio | `cleaned_text()`, jyutping | N/A | No |
| Tencent ASR | ASR | Audio only | N/A | N/A | N/A |
| Aliyun NLS | ASR | Audio only | N/A | N/A | N/A |
| FunASR | ASR | Audio only | N/A | N/A | N/A |
| PyCantonese (seg) | Segmentation | Joined chars | `cleaned_text()`, joined | Own tokenizer | No |
| PyCantonese (POS) | POS tagging | Word list | Stanza output text | N/A | No |
| Google Translate | Translation | Joined text | `cleaned_text()` | N/A | No |
| Pyannote/pyannoteAI | Diarization | Audio only | N/A | N/A | N/A |

## CHAT Structural Markers That Are Stripped

For reference, these are the CHAT markers that `cleaned_text()` and the
extraction pipeline remove before any text reaches an NLP engine:

| Marker | Example | Meaning |
|---|---|---|
| Category prefixes | `&-um`, `&~well`, `&+oh`, `0word` | Filled pause, filler, phonological fragment, omitted word |
| Form-type suffixes | `word@c`, `word@b`, `word@s:eng` | Child form, babbling, second language |
| Overlap points | (Unicode markers within words) | Conversational analysis overlap |
| CA prosodic markers | (Unicode markers within words) | Pitch, stress, prosody |
| Lengthening | `wo:rd` | Lengthened syllable |
| Syllable pause | `wo^rd` | Pause within word |
| Compound marker | `ice+cream` | Compound word boundary |
| Stress markers | (Unicode markers) | Primary/secondary stress |
| Shortening parens | `(be)cause` | Omitted sound (restored to `because`) |
| Timing bullets | `[bullet ranges]` | Word-level timestamps |
| Scoped annotations | `[= text]`, `[: text]`, `[!]`, etc. | Error coding, replacement, emphasis |

All of these are parsed into structured AST nodes by the CHAT parser and
are excluded from `cleaned_text()`, which concatenates only `WordContent::Text`
and `WordContent::Shortening` elements.
