# Language-Specific Processing Overview

**Status:** Current
**Last updated:** 2026-11-15 10:02 EST

This page is the single entry point for understanding how batchalign3 handles
non-English languages. It maps every stage of the processing pipeline to the
language-specific behavior at that stage.

## Pipeline Stages and Language Divergence

Every audio file flows through the same pipeline. At each stage, the pipeline
checks the language code and may take a different path:

```mermaid
flowchart TD
    input["Audio + lang code"]
    resolve["Model Resolution\n(lang → fine-tuned model)"]
    asr["ASR Transcription"]
    compound["Compound Merging"]
    numexp["Number Expansion\n(12 table langs + Chinese/Japanese)"]
    cantonorm["Han-script Normalization\n(yue, nan)"]
    rtlpunct["RTL Punctuation\nNormalization"]
    retok["Retokenization\n(punctuation-based)"]
    utseg["Utterance Segmentation\n(3 dedicated models)"]
    morpho["Morphosyntax\n(Stanza + per-lang workarounds)"]
    fa["Forced Alignment\n(Whisper/Wave2Vec/Cantonese FA)"]

    input --> resolve --> asr --> compound --> cantonorm
    cantonorm --> numexp --> rtlpunct --> retok --> utseg --> morpho --> fa

    style cantonorm fill:#f9e2b0
    style numexp fill:#d4edda
    style rtlpunct fill:#d4edda
    style morpho fill:#cce5ff
    style fa fill:#e2d5f1
```

## Where Each Language Diverges

### Stage 1: Model Resolution

The default `--asr-engine whisper` loads `openai/whisper-large-v3`
across every language (`batchalign/inference/asr.py:120`). UTR is
engine-based: `--utr-engine whisper` loads `openai/whisper-large-v3` at the
commit the manifest pins,
`--utr-engine rev` uses Rev.AI's cloud API, and
`--utr-engine tencent` routes to Tencent. There is no
per-language fine-tune resolver wired into `--asr-engine whisper` or
the UTR engines; per-language fine-tunes are opt-in through the
separate `--asr-engine whisper_hub` engine (see
[Whisper Hub ASR](whisper-hub-asr.md) for the seeded entries, today
only `mal → thennal/whisper-medium-ml`).

| Engine | Model |
|--------|-------|
| `--asr-engine whisper` (default) | `openai/whisper-large-v3` for all languages |
| `--asr-engine whisper_hub` | per-language HuggingFace fine-tune via `_RESOLVER` or explicit `--engine-overrides model_id` |
| `--utr-engine whisper` | `openai/whisper-large-v3` for every language, pinned to an exact commit |

See [Language Code Resolution](language-code-resolution.md) and
[Whisper ASR](whisper-asr.md) for the full picture.

### Stage 2: Number Expansion

Digit strings in ASR output are converted to language-appropriate word
forms by chatter's `talkbank_transform::num_words::expand_number`.

| Language group | Method | Example |
|----------------|--------|---------|
| Mandarin (zho, cmn) | Chatter CJK numerals (simplified) | 10000 → 一万 |
| Cantonese (yue), Japanese (jpn) | Chatter CJK numerals (traditional) | 10000 → 一萬 |
| Table languages | Chatter `num2lang.json` lookup | 5 → "five" (eng), "cinco" (spa), "cinq" (fra) |
| All others | Pass-through (no expansion) | 42 → "42" |

The table-driven languages are enumerated in chatter's `num2lang.json`
(`crates/talkbank-transform/data/num2lang.json` in the chatter
repository); that file is the canonical source, not a list maintained
here.

See [Number Expansion](number-expansion.md) for details on the CJK
numeral conversion and the table-based approach.

### Stage 3: Han-script Text Normalization (yue and nan only)

This stage activates only for the languages
`HanScriptNormalization::for_language` names. For Taiwanese (`nan`) it converts
simplified characters to Taiwan-standard traditional (`s2tw`) and nothing else.
For Cantonese (`yue`) it applies two transformations:

1. **Simplified → Traditional Chinese** via `ferrous-opencc` (embedded OpenCC
   `s2hk` conversion tables)
2. **31-entry domain replacement table** for Cantonese-specific character
   corrections (e.g., 系→係, 呀→啊, 中意→鍾意)

This runs in the core Rust pipeline (`batchalign`), **not** in a
separate plugin package. Every ASR engine's output benefits from it
automatically.

See [Cantonese Processing](languages/cantonese.md) for the full replacement
table and architecture.

For Taiwanese (`nan`), before each speaker turn is cut into chunks, each run of
one-character Han words the recognizer returned is grouped into words by
taibun's dictionary tokeniser, keeping its characters' timing; see
[Word segmentation](language-code-resolution.md#word-segmentation).

### Stage 4: RTL Punctuation Normalization

Arabic/Persian/Urdu punctuation is normalized to ASCII equivalents:

| RTL | ASCII |
|-----|-------|
| ؟ | ? |
| ۔ | . |
| ، | , |
| ؛ | ; |

Additionally, Japanese full-width period (。) is normalized to `.`, and
Spanish inverted punctuation (¿, ¡) is removed.

### Stage 5: Utterance Segmentation

Three languages have dedicated BERT-based utterance segmentation models:

| Language | Model | Source |
|----------|-------|--------|
| English | `talkbank/CHATUtterance-en` | TalkBank fine-tuned |
| Mandarin | `talkbank/CHATUtterance-zh_CN` | TalkBank fine-tuned |
| Cantonese | `PolyU-AngelChanLab/Cantonese-Utterance-Segmentation` | PolyU |

All other languages fall back to **punctuation-based splitting** (`.`, `?`,
`!`, and CHAT-specific terminators like `+...`, `+/.`).

See [Utterance Segmentation](utterance-segmentation.md).

### Stage 6: Morphosyntax (Stanza + Workarounds)

Stanza is the backbone for POS tagging, lemmatization, and dependency parsing.
Source correspondence, language-specific mapping and registered repairs share
that analysis. The current responsibilities are recorded below.

| Language | Processing responsibility | Reference |
| --- | --- | --- |
| English | GUM MWT package, typed UD content repairs and CHAT morphology conventions | [Stanza mitigation map](../architecture/stanza-defect-mitigation-map.md) |
| French | Native MWT components aligned to CHAT source words and French feature mapping | [French support](languages/french.md) |
| Japanese | Configured combined package and Japanese feature mapping | [Japanese morphosyntax](japanese-morphosyntax.md) |
| Hebrew | Hebrew UD feature extraction | [Hebrew morphosyntax](hebrew-morphosyntax.md) |
| Italian | Curated per-token repairs for registered word/clitic misanalyses | [Italian support](languages/italian.md) |
| Portuguese and Dutch | Source-bound realignment of native tokenizer/MWT output | [Stanza mitigation map](../architecture/stanza-defect-mitigation-map.md) |

Cross-language infrastructure:

| Feature | What | Reference |
|---------|------|-----------|
| MWT dispatch | Capability-driven: the language's entry in the cached Stanza catalog (`has("mwt")`) | [Stanza Limitations Defect 5](stanza-limitations.md#defect-5-mwt-processor-selection-must-come-from-the-live-capability-table-not-a-hardcoded-mirror) |
| ISO 639-3 → Stanza code mapping | The capability table: Rust's ISO 639-1 table plus the catalog and its aliases (`zho` → `zh-hans`, `nor` → `nb`), with `_STANZA_CODE_POLICY` for `cmn`/`yue` → `zh-hans` | [Language Code Resolution](language-code-resolution.md) |
| Number expansion | Table-driven via chatter's `num2lang.json` + built-in CJK numerals | [Number Expansion](number-expansion.md) |

### Stage 7: Forced Alignment

| Engine | Languages | Method |
|--------|-----------|--------|
| `wav2vec_fa` | All (default) | MMS FA CTC alignment over each word's romanized reading (Han read only for `zho`, `cmn`, `yue`); reports word start and end |
| `whisper_fa` | All | Whisper large-v2 cross-attention DTW; reports token onsets only |
| `wav2vec_canto` | All (as `wav2vec_fa`) | The same aligner and reader as `wav2vec_fa`; kept for existing commands |

A `yue` worker converts Chinese characters to tone-stripped jyutping
romanization before alignment, because Wave2Vec MMS was trained on romanized
text; both selections do this. See [Cantonese Processing](languages/cantonese.md).

## Language Code Flow

```mermaid
flowchart LR
    cli["CLI: --lang=yue"]
    iso3["ISO 639-3\n(3-letter, internal)"]
    resolve["Model resolver\n(yue → fine-tuned model)"]
    stanza["Stanza mapping\n(yue → zh)"]
    pipeline["Pipeline stages\n(yue triggers Cantonese norm)"]

    cli --> iso3
    iso3 --> resolve
    iso3 --> stanza
    iso3 --> pipeline
```

batchalign3 uses **ISO 639-3** (3-letter codes) internally everywhere.
Conversion to 2-letter codes only happens at the Stanza boundary. See
[Language Code Resolution](language-code-resolution.md).

## Cantonese Normalization Is Now Core

Older Python-only code paths did not apply Cantonese normalization uniformly
across every ASR path. Current `batchalign3` implements simplified-to-traditional
conversion plus the Cantonese replacement table once in Rust core and applies
it as a shared ASR post-processing stage, so every ASR engine benefits from
the same normalization contract.

Since 2026-09-16 "once" is literal: `AlignedNormalization`
(now reached through `HanScriptNormalization::admit` in
`crates/batchalign-transform/src/asr_postprocess/han_script.rs`) is the only
route to normalized text, and the server applies it a single time per
monologue, before any stage splits the words. The provider bridges and the
character tokenizer used to normalize as well, which mattered because the
transformation is not idempotent: `聯繫` normalized twice becomes `聯係`.

## Related Pages

- [Language Code Resolution](language-code-resolution.md), ISO mapping, model resolution
- [Cantonese Processing](languages/cantonese.md), normalization, char tokenization, FA
- [Hebrew Morphosyntax](hebrew-morphosyntax.md), HebBinyan, HebExistential
- [Japanese Morphosyntax](japanese-morphosyntax.md), verb forms, combined package
- [Number Expansion](number-expansion.md), chatter's cardinal tables and CJK numerals
- [Utterance Segmentation](utterance-segmentation.md), per-language models
- [Upstream defects and retirement](../developer/upstream-defect-policy.md), qualification and removal criteria
- [Whisper ASR](whisper-asr.md), engine selection, model IDs
- [Cantonese Language Support](languages/cantonese.md), engines, normalization, word segmentation, FA
- [Cantonese and CJK, Architecture](../../architecture/language-and-multilingual/cantonese-and-cjk.md), engine dispatch, normalization pipeline, segmenter selection
