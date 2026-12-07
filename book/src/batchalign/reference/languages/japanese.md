# Japanese Language Support

**Status:** Current
**Last modified:** {{git-dates:page}}

Japanese (`jpn`) uses Stanza's `combined` package, and under `--retokenize`
can divide transcriber words beside admitted particles before analysis.

## Quick Reference

| Pipeline Stage | Japanese-Specific Behavior |
|---------------|---------------------------|
| ASR | Whisper (default), no Japanese-specific alternatives |
| Text normalization | None, Japanese characters passed through as-is |
| Number expansion | Chinese number system (chatter's traditional-script CJK numerals) |
| Retokenize | Adds boundaries beside admitted independent particles and keeps existing boundaries |
| Morphosyntax | Stanza `ja` with forced `combined` package for all processors |
| MWT | Japanese Stanza models ship without an MWT processor |
| Forced alignment | Wave2Vec MMS (standard, no language-specific preprocessing) |

## Stanza Configuration

The analysis is pretokenized in both modes; `--retokenize` adds a division
pass before it:

| Property | Keep-Tokens (default) | Retokenize |
|----------|----------------------|------------|
| Analysis tokenizer | Bypassed (`pretokenized=True`) | Bypassed (`pretokenized=True`) |
| Division pass | None | Stanza `tokenize,pos` (`combined`), every word boundary forced |
| Package | `combined` (all 4 processors) | `combined` (all 4 processors) |
| Word boundaries | Preserved from CHAT | Kept; a word may be divided beside a particle |
| MWT processor | Not loaded | Not loaded |

BA3 selects the `combined` package for the Japanese processors in both modes.
Only the division pass uses the tokenizer to propose cuts. The analysis
pass always receives the actual CHAT words as pretokenized input.

## Retokenize Behavior

`ボールを` can become `ボール を`, while `食べたい` and `経済的` stay whole.
BA3 uses Stanza's UPOS and optional treebank POS to distinguish independent
particles from affixes. If a proposed cut lacks evidence or would change
authored markup, the word stays whole and morphology still runs. An authored
`%pho`, `%mod`, or `%sin` can hold the entire utterance's division. When a
rewrite removes stale `%wor`, run `align` to regenerate word timing.

Japanese division requires a full run with `--retokenize`. Use `--before`
without `--retokenize` for incremental analysis at the current word boundaries.
The [Japanese morphology reference](../japanese-morphosyntax.md#particle-division-under---retokenize)
explains the transcription policy, model evidence, and type transitions.

## Known Limitations

### No Japanese-specific ASR engine
Japanese uses Whisper like most other languages. There are no
Japanese-specific ASR alternatives (unlike Cantonese which has Tencent,
Aliyun, and FunASR options).

### Stanza `combined` package quality
The `combined` package is trained on the Japanese UD treebank, which is
based on formal written Japanese. Performance may differ on:
- Spoken/colloquial Japanese
- Child speech
- Code-mixed Japanese-English

### Whitespace artifacts in Stanza output
Stanza sometimes produces whitespace artifacts in Japanese lemmas and POS
tags. These require language-specific cleanup in the Rust POS mapping layer.
See the [Japanese Morphosyntax Pipeline](../japanese-morphosyntax.md) for
detailed whitespace handling documentation.

## Verified Behavior

- Particle division: where it cuts, what it refuses and what it does to
  dependent tiers are tested in
  `crates/batchalign-transform/src/retokenize/particles/tests.rs`; what real
  Stanza tags is pinned by
  `batchalign/tests/pipelines/morphosyntax/test_ud_pieces_golden.py`.
- Stanza `combined` package loads correctly for `ja`
  (`batchalign/worker/_stanza_loading.py:196-207`).
- MWT exclusion: the `ja` catalog entry reports `not has("mwt")`, and
  both morphotag and utseg read that entry; no language list decides it
  (see [Stanza Limitations Defect 5](../stanza-limitations.md)).

## Open Questions

1. **Would a Japanese-specific ASR model improve accuracy?** Whisper handles
   Japanese reasonably but a dedicated model might improve CER.
2. **Should a refused word decline its whole utterance?** Today a refusal
   leaves the utterance without `%mor`. Analysing it with the refused word
   kept whole would keep its `%mor` but needs a new reported category.

## Detailed Reference

For the complete Stanza configuration details, POS mapping rules, verb form
overrides, and whitespace artifact handling, see:
[Japanese Morphosyntax Pipeline](../japanese-morphosyntax.md)

## Source Files

| File | Role |
|------|------|
| `batchalign/worker/_stanza_loading.py` | Japanese `combined` package selection (`:196-207`); MWT eligibility from the catalog entry (`language_capability()`) |
| `batchalign/inference/morphosyntax.py` | Stanza inference (shared with all languages) |
| `crates/batchalign-transform/src/retokenize/particles.rs` | Particle division: `UdPieces`, `WordCuts`, `SplitPlan`, `SplitWords` |
| `crates/batchalign/src/pipeline/morphosyntax/division.rs` | Division before analysis, one `ud_pieces` request per model |
| `batchalign/inference/ud_pieces.py` | Stanza `tokenize,pos` with forced word cuts |
| `crates/batchalign-transform/src/morphosyntax/lang_ja.rs` | POS mapping with Japanese-specific rules |
