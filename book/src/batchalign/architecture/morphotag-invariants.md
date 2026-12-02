# Morphotag Reconciliation Invariants

**Status:** Current
**Last updated:** 2026-11-18 11:07 EST

This page documents the **1-to-1 invariant** that the morphotag pipeline
relies on, the three stages that together make it hold deterministically,
the two legitimate modes that intentionally skip it, and the typed
outcome model that replaces the old silent-skip pattern.

## Input admission and replacement ownership

Chatter admits every retained header, main tier and dependent tier before
collection or inference. Its source-bound, header-aware plan parses once and
lowers each construct once. Only an analysis plan physically removes `%mor`
and `%gra`, so corruption confined to those removed tiers may be accepted.
Under the default CA policy, pass-through preserves and validates every tier;
`--ca-policy analyze` selects actual morphology replacement instead.
`NoAlign` does not bypass morphotag. Parser or producer failure never certifies
either invalid CHAT or successful admission.

The returned ownership state carries admission into preparation; no weaker
main-tier-only admission or preliminary language parse competes with it.
Language is resolved from the admitted file, not a separately supplied job
value. Incremental processing fully admits the before-file before copying any
of its tiers. The after-file's old morphology is replaced by admitted prior
tiers or fresh analysis. A full-regeneration fallback consumes the existing
admission rather than parsing the after-file again.

Text-diff eligibility is not analysis completeness. The incremental reuse
producer borrows a complete `%mor`/`%gra` pair from the admitted prior before
it can copy either tier. A missing pair or isolated `%mor` leaves fresh analysis
owed even for unchanged text. After eligible complete pairs are installed,
the canonical payload collector selects all remaining analyzable utterances;
an additional changed-text filter must not discard these obligations. CHAT
permits absent annotation tiers, so ordinary CHAT validity alone cannot prove
that the requested morphotag work was completed.

Completion alone is not compatibility. `MorphologyInput` binds the canonical
payload to its originating utterance; both collection and incremental reuse
use this producer. Prior tiers can be installed only through a consumed
destination-bound permission after typed language, terminator, word-role,
POS-hint and grammatical-evidence comparison. Matching cleaned words cannot
authorize stale analysis after changing a precode, own/span language mark, special form,
sentence ending or meaningful pause. This is a structural input contract,
not a claim that an arbitrary prior has the current model's producing identity
or that structural CHAT validity establishes linguistic accuracy.

`InjectionResult` is minted only after every requested utterance has completed
injection. Mutable accumulation uses a private progress state, never a
premature completed result. Its real secondary-language payload is private:
`l2()` permits read-only inspection and `into_parts()` consumes completion into
retokenization traces and secondary-language evidence for the next stage.
Callers cannot fabricate completion or replace its L2 evidence independently.
There is no private unit marker or lint suppression standing in for this
construction boundary. This changes Rust field access, not worker wire data
or CHAT output.

## The invariant

The UD side has one admission owner, `UdTokens::walk`. Its iterator yields a
producer-created `WalkedUdToken` view that retains the token and its selected
external representative together. Mapping and language reconcilers consume
that view rather than pairing independently selected components and heads.
Italian collapse policy changes lexical analysis, not attachment ownership;
malformed multiword tokens without an external representative are rejected
by the walk, never promoted to a guessed root. The view borrows the existing
walk and adds neither a second traversal nor copies of the sentence.

For every CHAT utterance the pipeline visits:

> **Post-mapping, the number of `%mor` items equals the number of
> Mor-alignable words on the main tier.**

"Mor-alignable" is defined by
`TierWord::admit(word, TierDomain::Mor)` in `talkbank-model` (Chatter
0.35; it replaced `counts_for_tier` and also returns the admitted
spelling). It is the authoritative CHAT policy: regular words
count, replacement words count, tag-marker separators (comma `,`,
tag `„`, vocative `‡`) count; fillers (`&-hmm`), nonwords (`&~uh`),
phonological fragments (`&+le`), untranscribed material (`xxx`, `yyy`,
`www`), omissions, retrace content, and utterance terminators do not.

The canonical count is available as
`Utterance::mor_alignable_word_count()` on the
`talkbank_model::model::Utterance` type. **Any pipeline stage that
validates "dependent tier count matches main tier content" must call
this method.** Duplicating the walk locally risks drift from CHAT
policy and from sibling implementations: two copies of a word-counting
rule are two places the rule can silently drift out of sync.

## Why this can hold by construction

Three independent pipeline stages cooperate to make the invariant
deterministic. When each does its job, `|mors| == N` without any
post-hoc alignment.

```mermaid
flowchart TD
    U["Utterance U<br/>(main tier)"] --> E
    E["Stage 1: Extract<br/>collect_utterance_content(Mor)<br/>(../chatter/crates/talkbank-transform/src/extract.rs)"] --> Nlabel
    Nlabel{{"N Mor-alignable words<br/>(TierWord::admit rule)"}}

    Nlabel -->|"N == 0"| NA["MorOutcome::NotApplicable<br/>no %mor produced (correct)"]
    Nlabel -->|"N > 0"| D

    D["Stage 2: Dispatch<br/>tok_ctx.original_words = word_lists<br/>(_realignment_applied in batchalign/inference/morphosyntax.py)"] --> S
    S["Stanza neural tokenizer<br/>re-tokenizes text, realigning<br/>to word_lists boundaries"] --> P

    P["Stage 3: Project<br/>map_ud_sentence + MWT Range reassembly<br/>(crates/batchalign-transform/src/morphosyntax/sentence_mapping.rs)"] --> M
    M{{"|mors| =?= N"}}

    M -->|"yes"| OK["MorOutcome::Aligned<br/>inject %mor + %gra"]
    M -->|"no"| BUG["MorOutcome::MisalignmentBug<br/>typed diagnostic; loud, investigable"]
```

Stage 1 produces **N** from the CHAT side. Stage 2 tells Stanza "use
these N word boundaries when you re-tokenize the combined text." Stage 3
takes Stanza's UD output and reassembles MWT ranges (`don't` → `do + n't`)
back into one `%mor` chunk per CHAT word.

Each stage's correctness is independently testable:

- **Stage 1**: Chatter's own reference-corpus test
  (`mor_runs_partition_the_flat_extraction_over_the_reference_corpus` in
  talkbank-transform, from 0.34.3) asserts that the `%mor` aligner's
  position count (`count_tier_positions`, which
  `Utterance::mor_alignable_word_count()` delegates to) equals the flat
  `%mor` extraction on every reference utterance, and that the runs BA3
  receives partition it. Both walkers are Chatter's, so the invariant is
  gated in Chatter's release; BA3 kept a copy of this test until Chatter
  0.34.3, when finding Chatter's corpus began to need a Chatter checkout.
- **Stage 2**: the contract test at
  `batchalign/tests/inference/test_morphosyntax_realignment_contract.py`
  asserts that `tok_ctx.original_words = word_lists` happens before
  every `nlp()` call in normal mode, and is empty under `--retokenize`.
- **Stage 3**: unit tests in `nlp/mapping/mod.rs` exercise MWT
  reassembly across French (`du → de + le`), English (`don't → do + n't`),
  German (`im → in + dem`), Italian, Portuguese, Dutch, and a comma
  regression test that locks the mid-utterance-comma handling.

When a count mismatch nevertheless surfaces at the injection boundary,
it is **always a bug in one of those three stages**: never an
expected divergence class to be resolved by after-the-fact alignment.

## Dependency admission and cue projection

The appended terminator is evidence for Stanza, not a lexical `%mor` item.
Deleting its row alone can leave dependency heads pointing to a missing word,
even when input CHAT and token counts are valid. The Python producer therefore
admits complete MWT components, word IDs, targets and acyclic head chains in
`DependencyGraph` before projection. Logical realigned boundaries, not row
counts or POS tags, identify the cue.

An attached cue is contracted into its lexical parent. A root cue is removed
only when its sole lexical child can become root without a competing root;
multiple children require one new parse from the same model with lexical
boundaries only. `CueFreeRealigned` owns that retry: its output must preserve
the lexical token count and pass graph admission, and it has no cue to delete.
It cannot request another retry. A retry failure remains local to the item.
Only the resulting `AnalyzableSentence` reaches wire emission.
Its rows are private, and mutable JSON copies cannot change the admitted graph.
Cantonese POS tagging sees these lexical rows and may replace only their POS
values, never their IDs or dependency heads. Admission failures belong to the
affected item rather than poisoning every item of its language group.

```mermaid
flowchart LR
    R[RepairedSentence] --> G[DependencyGraph]
    G --> P[Realigned cue projection]
    P -->|Ambiguous root| L[One lexical-only model parse]
    L --> B[Graph and lexical boundary admission]
    G --> F[Preserved free tokenization]
    P --> A[AnalyzableSentence]
    F --> A
    B --> A
    A --> C[Optional POS transition]
    C --> W[Worker JSON]
    W --> U[Rust UdTokens and MOR GRA mapping]
```

This removes the raw `sentence[:-1]` operation and separate drop boolean.
Free tokenization owns no positional cue and preserves its rows. Rust still
admits external JSON and validates its walked graph: a Python proof object
does not cross IPC. Native boundary tests are not evidence that every real
model output or private transcript has been repaired.

## The two legitimate non-realignment modes

Two documented modes intentionally skip the realignment step because
they want Stanza to own tokenization:

| Mode | Trigger | Why skip realignment |
| --- | --- | --- |
| **CJK retokenize** | Mandarin (`zho`/`cmn`) with `retokenize=True`; `use_retok_pipeline=True` in `morphosyntax.py` | Chinese has no whitespace word boundaries; Stanza's neural segmenter produces the correct word boundaries for Chinese, and CHAT's main tier is rewritten to match. |
| **Generic retokenize** | Any language with `--retokenize` CLI flag; `req.retokenize=True` | The user has asked the pipeline to expand MWTs (`gonna → going + to`) and rewrite the CHAT main tier accordingly. Stanza must own tokenization for that. |

In both modes, the 1-to-1 invariant is **not** violated, it simply
operates at the Stanza-token level instead of the CHAT-word level.
The main tier gets rewritten to match Stanza's output, and the
resulting `%mor` count equals the rewritten word count by construction.
(The current implementation of this rewrite lives in
`crates/batchalign-transform/src/retokenize.rs` plus the
`crates/batchalign-transform/src/retokenize/` sub-modules.)

## MorOutcome: the typed outcome vocabulary

Every utterance the pipeline visits produces exactly one
``MorOutcome``
with one of three kinds. This replaces the previous silent-skip
behavior that previously let an upstream regression mask itself as
silent `%mor` loss.

| Kind | Meaning | Surfaces as |
| --- | --- | --- |
| `NotApplicable { reason }` | The utterance had zero Mor-alignable words. No `%mor` is produced, and that is correct. Reasons: `FillerOnly`, `FragmentOnly`, `NonwordOnly`, `UntranscribedOnly`, `OmissionOnly`, `AllRetraced`, `MixedNonLinguistic`, `Empty`. Each word is classified by a closed `WordKind` matched exhaustively from `WordCategory`, so an omission (`0is`) is never counted as linguistic. | Typed `morphosyntax:not_applicable` record. |
| `Aligned { n_words }` | `N` CHAT words, `N` `%mor` items; happy path. | No anomaly record. |
| `MisalignmentBug(diag)` | `|mors| ≠ N` after mapping. A bug in extract, realign, or project. Carries a typed diagnostic with `chat_words`, `stanza_tokens_after_mapping`, `expected`, `actual`, and a best-effort `suspected_class`. | The utterance is declined (`DeclineCause::Misaligned`): left as it was, and named in the file's `PrimaryMorphologyIncomplete` shortfall. |

No `review_level` value writes `%xalign` or `%xrev`. The typed outcomes exist
and anomaly records are traced, but morphotag does not yet persist the collected
records in a per-file evidence sidecar. See
[Decision Evidence](../developer/decision-provenance.md) for the current sink
matrix and the [Review Tiers guide](../user-guide/review-tiers-guide.md) for the
CHAT policy.

`MisalignmentClass` names the stage that observed the misalignment. The
code that observes it sets it; nothing infers it afterwards, and a class
no producer sets does not exist:

- `MorGraCountMismatch`: `%mor` chunks and `%gra` relations disagree in
  number at injection.
- `MergeCrossesContent`: retokenization produced a token joining words
  that other main-tier content (a retrace, a pause, a bracket edge)
  separates. The request carries the utterance's word runs so the
  Cantonese segmenter cannot produce one; this is the rebuild's guard.
- `TokensDivergeFromWords`: the model's tokens do not spell the
  transcript's words.
- `Unknown`: no class names the cause; a developer must inspect.

## What this architecture explicitly does **not** do

- It does **not** add a DP alignment layer between Stanza output and
  CHAT words. That would paper over bugs in the three stages rather
  than fix them. Batchalign2 did this (character-level DP inside
  Stanza's `tokenize_postprocessor`) and still silently skipped
  residual mismatches; the new architecture replaces both halves with
  a built-in Stanza realignment + typed outcomes.
- It does **not** change the CHAT Mor-alignable policy. If a future
  CHAT-manual-approved decision includes fillers in `%mor`, that is a
  change to `TierWord::admit` in `talkbank-model`, propagated through
  `mor_alignable_word_count()` to every caller. Pipeline-internal
  heuristics are banned.
- It does **not** reduce observability on the happy path. `Aligned`
  outcomes do not produce decision tiers by default, morphotag users
  see exactly the same output as before for every successful utterance.

## See also

- `crates/batchalign-transform/src/morphosyntax/outcome.rs`: outcome types
- `crates/batchalign-transform/src/inject.rs`: invariant check & outcome emission
- `crates/batchalign-transform/src/morphosyntax/payload.rs`: NotApplicable classification
- `batchalign/inference/morphosyntax.py`: realignment stage
- `batchalign/tests/inference/test_morphosyntax_realignment_contract.py`: Stage 2 tests
- Chatter `talkbank-transform/src/extract.rs`: Stage 1 test (reference-corpus parity)
- `talkbank-tools/../chatter/crates/talkbank-model/src/alignment/helpers/rules.rs`: `TierWord::admit`
