# Morphotag Reconciliation Invariants

**Status:** Current
**Last updated:** 2026-12-05 19:06 EST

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

## One policy through full-file analysis

Once collection has bound the run options to its payloads, the subsequent
transitions take no replacement options. Division, inference, injection,
and the final provenance stamp inherit that choice. The worker response
cannot reach injection directly from a collected state. Tests that supply
an authored response use the same division transition as production.

```mermaid
flowchart LR
    source["Admitted"] -->|"Bind options"| collected["Collected"]
    collected -->|"Resolve division"| divided["Divided"]
    divided -->|"Bind responses"| inferred["Inferred"]
    inferred -->|"Apply inherited options"| applied["Applied"]
    applied -->|"Stamp and validate"| checked["PostChecked"]
```

The incremental entry point separately admits a compatible tokenization
mode before it reads prior tiers. A full regeneration fallback carries
the existing CHAT admission into collection.

## Request ownership through reply admission

A prepared morphosyntax request carries the effective language, the exact
input batch and its attachment. Pool dispatch borrows the original items.
The doctor gives its probe items to the same prepared state. Serialization
borrows the items and MWT lexicon. The transport consumes preparation and
holds the attachment through the worker exchange. Reply admission uses the
retained input for cardinality and item-local diagnostics.

```mermaid
flowchart LR
    pool["Borrowed job chunk"] --> prepared["Prepared request and owned attachment"]
    doctor["Owned doctor probe"] --> prepared
    prepared -->|Consume via worker transport| reply["Reply with the same retained input"]
    reply -->|Check count and admit in order| admitted["Admitted analyses and producer evidence"]
```

## Retokenization evidence after writeback

Native retokenization and Japanese particle division share an
`AdmittedWordChange`. It holds the exact utterance, replacement content,
and the timing disposition. The original tier keeps its speaker, ending,
utterance bullet, and recovery evidence when the content is installed.

`%pho` and `%mod` use one comparison of the original and proposed
Pho-domain words. `%sin` has its own domain. If authored tiers would go
stale, the proposal is refused before projecting timing. A proposal for
an utterance with `%wor` compares the two canonical Chatter projections.
An untimed proposal carries just the replacement content.

The writer consumes the decision with either admitted morphology or an
instruction to clear morphology that predates the division. A written
retokenization carries its mapping forward. Secondary placement and POS
hints borrow it, and debug export converts its inline rows to arrays.

```mermaid
flowchart LR
    expanded["Replacement content"] --> authored{"Compare required authored domains"}
    authored -->|Changed| source["Keep source and report affected tiers"]
    authored -->|Compatible| timed{"Word timing present?"}
    timed -->|Yes| compare["Compare canonical WOR projections"]
    timed -->|No| admit["Admitted word change"]
    compare --> admit
    admit -->|Consume tier decisions| written["Install the replacement content"]
    written -->|Analyzed rewrite| retok["Carry installed retokenization evidence"]
    written -->|Particle division| divided["Divided words ready for analysis"]
    retok -->|Borrow mapping| placement["L2 placement and POS hints"]
    retok -->|Consume for export| debug["Dashboard trace"]
```

## Secondary-language splice and attribution

A prepared secondary span owns both its plan and the exact boundary-
preserving worker item. The transport borrows that item. Reply admission
checks the batch count and pairs replies with the original plans in worker
order. The merge consumes each admitted reply with its model and repairs
attached. An empty, failed or unmappable reply reports its cause at the
original span and produces no write request.

The splice consumes one batch in transcript order, regardless of the
order of language dispatch. Spans in the same utterance borrow its host
tiers once. Each span sees the grammar left by the preceding span,
including any restored grammar after a refusal.

The writer reports each decision as it settles. Only successful writeback
produces `WrittenSplice`. The provenance recorder consumes that proof
to credit the model and repairs. A refusal
reports the carried utterance ordinal and word range. The ordinal still
locates the original utterance when provenance headers change its AST
line position.

```mermaid
flowchart LR
    plan["Span plan and prepared worker item"] --> reply["Admit reply batch in worker order"]
    reply --> merge{"Merge sentence with its producer evidence"}
    merge -->|Refused| report["Locate the shortfall"]
    merge -->|Mapped| merged["Merged span with producer evidence"]
    merged --> ordered["Sort once in transcript order"]
    ordered --> host["Borrow host tiers once per utterance"]
    host --> effect{"Apply span to current host"}
    effect -->|Written| receipt["WrittenSplice"]
    effect -->|Refused| retained["Retained span and cause"]
    receipt -->|Consume proof| credit["Credit its model and repairs"]
    retained -->|Use carried coordinates| report
```

## Producer evidence through primary writeback

Each admitted reply carries its model identity and repair list into the
same batch item as the analysis. Binding assigns that item to its
destination utterance. A successful model installation produces
`WrittenPrimary`, which can be consumed once to credit its producer.
Morphology synthesized directly from CHAT special forms has its own
completion state. Declined responses produce the utterance diagnostic.
Full and incremental morphotag consume the same installation evidence
when building the file stamp.

```mermaid
flowchart TD
    reply["Admitted reply and producer evidence"] --> bound["Bind to the prepared utterance"]
    bound --> outcome{"Primary writeback"}
    outcome -->|"Model analysis installed"| installed["WrittenPrimary"]
    outcome -->|"Special forms synthesized"| synthesis["CHAT-derived morphology"]
    outcome -->|"Declined"| declined["Utterance shortfall"]
    installed --> stamp["Credit the model and repairs"]
```

Batch length is checked at admission. The worker protocol still uses
positional replies, so correspondence depends on worker order. See
[provenance](provenance.md#engine-identity-sources) for the written fields.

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
    E["Stage 1: Extract<br/>collect_mor_runs<br/>(../chatter/crates/talkbank-transform/src/extract.rs)"] --> Nlabel
    Nlabel{{"N Mor-alignable words<br/>(TierWord::admit rule)"}}

    Nlabel -->|"N == 0"| NA["NoWords<br/>no primary request"]
    Nlabel -->|"N > 0"| T{"Main-tier terminator?"}
    T -->|"present"| D
    T -->|"absent"| DECL["Unterminated<br/>decline without inference"]

    D["Stage 2: Dispatch<br/>tok_ctx.original_words = word_lists<br/>(_realignment_applied in batchalign/inference/morphosyntax.py)"] --> S
    S["Stanza neural tokenizer<br/>re-tokenizes text, realigning<br/>to word_lists boundaries"] --> P

    P["Stage 3: Project<br/>map_ud_sentence + MWT Range reassembly<br/>(crates/batchalign-transform/src/morphosyntax/sentence_mapping.rs)"] --> M
    M{{"|mors| =?= N"}}

    M -->|"yes"| OK["WrittenPrimary<br/>install %mor and %gra"]
    M -->|"no"| BUG["DeclinedUtterance<br/>typed misalignment diagnostic"]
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

## Preparation and installation results

| Stage | Result |
| --- | --- |
| Empty MOR runs | `MorphologyPreparation::NoWords` ends preparation. |
| Nonempty runs, missing terminator | `MorphologyPreparation::Unterminated` becomes `DeclineCause::NoMainTierTerminator`. |
| Nonempty runs and the source terminator | `MorphologyPreparation::Ready` carries the original words, partitioned request and terminator. |
| Successful writeback | `WrittenPrimary` carries the installed analysis evidence. |
| Refused writeback | `DeclinedUtterance` carries the source address and typed cause. |

The file's `PrimaryMorphologyIncomplete` shortfall and `%xbatchalign` notes
use the same declines. Misalignment diagnostics keep the observed counts,
tokens and suspected class during writeback admission.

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

- `crates/batchalign-transform/src/inject.rs`: writeback admission and invariant checks
- `crates/batchalign-transform/src/morphosyntax/payload.rs`: preparation and primary request admission
- `batchalign/inference/morphosyntax.py`: realignment stage
- `batchalign/tests/inference/test_morphosyntax_realignment_contract.py`: Stage 2 tests
- Chatter `talkbank-transform/src/extract.rs`: Stage 1 test (reference-corpus parity)
- `talkbank-tools/../chatter/crates/talkbank-model/src/alignment/helpers/rules.rs`: `TierWord::admit`
