# Incremental Processing

**Status:** Current
**Last updated:** 2026-12-05 19:21 EST

Incremental processing allows batchalign to reprocess only the utterances that
changed after a user edits a CHAT file, preserving cached dependent tiers
(`%mor`, `%gra`, `%wor`, bullets) for unchanged content. This is the key
enabler for the **transcribe → manual review → re-align** workflow.

## Motivation

The standard workflow is:

1. Run `transcribe` on audio → initial CHAT with ASR output
2. User reviews: fixes words, splits/merges utterances, corrects speakers
3. Run `morphotag` and/or `align` on the edited file

Without incremental processing, step 3 reprocesses every utterance even if
only 3 out of 50 changed. For morphosyntax, this means redundant Stanza
inference calls. For forced alignment, this means re-aligning audio for groups
whose words and existing timing are still structurally trustworthy.

The diff engine solves this by comparing the "before" version (pre-edit, with
existing dependent tiers) against the "after" version (post-edit) and computing
a precise per-utterance change classification.

## Architecture

### Optional prior for each file

For a directory submission, `--before DIRECTORY` matches each current file to
its same-named prior. Missing companions select fresh processing only for those
files; other files retain their own reuse opportunities. Absence never shifts
the next prior onto a different current file, and does not exempt the current
document from command-specific CHAT admission.

The paths-mode request represents this as `before_paths: [null, "/prior/b.cha"]`.
An empty list means no priors; a nonempty list must still have exactly one slot
per `source_paths` entry. Existing lists containing only strings retain their
wire representation. The Rust request field is `Vec<Option<ClientPath>>`; in
the job, each file's prior is part of that file's own input entry
(`PathsInput::before: Option<AdmittedPath>`), admitted like its source and
output, so no lookup by position can reach a neighbour's prior. It is stored
in the job row's `before_paths` column (a JSON array parallel to
`source_paths`, empty when no file has a prior), so a restart or a recovered
job admits and uses the same priors; rows from before that column read as
having none.
Clients using null entries require a server supporting this request extension.
Alignment provenance marks incremental processing per file, not per batch.

When morphology is reused, its prior morphology stamps travel with the copied
tiers. A reuse-only result keeps the original model, build and date, rather
than claiming fresh inference or assuming the edited input already has the
right stamp. Other commands' stamps and contributor comments in the current
document remain untouched. Missing prior stamps mean unknown attribution;
damaged optional stamp contents remain as evidence and do not block reuse.
This retention policy does not certify the contents of a damaged stamp.

Provenance finalization is separate from CHAT validation. If prior attribution
is missing, malformed or already marked incomplete, valid morphology is still
written. A `morphology_provenance_incomplete` shortfall reaches stored file
status, CLI and dashboard; the CHAT carries `provenance_incomplete=true`.
Original prior records remain as evidence. Any appended record names only
faithfully representable new models, and its repair count describes that new
run, not an invented historical total. Reuse without inference does not invent
an engine or repeatedly append an existing incomplete marker.

Incomplete attribution stays incomplete on later incremental readback. Only
a fresh analysis that replaces the old morphology can discard its provenance
shortfall. Prior stamps do not contribute when none of their tiers were reused.
Clean mixed runs retain the existing combined-stamp representation.

### Ownership of reused morphology

An admitted prior pair must contain morphology items and a corresponding
grammar tier. A terminator-only pair contributes no word analysis. A current
utterance with analyzable words and no reusable morphology stays eligible for
fresh inference.

Current-file admission binds tokenization and multilingual policy together.
For example, a Japanese precode skipped at admission stays skipped when
fresh work is collected. The comparison owns its current revision, borrows
the exact admitted prior, and keeps their computed diff private. Full
regeneration can consume that comparison and reuse the current admission.

Selection keeps each installed pair disjoint from fresh work. A pending
document carries at least one prepared item. The document and its exact
prior-use evidence travel together through selection and primary injection
before they reach final writeback.

```mermaid
flowchart TD
    current["Current CHAT admitted with tokenization and language policy"] --> compared["Compared revisions and their diff"]
    prior["Admitted prior CHAT"] --> compared
    compared -->|No reuse candidates| full["Full analysis of the admitted current file"]
    compared -->|Candidates present| selection["Select compatible pairs and fresh work"]
    selection -->|No work owed| ready["Ready document and prior-use evidence"]
    selection -->|Fresh work owed| pending["Pending document and nonempty prepared items"]
    pending -->|Inject fresh results into their items| ready
    ready --> published["Stamp the written morphology and validate CHAT"]
```

Missing companions and invalid prior contents are distinct: morphotag can
discard an invalid prior and freshly analyze its independently admitted current
document. Internal admission failures remain errors, not evidence of an
unusable prior. Alignment retains its own prior-admission policy.

```text
Before CHAT (with %mor/%gra/%wor/bullets)
   │
   ├── complete retained-source admission → admitted prior
   │
After CHAT (user-edited)
   │
   ├── source-bound command-plan admission → admitted working document
   │
   ▼
diff_chat(before, after) → Vec<UtteranceDelta>
   │
   ├── Unchanged    → copy dependent tiers from before
   ├── SpeakerChanged → copy dependent tiers (words identical)
   ├── TimingOnly   → copy %mor/%gra, re-align FA group
   ├── WordsChanged → reprocess NLP, re-align FA group if timing changed
   ├── Inserted     → process from scratch
   └── Deleted      → absent from output
```

### Layer 1: Diff Engine (`crates/batchalign-transform/src/diff/`)

The diff engine lives in `batchalign-transform` and has no server
dependencies. It operates purely on `ChatFile` ASTs.

**Algorithm:**

1. Extract Mor-domain words per utterance from both files using
   `extract_words()`.
2. Compute fingerprints: space-joined cleaned word text per utterance.
3. Run Hirschberg DP alignment on the fingerprint sequences (reusing the
   existing `dp_align::align()` infrastructure).
4. Post-process the alignment to detect substitution pairs (adjacent
   `ExtraPayload` + `ExtraReference` from the DP aligner).
5. Classify each result into an `UtteranceDelta`.

For matched pairs (same fingerprint), the classifier checks speaker codes and
bullet timing to distinguish `Unchanged`, `TimingOnly`, and `SpeakerChanged`.

**Files:**

| File | Purpose |
|------|---------|
| `diff/types.rs` | `UtteranceDelta` enum, `DiffSummary` |
| `diff/classify.rs` | `diff_chat()`: DP alignment + classification |
| `diff/preserve.rs` | `copy_dependent_tiers()`: tier transfer between files |

### Layer 2: Selective Orchestrators (`batchalign`)

Each incremental orchestrator receives an admitted prior and command-admitted
working input, runs the typed diff, and selectively reprocesses. A prior's
dependent tiers have no replacement exemption: they may be copied into output.

#### Morphosyntax (`process_morphosyntax_incremental`)

```mermaid
flowchart TD
    Inputs["Admitted prior and working CHAT"] --> Diff["Find candidate correspondences"]
    Diff --> Prepare["Walk the working document and prepare each candidate or owed input once"]
    Prepare --> Compare["Check input compatibility against the admitted prior pair"]
    Compare -->|"Equivalent"| Compatible["CompatiblePair"]
    Compatible --> Reuse["Consume pair to install prior MOR and GRA"]
    Compare -->|"Different"| Fresh["Current input with any observed isolation"]
    Prepare -->|"No prior pair"| Fresh
    Fresh --> Pending["Pending work owns its document and prepared inputs"]
    Reuse --> Pending
    Reuse -->|"No inference owed"| Finish["Finalize provenance and validate output"]
    Pending --> Inference["Run Stanza and bind responses"]
    Inference --> Write["Write fresh morphology with current isolation evidence"]
    Write --> Finish
```

Only utterances with outstanding analysis are sent to the Stanza worker.
Unchanged words are not sufficient to reuse an absent or partial analysis.
Nor does word equality establish equivalent analysis inputs: the canonical
`MorphologyInput` producer is shared with fresh payload collection. Reuse
requires matching resolved utterance language, typed terminator, ordered word
texts and roles (including special forms and resolved own/span code-switches),
transcriber POS hints, and equivalent complete isolation evidence.
Changing a language declaration, precode, form marker, question terminator or meaningful
pause can therefore require inference without changing the cleaned words.
The selector compares against the same destination it edits. A prepared input
that cannot reuse a prior pair moves directly into the worker batch, without
extracting words and resolving language roles again. If the comparison
already observed the current utterance's isolation, the pending item
carries it into grammatical rewrites. For other items, writeback reads
isolation only if a rewrite uses it. Recollection after a main-tier rewrite
consumes the prior payload and its observations.
Any pending plan owns the
exact document behind its collected line addresses. It exposes only shared
views for inference and consumes its responses to inject into that document.
Only then can the orchestrator edit stamps, which can shift line addresses.
Late diagnostic notes use utterance ordinals. Installed prior tiers carry an
owned proof of use borrowing the same admitted source. A comparison with no
installed pair produces no such proof.

```mermaid
flowchart TD
    Finished["Primary and secondary analysis complete"] --> Prior{"Prior tiers contributed?"}
    Prior -->|No| Fresh["Write current run attribution"]
    Prior -->|Yes| Observe["Observe prior stamps once"]
    Observe -->|Readable attribution and new analysis| Combined["Write one combined stamp"]
    Observe -->|Readable attribution and reuse only| Preserve["Retain original stamps"]
    Observe -->|Incomplete attribution| Evidence["Retain original stamps and report shortfall"]
```

An incomplete observation retains the first attribution error and still
records a later readable incomplete marker. A reuse-only run with that
marker already present does not add a second one. A combined stamp can be
written directly, since the producer has already read the prior names and
repair counts.

Speaker-only and timing-only changes retain their compatible fast paths.
Text NLP is not cached; complete admitted prior tiers provide the incremental
fast path. A partial prior pair is not copied, since an isolated `%mor` would
cause the canonical collector to consider the utterance already analyzed.

#### Forced Alignment (`process_fa_incremental`)

FA operates on groups (time windows containing multiple utterances), but the
incremental path now preserves stable utterance-level timing before it decides
which groups need worker or cache work:

```text
1. Admit complete prior and adaptive word-timing working input before UTR
2. diff_chat(before, after) → deltas
3. For Unchanged / SpeakerChanged / TimingOnly utterances:
     admit prior %wor against the destination before copying it
     if the prior is absent or rejected, try the submitted %wor
     refresh timing from the admitted tier and record actual prior adoption
4. Group utterances in the refreshed "after" file
5. For each group:
     if every utterance in the group was refreshed successfully:
       → reuse current main-tier timing directly
     else:
       → check cache, then send misses to the FA worker
6. Inject remaining timings and serialize
```

This gives `align --before` three tiers of reuse:

1. full-file `%wor` refresh when the whole file is already reusable
2. per-utterance `%wor` preservation for unchanged regions in an edited file
3. cache lookup and worker FA only for the remaining changed groups

A single changed utterance still causes its containing FA group to be
re-aligned when that group cannot be reconstructed from preserved timing. But
fully reusable groups can skip acoustic alignment. The debug sidecar's
`prior_wor_adoptions` lists the prior and submitted utterance coordinates
for each successful copy before final timing repair.

### Layer 3: Dispatch Integration (`runner/dispatch/`)

The dispatch layer reads each file's optional prior from its own input entry
(`PathsInput::before`, admitted like the source). The route is
decided first (`AlignRoute::decide`); on the `NeedsAudio` route alone, active
alignment admits the declared prior once (`ActiveAlignment::with_prior`),
before media preparation or UTR, retains it across retries, and refuses
missing or invalid declared input rather than silently falling back. A
declared no-op and a complete-`%wor` file finish on `WithoutRecording` and
never read the prior: since 2026-11-03 a `--before` beside a file whose
`%wor` is already complete refreshes that file from its own `%wor` rather
than aligning it against the prior, and its stamp carries no `incremental`
(the stamp says `incremental` only on a run that aligned against a prior).

The recording route can keep a partial assessment of the submitted `%wor`.
UTR adds anchors without editing those tiers. A comparison that falls back to
the full path resumes this assessment, while the prior-adoption path consumes
the pristine attempt before writing any prior tiers.
See [Submitted word timing across audio attempts](../developer/commands/align.md#submitted-word-timing-across-audio-attempts).

```text
source parse → source-bound working disposition → AlignRoute::decide
WithoutRecording → pass-through or refresh_from_complete_wor (no prior read)
NeedsAudio + optional admitted prior → attempt
attempt + prior → process_fa_incremental
attempt without prior → run_fa_from_ast
processed structure → complete construction admission → output
```

For morphosyntax, the batched dispatch similarly checks `before_texts`:

```text
if !before_texts.is_empty() {
    // Per-file incremental path
    process_morphosyntax_incremental(before, after, services, &params).await
} else {
    // Batch path
    process_morphosyntax_batch(&files, services, &params).await
}
```

## `UtteranceDelta` Type

```rust,ignore
pub enum UtteranceDelta {
    Unchanged     { before_idx, after_idx },
    WordsChanged  { before_idx, after_idx, timing_changed: bool },
    TimingOnly    { before_idx, after_idx },
    SpeakerChanged { before_idx, after_idx },
    Inserted      { after_idx },
    Deleted       { before_idx },
}
```

Helper methods:

| Method | Returns `true` for |
|--------|--------------------|
| `needs_nlp_reprocessing()` | `WordsChanged`, `Inserted` |
| `affects_timing()` | `WordsChanged` (with timing), `TimingOnly`, `Inserted`, `Deleted` |
| `before_idx()` | All except `Inserted` |
| `after_idx()` | All except `Deleted` |

## Dependent Tier Preservation

`copy_dependent_tiers()` in `diff/preserve.rs` transfers specified tiers from
a "before" utterance to an "after" utterance using the existing
`replace_or_add_tier()` injection function. It's idempotent, safe to call
multiple times.

```rust,ignore
copy_dependent_tiers(
    &before_file, before_idx,
    &mut after_file, after_idx,
    &[TierKind::Mor, TierKind::Gra],
);
```

## "Before" File Sources

| Context | Before source | After source |
|---------|--------------|--------------|
| `--in-place` CLI | Current file on disk | Same file (pre-edit is the "before") |
| `--before` flag | Explicit path | Input file |
| REST API | `before_text` field | File content |
| First run | None → full processing | Input file |

When no "before" is available, the orchestrator falls back to full processing
automatically.

## Fallback Behavior

The incremental path falls back to full processing when:

- No "before" text is provided (first run)
- For morphotag, the prior CHAT fails data admission: no prior content or
  analysis is reused, and the independently admitted current document follows
  normal fresh analysis. Internal parser failures still fail the operation;
  this fallback does not weaken current-input admission or change align's
  stricter declared-prior policy.
- All utterances changed (`summary.unchanged == 0 && summary.speaker_changed == 0`)
- The diff engine cannot establish any correspondence

This ensures incremental processing is always safe, worst case, it does the
same work as batch processing, while the best common rerun case avoids both
cache lookup misses and worker FA for stable regions.

## Command Applicability

| Command | Incremental? | Granularity | Behavior |
|---------|-------------|-------------|----------|
| `morphotag` | Yes | Per-utterance | Skip unchanged; reprocess changed words |
| `align` | Yes | Per-group | Any changed utterance in a group → re-align group |
| `utseg` | Not yet | Per-utterance | Would skip unchanged utterances |
| `translate` | Not yet | Per-utterance | Would skip unchanged utterances |
| `transcribe` | N/A | Whole-file | Creates from scratch (audio → text) |
| `coref` | N/A | Whole-document | Context-dependent, must reprocess entirely |

## Cache Interaction

The per-utterance BLAKE3 cache complements the diff engine:

- **Cache hit on unchanged utterance:** Diff engine preserves tiers directly
  from "before", cache isn't even consulted for these.
- **Cache hit on changed utterance:** The new content might match a previous
  cache entry (e.g., fixing a typo back to the original). Cache is checked
  for all utterances that need reprocessing.
- **Cache miss on changed utterance:** Normal path, infer and cache the result.

The diff engine adds value beyond caching by preserving dependent tier
*alignment* (the cache stores NLP results, but tier injection requires the
full AST context) and by enabling FA group-level optimization (cache is
per-utterance, but FA operates per-group).

## Performance Impact

For a file with 50 utterances where 3 were edited:

| Path | Worker calls | Cache checks |
|------|-------------|-------------|
| Batch | 50 utterance payloads | 50 |
| Incremental | 3 utterance payloads | 3 |

For FA with 8 groups where 1 contains a changed utterance:

| Path | FA groups aligned |
|------|-------------------|
| Batch | 8 |
| Incremental | 1 |

## Files

| File | Crate | Purpose |
|------|-------|---------|
| `diff/types.rs` | talkbank-transform | `UtteranceDelta`, `DiffSummary` |
| `diff/classify.rs` | talkbank-transform | `diff_chat()` algorithm |
| `diff/preserve.rs` | talkbank-transform | `copy_dependent_tiers()` |
| `morphosyntax/` | batchalign | `process_morphosyntax_incremental()` |
| `fa/` | batchalign | `process_fa_incremental()` |
| `execution/morphotag/mod.rs`, `fa_pipeline.rs` | batchalign | Dispatch routing for incremental paths |
