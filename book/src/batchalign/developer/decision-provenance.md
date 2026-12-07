# Decision Evidence

**Status:** Current
**Last updated:** 2026-12-05 19:06 EST

## Current policy

Batchalign3 records machine decisions such as timing removal, boundary
clamping and grouping refusal as typed `DecisionRecord` values. Morphotag
records mapping failures as typed per-utterance declines and reports them
in job shortfalls and `%xbatchalign` review notes. It does **not** write `%xalign` or `%xrev` dependent
tiers. The `align` and `morphotag` serialization paths strip those two
abandoned legacy tiers if they are present in an input file.

The CLI and wire protocol still accept `review_level` values so stored jobs and
older clients continue to deserialize. The value is deliberately absent from
the operation that finalizes decision evidence, so no caller can use it to
authorize CHAT-tier generation.

```mermaid
flowchart LR
    P["Pipeline decision"] --> R["DecisionRecord<br/>typed module + strategy"]
    R --> L["Structured tracing"]
    R --> F["FA decision finalizer"]
    F --> W["WrittenFaDecisions<br/>typestate proof"]
    W --> J["FaDecisionTrace<br/>in *_fa_evidence.json"]

    C["Parsed CHAT"] --> S["strip_decision_tiers"]
    S --> O["Serialized CHAT<br/>no %xalign / %xrev"]

    V["Legacy ReviewLevel"] -. "wire compatibility only" .-> X["No presentation authority"]
```

This separation is intentional. CHAT remains the researcher-facing transcript;
machine confidence and provenance remain machine-readable evidence rather than
dependent-tier clutter.

## The typed record

`DecisionRecord` is defined in
`crates/batchalign-transform/src/decisions.rs`:

```rust,ignore
pub struct DecisionRecord {
    pub line_idx: LineIdx,
    pub speaker: String,
    pub strategy: DecisionStrategy,
    pub reason: String,
    pub needs_review: bool,
}
```

`LineIdx` is a newtype over the index into `ChatFile::lines()`; it cannot be
silently confused with an utterance ordinal. `DecisionStrategy` is an
exhaustive enum over module-specific strategy enums. Stable module and strategy
names are derived from those variants for tracing and serialized evidence.

`DecisionRecord::new_and_trace()` constructs and immediately traces a record.
Callers that construct records through an outcome adapter call `trace()` at the
decision boundary. A caller must not emit a second ad-hoc warning for the same
decision.

## Forced-alignment evidence lifecycle

Forced alignment has the complete durable path. The pipeline collects every
decision source in a `FaDecisions` struct rather than assembling parallel
vectors by convention. Adding a new source breaks both the full and incremental
paths at compile time until each explicitly supplies it.

```mermaid
stateDiagram-v2
    [*] --> FaApplied: apply word timings
    [*] --> NoInjectionProjection: reuse or empty groups
    FaApplied --> FaFinalized: optional repair, then typed monotonicity
    NoInjectionProjection --> FaFinalized: finalize_without_injection
    FaFinalized --> FaDecisions: add rescue / grouping records
    FaDecisions --> WrittenFaDecisions: retain_decision_evidence
    WrittenFaDecisions --> FaEvidence: into_evidence
    FaEvidence --> [*]: serialize debug evidence
```

`retain_decision_evidence` performs two inseparable actions:

1. strips legacy `%xalign` and `%xrev` tiers from the CHAT model; and
2. returns `WrittenFaDecisions`, whose records and numeric timing effects are
   consumed into the FA evidence trace.

With `--debug-dir`, the resulting `<stem>_fa_evidence.json` contains typed
decision records alongside group windows, word identities, each group's `span`
(how it was executed, with every request's cache key and source
classification), raw/pre-injection timings, fallback events, and validation
violations. The evidence file is the research and replay surface; CHAT is not.

### Discarded measurements: `dropped_word_timings`

One decision does not adjust a timing, it removes one. When two utterances'
measured words genuinely interleave, the resolver clamps the earlier bullet
and every word past the bound; a word lying wholly past the bound keeps no
positive extent, so its measured span is discarded and the `%wor` slot is left
untimed. That span is a measurement, and losing it silently would be the
defect.

The artifact therefore carries a flat `dropped_word_timings` section: one
entry per discarded span, each naming the line and utterance it came from, the
speaker, the tier (`main_tier` or `wor`), the word's position on that tier, the
measured `start_ms`/`end_ms`, and the `bound_ms` it exceeded. The join is
already done, so an entry is readable on its own; the nested form inside
`timing_decisions` only knows the span and the position, and needs its parent
effect for everything else.

The section is DERIVED from `timing_decisions` when the trace is assembled
(`FaTimingDecisionTrace::dropped_word_timings`), never maintained beside it, so
the two cannot disagree. It is always present, and empty when the run discarded
nothing: an absent key and an empty one read identically to a consumer that does
not know which schema version wrote the file.

### Search corridors: `search_corridor`

A `search_corridor` decision (schema 10) records the window grouping admitted
for an untimed utterance whose words utterance timing recovery could only
bound, not place: the order corridor between its measured neighbours. It is
not a review item. The decision carries `search_corridor`, an object with the
admitted window (`start_ms`, `end_ms`; an admitted endpoint anchor may have
narrowed it) and the provenance of each edge, `floor` and `ceiling`, each
tagged by `kind`: `measured` (the edge's `ms` and the zero-based `utterance`
that supplied it), `recording_edge` (no measured utterance on that side),
`marked_overlap_unbounded` (a floor: the utterance's own overlap marker
withholds it) or `following_overlaps` (a ceiling: the next utterance is marked
as overlapping, which stops the chain of following measurements). In the
domain it is
`batchalign_transform::decisions::SearchCorridor`, whose `Display` is the only
source of the prose `reason`. A `window_refused` decision on the same line
follows it, so a refused corridor is explained beside its refusal.

### Refused windows: `refused_window`

A `window_refused` decision records that no alignment request was made for an
utterance. From schema version 5 the decision also carries `refused_window`,
an object tagged by `cause` that holds only the numbers that cause has:
`over_budget` (`start_ms`, `end_ms`, `budget_ms`), `empty` (`at_ms`),
`inverted` (`start_ms`, `end_ms`), `past_recording` (`start_ms`, `end_ms`,
`exceeds_by_ms`) and, from schema version 6, `anchor_gap` (`start_ms`,
`end_ms`, `budget_ms`, `gap_start_ms`, `gap_end_ms`) and `anchors_unusable`
(`start_ms`, `end_ms`, `budget_ms`, `unusable`). In the domain it is the
enum `batchalign_transform::decisions::RefusedWindow`, so a window cannot
contradict its cause, and its `Display` is the only source of the prose
`reason`. The field is absent on every other strategy.

For an utterance longer than the engine budget, the three causes partition
what utterance timing recovery (UTR) said about it:

- `over_budget`: nothing. UTR did not run, ran with no tokens, or matched none
  of the utterance's words.
- `anchors_unusable`: UTR matched the utterance, but its matches give no usable
  cut. `unusable` names why, from a closed set: `no_reliable_anchors` (every
  match fuzzy or to a multi-word token), `anchors_refused` (out of word order,
  overlapping in time, inverted, or naming a token absent from the stream),
  `anchors_describe_other_words`, or `no_interior_cut`.
- `anchor_gap`: the anchors exist and are the problem: two neighbouring cut
  points (or a window edge and its nearest cut) lie farther apart than the
  budget, the signal that UTR placed the utterance across audio it does not
  belong to. `gap_start_ms`/`gap_end_ms` locate the widest uncrossable
  stretch.

All three have `needs_review: true`.

### Split windows: `split_window`

An utterance longer than the budget whose anchors allow it is aligned in
pieces cut at the ends of anchored words (see the forced-alignment reference,
"Over-budget utterances"). That is recorded as a `window_split_at_anchors`
decision with `needs_review: false` (every cut is an acoustic observation and
the aligner measured every word) and, from schema version 6, a `split_window`
object (`start_ms`, `end_ms`, `budget_ms`, `pieces`) from
`batchalign_transform::decisions::SplitWindow`. The pieces themselves (each
window, first and last word, evidence source and cache key) are on the group's
`span` in `groups`, where a reader of the timings needs them.

Grouping's decisions, refusals and splits alike, reach the evidence through
the `grouping` field of `FaDecisions`.

The full, incremental, complete-`%wor`, and grouping-empty paths all produce
the same `FaFinalized` typestate. Optional repair is therefore always before
the declared monotonicity policy, and a run with zero fresh inference groups
cannot substitute compatibility policy, erase a grouping refusal, or omit a
monotonicity decision.

## Other command families

The shared vocabulary is broader than the currently durable evidence sinks.
That distinction matters:

| Command family | Typed outcome/record today | Trace today | Durable per-file decision evidence today |
|---|---|---|---|
| Forced alignment | Yes | Yes | Yes, in FA debug evidence when requested |
| Morphotag | `DeclinedUtterance` and installed analysis evidence | Decline and mapping diagnostics | `PrimaryMorphologyIncomplete` job shortfall and `%xbatchalign` review notes |
| Utterance segmentation | Typed outcomes and adapters exist | Not a complete production sink | No |
| Coreference | Typed outcomes and adapters exist | Not a complete production sink | No |

The morphotag report uses the declines carried by its owned command result.
`DecisionRecord` supplies structured evidence separately for the commands
that emit it.

## CHAT cleanup paths

Both `align` and `morphotag` strip legacy review tiers unconditionally before
serialization. This includes:

- a normal inference run;
- a cache-only or no-work run;
- incremental morphotag with no changed utterances; and
- CA morphotag pass-through.

The CA case is covered by an end-to-end pipeline regression test because it
previously returned before cleanup and preserved old tiers.

## Adding a decision

1. Add a variant to the narrowest module-specific strategy enum.
2. Add its stable name in that enum's exhaustive `as_str()` match.
3. Construct the record at the point where the decision is made, using a typed
   line index and a structured key/value reason.
4. Set `needs_review` only when a human can usefully adjudicate the outcome.
5. Thread the record into the command's typed result. For FA, add a field to
   `FaDecisions` if it is a new producer; do not append it independently in the
   full and incremental paths.
6. Add a boundary test proving the record reaches its evidence sink. Do not add
   a test for CHAT-tier generation; no such operation exists.

## Legacy compatibility

`ReviewLevel::{None, LowConfidence, All}` remains serializable and parseable.
All values have the same presentation behavior: no `%xalign` or `%xrev` output.
New scripts should omit `--review-level`.

`strip_decision_tiers` retains its explicit legacy labels because removal must
recognize old files. References to those labels in cleanup tests are historical
fixtures, not supported output examples.
