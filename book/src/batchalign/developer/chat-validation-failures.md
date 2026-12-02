# CHAT Validation Failures

**Status:** Current
**Last updated:** {{git-dates:page}}

The [command contract](../architecture/command-contracts.md) is the authoritative
input-admission and output policy. This page explains how validation failures
are handled, and why the handling depends on who produced the CHAT. It does not
define a competing validity policy: Chatter owns validity, and every output is
judged against exactly the same complete admission.

## Two kinds of CHAT, two kinds of failure

| CHAT came from | Example commands | A failed judgement means | Handling |
| --- | --- | --- | --- |
| A user (submitted CHAT that a command transforms) | `morphotag`, `utseg`, `align`, `translate`, `coref`, `compare` | the input is invalid, or the transform broke a valid document | the file fails; nothing is written |
| Our own code (CHAT a producer generated) | `transcribe` | a fact about the generated document: an ASR token kept verbatim for review, or a defect in our builder | the output is written, with every finding, and the file is reported **diagnosed** |

For submitted CHAT, refusal is the right answer: the user can fix their file,
and writing a transform of invalid input would publish a defect as ours. For
generated CHAT the opposite is true. The document was built by `build_chat()`
from an ASR response; if it does not pass admission, that is not bad user
input, and the generated CHAT is the most valuable diagnostic artifact anyone
has. Refusing it makes a whole transcript vanish behind a file error because of
one token. So, for internally generated CHAT:

1. **Always write the output.** The generated document is written exactly as
   built.
2. **Report every finding with it.** The file's outcome is `diagnosed`, carrying
   the complete, non-empty list of what admission found (for example
   `E220 ...` for `abc123`, digits inside a word). It is terminal, never
   retried, and not a failure: a job whose files are all done or diagnosed
   completes.
3. **Refuse a stage only where the fault is.** Utterance segmentation and
   morphosyntax work utterance by utterance: on a diagnosed document each runs
   on every utterance the findings do not belong to (`DiagnosedOutput::localize`
   finds them; see below) and records the left-out ones as `StageHeldOut`.
   Morphosyntax localizes the document afresh after segmentation, which
   renumbered its utterances. When the findings cannot be confined to
   utterances the stage is skipped (`StageSkipped`). Each is recorded with the
   file's outcome.

Validation itself is not relaxed anywhere. The generated document is judged by
the same complete Chatter construction admission, including tier alignment, plus
the same command-completion checks, as any other output.

## Input refusal

Chatter owns CHAT validity. Retained input must be admitted before inference,
including no-work, CA and `NoAlign` branches. A replacement exemption belongs to
the actual file-bound plan and only to tiers that plan discards and regenerates.
Recovery is available for diagnostics, not evidence of successful admission.
BA3 no longer has a partial output check of its own: Chatter 0.35 removed the
workflow-level `ValidityLevel` checks, and every output passes construction
validation.

Invalid submitted CHAT is a client-input failure. An internal parser failure
does not establish that the submitted file is invalid; preserve that distinction
through HTTP and per-file reporting.

## Output proofs

Writers require a judged proof (`crates/batchalign/src/pipeline/post_validate.rs`),
never a bare string or mutable model. `PostValidated` always proves admission;
a generating producer's output that does not pass is a different type,
`DiagnosedOutput`, and the producer transition returns the sum of the two:

```mermaid
stateDiagram-v2
    Gated: PostValidated Gated (admitted, transformed)
    Declined: PostValidated Declined (admitted, decision tiers removed)
    PassedThrough: PostValidated PassedThrough (admitted, original bytes)
    Diagnosed: DiagnosedOutput (generated, with findings)
    [*] --> Gated: gate_owned / preserving (strict, may refuse)
    [*] --> Declined: declined_stripping_decision_tiers (strict)
    [*] --> PassedThrough: pass_through (admitted source)
    [*] --> Gated: produced, judgement passes (ProducedOutput::Admitted)
    [*] --> Diagnosed: produced, judgement finds anything (ProducedOutput::Diagnosed)
    Gated --> Gated: merge / provenance (re-judged)
    Diagnosed --> Diagnosed: merge (re-judged by produced)
    Diagnosed --> Gated: merge repairs it (re-judged by produced)
    Gated --> Written: writer, file Done (or Diagnosed with shortfalls)
    Declined --> Written: writer, file Done
    PassedThrough --> Written: writer, file Done
    Diagnosed --> Written: writer, file Diagnosed
```

- **Strict transitions** (`gate_owned`, `gate`, `preserving`,
  `declined_stripping_decision_tiers`) refuse: a failed construction or
  completion check produces `OutputAdmission`, HTTP 500 and a system-category
  file failure. It is a tool failure, not evidence of invalid client input.
  Nothing is written as successful or partial CHAT.
- **The producer transition** (`PostValidated::produced`) runs the identical
  judgement and never fails. It returns `ProducedOutput::Admitted(PostValidated)`
  or `ProducedOutput::Diagnosed(DiagnosedOutput)`; the latter holds the model it
  judged, its lazily serialized bytes and its `OutputFindings` (the bar, and a
  first finding plus the rest, so the list cannot be empty). Only generating
  producers call it: transcription, once, at CHAT assembly. Nothing that reads
  submitted CHAT may.
- **Stages cannot receive a diagnosed document whole.** Post-CHAT utterance
  segmentation (`EvidenceRetainingUtsegRequest::document`), morphosyntax over a
  constructed document (`ParsedFile::from_output`), the shared admitted text
  pipeline (`run_admitted_text_pipeline`) and compare's constructed main side
  all take a `PostValidated`, so a `DiagnosedOutput` has no route into them; the
  compiler, not a check, enforces it. The per-utterance routes take a
  `LocalizedDiagnosis` instead (`run_localized_text_pipeline` for segmentation,
  `ParsedFile::from_localized` for morphosyntax), which only `localize` builds
  and which grants no admission.
- **Morphosyntax outside held-out utterances.** The analysis phases are generic
  over an `AnalysisScope`, which pairs which utterances are analyzed with how
  the result is judged: `WholeDocument` analyzes every utterance and is judged
  by the strict gate; `OutsideHeldOut` never collects a held-out utterance for a
  worker and is judged by `PostValidated::produced_outside`. That judgement
  admits the result if it passes; otherwise it is diagnosed only if the
  document without the held-out utterances passes (every finding is still
  theirs); if not, the analysis added a finding of its own and is refused like
  an admitted document's stage output, and transcribe keeps the document from
  before the stage (`StageNotApplied`).
- **Shortfalls.** Requested work the written document does not carry is a
  `Shortfall`: `StageSkipped(stage)` when a diagnosed transcript could not enter
  a stage, `StageNotApplied { stage, refusal }` when an optional stage ran and
  its own output was refused, so the admitted document from before it was kept,
  and `TimingIncomplete` when forced alignment left required words untimed (see
  the [align developer reference](commands/align.md)).
  Shortfalls are facts about the run, carried beside the document
  (`TranscribeOutput { document, shortfalls }`, then
  `FileOutput::Chat { document, shortfalls, .. }`), and the writer reports them
  through `OutputReport::of(document, shortfalls)` whatever the document's
  standing: a file with any shortfall is never reported clean, even when its
  document is admitted or a merge repairs it.
- **Exclusions.** Part of the input a producer left out of its work on
  purpose, by a recorded ruling, is an `Exclusion`
  (`OutputExclusionRecord`), a separate channel from shortfalls: today only
  align's `not_in_recording`, the `[+ diary]` notes it never looks for in the
  audio. An exclusion is information. It travels beside the shortfalls
  (`ChatOutput { document, shortfalls, exclusions, .. }`) but
  `OutputReport::of` does not take it, so it cannot make a file diagnosed; a
  file whose only untimed utterances are notes is `done`.
- **Edits on a diagnosed document.** None are made after judgement. Only
  `align` stamps provenance through the proof
  (`PostValidated::with_provenance_injected`), and its output is never
  diagnosed. (Transcribe's `--merge-abbrev` runs on the recognized words before
  the document exists, so it is judged with everything else.)

Unchanged output carries original bytes bound to their exact admitted parse.
Declining analysis does not exempt the resulting document from admission.

## Transcription, stage by stage

```mermaid
flowchart TD
    asr["ASR response"] --> build["build_chat: typed model,<br/>provenance, review comments"]
    build --> produced{"PostValidated::produced<br/>(complete admission)"}
    produced -->|"admitted"| ready["Built::Admitted<br/>(PostValidated)"]
    produced -->|"findings"| diag["Built::Diagnosed<br/>(DiagnosedOutput)"]
    ready --> utseg{"optional utterance segmentation<br/>(ends in the strict gate)"}
    utseg -->|"admitted"| mor{"optional morphosyntax<br/>(ends in the strict gate)"}
    utseg -->|"its output refused"| keep1["keep the pre-stage document,<br/>shortfall StageNotApplied"]
    keep1 --> mor
    mor -->|"admitted"| done["written: file Done,<br/>or Diagnosed if any shortfall"]
    mor -->|"its output refused"| keep2["keep the pre-stage document,<br/>shortfall StageNotApplied"]
    keep2 --> done
    diag --> loc{"localize: findings confined<br/>to some utterances?"}
    loc -->|"yes"| held["segmentation of every other utterance,<br/>judged by produced_outside; shortfall StageHeldOut"]
    loc -->|"no"| skip["segmentation skipped,<br/>shortfall StageSkipped"]
    held -->|"it added a finding of its own"| keep3["keep the pre-stage document,<br/>shortfall StageNotApplied"]
    held -->|"still diagnosed"| morloc["morphosyntax outside the held-out utterances<br/>(localized afresh), or skipped"]
    held -->|"segmentation cleared every finding"| mor
    keep3 --> morloc
    skip --> morloc
    morloc --> diagw["written: file Diagnosed"]
```

`DiagnosedOutput::localize` judges each utterance on its own (a copy of the
header-only document holding just that utterance) and holds out the ones that
fail; it then judges the document without them, and only if that passes are the
findings confined. The result, `LocalizedDiagnosis`, grants no admission: the
stage (`run_localized_text_pipeline`) never sends a held-out utterance to the
model, edits the others, and judges the result with
`PostValidated::produced_outside`, as morphosyntax does: admitted if the stage
removed every finding's cause (it then continues as an admitted document),
diagnosed if every finding is still the held-out utterances', and refused if
the stage added a finding of its own outside them, in which case transcribe
keeps the document from before the stage (`StageNotApplied`). Segmentation
renumbers utterances, so the held-out ones are found in its output by the
split itself, never by matching content: `LocalizedDiagnosis::split` consumes
the localized document, plans every split from the admitted remainder's
error-free utterances (each paired with its ordinal in the diagnosed
document), and reports each held-out utterance's output position from the
planned children (`SplitChildren::whole_output_ordinal`): a held-out
utterance stays whole and only moves past the extra children of the splits
before it. Output positions are their own type, `HeldOutInOutput`, which
`produced_outside` requires: only `LocalizedDiagnosis::split` (or
`HeldOutUtterances::in_place`, for morphosyntax, which edits utterances in
place) makes one, so input positions cannot be judged against a renumbered
output. An utterance that fails only in isolation is held out too,
which costs it the stage and never its content.

An optional stage's failure is a shortfall only when it is a refusal of the
stage's OWN output (`ServerError::OutputAdmission`): the admitted document from
before the stage is still good. Every other failure (a worker that died,
cancellation, persistence) remains the file's error, so retry and failure
policy apply to it unchanged. Every stage ends in the strict gate (or kept its
admitted predecessor), so the final document is admitted without a second
judgement.

`benchmark` transcribes and then compares; its deliverable is the comparison,
and comparing needs an admitted transcript. A diagnosed transcript therefore
refuses the benchmark file with the same `OutputAdmission` failure, naming the
findings, as it did before transcription kept such output. An admitted
transcript with a shortfall is still compared (compare morphotags the main side
itself); the shortfall is logged, since it is not part of benchmark's outputs.

## The file's outcome

A diagnosed output reaches the runner through the writer's private
`WrittenOutcome::Diagnosed` inside `WrittenOutput`. `OutputReport::of` judges
the proof actually written after any merge and the run's shortfalls. Only a
successful writer constructs the receipt. Consuming it records completion
against its carried input name. The runner records `FileCompletion::Diagnosed`, which the store keeps as
`FilePhase::Diagnosed { started_at, finished_at, diagnostics, exclusions }`:

- On the API, `FileStatusKind::Diagnosed` (wire value `"diagnosed"`) is
  terminal, not resumable and not an error. `FileStatusEntry::diagnostics`
  (`FileOutputDiagnostics`) is present only for
  that status, following the existing `error` field pattern.
- In the job database, the `file_statuses.diagnostics` column holds the same
  record as JSON; a row restores to the same phase.
- Exclusions are reported on both written phases (`FilePhase::Done` and
  `FilePhase::Diagnosed` each carry `exclusions`), as
  `FileStatusEntry::exclusions` on the wire (omitted when empty, so the field
  is additive) and the `file_statuses.exclusions` column (a JSON array, NULL
  when empty). The CLI prints them indented under the file's line, done or
  diagnosed, and in the results summary; the dashboard shows a neutral
  summary beside the status and each record's line (totals and the first
  utterance) when the row is expanded.
- A job whose files are all done or diagnosed completes. A diagnosed file is
  never retried, never requeued by a restart and never counted as failed, but
  a completed job with diagnosed files is not a clean success: `JobListItem`
  reports `diagnosed_files`, and the CLI exits `7` (`EXIT_DIAGNOSED`) rather
  than `0`.
- The CLI prints a diagnosed file as written with N diagnostics and lists the
  first findings, how many more there are and where, and each shortfall in its
  results summary; the dashboard renders it in its own colour
  with an expandable list, never as an error and never as a clean success.

## What a diagnosed file records

`FileOutputDiagnostics` is typed and bounded, because it is copied into every
file status entry on every poll and stream event. It has two fields:
`findings`, present only when output admission found something, and
`shortfalls`. The bar the output was judged against lives inside `findings`
(`JudgedFindingsRecord`), so a file diagnosed only for its shortfalls, whose
document was admitted, reports no bar. Records stored before the bar was
recorded (the flat shape, with `finding_count` at the top level) are still read,
as construction judgements: transcription, judged against complete
construction, was their only producer. Inside `findings`:

- `bar`: `construction` or `preservation`, the bar the judgement held the
  output to.
- `finding_count`, and `findings_by_code` (how many findings carried each CHAT
  error code, most frequent first; a finding from a command's own completion
  check carries no code).
- `first_findings`: at most `FileOutputDiagnostics::FIRST_FINDINGS` (20)
  records `{code, level, message}`, the level naming the check that made the
  finding: a gate validity level (`parseable`, `structurally_complete`,
  `main_tier_valid`) or `construction`, complete construction admission, which
  the gate levels do not grade.
- `full_findings`: `{"kind": "inline"}` when the first findings are the whole
  list, or `{"kind": "sidecar", "path": ...}` when a longer list was written
  once, in full, as JSON beside the job's staged outputs
  (`<staging>/diagnostics/<file>.findings.json`), never into the user's output
  tree, or `{"kind": "unwritten", "path": ..., "error": ...}` when that write
  failed. The writer records it (`DiagnosticsDraft::record`); a draft cannot
  reach the store. Recording cannot fail: it runs after the output is on disk,
  and an unwritable diagnostics file does not turn a written output into an
  error. A list that fits removes any sidecar an earlier attempt of the file
  left at that path.
- `shortfalls`: `{"kind": "stage_held_out", "stage", "held_out_utterances",
  "first_held_out"}` (at most 20 utterance positions, counting from 1),
  `{"kind": "stage_skipped", "stage": ...}` or
  `{"kind": "stage_not_applied", "stage": ..., "refusal": ...}`, with
  `stage` one of `utterance_segmentation` or `morphosyntax`. The refusal is
  bounded the same way (`StageRefusalRecord`): `{"kind": "judged", "bar",
  "finding_count", "findings_by_code", "first_findings"}` when the stage's
  output was judged and failed, or `{"kind": "unestablished", "reason"}` when
  the stage produced no output to judge (a malformed worker result). It is
  built from the typed refusal (`ServerError::OutputAdmission` carries an
  `OutputAdmissionRefusal`, never a rendered list), and the full refusal is
  logged once by the server. The tally per code is
  `FindingCodeCount::tally`, shared with the file's own findings.
  Or `{"kind": "timing_incomplete", "required_words", "untimed_words",
  "untimed_utterances", "first_untimed"}` from align, where `first_untimed`
  holds at most 20 `{utterance, main_tier, words, untimed_words, cause}`
  records (`utterance` counts from 1; `main_tier` is the utterance as the
  model's writer renders it, without its bullet, cut to 160 characters, so a
  reader can search for it; together they are a `StoredUtteranceLocation`,
  described below; `cause` is `{"kind": "window_refused",
  "window": ...}` with the refused window grouping recorded,
  `{"kind": "not_placed"}` when grouping could place it in no request,
  `{"kind": "localization_unavailable"}`, `{"kind": "removed", "removals":
  [{"effect": {"kind": ...}, "measured": [...]}]}` when the run measured the
  words' intervals and removed them while enforcing timing order (each
  `effect` is one of `start_regression_stripped`, `start_regression_raised`
  (which also lists the `words_trimmed` to the raised start),
  `zero_duration_clamp_stripped`, `end_clamped_interleaved_words`,
  `yielded_to_kept_bullet_stripped` and
  `yielded_to_kept_end_leading_words_dropped`, with the boundary it enforced
  and the line index that supplied it; each `measured` entry is a
  `{word_index, tier, start_ms, end_ms}` interval the effect removed),
  `{"kind": "requested", "answered", "unaligned", "refused", "unrequested"}`
  counting what the requests covering it yielded (`refused` counts replies
  that did not answer for exactly their request; records written before it
  existed read it as 0, because such a reply then failed the file), or `{"kind": "unrecorded"}` when
  nothing the run recorded explains it; `{"kind": "no_usable_timing"}` is
  read from older records only). The complete account, every untimed word, is logged once.

The database column holds the record's own JSON (`to_column_json` is
`serde_json::to_value(self)`), so its field list is written once.

### Naming an utterance in a record

Every record that names an utterance (untimed and held-out utterances,
secondary-morphology spans and unplaced utterances, utterances not in the
recording) carries a `StoredUtteranceLocation`, flattened into it as
`{utterance, main_tier}`. The graph has one entry point and one exit:

```mermaid
flowchart LR
    doc["document + UtteranceIdx"] -->|"UtteranceLocator::of"| loc["UtteranceLocator<br/>(position + main tier)"]
    loc -->|From| stored["StoredUtteranceLocation"]
    wire["stored JSON"] -->|"Deserialize"| stored
    stored --> record["record field"]
```

- `UtteranceLocator::of(document, index)` is the only way to make a
  locator: position and text come from the same document, so they cannot
  name different utterances. An index past the document is
  `UtteranceNotInDocument`, an internal fault
  (`ServerError::UtteranceLocation`), never a position without text.
- A record is located where its document is in hand, and only for what it
  names: align's accounts (`Recorded<T>` in `fa/completion.rs`) locate the
  first `FIRST_FINDINGS` while admitting the output; a held-out stage asks
  `LocalizedDiagnosis::held_out_locations`, which owns both the ordinals and
  the document they index; morphotag keeps internal `SpanAddress`es by
  utterance index and locates the bounded first ones in
  `MorphosyntaxOutput::finish`, against the document it writes.
- Morphotag's utterance index is born where the utterances are walked:
  `collect_payloads` gives each `CollectedUtterance` an `UtteranceAddress`
  (line and utterance index from the one walk), and injection carries it to
  every `L2DeferredPosition`, `L2SpanPlan` and `UnalignedL2Utterance`.
  Nothing counts utterances back from a line, which would also shift when
  `annotate` inserts its comment.
- Known gap: a held-out stage's `utterance` number counts the document from
  before the stage. Its excerpt is right, because a held-out utterance keeps
  its generated form; numbering it in the output needs the localized stage
  to return its output-space positions (`HeldOutInOutput`).
- The numbered state (no `main_tier`) is reachable only by reading a record
  an earlier build stored, as an object without `main_tier` or a bare number.
  A `main_tier` that does not read is an error, not a numbered location.
- A shortfall that carries utterances (`OutputShortfallRecord::detail_lines`)
  gives counts on its own line and lists each named utterance under it, and
  an exclusion does the same (`OutputExclusionRecord::detail_lines`).

### One renderer for every reader

`FileReview::of(status, diagnostics, exclusions)` renders a file's record as
a reader sees it: a summary line and the lines under it, and what was left
out on purpose. The server puts it on every `FileStatusEntry` it sends
(`review`, built in `to_entry` beside `progress_label`, never stored), and the
CLI lays out the same review at the end of a run and in `jobs JOB_ID`. The
dashboard displays `review` as sent and keeps no copy of the wording, so a
change to a record's text is one change in Rust, pinned by the
`a_file_review_renders_every_record_kind_once` snapshot.

## Stage-to-stage ownership

Transcription assembles a typed document and judges it before its optional
CHAT stages. Segmentation, morphology and benchmark handoff consume that
document directly; they do not parse the pipeline's own serialization. Editing
consumes admission, and the edited document must establish a new proof. The
final writer retains the proof for the document whose bytes it writes. Optional
debug artifacts, where configured, are diagnostic observations, not command
output.

## Tests at the boundary

- `pipeline::post_validate`: a generated document with an invalid word is kept
  with its findings by the producer transition, and the same document is still
  refused by the strict gate; the producer transition is a sum of admitted and
  diagnosed; shortfalls are reported whatever the standing; a merge re-judges a
  diagnosed document.
- `pipeline::transcribe::tests`: only a refusal of an optional stage's own
  output is a shortfall; any other failure stays the file's error.
- `pipeline::transcribe::tests::rev_replay`: a whole replayed transcription with
  an unresolved numeral is written diagnosed with its `E220` finding.
- `runner::dispatch::audio_output` and `audio_task`: the real writer puts the
  diagnosed bytes on disk, and the runner shell records the file diagnosed, not
  done, not an error, and not retried.
- `store::queries` and `store::job`: the phase round-trips through the database,
  completes its job, and survives a restart without being requeued.
