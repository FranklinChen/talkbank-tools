# Forced Alignment Design

**Status:** Current
**Last modified:** {{git-dates:page}}

## Overview

For Whisper FA, `--debug-dir PATH` also opts active FA requests into numeric
attention capture. Each newly inferred request exclusively creates a
`whisper-attention-*.sqlite` data-plane artifact containing the selected heads'
pre-normalization attention, final DTW costs, token IDs/text/roles, row-entry
frames, model identity, frame geometry and the prepared PCM SHA-256. The worker
request ID and semantic FA key bind the observation to its request. Only a
small BLAKE3 receipt travels in the response/cache; tensors are not JSON ledger
data. A requested artifact must be complete and its digest/identity verified,
or the diagnostic run fails. Writes report `progress_v2` and never overwrite
an existing capture. Token-only cache rows do not satisfy a capture request;
an intact, request-matching earlier numeric capture can be reused. Ordinary
runs without `--debug-dir`, non-Whisper engines and the alignment algorithm are
unchanged. Captures are diagnostic observations, never additional authority to
write word timings. Complete existing `%wor` populations are still preserved.
Hub model identity is resolved from its config snapshot before loading; the
model and processor both load that exact revision. Custom local model folders
remain usable for ordinary inference but cannot claim a hub capture identity.

For a consolidated statement of current defaults, validity, and policy
precedence, see [Bullet and Word-Timing Policies](bullet-policies.md).

The `align` command estimates word-level timestamps from a transcript and an
audio file. A valid output interval is not proof that the word occurs there.
The former proportional-window fallback has been removed;
see the [decision contract below](#current-decision-contract-and-evidence-limits).

## Current decision contract and evidence limits

These are implemented choices, not guarantees of acoustic accuracy.

| Decision | Current behavior | Evidence limit |
|---|---|---|
| Existing word timing | Reuse admitted complete or per-utterance `%wor` timing under the configured policy | Structural admission does not independently verify earlier timing against audio |
| Missing utterance timing | Attempt configured UTR recovery; retain its matches and refusals | A finite-work refusal means recovery did not establish a match, not that the speech is absent |
| Untimed FA placement | Require source-bound UTR search evidence; otherwise report `localization_unavailable` without a request | Lexical correspondence and supplied timing remain fallible; no word-count fallback |
| Request admission | Enforce recording, label and window constraints; split oversized windows where supported anchors permit it, otherwise refuse | Resource feasibility and evidence provenance do not certify acoustic fit |
| Model result | Reconcile returned labels and admit intervals under the engine contract | A forced model can fit supplied text to the wrong speech; positive duration is insufficient evidence of correctness |
| Timing postprocessing | Apply configured gap, main-bullet and overlap policies, recording applicable changes | Clamping, monotonicity and consistency cannot repair an incorrectly localized request |
| Output construction | Construct and validate CHAT; count required timing from its durable output projection | Serialization and coverage describe the written artifact, not timing accuracy |
| Incomplete work | Report missing required timings as `timing_incomplete`; unavailable required replacement evidence can prevent writing | Even complete coverage does not mean acoustic acceptance; missing coverage alone does not detect false placements |

MMS forced-alignment scores describe a fit conditional on the submitted
words. When a word is spoken twice, one requested copy can acquire a span
that starts in the first occurrence and ends in the second. An apparently
stable endpoint does not resolve which occurrence the transcript refers to.

See [Proportional FA Estimation](../../architecture/alignment/proportional-fa-estimation.md)
for the former failure mechanism and repaired request boundary, and
[Bullet and Word-Timing Policies](bullet-policies.md) for policy precedence.

## Timing ownership and construction boundaries

The first diagram is the **current active FA path**, not the intended contract.
The early projection and its sequential policy choices are reachable today.
No-group, complete `%wor` and pass-through routes have separate finalization
paths and do not establish that the active path is final-only.

```mermaid
flowchart TD
    src["Admitted input<br/>original bullet census"] --> bound["SourceBoundDocument<br/>working CHAT + source census + identity"]
    bound --> input["SourceBoundUtrInput<br/>borrow + source identity"]
    input --> recovery["UTR observation<br/>private candidate projection + identity"]
    response["Recognizer response<br/>per bounded window"] --> convert["UTR token conversion<br/>accepted tokens + typed refusals"]
    convert --> prepared["PreparedRecognition<br/>tokens + window responses + producer"]
    prepared --> completed["CompletedRecognition<br/>correspondence + its recognition inputs"]
    completed --> verify["recover_timing<br/>reject foreign identity"]
    verify --> retained["RetainedUtrPass<br/>window responses + refusals + producer"]
    retained --> group["group<br/>original source + retained UTR anchors"]
    group --> ledger["UnitLedger<br/>receive unique tickets; assemble primary groups"]
    ledger --> primary["ResolvedFaPopulation<br/>primary groups + retained preparation + UTR passes"]
    primary --> early["inject<br/>primary postprocessing writes working CHAT"]
    early --> applied["FaApplied"]
    applied --> impose["then_impose<br/>restore kept bullets and clamp"]
    impose --> session["SuppliedRetrySession<br/>derive missing slots and neighbour bounds"]
    session --> pending["Consume actual missing-slot attempt<br/>one retained preparation + one observation"]
    pending --> session
    session -->|"all needed attempts observed"| finish["then_finalize<br/>retry application, repair, start and overlap policy"]
    finish --> final["FaFinalized<br/>kept-bullet proof"]
    final --> admitted["FaAdmission::finish<br/>validated output"]
    admitted --> timeline["FA timeline, when requested"]
    admitted --> sidecar["UTR sidecar, when debug directory requested"]
    bound -.->|"DerefMut still permits changes<br/>to the working CHAT"| identitygap["Working source content is not sealed"]
    primary -.->|"projection is allowed before<br/>joint assessment"| timinggap["Final-only rule not enforced"]
```

Opening a `UnitLedger` creates each receiving slot together with its only
non-cloneable `ReplyTicket`. Cache hits consume the ticket; misses carry it
through inference authorization and retained preparation. Only the transport's
prepared-dispatch producer can pair the ticket with its worker outcome. A
consumer cannot choose a different ledger or submit the ticket twice. Reused
groups and unavailable ranges mint no tickets. Assembly still refuses actual
missing replies and malformed timing populations; it does not invent timings.

```mermaid
flowchart TD
    plan["Planned awaited request"] --> pair["Receiving slot + unique ReplyTicket"]
    pair --> lookup["Ticket carries request through cache lookup"]
    lookup -->|"hit"| cached["Consume ticket with admitted cached timings"]
    lookup -->|"miss permitted"| auth["Authorization owns ticket"]
    auth --> prepared["Prepared dispatch: canonical + alias tickets"]
    prepared --> reply["Completed reply: ticket + admitted outcome"]
    reply --> retain["Consume: cache once, complete slot, advance progress"]
    cached --> assemble["Assembly reads its own receiving slots"]
    retain --> assemble
    assemble --> output["Source-bound group resolutions"]
```

Canonical evidence is retained before dispatch continuation is released.
Aliases share timings from that execution and have distinct receiving tickets,
but no second raw-evidence write capability. Progress advances only when a
ticket completes its slot, starting with the already reused population. Losing
the receiving owner is an internal failure, distinct from user cancellation.
Optional supplied-window recovery keeps its separate single-request owner;
it does not mutate a primary reply slot.

The completed recognition's correspondence and window evidence come from the
same prepared inputs. Neither a search corridor nor a recognizer or FA
observation proves an acoustic boundary.

For a completed UTR pass, the following boundary is implemented.
For partial recovery, each `PendingWindow` owns its planned window and the
same execution context across cache lookup or inference and conversion.
Only exhausting that plan after at least one recognized window constructs
`CompletedPartialRecognition`. It carries the observed responses and their
language, engine and optional regional replay evidence into
`PreparedRecognition`. Cache and worker access end with execution.
Preparation normalizes the accepted tokens and retains their windows. The
consuming search constructs `CompletedRecognition`. Production callers cannot assemble that outcome from
independently supplied correspondence and window evidence. The
partial path binds each conversion to the window used for its cache key or
segment extraction. A full-file request proves its recording bounds before
cache lookup or inference, then keeps its response, recording, engine and route
together through conversion. If the bound cannot be established, the request
stops before reading recognition evidence or invoking an engine. These
boundaries do not independently verify a provider's response or a cached
response's producing implementation.

```mermaid
flowchart LR
    response["Recognizer response<br/>all tokens + model identity"] --> conversion["UtrTokenConversion<br/>owns response + window"]
    window["Recording-bounded FaWindow"] --> conversion
    full["Full-file execution context"] --> bound["BoundedRequest<br/>recording + whole-file window"]
    bound -->|"cache or inference"| conversion
    conversion -->|"full-file route"| fullresult["FullRecognition<br/>conversion + route"]
    fullresult --> prepared["PreparedRecognition<br/>normalized tokens + windows + producer"]
    plan["Planned partial windows + execution context<br/>+ NonRevAsrBackend"] --> pending["PendingWindow<br/>cache key or segment + response"]
    pending --> conversion
    conversion -->|"next planned window"| pending
    conversion -->|"plan exhausted"| partial["CompletedPartialRecognition<br/>nonempty conversions"]
    partial --> prepared
    pending -->|"abandoned"| fallback["Full-file recovery<br/>retains partial attempt"]
    fallback -->|"failed; debug requested"| failure["Failed-fallback evidence<br/>partial attempt + failure"]
    failure -->|"write fails"| stop["UtrRecoveryStop::Failed<br/>typed fault; file fails, no retry"]
    fallback --> prepared
    prepared --> search["PendingUtr<br/>searches with those tokens"]
    search --> completed["CompletedRecognition<br/>observation + those windows"]
    completed --> identity{"Same source identity?"}
    identity -->|"yes"| pass["RetainedUtrPass<br/>only after completed recovery"]
    identity -->|"no"| binding["UtrRecoveryFailure::SourceBinding"]
    binding --> stop
    response -.->|"no independent window constructor"| evidence["UtrRecognitionWindow"]
    prepared -.->|"cannot attach unrelated observation"| completed
    conversion -.->|"refused tokens are retained, not timed"| refused["Typed refusals<br/>index + reason"]
```

**What each engine reads.** A pass reads the recording bound once, before
any cache lookup, and hands it to whichever route runs. The context carries
a `UtrRecognizer`: the engine together with its input, derived from the
engine once in `UtrRecognizer::new`, with private fields so no context can
pair an engine with the other engine's input. Rev.AI's input is an
`OriginalRecording` (the file as found, minted only by the media resolution
that found it), so its content-keyed evidence is shared by the initial and
the fallback pass. A worker-hosted engine's input is its `NonRevAsrBackend`,
and it reads the prepared WAV inside `AudioContext`. The partial route starts
only from a worker input, cuts its windows from the prepared WAV whose
duration bounds them, and recognizes them through `infer_worker_utr`, so no
segment can reach Rev.AI; the required-cache gate also matches on the input,
not on engine names. The fallback pass used to hand Rev.AI the prepared WAV,
which for an mp3 or mp4 missed the evidence the first pass had paid for.

UTR observations now carry the identity minted by `SourceBoundDocument` and
`recover_timing` rejects observations from another source before retaining them.
`UtrRecoveryFailure` keeps source-binding and requested-evidence retention faults
in a typed terminal family. `UtrRecoveryStop::Failed` stops initial recovery or
an already-granted FA retry, records a system failure, and prevents output
writeback. Such a refusal cannot become a provider-unavailability shortfall;
ordinary provider failures retain their existing diagnosed-output behavior.

```mermaid
flowchart TD
    source["Source identity refused"] --> binding["UtrRecoveryFailure<br/>SourceBinding"]
    write["Requested evidence cannot be saved"] --> evidence["UtrRecoveryFailure<br/>EvidenceRetention"]
    binding --> stop["UtrRecoveryStop::Failed<br/>typed internal fault"]
    evidence --> stop
    stop --> initial["Initial recovery<br/>fail the file as a system error"]
    stop --> retry["Retry hook<br/>abandon the granted retry"]
    initial --> closed["No output writeback or retry"]
    retry --> closed
```

This identity check does not seal the working CHAT against mutation or make UTR
a pure evidence-only search. A later normalization or search failure can still
lose the full-file response.

The next diagram is the **target contract, not implemented types or current
behavior**. Solid arrows describe intended consuming transitions; dotted
arrows name constructions that the finished design must make impossible.
An unresolved outcome is retained evidence, not a fabricated timing.

```mermaid
flowchart LR
    source["SourceBound<br/>original document + source identity"] --> recovered["Recovered<br/>source + UTR observations or refusals"]
    recovered --> grouped["Grouped<br/>source-bound search windows"]
    grouped --> resolved["Resolved<br/>primary FA observations and failures"]
    resolved --> alternatives["AlternativesCollected<br/>primary + retry + UTR evidence"]
    alternatives --> assessed["Assessed<br/>joint constraints + unresolved conflicts"]
    assessed --> finalized["Finalized<br/>chosen or explicitly unresolved timing"]
    finalized --> output["Validated output + retained provenance"]
    source -.->|"forbid replacing source"| wrong["Different document / foreign response"]
    grouped -.->|"forbid fabricating missing evidence"| fake["Invented observation or boundary"]
    alternatives -.->|"forbid selecting or writing timing"| premature["Premature final timing"]
    assessed -.->|"forbid suppressing uncertainty"| fake
```

The target assessment must consider start ordering, same-speaker end conflicts,
marked overlap and kept bullets together. Its types and policy still need to be
implemented and qualified; these diagrams do not claim acoustic correctness.

## Processing overview

This overview omits ownership details; the active-path diagram above records the
current construction boundaries and their limitations.

```mermaid
flowchart TD
    chat["CHAT file + audio"]
    parse["Parse CHAT → AST"]
    reuse{"Complete reusable<br/>%wor timing?"}
    refresh["Refresh main-tier bullets<br/>from %wor + optionally<br/>regenerate %wor"]
    partial{"Per-utterance<br/>partial %wor?"}
    partial_refresh["Refresh clean utterances<br/>from %wor, track reusable set"]
    count{"Untimed<br/>utterances?"}
    utr["UTR pre-pass:<br/>run_utr_pass() with ASR caching<br/>+ partial-window optimization"]
    group["Group utterances<br/>by time window + token limit"]
    extract["Extract words per group"]
    cache{"Cache<br/>lookup"}
    fa["execute_v2('fa', prepared_audio + prepared_text)<br/>→ Whisper/Wave2Vec"]
    dp["Admit/map indexed or lexical timings<br/>into original CHAT word slots"]
    inject["Inject timings<br/>+ generate %wor tier"]
    mono["Enforce document order<br/>strip backward starts; resolve same-speaker<br/>overlap by speaker stream, not file adjacency"]
    out["Serialize → CHAT"]
    retry{"FA failed +<br/>untimed?"}
    fallback["Fallback UTR:<br/>run_utr_pass() (once)"]

    chat --> parse --> reuse
    reuse -->|"yes"| refresh --> out
    reuse -->|"no"| partial
    partial -->|"some clean"| partial_refresh --> count
    partial -->|"none"| count
    count -->|"yes + utr_engine"| utr --> group
    count -->|"no (all timed)"| group
    count -->|"yes + no utr_engine"| group
    group --> extract --> cache
    cache -->|miss| fa --> dp --> inject
    cache -->|hit| inject
    inject --> mono --> out

    fa -.->|"error"| retry
    retry -->|"yes (first time)"| fallback --> group
    retry -->|"no"| backoff["Retry with backoff"]
    backoff --> extract
```

## Prerequisites

Before alignment can begin, these steps must succeed:

0. **Input admission**: the transcript is parsed once and admitted, and its
   `@Media` declaration is decided, before any media is resolved or any
   inference runs. See [What align accepts](#what-align-accepts).
0a. **Language check**. The server checks the file's declared language
   against the configured engine's language support.
0b. **Route decision** (`fa::AlignRoute::decide`, once per file). A declared no-op
   (`@Options: NoAlign`) and a file whose every alignable word already
   carries reusable `%wor` (and that did not ask for re-alignment, see
   [Step 0](#step-0-cheap-reuse-for-already-word-timed-files)) finish on
   `AlignRoute::WithoutRecording`: the server needs neither a recording nor a
   worker on this route. Every other file takes
   `AlignRoute::NeedsAudio`, the only route whose task holds a
   `ResolvedMedia`, and the two steps below run for it alone. Until
   2026-11-03 media resolution ran for every file before this was known, so a
   complete-`%wor` file whose recording was not where the search looked
   failed although nothing on its route reads audio.
1. **Worker admission and media resolution** (`NeedsAudio` only): The first
   probe for a language obtains the worker's reported cache namespace and
   can start the worker. The server locates the audio
   file for the CHAT file from server-visible local paths, either alongside
   it (paths mode), through a shared `source_dir`, via local
   `media_mappings`, or via an explicit `--media-dir`. See
   [Media Conversion](media-conversion.md#media-resolution). A recording
   that cannot be found fails the file by name, listing every place searched.
2. **Media conversion** (`NeedsAudio` only): If the audio is in a container
   format that `soundfile` cannot read (MP4, M4A, WebM, WMA), it is
   automatically converted to 16 kHz mono WAV via ffmpeg and cached at
   `~/.batchalign3/media_cache/`. See [ensure_wav](media-conversion.md#ensure_wav-conversion-cache).

The Rust server owns these decisions. Only `NeedsAudio` submits a file
inference request.

### What align accepts

Admission (`crates/batchalign/src/fa/input.rs`) decides whether a transcript
is one align can transform and what its output then owes. A transcript align
writes back unchanged (`@Options: NoAlign`, dummy files) is admitted as it is
and needs no `@Media`. Every other transcript is admitted or refused by its
`@Media` header and its timing:

| `@Media` header | Timing in the input | Outcome |
| --- | --- | --- |
| `@Media: name, audio` (or `video`) | some | aligned |
| `@Media: name, audio, unlinked` | none | aligned; `unlinked` is removed once the output carries timing, and kept if alignment produced none (the file is then written untimed and reported diagnosed) |
| `@Media: name, audio` | none | aligned; the output must carry timing, because a linked header without timing is invalid CHAT (E544), so if alignment produces none the file is refused with a message saying so and nothing is written |
| `@Media: name, audio` | only on `[+ diary]` notes | as the row above under `--main-bullets derive`: align never uses a note's timing and `derive` does not write its bullet, so the speech must gain timing, and if none is aligned the file is refused (`evidence_unavailable`) naming the note and the remedies (`--main-bullets keep`, a compatible UTR backend, or `, unlinked`); under `keep` and `exact` the note's given bullet is written as given, so nothing more is owed |
| none | none | refused before any work: add `@Media: name, audio, unlinked` (or `video`) after the `@ID` headers |
| `missing` status, or `notrans` | any | refused before any work, with the header change named |
| `missing` as the media type (`@Media: name, missing`) | any | refused by Chatter 0.35 (E535) as invalid CHAT; write `@Media: name, audio, missing` |
| `name, audio, unlinked` | some | refused by Chatter (E552): `unlinked` beside timing contradicts itself |

A linked header with no usable timing (none, or none but word timing on notes)
under `--main-bullets exact` is refused before any work too: `exact` keeps untimed utterances untimed and runs no UTR, so the
timing the header requires could never be written. Two `@Media` headers, or a
media type or status CHAT does not define, are refused by Chatter's validation
(E501, E535, E536) with its own message.

`name` is the transcript's own file name without its extension: CHAT requires
the two to match (E531), and the media search looks for the recording under
that name. The CHAT manual's `unlinked` ("transcripts that have not yet been
linked to media") is the declaration for a transcript awaiting its first
alignment; the plain linked form without timing is also accepted, because
removing exactly that condition is what align is for. It is admitted through
Chatter's own timing-regeneration validation, which applies every other rule,
so any other fault in the transcript still refuses it. Only a refusal Chatter
classifies as invalidity alone (complete parse, no tool failure:
`ValidationFailure::classify` returning `Invalid`) can enter that route, by
`InvalidModel::into_timing_regeneration`; BA3 reads no parse-health flag of
its own.

Align does not write a missing `@Media` header itself. The header's media
type is a declaration about the recording (audio or video) that the media
search does not establish: it finds a file by name under any of several
extensions, and a container such as `.mp4` can hold either. Authoring that
declaration would be a change to the transcript beyond the timing the user
asked for, so align names the line to add instead, and refuses before running
any inference, so the refusal costs nothing.

Every refusal here is the input's: it is reported as such, with the change to
make, never as an internal error to restart. Because admission has decided
the declaration, the media/timing transition that runs after alignment
(`FaAdmission::reconcile_output`, over Chatter's `reconcile_media_timing`)
cannot fail for a reason in the input; if it ever does, the alignment changed
the header, and that is reported as the internal fault it is.

## Execution flow and ownership

The most important architectural fact is that **direct mode and explicit server
mode share the same FA pipeline**.

- Without `--server`, the CLI runs `align` through `DirectHost`. No HTTP server
  or daemon is spawned for that path.
- With a loopback `--server`, `align` submits a shared-filesystem `paths_mode`
  job: the execution host reads the submitted source path, resolves media from
  its own filesystem view, and writes the requested output path, all inside
  the folders its `paths_mode_roots` lists.
- With a `--server` on another host, `align` submits the transcript text
  (content mode) and the server resolves the recording through its own
  `media_mappings` and `media_roots`; see
  [Server Mode](../user-guide/server-mode.md).

Both routes end up in `process_one_fa_file()` in
`crates/batchalign/src/runner/dispatch/fa_pipeline.rs`.

### Single-parse architecture

The CHAT file is parsed **once** into a `ChatFile` AST. UTR observes the source
through a shared borrow and keeps any provisional projection on a private
candidate (no serialization). FA receives the unchanged source AST directly via
`run_fa_from_ast()` (no re-parse). The file is serialized **once** at the end.

```mermaid
flowchart TD
    start["align request"]
    host{"direct or<br/>--server?"}
    direct["DirectHost<br/>inline execution"]
    server["ServerBackend<br/>queued paths_mode job"]
    parse["Parse CHAT → ChatFile AST<br/>(single parse, admission)"]
    engine["Check language and admit the worker's reported identity"]
    route{"AlignRoute::decide"}
    preserve["Keep the exact source CHAT bytes"]
    norec["Refresh complete word timing without opening the recording"]
    media["NeedsAudio: resolve media<br/>on the execution host"]
    wav["ensure_wav()<br/>container → cached WAV if needed"]
    utr["UTR: observe source<br/>private candidate; no source write"]
    fa["run_fa_from_ast(ActiveFaInput)<br/>FA grouping + worker dispatch<br/>(no re-parse)"]
    inject["Inject timings + %wor"]
    finalize["FaFinalized<br/>optional repair, then typed monotonicity"]
    serial["Serialize ChatFile → CHAT text<br/>(single serialize)"]
    publish["Publish the admitted CHAT"]

    start --> host
    host --> direct --> parse
    host --> server --> parse
    parse --> engine --> route
    route -->|Declared pass-through| preserve --> publish
    route -->|Complete tier| norec --> finalize
    route -->|Needs audio| media --> wav --> utr --> fa --> inject --> finalize --> serial --> publish
```

**Key functions:**
- `AlignRoute::decide(FaWorkingDocument, RealignmentRequest)`: decides once,
  at admission, whether the recording is read at all; only `NeedsAudio`
  resolves media
- `run_utr_pass(&SourceBoundUtrInput, ...)`: retains identity-bound UTR
  observations without mutating the source AST; `recover_timing` rejects
  observations from a different admitted source
- `run_fa_from_ast(ActiveFaInput, ...)`: accepts an active attempt (a file
  with words to align, by type) and returns the admitted, writable result;
  every path ends in `FaAdmission::finish`, which takes the draft through the
  media/timing transition and the output gate
- `refresh_from_complete_wor(&CompleteWor, ...)`: the complete-`%wor` route,
  reached only through the proof `AlignRoute::decide` issues

## Pipeline: UTR then FA

Alignment runs as a two-step pipeline:

1. **UTR (Utterance Timing Recovery)**: Assigns utterance-level timing boundaries.
2. **FA (Forced Alignment)**: Assigns word-level timing within those boundaries.

### Step 0: Cheap reuse for already word-timed files

At admission, `align` checks whether the parsed file already contains a
complete reusable `%wor` tier. This is the cheapest safe rerun path for files
that have already been aligned once and are being passed through `align`
again, and since 2026-11-03 it is its own route
(`AlignRoute::WithoutRecording(RefreshOnly)`, run by
`fa::refresh_from_complete_wor`): the recording is not resolved or opened, so
an aligned transcript can be re-run with its recording absent (archived, on
another machine) and still get its bullets refreshed. The output's stamp says
so with `timing=refreshed_from_wor`. Only recording-backed runs obtain a
worker identity for `fa=` and the debug receipt's optional `engine_version`.

`--override-media-cache` (or `--override-media-cache-tasks forced_alignment`)
is the request to align such a file again from its recording: the route is
then `NeedsAudio`, the recording is required and a missing one is refused by
name, and the file's `%wor` is recomputed. Before 2026-11-03 the flag never
reached a complete-`%wor` file (the refresh ran before any cache was
consulted), so nothing short of deleting the `%wor` by hand could ask for a
re-alignment.

The refresh can still leave words untimed: a previous run may have written
backward `%wor` (UTR anchor drift placing an utterance in the preceding task's
audio window), and the finalizer strips such an utterance's timing and removes
its `%wor` so the next run does not reconstruct the backward bullet. Because
this run read no audio, nothing in it could time those words again, and the
completion report says so: the file is written diagnosed with a
`timing_incomplete` shortfall whose cause for each such utterance is
`needs_recording` ("retained %wor timing removed as out of order while
refreshing bullets with no recording read; these words need a run with the
recording"). A plain `align` with the recording present then times them.

The important detail is that this check is **not** based only on
`main`-tier `Word.inline_bullet`. After a CHAT parse roundtrip, main-tier word
timing may be represented as `InternalBullet` tokens while `%wor` carries the
durable first-class timing bullets. The server therefore:

1. verifies that every alignable main-tier word has a clean main↔`%wor`
   positional mapping,
2. verifies that every mapped `%wor` word has a timing bullet,
3. copies those timings back onto main-tier words, and the time `%wor`
   records for an untranscribed stretch (`xxx`, `yyy`, `www`) onto that
   main-tier marker,
4. removes parsed `InternalBullet` tokens, and
5. refreshes utterance bullets and optionally regenerates `%wor`.

A `%wor` tier can record an optional time for a stretch
(`one 0_100 xxx 100_200 two 250_300 .`). Chatter's completed placement
enumerates every main-tier stretch in order, including markers omitted
from `%wor`. BA3 carries one update per marker to the writeback walk of
that same main tier. The regenerated `%wor` keeps each recorded stretch
interval at its own marker. An omission or an untimed slot clears the
marker time. Generated `%wor` leaves the utterance language precode on
the main tier.

If that verifier succeeds, `align` retains the source and admitted slots as
one refresh capability. It skips audio resolution and applies those same
slots directly. Each canonical CHAT word gets one interval, even when a
fresh alignment would split that word's compound filler into model tokens.

When the whole-file check fails, `refresh_submitted_wor` assesses reuse per
utterance on the working transcript after UTR. It refreshes only admitted
slots. Groups covered entirely by refreshed intervals carry that decision
through planning and skip cache lookup and worker inference.

```mermaid
flowchart TD
    start["Admit source CHAT"] --> verify{"Main tier and %wor admit complete reuse?"}
    verify -->|Complete| retained["Retain source, word intervals and ordered stretch updates"]
    retained --> refresh["Refresh each CHAT word without audio"] --> finalize["Enforce ordering and write %wor"]
    verify -->|Incomplete or refresh overridden| audio["Resolve audio and run UTR if needed"]
    audio --> partial["Admit and refresh eligible CHAT slots"]
    partial --> group["Group owns admitted reuse or requests"] --> finalize
```

### Step 1: UTR (detect-and-skip)

UTR observes the admitted AST through `run_utr_pass(&SourceBoundUtrInput, ...)`;
the input grants only a shared borrow and carries its source identity. The
completed observation returns that identity, which `recover_timing` checks
before retaining it. No serialization occurs, and the unchanged source AST
flows directly to FA. The orchestration lives in
`crates/batchalign/src/runner/dispatch/utr.rs`; the core UTR correspondence
and private candidate projection live in
`crates/batchalign/src/chat_ops/fa/utr.rs`.

**Detection:** `count_utterance_timing()` counts timed vs untimed utterances.
If all utterances are timed, UTR is skipped entirely (the common case for
production CHAT files from CLAN).

**Recovery:** When untimed utterances exist and a UTR engine is configured
(`--utr`, the default), the `run_utr_pass()` helper:

1. Plans recognition from the source and the measured recording:
   - **Local Whisper** admits a partial schedule only when every missing run
     has ordered bounds inside the recording, no explicit overlap involves an
     untimed turn, and the union of the padded windows covers less than the full
     recording. The recording edges bound leading and trailing runs where there
     is no neighboring timed turn.
   - **Tencent** uses windows when more than half the utterances are timed
     and audio exceeds 60 seconds. Its paid-work estimate uses this same
     schedule. **Rev.AI** always recognizes the whole recording.
2. Resolves exact ASR cache evidence. Before cutting local windows, Whisper
   replays an eligible whole-recording cache hit if reads are allowed. Otherwise
   each partial request has its own cache key, and a miss may cut a WAV segment
   and run ASR. Segment token times are offset by their window starts. Windows
   allow 500 ms of surrounding context and are merged if they touch or overlap.
   If no partial schedule is admitted, recovery uses the whole recording.
3. Converts ASR response tokens to `AsrTimingToken` (text + start_ms + end_ms).
4. Computes `inject_utr_timing()` on a private candidate, not on the admitted
   source. That function first partitions the transcript
   into **anchored regions** (see "Anchored regions" below): the bullets the
   file already has bound both the utterances and the ASR onsets each region
   may match, and each region is solved on its own, within its own budget.
   The file's order model determines each region's proof. Monotonic files first
   try a unique exact subsequence; otherwise a selected Hirschberg path is kept
   separately from a budgeted sparse proof of common matches. Interleaved files
   use the joint source-bound speaker-episode graph, even where one region has
   only one participating speaker. Its feasible score band preserves every
   optimum; long literal witnesses use the packed score producer described
   below. The default global strategy uses **case-insensitive exact matching**.
   Timed utterances participate to anchor their neighbors but their bullets
   stay unchanged. A selected path is inspection evidence only: timing uses
   correspondences proven common to **every** optimal alignment of the declared
   order model.
   For each untimed utterance, the timing hull of those admitted provider
   observations determines the provisional span. The global alignment
   avoids the token-exhaustion problem that per-utterance windowed approaches
   suffer from. The joint graph permits bounded adjacent-speaker episodes, not
   arbitrary text/audio reordering, three-way overlap or acoustic speaker proof.

   The private prepared pass owns the candidate, census, selected plan, anchors
   and following retained timing bounds. Projection consumes that pass; it
   cannot accept another transcript or independently supplied observations.
   Its candidate timing is not installed into the source. Non-overlap hints intersect their
   provider span with the preceding non-overlap timing floor and the earliest
   following retained non-overlap start. Existing bullets are never rewritten.
   A nonempty intersection may narrow a hint but never extend it; exhaustion
   leaves the turn untimed and records a review-required
   `projection_exhausted` decision. Marked overlap keeps its existing exemption
   and supplies neither bound. The original lexical plan remains available:
   this geometric refusal neither rematches words nor proves uniqueness or
   acoustic accuracy.

   **Two-pass only:** `--utr-fuzzy <threshold>` configures the experimental
   `--utr-strategy two-pass` strategy (default 0.85; 1.0 for exact-only
   matching). It does not change the default global strategy.
5. Retains the correspondence, candidate proposal and typed decisions; no UTR
   timing is written to the source CHAT at this stage. Final joint disposition
   with FA and retry evidence remains unimplemented.

```mermaid
flowchart TD
    words["Transcript words + ASR words"]
    regions["Partition at retained bullets<br/>into anchored regions"]
    budget{"Region within<br/>its search budget?"}
    refused["Refuse this region only:<br/>untimed turns refused with<br/>region + budget named;<br/>timed turns keep their bullets"]
    order{"File order model?"}
    unique{"Unique exact<br/>monotonic subsequence?"}
    exact["Observe unique common matches<br/>without DP"]
    monotonic["Selected path +<br/>sparse all-optimal proof"]
    joint["Joint speaker-episode DAG<br/>exact feasible-score band"]
    common["Admit common endpoint evidence<br/>selection alone grants no timing"]
    bullets["Inject/recover<br/>utterance bullets"]

    words --> regions --> order
    order -->|"monotonic"| unique
    order -->|"interleaved"| joint
    unique -->|"yes"| exact --> common
    unique -->|"no"| monotonic
    monotonic --> budget
    joint --> budget
    budget -->|"yes"| common --> bullets
    budget -->|"no"| refused
```

#### Anchored regions

One whole-file correspondence search used to have one fixed budget. A long
recording with a partly timed transcript exceeded it as one problem, and every
utterance in the file was refused, including the timed ones and the untimed
ones whose neighbours were timed. The bullets a file already has are exactly
the information that makes the problem small, so the search is partitioned by
them (`chat_ops/fa/utr/regions.rs`):

- An **anchor** is a timed utterance with no overlap marker. Anchors whose
  starts decrease in document order contradict each other, so the anchors used
  are a longest chain of non-decreasing starts (patience sorting, O(n log n));
  a timed utterance outside that chain keeps its bullet and is an ordinary
  member of the region around it.
- A **region** begins at an anchor (the first one at the first utterance) and
  owns every utterance up to the next anchor. Its search also reads that next
  anchor as unowned **context**, so the anchor's own words absorb its own
  tokens and a turn just before it may still interleave with it.
- Its **ASR window** is every token whose onset lies between the leading
  anchor's start and the trailing anchor's end, never closing before the
  leading anchor's own end (anchors may share a start, and a zero-length
  trailing bullet would otherwise leave the region no tokens). The first region
  opens at the stream edge and the last closes at it, so every token lies in
  some window. Edges are typed (`UtrRegionEdge::StreamEdge` or `Anchor`), never
  a sentinel time.
- Neighbouring windows **overlap** on the shared anchor's own span, and each
  region claims a token at most once within itself. Across regions, a token
  inside the anchor's span can be claimed twice: in an interleaved file an
  untimed turn on each side of the anchor may each claim it, and each region's
  claim is proved only for that region's problem. (The unit is the provider
  token, which may hold several words; the whole token is withdrawn.) Such a token is
  **contested**: the decomposition cannot say which claim, if either, the whole
  file would admit, so neither is admitted. The regions that claimed it are
  planned again with that correspondence withdrawn (the first pass finds the
  contest; only the regions involved are planned twice); both utterances keep
  their other evidence, and each region's summary lists the token in
  `withdrawn_claims`. Reconciliation happens before deriving measured
  neighbours. If a required word has a contested candidate, its full
  candidate set cannot supply an order-corridor bound. Candidate search
  envelopes can still describe where disputed speech may be searched.
  In a monotonic file hint projection also crops a second
  claim away (an utterance before the anchor and one after it cannot both be
  bounded inside it).
- The **order model** (monotonic, or interleaved when adjacent participating
  turns belong to different speakers) is still chosen once per file, exactly as
  before; regions bound the work, not the model. Hint projection reads the
  pass's `UtrOrderModel`.
- Each region's plan is built in the region's local numbering and reaches the
  file plan only through `UtrAlignmentPlan::assemble`, which places every
  utterance and word address with `UtrUtteranceOrdinal::placed_after` and
  drops the trailing context's evidence (its own region publishes it).

```mermaid
flowchart LR
    proof[Regional correspondence evidence] --> claims[Reconcile shared token claims]
    claims --> withdrawn[Withdrawal receipt]
    claims --> retained[Retained common matches]
    retained --> measured[Measured neighbours and timing proposals]
    proof --> candidates[Required-word candidate set]
    candidates -->|Every candidate usable after reconciliation| corridor[Order corridor bound]
    candidates -->|Contains a contested candidate| withhold[Withhold this bound]
```

A region whose proof work still exceeds a budget is refused **as that region**.
Each untimed utterance it owns is `refused` with
`{"budget_exhausted": {"region": ..., "budget": {"kind": ..., "limit": ...}}}`
and a review decision `correspondence_budget_exhausted` naming the region and
budget. Each timed utterance it owns is `retained_unsearched`, its `unsearched`
the same `{"budget_exhausted": ...}`: its bullet is kept, and recovery simply
observed no word anchors for it. Timing is never
refused, and no other region is affected. A transcript with no bullets at all
is one region, so it behaves as before.

This remains a practical limitation for long, fully untimed conversations.
There is no fixed word-count cutoff: turn lengths, speaker changes and lexical
agreement determine the joint graph's admitted score band. A canonical-order
match score supplies a feasible lower bound; only states that cannot attain it
are removed. Perfect long dialogue can therefore recover without initial
bullets, while weak lexical evidence can leave the band too wide to search.
Retained bullets can further divide that work, but unanchored recovery is not
guaranteed. These controls measure UTR hints, not end-to-end acoustic alignment.

When a literal joint-search band would exceed its work limit, recovery also
checks how many occurrences of each reference word can match the source.
Prefix/suffix word-count bounds can safely narrow that band, especially when
ASR repeats words more often than the transcript. Every optimal assignment and
missing-word possibility is preserved; no repeated occurrence is chosen merely
to make recovery succeed. This is automatic for exact and ASCII-case-insensitive
matching, with no new option, and does not alter fuzzy matching. Existing work,
memory and candidate limits still apply, so some unanchored conversations remain
refused. A recovered lexical hint still needs FA and final timing validation.

The shared algorithm is corpus- and ASR-provider-independent: long conversations
from any source can benefit when they reach the joint literal-witness path.
No new option is needed. This is not a guarantee of recovery on every input,
and it does not change morphotag, acoustic FA models, the separate monotonic
proof or fuzzy witnesses.

Large exact/case-insensitive feasible witnesses use bit-parallel LCS row
differences with sparse word masks. Small witnesses retain prefix/suffix
stripping and scalar rows; fuzzy relations retain the general scalar method.
The owned witness is bound to the scoring relation, and the admitted band uses
that same relation throughout forward, backward and selected-path analysis.
A feasible score is not a correspondence certificate: only the subsequent
all-optimal proof can grant a common match or timing hint. Work, score memory
and candidate limits remain enforced, without heuristic chunks or guessed
anchors.

An `interleaving_work` budget record also reports `phase` (`graph_shape`,
`feasible_witness`, `banded_search` or `packed_search`) and `required_at_least`. Banded admission
counts the complete score band before allocating/scoring it. The required work
counts scalar witness cells or packed-word passes, optional word-count
preparation passes, and admitted band cells,
not elapsed time. Graph-shape arithmetic overflow saturates the count. These
diagnostics distinguish proof work that was not performed from ambiguity.

A work-refused exact/ASCII-case-insensitive joint band can use an optional packed
proof over the same complete legal-order graph. It retains only score-viable
prefixes derived from the witnessed lower bound, not heuristic chunks or guessed
anchors. Complete forward/backward proof still determines all possible matches
and omissions; a selected path alone never grants a timing hint. Affordable
dense searches and fuzzy policies are unchanged, with no new CLI option.
Storage is admitted before allocation. Once packed execution is admitted, its
operation counter is diagnostic: crossing 64 million operations no longer
refuses the proof. The source-bound preparation owner also retains one graph
survey across full/viable representation admission, avoiding repeated preparation.
Preparation/representation work, storage and candidate limits still apply;
`packed_search` work refusal can still arise during geometry admission. None
of these refusals proves missing ASR evidence or gives a full-run cost estimate.
Shared host-memory admission for UTR remains unfinished. See the
[packed joint proof](../developer/backchannel-aware-alignment.md#optional-packed-joint-proof)
for the ownership, pruning argument and independent-oracle tests. Recovered UTR
hints remain distinct from acoustic FA, coverage and publication acceptance.

The viable packed proof fuses row preparation and the paired deletion/matching
scan to reduce work without changing what is proved. It avoids dense temporary
equality masks and padded parent copies, and shares actual score origins across
both edge observations. Empty domains and matching-only boundary cuts remain
distinct from missingness evidence. The same graph, equality policy, ownership,
candidate deduplication and finite budgets apply; this is not a new heuristic,
normalization or timing policy. See the
[fused-pass implementation](../developer/backchannel-aware-alignment.md#fused-profile-and-edge-passes).

Rows also retain their producer-owned terminal score, avoiding a repeated
population scan during suffix preparation. This general packed-kernel reduction
applies wherever exact/ASCII joint proof is eligible; it uses no transcript,
provider or corpus-specific rule. Its viable work charge reflects the removed
pass, while full-profile conservative reservations and all finite caps remain
unchanged. Complete candidate/missingness proof, inspection tie order and timing
admission are unchanged; lower search work is not acoustic-accuracy evidence.

The shared canonical witness and monotonic packed row also stream sparse masks
directly, reducing preparatory work without changing their scores or matching
policy. Library callers can observe read-only, stage-bound viable-search cost
receipts through cooperative control; this does not add a CLI option or change
UTR evidence on the wire. Counts include preparation/metadata reservations,
not wall time, and neither a completed cost receipt nor recovered hints certify
final acoustic timing. See
[cost receipts and witness streams](../developer/backchannel-aware-alignment.md#stage-bound-cost-receipts-and-sparse-witness-streams).

Packed search reuses live proof blocks for inspection traceback instead of
reconstructing them a second time. This exact reduction can admit cases that
previously exhausted work during inspection; it does not raise budgets or let
one selected path stand in for complete candidate/missingness evidence. The
pending proof owns the cursor, and no partial result survives refusal or
interruption. See
[live-block inspection](../developer/backchannel-aware-alignment.md#live-block-inspection-trace).

Full and viable packed rows now share one input-bound proof lifecycle. The
representation and its budgeting policy are admitted together: full passes
remain pre-reserved, viable passes remain incrementally charged, and candidate
visits stay bounded under both. This consolidation preserves order models,
matching policy, scalar/fuzzy support and public strategy/wire contracts. It is
not a new fallback from a storage refusal or permission to exceed a cap.

Bullets are trusted as region bounds. A provider token far outside the bullets
around it (seconds, not the usual few hundred milliseconds of boundary
imprecision) is outside every window that could claim it for the wrong
utterance, and an anchor's own first word heard before its bullet starts is
matched only as the previous region's context, so it yields no word anchor.

#### UTR alignment evidence and offline replay

UTR matches in **lexical units**, and both sides are projected into the same
ones. `UtrLexicalUnits` is chosen once from the transcript's primary
language, through its Han-script handling (`HanScriptNormalization`), and
travels with the tokens as `PreparedUtrTokens`, so the transcript cannot be
projected differently from the tokens it is matched against:

| Units | Languages | A provider token | A transcript word |
|-------|-----------|------------------|-------------------|
| `space_delimited_words` | every language without Han-script handling, and Taiwanese | its whitespace-separated words that hold a letter or digit | one unit |
| `han_characters` | Cantonese (`yue`) | each Han character, and each run of other characters that holds a letter or digit; CJK punctuation and punctuation-only runs (`?`, `...`, an ellipsis) are no unit | the same: one unit per Han character |

Punctuation alone is never a unit, on either side. That matters beyond
matching: a token is exactly one transcript word, and anchors it, only when
its unit count equals the word's, so `嘢?` is one unit and anchors the word
`嘢`.

Cantonese is written both ways in the corpora (one character per word, and
multi-character words; between 0% and 46% of Han-bearing words have more
than one character, depending on the corpus) and recognizers return both
phrases and words, so only a shared character space lets any segmentation
meet any other.

`UtrLexicalStream` owns the relationship between the provider's units and the
original token stream: a match records the original `token_index` and the
unit's `unit_index` within the token's text; skipped blank tokens do not
renumber later provider tokens. On the transcript side each unit's address
names its `unit_index` in the utterance and the word it belongs to
(`word_index`, `part` of `parts`). The tokens keep the provider's own text:
the projection is a reading, so debug dumps and cache rows show what the
provider said.

Projection preserves the provider's interval for every unit of a token. It
does not interpolate word timestamps or divide a token's interval among its
units. Two utterances matched within one segment can therefore receive the
same coarse interval. Forced alignment must still establish word boundaries.
The projection is applied when UTR reads retained provider tokens, so it needs
no inference of its own. An utterance's endpoints are its first and last UNITS: a word
whose first character is unproved does not bound where the utterance starts.

The global alignment plan is a first-class typed value. It records the chosen
strategy, participation policy, every utterance state, every monotone
word-to-token match, its lexical relation, separately admitted common
correspondences, and their checked timing hull. Deliberately excluded overlap lines are
distinct from attempted but unmatched lines. A matched utterance has a
nonempty selected and admitted collections by construction. A `selected_only`
utterance retains its chosen matches but has no proposal; its reason distinguishes
proved ambiguity from proof-budget exhaustion. Positive and nonpositive proposals
are distinct states. Source-bound correspondence carries the original timing;
neither projection nor anchors can supply a different ASR stream beside the proof.

For single-speaker monotonic matching, the plan retains a separate **FA search envelope** when every participating
lexical word has a complete exact, case-insensitive embedding in ASR. Forward
and reverse scans bound the earliest through latest possible embeddings in
linear space; repeated-word ambiguity retains the entire candidate range. This
is not a selected correspondence, UTR hint, word anchor, bullet or write proof.
Grouping may use it only for an untimed utterance with the identical source word
census, and only when the whole range fits its existing recording/neighbor
corridor. Missing lexical words, invalid provider timing or a conflicting
corridor leave ordinary recovery/refusal intact; unresolved candidates are never
cropped away to fit an engine budget. Provider segments may bound a search but
cannot supply individual word anchors. Original bullets stay authoritative,
trailing padding remains budget-bound, and normal output still requires complete
producer-admitted word timing. Debug evidence records `search_envelopes`
separately from admitted correspondences and proposals.

For adjacent different-speaker turns, the whole-source planner instead analyzes
joint singleton/speaker-run compositions. It preserves source word and same-speaker
turn order while permitting disjoint adjacent-speaker episodes; extending a
following speaker's run requires source-observed overlap continuations. Reference
words cannot be assigned twice or stolen from later turns by an independent
local match. Common endpoint proof permits hints, while mandatory but ambiguous
words retain their full candidate hull as search-only evidence. A candidate
hull is checked for containment against retained same-speaker bounds only,
never another speaker's provisional crop: its words were heard, and where they
were heard is the evidence. An order corridor for words that were NOT heard is
bounded differently (2026-11-03): by the nearest measured utterance before and
after it in document order, whatever the speaker, because a turn that carries
no overlap marker begins after the turn before it ends and ends before the turn
after it begins. Each edge of the corridor records where it came from
(`CorridorFloor`, `CorridorCeiling` in `chat_ops/fa/utr/search.rs`): a
preceding or following measurement (a retained bullet's inner edge, a proved
provider token's outer edge, or a required word's candidate extremum) with the
utterance that supplied it; the recording's own edge, only when no measured
utterance lies on that side; or an overlap marker that withholds the bound: the
searched utterance's own `+<` withholds its floor (a listened `+<` turn began
before the previous turn's start, so neither of that turn's edges may cut the
search), and a `+<` on the following utterance withholds the ceiling, since
that turn overlaps this one. The same speaker's retained
chain and the joint producer's obligatory words can only narrow it further. A
corridor therefore cannot start at 0 beside a measured neighbour: before this,
an unheard one-word acknowledgement between two heard turns searched from 0,
exceeded the earlier grouping duration cutoff in a long recording, and was refused before any
request, although the word was there, inside the bounded corridor.
Original bullets and output-completion requirements are unchanged. This bounded
model does not cover arbitrary reordering or prove acoustic speaker identity.
See [implementation and limits](../developer/backchannel-aware-alignment.md#bounded-partial-order-correspondence-kernel).

The monotonic bounded proof uses the existing match relation, not a second fuzzy policy.
With substitution costing two gaps, optimal lexical matches are longest monotone
chains. Sparse forward/backward chain ranks identify the edges on optimal chains;
the sole optimal edge at a rank is common to every optimum. This avoids a
quadratic-memory matrix. Exact/case-insensitive modes use word posting lists;
fuzzy words are prepared once before comparison. The proof admits at most
1,048,576 candidate edges and 64,000,000 fuzzy comparisons per region. When raw
literal postings exceed the edge allowance, a bounded packed-score proof may
discard edges proved nonoptimal before admission. It retains every optimal
assignment, certifies only the sole optimal edge at each rank, and uses the same
edge limit. If that optional workspace cannot be admitted, the existing sparse
route and its raw-edge refusal remain. This does not replace joint search with
a monotonic fallback. See
[packed monotonic proof and limits](../developer/backchannel-aware-alignment.md#packed-monotonic-common-proof).
The joint interleaved proof has its own work, score-memory and candidate limits.
Retained joint-search checkpoints use lossless equal-score runs when smaller
than dense rows; working rows remain dense. The same score-memory limit counts
both run indices and scores. This may admit compressible memory-refused cases,
but does not relax work/candidate limits or authorize guessed timing. See
[checkpoint ownership and accounting](../developer/backchannel-aware-alignment.md#lossless-retained-checkpoints).
For exact/ASCII-case-insensitive joint search, words with no possible counterpart
are omitted only from the computational layout. The full original word census,
turn/overlap boundaries and reference indices remain in the returned evidence;
an omitted source word is definitely unmatched, never silently deleted from
CHAT. Fuzzy matching keeps its existing layout. See
[lossless projection and proof lifting](../developer/backchannel-aware-alignment.md#lossless-literal-projection).
Exceeding any limit means `budget_exhausted` for that region, naming the budget
(`candidate_edges`, `fuzzy_comparisons`, `interleaving_work`,
`interleaving_memory` or `interleaving_candidates`) and its limit; it is not a
claim that the words are ambiguous. A region whose packed interleaved search
contradicts its own admission is refused as `inconsistent` instead (never as a
budget), with the review decision `correspondence_search_inconsistent` and the
inconsistency named (`no_complete_composition`, `optimum_below_feasible` or
`reconstruction_mismatch`): the search reached no complete composition, scored
below the feasible witness admission proved, or reconstructed a different
number of matches than its optimum. Each is checked in every build. Timing is
still never refused: a timed utterance in such a region is
`retained_unsearched` with `{"inconsistent": {...}}`.
The existing unique full-subsequence fast path needs no sparse proof work.
Local overlap recovery uses the same common-correspondence admission within
its selected window; repeated words alone cannot authorize a local hint.

`UtrResult` retains this plan even though production projection still changes
bullets only for untimed utterances. This distinction lets experiments inspect
what the same global alignment proposed for already timed neighbors without
claiming that BA3 changed those authoritative bullets.

For an offline replay over retained debug artifacts:

```bash
batchalign3 eval utr-alignment \
  --chat recording_utr_input.cha \
  --source-name recording.cha \
  --tokens recording_utr_tokens.json \
  --fuzzy-threshold 0.85 \
  --output recording_utr_alignment.json
```

The command performs no inference and does not mutate CHAT. It requires
complete named CHAT admission, with no retained-tier regeneration exemption,
before reading tokens. It fingerprints both inputs with BLAKE3, records the executable build
identity, and atomically publishes a complete report without overwriting an
existing output. Omit
`--fuzzy-threshold` for case-insensitive exact matching. Add
`--participation exclude-marked-overlap` to
replay the participation rule used by the first pass of two-pass UTR.

Offline report schema 12 records `lexical_units`, the projection both sides
were matched in, and addresses each payload unit by `unit_index` and the word
it belongs to (`word_index`, `part`, `parts`); schema 13 names an ASR token's
unit `unit_index` too (`UtrAsrUnitOrdinal`; it was `word_index`). The replay
reads the projection from the
transcript's primary `@Languages` code and matches the retained tokens as
they are (they were dumped after script normalization, which is not
idempotent). Schema 11 retains the schema-9 plan's `strategy` as the pass's order
model (`monotonic` or `interleaved`), `regions` (each anchored region's
span and the algorithm it used), named region/budget refusals, and
`retained_unsearched`. Since schema 4 it retains the
within-token word address and checked source-name identity, `admitted_matches`,
and the distinction between `selected_only` and timing-authorized `matched`.
Completed inspection's `matches` describes only the selected path, not timing
authority. When independently bounded inspection is unavailable, schema 11
omits `matches` and records `inspection_refusal`; completed common proof
remains available. For renamed debug snapshots,
`--source-name` declares the original filename; otherwise admission uses the
actual input filename. It neither guesses suffixes nor exempts filename checks.
The declaration is not independently verified historical provenance.
The input token JSON format is unchanged. Older reports
retain their original meaning and should be kept alongside a fresh replay.

The resulting proposal is evidence, not a final main-tier or `%wor` policy.
**Partial-span boundary limitation:** a common interior word does not locate
the utterance's unresolved prefix or suffix. For example, in `hello now`
against `hello hello now`, correspondence can prove only `now`. Its interval
cannot establish where the whole utterance starts, so such an utterance gets
no hint (`interior_only`, review decision `incomplete_boundary`). It is still
not unlocated: in a monotonic region every one of its words lies after every
proved word of the utterances before it and before every proved word of the
utterances after it, and inside any retained non-overlap bullets around it.
When both sides are bounded that way and the bounds contain its own proved
words, the plan gives it an `order_corridor` search envelope between those
neighbouring proved timings (`chat_ops/fa/utr/interior.rs`; the decision
records `bounded_search_window`), each edge naming the utterance it was read
from. Forced alignment may search the utterance's
words inside it; it never becomes a bullet, so it stays distinct from an
endpoint-proved timing. An unbounded side, contradictory bounds or provider
timing out of token order give no corridor, and the utterance keeps the
ordinary unhinted path. Interleaved regions derive their corridors from the
joint producer instead.

At grouping, an admitted single-word anchor for the actual first or last
alignable word bounds that side of the order-corridor search. A missing
endpoint keeps the wider obligation; an interior anchor cannot replace it.
This avoids searching past a known ending merely because the beginning is
unresolved. Ordinary bounded request padding remains separate. The narrower
window is not a final timing and does not certify acoustic correctness.
Grouping records every corridor-localized utterance as a `search_corridor`
decision (not a review item) carrying the admitted window and the provenance
of each edge, so the evidence can say `search window 1600ms-15250ms from the
order corridor; floor: 1600ms from utterance 0's measurement; ceiling: 15250ms
from utterance 2's measurement`, and a refusal that follows it on the same
line is explained by it. In the FA evidence file the decision carries the same
facts as a `search_corridor` field (schema 10).

FA evidence schema 12 also retains each source utterance's window and word
range with the group, before merging, padding and resource partitioning. Its
localization distinguishes an order corridor, a recognizer-candidate hull and
a bullet in the working document. Full and incremental alignment bind that
window to the original input's bullet or its absence before UTR runs. A
working bullet may have come from UTR or another preparation step; its
presence does not imply it was supplied. Older evidence and historical
anchored geometries may omit source windows or original-bullet provenance.

Complete lexical coverage does not by itself establish word-boundary accuracy,
and partial or unmatched states require an explicit abstention or fallback in
downstream research code.

Even common-to-every-optimum lexical correspondence is not acoustic-accuracy proof.
Repeated vocabulary and temporally interleaved overlap can remain ambiguous even
when every proposed interval is positive. Choosing between strategies by timed
utterance or FA group count does not establish which correspondence is correct.

Synthetic drift regressions retain recovery coverage separately from misplaced
intervals. Untimed turns remain visible, distinguished by whether any of their
synthetic ASR words survived recognition loss. An empty violation list means
only that no observed timing violated the checks; it cannot certify complete
recovery. The short control requires a checked complete-observation state.
These tests measure synthetic correspondence, not model or corpus accuracy.

#### Overlap Strategy Selection

Local recovery in the explicit two-pass strategy computes common lexical
correspondence directly, without the unused diagnostic selected-path alignment.
This reduces unnecessary search work; it does not alter its proof budgets,
endpoint admission, ambiguity refusals or timing policy. Global-plan diagnostic
inspection now has independent work and score-storage caps: refusal drops only
the selected path, preserving completed common proof and its admitted timing.
Evidence uses `inspection_refusal` instead of `matches` when inspection could
not finish. `uninspected` means no admitted common match and unavailable
inspection, not absent recognition or an acoustic failure. Existing bullets
remain unchanged; selected-only evidence never authorizes a hint.

Global UTR observes the file's speaker order: monotonic or a bounded joint
adjacent-speaker composition. It is not solely a monotonic matcher. Typed
`+<` and CA overlap markers affect source participation/episode continuity;
their presence does not automatically select the experimental two-pass strategy.

**Current default:** `auto` always uses `GlobalUtr`. The experimental
two-pass strategy is available via `--utr-strategy two-pass` but is not
production-ready, it has not been validated on enough corpora and can
regress alignment on real files.

The two strategies are:

```mermaid
flowchart TD
    start(["UTR alignment requested"])
    scan{"Explicit two-pass opt-in?"}
    start --> scan
    scan -->|No: auto/global| global["GlobalUtr<br/>Joint source-bound lexical proof<br/>monotonic or speaker-episode DAG"]
    scan -->|Yes| twopass["TwoPassOverlapUtr<br/>Configured participation + local recovery"]
    twopass --> density{"Overlap density<br/>> max_exclusion_density?"}
    density -->|"Yes (>30%)"| global_anyway["Include overlap utterances<br/>in joint global proof"]
    density -->|"No (≤30%)"| pass1["Pass 1: Joint global proof<br/>excluding marked overlap utterances"]
    pass1 --> pass2["Pass 2: Per-overlap recovery<br/>narrow ASR window around<br/>previous utterance's bullet"]
    compare["Compare with global candidate<br/>Prefer groups, then timed count"]
    global --> result(["UtrResult"])
    global_anyway --> compare
    pass2 --> compare --> result
```

**Managed strategy selection** (`ResolvedUtrStrategy::from_options` in
`crates/batchalign/src/runner/dispatch/options.rs`):

| Strategy | When selected | Behavior |
|----------|--------------|----------|
| `GlobalUtr` | `auto` or `global`, whether overlap markers exist or not | One source-bound proof per anchored region; monotonic or bounded speaker-episode order |
| `TwoPassOverlapUtr` | Explicit `two-pass` | Configured global participation followed by bounded local overlap recovery; compared with a global candidate using the same configured relation |

The two-pass approach prevents overlap utterances from desynchronizing the
global alignment. Pass 2 uses CA markers (`⌈⌉⌊⌋`) when present to place the
lower edge of the initial search near the estimated overlap onset.
Retries can only enlarge that window. Before proving correspondence again,
BA3 requires at least one additional unclaimed lexical unit. Repeated
occurrences stay in the proof population when the search grows.

When overlap density exceeds `max_exclusion_density` (default 30%), excluding
overlaps would starve the global DP of context, so all utterances are included
in the global participation pass instead. The two-pass implementation also
computes a global candidate. With grouping context it prefers more FA groups,
then timed-utterance count; without that context it uses timed-utterance count.
This comparison is a strategy heuristic, not an acoustic-accuracy certificate.

**CLI flags for overlap control:**

| Flag | Default | Effect |
|------|---------|--------|
| `--utr-strategy auto\|global\|two-pass` | `auto` | `auto` and `global` both use global; `two-pass` is explicit opt-in |
| `--utr-ca-markers enabled\|disabled` | `enabled` | Whether Pass 2 uses CA markers for window narrowing |
| `--utr-density-threshold <0.0-1.0>` | `0.30` | Overlap fraction above which two-pass falls back to global |
| `--utr-tight-buffer <ms>` | `500` | Initial Pass 2 buffer. A retry may increase it when more lexical evidence is available. |
| `--utr-fuzzy <threshold>` | `0.85` | Two-pass only: Jaro-Winkler similarity threshold |

The fuzzy threshold and overlap-density threshold are finite closed-interval
types. CLI and serialized configuration inputs outside `0.0` through `1.0`
are rejected before alignment policy exists.

The two-pass defaults were tuned on SBCSAE, Jefferson NB, TaiwanHakka, and
APROCSA corpora but have not been broadly validated. Use `--utr-strategy
two-pass` to opt in for experimentation.

#### Legacy CA suppression of word-tier output

Current `align` runs on `@Options: CA` files but suppresses `%wor` even when
word-tier output was requested. `NoAlign`, a separate option, is the actual
alignment opt-out. This legacy CA rule is not evidence that CA notation makes
alignment or word-tier output unsuitable; do not add the header merely because
an older edition carried it.

Do not assume generated word intervals survive inline when `%wor` is absent.
Injection into an in-memory `Word.inline_bullet` field and a serialized main-tier
`InternalBullet` are different representations. Completion counts assessed in
memory do not establish coverage in the written CHAT file. See
[`@Options`: format exceptions and legacy processing policy](chat-options.md)
for the effective-policy table, serialization boundary and reassessment.

#### End-Time Overlap Clamping

After alignment, `enforce_monotonicity()`'s Pass 2 resolves end overlap in
TWO sweeps, in this order (2026-09-01 review, item 15):

1. **Same-speaker, by SPEAKER STREAM, unconditionally.** Each speaker's own
   bulleted utterances, in file order, are paired and resolved
   CONSECUTIVELY WITHIN THAT SPEAKER'S OWN STREAM -- an intervening
   other-speaker utterance is skipped, never breaks the pairing. This runs
   regardless of `--end-overlap-policy`: E704 (CLAN 133, a speaker may not
   overlap themself) is defined on the speaker's own sequence, not on
   physical line adjacency, and an intervening line (ordinary A-B-A
   dialogue) must not hide a same-speaker overlap from resolution. The word
   "adjacent" does NOT describe this sweep's pairing; only file position
   within one speaker's own stream does.
2. **Then, additionally under `--end-overlap-policy clamp-all-adjacent`
   only** (the default is `preserve-cross-speaker`), every PHYSICALLY
   adjacent pair regardless of speaker. This sweep cannot undo sweep 1: every
   resolution below only SHRINKS the pair it touches, so a pair sweep 1
   already resolved satisfies sweep 2's own entry guard (no overlap left) and
   is silently skipped, not re-clamped.

Either sweep classifies from MEASURED word timings, never guessed, into one
of three cases (`coverage_only`, `boundary_from_words`, `interleaved_words`;
see [Monotonicity warnings](#monotonicity-warnings) below for the full
breakdown), and either sweep's `BoundaryFromWords` guards against creating a
fresh FILE-ORDER start violation the SAME way, regardless of which sweep
formed the pair (2026-09-01 review, item 16; see below): the next BULLETED
utterance in file order, any speaker, not "whatever this sweep would pair
`next` with" -- that narrower reading was itself the item-16 regression,
since sweep 1's own next same-speaker utterance can sit well past an
intervening different-speaker line the move would actually violate. UTR
token-range assignment is one source of overlap, but a rerun
can also expose stale prior bullets, segmentation conflict, conversational
overlap, or fresh FA evidence that crosses the next main-tier boundary. The
decision records the neutral cause `adjacent_utterance_overlap` (a legacy
name predating sweep 1; it names the CAUSE category, not the pairing rule)
plus which of the three resolutions applied. Only `interleaved_words` (a
genuine word conflict) requests review; the other two never touch a measured
word and never need one. This is current behavior, not evidence that a
clamped boundary is acoustically correct.

A `BoundaryFromWords` resolution can also move the FOLLOWING utterance's
start forward, to its own measured word hull. When doing so would push it
to or past the start of the next BULLETED utterance IN FILE ORDER, ANY
SPEAKER (2026-09-01 review, item 16 -- not that speaker's own next
utterance, corrected from an earlier, narrower guard), the resolution falls
back to `interleaved_words` for that pair instead, so the move never
happens and nothing is stripped. This is Pass 1's own rule (file-order
start monotonicity across every speaker) applied to Pass 2's own output:
Pass 1 already ran and cannot see a start Pass 2 is about to create, so
Pass 2 must not undo what Pass 1 established. `orchestrate::file_order_successor_start_ms`
is the ONE function both Pass 2 sweeps and repair's own boundary-averaging
call for this (2026-09-01 review, item 16): it walks forward from the pair's
`next` utterance, live, to the first utterance that CURRENTLY has a bullet,
regardless of speaker, so an earlier pair's strip in the SAME sweep is
already reflected. Real-data regression this closed: chatter's E362 fired
1,353 times across 178 files when a same-speaker `BoundaryFromWords` moved
a start past an intervening different-speaker line's start, because the
per-speaker-stream sweep's guard (item 15) checked only that speaker's OWN
next utterance, missing the intervening line entirely.

Source: strategy selection in `crates/batchalign/src/chat_ops/fa/utr.rs`,
two-pass config and algorithm in `crates/batchalign/src/chat_ops/fa/utr/two_pass.rs`.

**Recovery evidence:** With a debug directory configured, alignment writes
`<stem>_utr_evidence.json` alongside its other debug artifacts. Schema 3
records each completed recognizer pass, its engine and reported model status,
the per-window recognizer responses and token-conversion refusals, prepared
tokens and lexical units, and the correspondence result. Each refusal names
its token in the response from the same bounded window. Initial and fallback
passes remain separate. Failure to write the requested artifact fails the file
rather than silently discarding it.

In new schema-3 artifacts, the optional `inputs.token_sources` array is in
the same order as `tokens`. Use a match's `token.token_index` to look up that
entry in the **same pass**. `response_index` is zero-based over `inputs.first`
followed by `inputs.remaining`. `response_token_index` is the zero-based
position in the retained `AsrResponse.tokens` before UTR rejection, timing sort
or script normalization. An absent field in earlier artifacts means lineage is
unrecorded. An empty array means no timing token was admitted in this pass.
The address identifies one response token, which can supply several lexical
units. It does not provide an acoustic boundary inside that token.

```mermaid
flowchart LR
    raw[Raw response and recorded window] --> project[Project timing with raw token ordinal]
    project --> rejected[Rejected span with raw ordinal]
    project --> accepted[Admitted timing with raw ordinal]
    accepted --> bind[Bind response ordinal before sorting]
    bind --> normalize[Prepare script and retain source addresses]
    normalize --> tokens[Prepared timing tokens]
    normalize --> sources[Token source addresses]
    tokens --> match[Correspondence with prepared token index]
    match --> resolve[Resolve in the same pass]
    sources --> resolve
    resolve --> raw
```

The completed-pass artifact covers completed passes only: an empty list does
not distinguish no recognition from a failed pass. When an abandoned partial attempt is followed
by successful full-file recovery, the completed pass retains its window plan,
completed window responses, admitted tokens, refusals, and the reason and
location of abandonment. An abandoned window's `accepted_tokens` carry
`response_token_index` within that window's own response. Those tokens do not
enter the full-file correspondence or its token-source array. If full-file
recovery also fails, a requested debug directory
receives a separate schema-1 `<stem>_utr_<pass>_failed_evidence.json` with the
abandoned partial attempt and the full-file failure and category. If this
artifact cannot be written, recovery stops with a system file failure carrying
both the recovery and write errors. Without a debug directory this artifact is
disabled. The artifact does not retain a full-file response consumed before
a later normalization or search failure. Recording-bound admission happens
before recognition, so that failure cannot consume a response. Other partial-path errors and
dropped-future cancellation are not covered. The pass-level
model status is an aggregate; individual window responses retain their own
reported identities. Without a debug directory this evidence is not durably
recorded; dashboard timeline capture alone does not include it. These
observations and correspondences do not establish acoustic accuracy.

**Fallback UTR:** A retryable FA failure can spend one fallback permit when
the initial recovery had unmatched utterances or an eligible failure. This
opens a fresh recognition pass against the same source and retains its own
observations. The permit is consumed when the fallback starts. A run with
`--no-utr` uses the no-engine route below.

Local Whisper can use a wider **cached** request on this fallback. The
initial pass must have completed a partial schedule with monotonic global
correspondence. The planner requires exactly one eligible unresolved region
bounded by submitted bullets, with one original recognition window inside
it. The wider request stays inside the region and stops at neighbouring
request edges. The fallback independently reads the wider row and every
unchanged row. A missing row or a wider response that fails cache admission
leaves the original fallback schedule available. Forced refresh follows its
ordinary inference policy.

The retry plan carries the exact response slot and the scheduled requests
before and after it. The wider response takes that slot, preserving the
response order even though its audio extent changed. The complete
correspondence proof runs again, so a neighbouring region can
withdraw a claim if both regions now see a competing observation. The
optional `inputs.region_retry` field names the region, original and retry
windows, and the replaced response index in the pass. The original pass stays
in the same artifact for comparison.

```mermaid
flowchart TD
    permit[Spend the FA fallback permit] --> prior{Admitted initial partial Whisper evidence?}
    prior -->|Yes| scope{One eligible anchored region can grow?}
    prior -->|No| ordinary[Ordinary fallback schedule]
    scope -->|Yes| schedule[Carry exact replacement slot and neighbouring requests]
    schedule --> lookup{Wider and unchanged cache rows available?}
    scope -->|No| ordinary
    lookup -->|Yes| replace[Replace one response and retain both passes]
    lookup -->|No| ordinary
    replace --> prove[Run correspondence and reconcile shared claims]
    ordinary --> prove
```

**No engine fallback:** When no UTR engine is configured (`--no-utr`), untimed
utterances without source-bound search evidence receive no FA request and are
reported as `localization_unavailable` (see
[Proportional FA Estimation](../../architecture/alignment/proportional-fa-estimation.md)).

UTR injects **utterance-level bullets only**: it does not set word-level
timing. FA handles word-level alignment after UTR provides the boundaries.

### Step 2: FA

FA takes the utterance boundaries (from UTR or from the original CHAT) and
groups them into segments. For each segment, it extracts the corresponding audio
chunk and runs the FA model (Whisper cross-attention DTW or Wave2Vec CTC
alignment) to get precise word-level timestamps.

The FA model returns timestamps **relative to the chunk start** (0-based). These
must be converted to absolute timestamps through the request's own window
(`FaWindow::to_file`: the group's window, or one piece's window for an anchored
group) before injection into the AST.

#### FA grouping strategy

Groups are formed by `group_utterances()` in
`crates/batchalign/src/chat_ops/fa/grouping.rs`. Each group maps
to one FA worker call, except an anchored group (below), which is one call per
piece.
Grouping uses two preferences when joining neighbours. Neither is permission
to refuse an individual utterance:

| Preference | Source | Effect |
| --- | --- | --- |
| Time target | `FaAggregationTarget`, from the selected engine's row | Start a new group when a join exceeds the target. Keep one longer supplied utterance intact, without padding or merging it. |
| Label bytes | `MAX_GROUP_LABEL_BYTES`, counted by `LabelBytes` | Avoid large joins. A single utterance may exceed this preference; actual tokenizer labels are checked during loaded-model preparation. |

The old engine duration constants did not establish intrinsic model capacity.
The new request path separates aggregation, actual model constraints, projected
workspace and the execution lease. See
[FA preparation and adaptive admission](../developer/adaptive-fa-admission.md)
for the implemented states and the remaining resource-driven partition work.

```mermaid
flowchart TD
    utt(["Next utterance<br/>(requires timing bullet or UTR search evidence)"])
    extract["collect_fa_words()<br/>Extract words → count UTF-8 bytes<br/>(utt_bytes)"]
    over_time{"(current duration +<br/>new duration) > aggregation target<br/>or time went backwards?"}
    over_chars{"current_bytes +<br/>utt_bytes > 448?"}
    flush["Flush current group<br/>Reset: current_bytes = 0<br/>Extend audio window into gap"]
    add["Add utterance words to group<br/>current_bytes += utt_bytes"]
    more{"More<br/>utterances?"}
    final["Flush final group<br/>(extend into trailing audio)"]

    utt --> extract --> over_time
    over_time -->|"yes"| flush
    over_time -->|"no"| over_chars
    over_chars -->|"yes and group non-empty"| flush
    over_chars -->|"no"| add
    flush --> add
    add --> more
    more -->|"yes"| utt
    more -->|"no"| final
```

The merge guard cannot arbitrarily cut one utterance's words or audio. The
backend's tokenizer/configuration and projected workspace must decide whether
that complete request is feasible. Additional groups or timestamps alone do not
establish acoustic accuracy.

#### Over-budget utterances: anchored splitting

**Historical declared-capacity partition algorithm.** The current production
paths use [adaptive model admission](../developer/adaptive-fa-admission.md#integrated-source-bound-adaptive-partitioning).
The details below explain retained fixtures and older sidecars.
The following describes splitting under an explicitly declared capacity, as
exercised by the anchor/context regression fixtures and represented in earlier
debug sidecars. It must not be read as a proof that the legacy 15/20-second
aggregation preferences are model limits. The production grouping path no
longer refuses or partitions a complete utterance merely for crossing that
preference. Resource-driven partitioning must use loaded-model evidence, retain
source-bound cuts, and prepare every resulting request before execution. A long
anchor gap alone is not proof of acoustic misplacement.

- **Anchors** (`chat_ops/fa/utr/anchors.rs`). A `WordAnchor` is a transcript
  word every one of whose lexical units has a correspondence in every optimal
  alignment, matched EXACTLY or CASE-INSENSITIVELY, unit for unit, to ONE ASR
  token that holds exactly those units: the token is exactly the word. Its
  interval is that token's observation, bound into the proof. Ambiguous
  matches, fuzzy matches, multi-word tokens (provider segments), and a
  Cantonese word matched only in part, across tokens, or inside a token
  holding other characters are not anchors: none says when this word ended. Anchors come from the global pass only. `AnchorIndex::from_plan`
  is the only production constructor of an observed index, called in
  the prepared global pass; it consumes the source-bound plan without an
  independently supplied token stream. Each selected utterance is recorded as anchored, as having no
  reliable match, or as refused with an `AnchorDisorder` (out of word order,
  overlapping in time, or inverted);
  a disordered set is refused, never re-sorted. UTR's word ordinal converts to
  FA's `WordIdx` in one function (`UtrWordOrdinal::fa_word`), which is sound
  because both extract words with `collect_fa_words`. When no UTR pass with
  tokens ran, the index is `not_observed`; a later pass without tokens (the
  fallback UTR retry, say) never replaces an earlier pass's anchors.
- **The split** (`chat_ops/fa/split.rs`, `AnchoredSplit::plan`). It accepts
  only an `OverBudgetWindow`, which `GroupWindow::admit` mints exactly when the
  window exceeds the budget, so every split has at least two pieces.
  Candidate cuts are the END times of anchored words strictly inside the
  utterance window, excluding the last word. If any stretch between
  neighbouring cut points (or a window edge) is longer than the budget, only
  that part is unavailable (`anchor_gap`). Bounded parts before and after it
  remain requestable; no guessed cut or wider request is introduced. A greedy
  walk extends each request to the furthest cut that keeps it within budget.
  `AnchoredPart::Request` owns the within-budget capability, while
  `AnchoredPart::Unavailable` owns the unrequested range and its cause.
  Each part OWNS its words (`NonEmptyWords`,
  split off the utterance's list) and its window (`FaWindow::split_at`), and
  neither split can leave an empty side, so the pieces partition both by
  construction.
  A narrow refinement can rescue the final word of an unavailable part: its
  admitted positive anchor must end exactly at the part's end, its complete
  interval must fit the budget, and a nonempty preceding word range must
  remain over budget. Only this anchored word gains a request, starting at
  its observed start; the prefix remains explicitly unavailable. Existing
  requests are unchanged. This is not a general start-cut policy, a crop for
  unknown words, or permission to use ASR timing as the final FA result.
- **Execution** (`fa/units.rs`). The utterance stays ONE group, because
  injection walks a group's words with one cursor and a group holding part of
  an utterance would desynchronize it. The pieces are how the group is
  EXECUTED: `DispatchPlan::build` lays out each group's requests in the
  group's own shape (one `DispatchUnit`, or one per admitted piece), each with its own
  words, window and cache key. Cache lookup, worker dispatch, raw evidence and
  engine fallback are per unit; the authorization to infer holds the missed
  units themselves. `UnitLedger` holds each group's resolution in the same
  shape (a `%wor`-reused group has no request slots at all), and
  `UnitLedger::assemble` is the one place unit timings become group timings,
  concatenated in word order. An unavailable part has no reply slot or cache
  key; assembly contributes exactly its original number of untimed slots.
  `%wor` reuse, injection and post-processing stay
  per group and are unchanged. A single group is keyed by its own words and
  window, so its cache entries stay reachable.
- **Evidence.** The split is a `window_split_at_anchors` decision
  (`needs_review: false`, with `split_window` carrying the piece count), and
  the group's evidence `span` is `anchored`, listing each requested piece's
  window, first/last word, evidence source and cache key. Partial partitions
  instead record their `anchor_gap` review decisions and list exact
  `unrequested` word ranges and causes beside the requested pieces (evidence
  schema 7; older spans deserialize with no unrequested ranges). Both lists
  together cover the original population; neither partial coverage nor a valid
  CHAT file is reported as complete alignment. Prior `%wor` reuse remains
  distinguishable from newly missing timing on an unrequested range.
  Refusals are durable data: `over_budget` when recovery has nothing to say
  about the utterance, `anchors_unusable` with a closed cause
  (`no_reliable_anchors`, `anchors_refused`, `anchors_describe_other_words`,
  `no_interior_cut`) when it matched the utterance but gave no usable cut, and
  `anchor_gap` for the A4 signal.

```mermaid
flowchart TD
    long["window exceeds declared capacity<br/>(partition fixture)"]
    lookup{"what did UTR<br/>observe here?"}
    cuts{"any interior cut?<br/>(anchored word end,<br/>not the last word)"}
    split["AnchoredSplit: source-owned partition<br/>(all original words)"]
    gap{"this piece fits budget?"}
    request["request this piece"]
    refuse_gap["keep this piece untimed<br/>anchor_gap (needs review)"]
    refuse_unusable["refuse: anchors_unusable<br/>(cause)"]
    refuse_over["refuse: over_budget"]
    long --> lookup
    lookup -->|"nothing (not run, no tokens,<br/>utterance unmatched)"| refuse_over
    lookup -->|"only fuzzy / multi-word,<br/>refused set, other words"| refuse_unusable
    lookup -->|"admitted anchors"| cuts
    cuts -->|"no"| refuse_unusable
    cuts -->|"yes"| split
    split --> gap
    gap -->|"yes"| request
    gap -->|"no"| refuse_gap
```

An anchored group is never merged with a neighbour: grouping closes the
pending group before it and holds the anchored group until the next
utterance's start is known. Its last piece is then padded into the following
silence as a single group's window is (half the gap, at most 1.5 s), but only
as far as keeps that piece within the budget. An unavailable last piece is not padded.

### Failure points, recovery, and what the user sees

`align` has two distinct error scopes: **request-level** failures (affect one
audio window, a group's or one piece of an anchored group's; other requests
continue) and **file-level** failures (abort the whole file).  The diagrams
below show every fallback path.

#### Full fallback map

The outermost loop is the file-level retry loop in
`fa_pipeline.rs:process_one_fa_file()`.  The inner loop is the per-request
dispatch in `fa/transport.rs:infer_units_v2()`, reached through
`fa/units.rs:resolve_group_timings()`.  These two loops share one
entry arrow in the diagram: `run_fa_from_ast()` / `process_fa_incremental()`.

```mermaid
flowchart TD
    start(["process_one_fa_file()<br/>fa_pipeline.rs"])
    media["Resolve audio<br/>(5-tier search)"]
    parse["Parse CHAT → ChatFile AST<br/>(single parse, fa/mod.rs)"]
    utr_check{"Untimed<br/>utterances?"}
    utr_run["UTR pre-pass<br/>run_utr_pass()<br/>(crates/batchalign/src/chat_ops/fa/utr.rs)"]
    utr_warn["No UTR engine:<br/>unsupported utterances receive<br/>no alignment request"]
    incremental{"--before PATH<br/>provided?"}
    fa_full["run_fa_from_ast()<br/>(fa/mod.rs)"]
    fa_inc["process_fa_incremental()<br/>(fa/incremental.rs)"]
    fa_groups["Group utterances<br/>+ per-request dispatch<br/>(fa/units.rs, fa/transport.rs)"]
    fa_ok{"All groups<br/>resolved?"}
    finalize["FaFinalized<br/>optional bullet repair first"]
    mono["enforce_monotonicity_with_policy()<br/>strip non-monotonic starts<br/>clamp ends per typed policy<br/>(chat_ops/fa/orchestrate.rs)"]
    mono_warn["WARN monotonicity:<br/>end_clamped_* / timing_stripped /<br/>start_raised_to_preceding_start<br/>for affected utterances"]
    post_val["Post-validation<br/>(warn-only, never fatal)"]
    out["Serialize → CHAT<br/>write output"]
    fa_err{"Error type?"}
    utr_fallback{"Retryable +<br/>untimed +<br/>fallback UTR<br/>not yet tried?"}
    utr_fb["Fallback UTR:<br/>run_utr_pass() once<br/>then retry FA"]
    backoff["Retry with<br/>exponential backoff"]
    terminal["Terminal file error<br/>with real message"]

    start --> media --> parse --> utr_check
    utr_check -->|"all timed"| incremental
    utr_check -->|"untimed + engine"| utr_run --> incremental
    utr_check -->|"untimed + no engine"| utr_warn --> incremental
    incremental -->|"yes"| fa_inc --> fa_groups
    incremental -->|"no"| fa_full --> fa_groups
    fa_groups --> fa_ok
    fa_ok -->|"yes"| finalize --> mono
    mono --> mono_warn -.->|"(warn only)"| post_val --> out
    fa_ok -->|"no"| fa_err
    fa_err -->|"retryable worker error"| utr_fallback
    utr_fallback -->|"yes"| utr_fb --> fa_groups
    utr_fallback -->|"no"| backoff --> fa_groups
    fa_err -->|"non-retryable<br/>or retry budget exhausted"| terminal
```

> Source files: `crates/batchalign/src/runner/dispatch/fa_pipeline.rs`,
> `crates/batchalign/src/fa/mod.rs`, `crates/batchalign/src/fa/transport.rs`,
> `crates/batchalign/src/chat_ops/fa/orchestrate.rs` (enforce_monotonicity, strip_e704_same_speaker_overlaps)

#### Per-request fallback detail

Each FA request (dispatch unit) goes through its own dispatch in
`infer_units_v2()`. `%wor` reuse is decided first, for whole groups;
everything after it is per request. Request-level failures either resolve
silently (leaving that request's words unaligned) or propagate upward as a
file-level failure.

```mermaid
flowchart TD
    group(["FA request<br/>(audio window + words)"])
    wor{"Reusable corroborated<br/>%wor timing?"}
    raw{"Raw FA evidence<br/>admitted?"}
    replay["Replay raw response through<br/>current Rust projection"]
    derived{"Derived timing vector<br/>admitted?"}
    cached_timings["Reuse derived timings<br/>(compatibility fallback)"]
    policy{"Cache policy permits<br/>inference?"}
    required_fail["RequireCache failure<br/>(no dispatch authority)"]
    build["build_forced_alignment_request_v2()<br/>(worker/request_builder_v2.rs)"]
    empty{"EmptyAudioSegment?<br/>(0 PCM frames after ffmpeg)"}
    skip_empty["WARN: request decoded no audio samples<br/>Leave words unaligned<br/>→ continue to next request"]
    dispatch["dispatch_execute_v2()<br/>→ Python worker"]
    parse{"FaUnitEvidenceAdmission::admit()<br/>(admit, then parse)"}
    ok["Request timings resolved"]
    err_kind{"PrimaryStep::after()<br/>(typed FaUnitFailure)"}
    ctc["Wave2Vec CTC fallback<br/>(see diagram below)"]
    runtime_fail["Recognized engine constraint<br/>without a fallback<br/>Leave words unaligned<br/>+ WARN in server log"]
    other["FailFile: unclassified runtime failure,<br/>ModelUnavailable on the primary,<br/>a refusal or protocol fault<br/>→ file fails with the worker's category"]

    group --> wor
    wor -->|"yes"| ok
    wor -->|"no"| raw
    raw -->|"yes"| replay --> ok
    raw -->|"absent/refused"| derived
    derived -->|"yes"| cached_timings --> ok
    derived -->|"no"| policy
    policy -->|"UseCache/SkipCache"| build --> empty
    policy -->|"RequireCache"| required_fail
    empty -->|"yes"| skip_empty
    empty -->|"no"| dispatch --> parse
    parse -->|"OK"| ok
    parse -->|"error"| err_kind
    err_kind -->|"Retry: engine constraint<br/>+ row has a fallback"| ctc
    err_kind -->|"LeaveUnaligned: constraint with no fallback"| runtime_fail
    err_kind -->|"FailFile"| other
```

#### Wave2Vec → Whisper CTC fallback

When the worker's `RuntimeFailure` names one of three PyTorch engine
constraints and the engine's row has a fallback target (Wave2Vec and the
Cantonese wav2vec retry on Whisper), `infer_units_v2` retries **that single
request** on the target. No other failure triggers this retry.

```mermaid
flowchart TD
    w2v["Wave2Vec worker failure<br/>(FaWorkerFailure::classify)"]
    reason{"FaEngineConstraint<br/>(worker/fa_result_v2.rs)"}

    w2v --> reason

    r1["Reason: targets length<br/>is too long for CTC<br/>, group has too many words<br/>for CTC context window"]
    r2["Reason: targets Tensor<br/>shouldn't contain blank index<br/>, word contains char that<br/>maps to CTC blank token"]
    r3["Reason: Kernel size<br/>can't be greater than<br/>actual input size<br/>, audio segment &lt; ~25ms<br/>(Wave2Vec conv layer 7<br/>needs ≥ 2 samples after<br/>6 conv layers at 16 kHz)"]
    none["Not a constraint:<br/>PrimaryStep decides<br/>(unaligned or file failure)"]

    reason -->|"'targets length is too long<br/>for CTC'"| r1
    reason -->|"'targets Tensor shouldn't<br/>contain blank index'"| r2
    reason -->|"'Kernel size can't be greater<br/>than actual input size'"| r3
    reason -->|"any other error"| none

    whisper["Retry group with<br/>FaEngineName::Whisper<br/>(new request namespace<br/>to avoid artifact collision)"]
    fallback_ok["Group timings resolved<br/>+ FaFallbackEventTrace<br/>recorded in job traces"]
    fallback_err{"Whisper response OK?"}
    model_unavail_err["ModelUnavailable:<br/>no fallback model loaded: <br/>leave words unaligned<br/>+ WARN in server log<br/>(FallbackStep::after)"]
    runtime_fail_err["Recognized engine constraint:<br/>leave words unaligned<br/>+ WARN in server log<br/>(FallbackStep::after)"]
    other_whisper_err["Other failure<br/>(refused request, protocol fault)<br/>→ file-level failure"]

    r1 --> whisper
    r2 --> whisper
    r3 --> whisper
    whisper --> fallback_err
    fallback_err -->|"yes"| fallback_ok
    fallback_err -->|"ModelUnavailable"| model_unavail_err
    fallback_err -->|"Recognized engine constraint"| runtime_fail_err
    fallback_err -->|"other error"| other_whisper_err
```

The `WARN` log line for a successful fallback:

```text
WARN fa_transport: FA engine hit a recoverable target constraint; retrying group on its fallback engine
     group=24 start_ms=379515 end_ms=381395 reason="targets length is too long for CTC"
     failed_engine="wav2vec" retry_engine="whisper"
```

A successful fallback appends a `FaFallbackEventTrace` to the job's trace
payload.  Inspect it with:

```bash
curl http://127.0.0.1:8001/jobs/JOB_ID/traces | python3 -m json.tool
```

#### Whisper fallback when worker has no Whisper model

The Python worker loads **exactly one** FA model, in its FA `ensure_task`,
named by `engine_overrides["fa"]`; its load registry holds that one FA host
(`LoadedWordFa` for Wave2Vec). If Wave2Vec hits a CTC overflow and the
Whisper fallback reaches a worker whose FA host is Wave2Vec, the PyO3
executor finds a Wave2Vec host for a Whisper request and returns
`ExecuteOutcomeV2::Error { code: ModelUnavailable }` ("this worker loaded the
wave2vec forced-alignment backend, and the request asks for whisper").

`FallbackStep::after()` in `crates/batchalign/src/fa/transport.rs` reads the
failure's protocol code (`FaWorkerFailure::ModelUnavailable`) and treats a
fallback that lands on a worker without the fallback model as a **worker
capability gap**, not a data error. The request's words are left unaligned
(same treatment as an empty audio segment) and the server logs:

```text
WARN fa_transport: fallback FA engine could not align the request either;
     leaving request words unaligned
     request=24 group=24 start_ms=379515 end_ms=381395 retry_engine="whisper"
```

On the PRIMARY engine the same code fails the file (`PrimaryStep::FailFile`):
every later request would meet the same missing model.

The file is written with all other groups aligned normally.

To diagnose whether a worker has Whisper loaded, check the `health` endpoint:
if `loaded_pipelines` contains only `profile:gpu:eng`, Whisper FA is not
available and CTC-overflow groups will be left unaligned.

When Wave2Vec is the primary engine and CTC overflow occurs, the affected
utterances lose word-level timing.  Use the default Wave2Vec FA engine
(`--fa-engine whisper` or omit `--fa-engine`) to avoid this entirely.

#### Unclassified runtime failures reach bounded file retries

A generic `RuntimeFailure` without a recognized engine constraint reaches the
file retry policy as `LocalRuntime`, on either the primary or fallback engine.
The existing default budget is three total attempts, with backoff. The code
alone does not establish OOM, a permanent input defect or that other groups
will succeed. Exhausting the budget fails the file; it does not publish a
successful partial alignment.

Typed download failures, device OOM, access refusals and quota failures keep
their own categories. `torch.OutOfMemoryError` becomes `DeviceOutOfMemory`
and retries as memory pressure. An MPS failure raised only as generic
`RuntimeError` retries as `LocalRuntime`, without inventing an OOM diagnosis.

`FaWorkerFailure::classify` is the sole admission boundary. Its exhaustive
match over `ProtocolErrorCodeV2` recognizes the three established engine
constraint phrases through `FaEngineConstraint`. Everything else is either
`ModelUnavailable` or `FileFailure`; there is no generic group-local runtime
variant for transport to skip.

1. `PrimaryStep::after()` retries a recognized constraint on the engine row's
   fallback target, or leaves it unaligned if there is no fallback. Other
   failures reach the file policy.
2. `FallbackStep::after()` leaves a recognized constraint or a missing fallback
   model unaligned. Other failures reach the file policy. It has no group-retry
   variant, so fallback engines cannot chain.

The failure retains its producing category through
`From<FaUnitFailure> for ServerError` and
`ExecuteFailureRead::into_server_error`. A response that does not fit its
request remains a terminal `WorkerProtocol` fault, not invalid input.

**Log lines:**
```text
WARN fa_transport: FA engine constraint has no fallback;
     leaving words unaligned
     request=0 group=0 start_ms=0 end_ms=10970 error="..."

WARN fa_transport: fallback FA engine could not align the request either;
     leaving request words unaligned
     request=7 group=7 start_ms=100000 end_ms=111000 error="..."
```

#### Summary: all recovery behaviors for a single group

| Condition | Scope | Outcome | Log |
|-----------|-------|---------|-----|
| FA cache hit | Group | Reuse cached timings silently |, |
| Audio extraction produces no frames | Group | Leave words unaligned; continue | `WARN: group decoded no audio samples` |
| Wave2Vec CTC target overflow (3 patterns) | Group | Retry on the row's fallback engine; record fallback trace | `WARN: retrying group on its fallback engine` |
| Whisper retry succeeds | Group | Group timings resolved |, |
| Fallback retry: `ModelUnavailable` (worker has no such model) | Group | Leave words unaligned; continue | `WARN: fallback FA engine could not align the request either` |
| Worker generic `RuntimeFailure` without a recognized constraint | File | Bounded retry as `LocalRuntime` | Original worker details |
| Typed `DeviceOutOfMemory` or `ModelDownloadFailed` | File | Retry under the memory-pressure or transient-provider policy | Worker failure details |
| Fallback hits an unclassified `RuntimeFailure` | File | Bounded retry as `LocalRuntime` | Original worker details |
| Primary `ModelUnavailable`, refused request, protocol fault | File | Fail with the worker's category (never `validation`) |, |
| Other worker error (retryable) | File | Retry with backoff; fallback UTR if untimed | `WARN: FA error (raw)` |
| Retry budget exhausted | File | Terminal failure with real error message |, |

#### Monotonicity warnings

After all groups are resolved, monotonicity enforcement makes Pass 1
(strip backward starts) then Pass 2, itself two sweeps (2026-09-01 review,
item 15): sweep 2a resolves same-speaker end overlap by SPEAKER STREAM
(unconditionally, any `--end-overlap-policy`, skipping intervening
other-speaker lines rather than requiring physical adjacency); sweep 2b
additionally resolves every physically adjacent pair, regardless of speaker,
under `--end-overlap-policy clamp-all-adjacent` only (the default,
`preserve-cross-speaker`, runs sweep 2b too, but it then skips every
cross-speaker pair and finds every same-speaker pair already resolved by
sweep 2a). See [End-Time Overlap Clamping](#end-time-overlap-clamping) above
for the full account and the proof sweep 2b cannot undo sweep 2a. Each
stripping or resolving decision is recorded in structured evidence and emits
a `WARN` log line. BA3 does not project these records into `%xalign` or
`%xrev` (see [Decision evidence](../user-guide/review-tiers-guide.md)). The
decision strategies have different severity and review priority:

| Decision | Cause | Needs review? | Action needed? |
|----------|-------|:---:|---|
| `end_clamped_coverage_only` | Only the bullet's inherited coverage overshot the next utterance's start; no measured word conflicted | **No** | Informational; automatic |
| `end_clamped_boundary_from_words` | Both bullets' inherited boundary replaced by their measured word hulls; the words never conflicted | **No** | Informational; automatic |
| `end_clamped_interleaved_words` | The words themselves interleave, or the next utterance has none: a genuine conflict | **Yes** | Adjudicate; the bullet and every affected word were clamped together |
| `timing_stripped` (start ahead, `reason="ahead_of_following_start ..."`) | Utterance start comes after the next start of the chosen chain of in-order starts, which left it out (a mistyped start, or a `+<` start above such a chain start); full timing removed, every later utterance keeps its timing | **Yes** | Check the utterance's original start |
| `timing_stripped` (start regression) | Utterance start precedes the previous accepted start and the utterance carries no `+<` overlap marker (or carries one but has no timed extent after that start); full timing removed | **Yes** | Review utterance; may indicate transcript/audio reordering |
| `start_raised_to_preceding_start` | Utterance start precedes the previous accepted start and the transcriber marked the utterance `+<` (it overlaps the previous one); the start is raised to the previous start, words wholly before it lose their timing, the word straddling it is cut to it, the rest keep their measured times | **Yes** | Review the dropped and trimmed words; the raise itself is what CHAT's start-order rule allows of a transcribed overlap |
| `kept_bullet_left_unresolved` | Under `--main-bullets keep`, two kept bullets overlap, or one starts before an earlier one; neither changed | **Yes** for a same-speaker overlap or a backward start; **No** for a cross-speaker overlap | Review the input's own bullets; the run did not touch them |
| `yielded_to_kept_bullet` | Under `--main-bullets keep`, a derived bullet overlapping a kept one moved its start to the kept end | **Yes** only if a word was cut | Informational unless words were cut |
| `words_untimed_for_kept_absence` | Under `--main-bullets exact`, an utterance the input left without a bullet had words the aligner timed; their timings were removed so it stays without one | No | Informational: the reason lists where each word had been placed |

The three `end_clamped_*` strategies are classified from what is MEASURED
(word timings), never from the bullet's own extent, since the bullet at this
point may already be wider than its words (`update_utterance_bullet`'s
`Preserve` policy unions a bullet with prior coverage and never shrinks it).
Each strategy corresponds one-for-one to a `MonotonicityEffect::EndClamped*`
variant in structured evidence (`fa/orchestrate.rs`), and each variant embeds
one `OverlapEdge` (the two utterances involved: line index, ordinal, speaker,
on both sides) rather than repeating those seven fields per variant:

- **`end_clamped_coverage_only`**: the previous utterance's last measured
  word already ends at or before the next utterance's start (or the
  utterance has no measured words at all). Only the bullet's inherited
  coverage overshot; the bullet end moves to the word hull (or, with no
  words, to the next start directly). Words are untouched.
- **`end_clamped_boundary_from_words`**: the previous utterance's last
  measured word ends after the next start, but the two utterances' words do
  not interleave (the next utterance's first measured word starts at or
  after that end). The boundary is itself measurable, so BOTH bullets take
  their word-hull edges instead of the arbitrary next-start clamp; the far
  side of each bullet is untouched. Words are untouched. This resolution is
  refused, falling back to `end_clamped_interleaved_words` instead, when
  moving the next utterance's start to its measured hull would reach or
  pass the start of the next BULLETED utterance in FILE ORDER, ANY SPEAKER
  (2026-09-01 review, item 16): that would undo Pass 1's own file-order
  start-monotonicity guarantee, which already ran and cannot see a start
  Pass 2 is about to create, so the move never happens and nothing is
  stripped.
- **`end_clamped_interleaved_words`**: the two utterances' measured words
  genuinely overlap in time, or the next utterance has no measured word to
  fix a boundary against (or the boundary-from-words move above was
  refused). A real conflict between segmentation and FA: the bullet is
  clamped to the next start AND every previous-utterance word past that
  bound is clamped with it (through the same `clamped_to_bullet` route
  postprocessing uses, so the clamp is a real, invariant-checked cut rather
  than a second hand-rolled `.min()`), flagged for review.

```text
WARN monotonicity: strategy="end_clamped_interleaved_words" speaker=PAR line_idx=59
     reason="end_truncated_by=2160ms clamped_to=136005
             cuts_word_timing=true resolution=interleaved_words
             words_trimmed=1 words_dropped=0 cause=adjacent_utterance_overlap"

WARN monotonicity: strategy="timing_stripped" speaker=INV line_idx=23
     reason="non_monotonic start_ms=130000 previous_start_ms=131500
             previous_line_idx=22 previous_speaker=CHI cause=no_overlap_marker"
```

`words_trimmed` and `words_dropped` are two different facts, not one count: a
trimmed word kept a shorter positive extent and still has a timing; a dropped
word's start was already at or past the bound, so nothing survives the cut
and a MEASURED (or transcript-carried) timing is thrown away. The prior
single `words_clamped` count could not tell these apart, so a caller reading
the log could not tell whether a review was looking at a word that merely
got shorter or one that lost its timing outright. Both are carried the same
way through `MonotonicityEffect::EndClampedInterleavedWords` and its
`FaTimingDecisionTrace` wire form, and neither side is a count: each is one
record per word, a dropped word's carrying the extent that was lost and a
trimmed word's carrying the extent it had and the extent it kept (the
trimmed side was a count until FA evidence schema 10). The log line prints
the two lengths.

Those discarded extents are also written to the run's evidence artifact as a
flat `dropped_word_timings` section, so a reviewer can recover every
measurement this pass threw away without walking the tagged effect union. Each
entry names the line and utterance, the speaker, the tier, the word's position
on that tier, the measured start and end, and the bound it exceeded. See
[Decision provenance](../developer/decision-provenance.md).

A note on why the words are cut rather than kept and marked: the natural
alternative is to preserve the timing and annotate the overlap. No typed CHAT
construct expresses that here. The discarded timings live on `%wor`, which is a
flat list of words and separators that carries no annotations at all; and
CHAT's overlap annotations `[<]` / `[>]` assert simultaneous speech by two
DIFFERENT speakers, while under the default policy this resolution only fires
on a pair sharing one speaker code, where a speaker overlapping themself is
exactly what the validator's speaker-self-overlap rule rejects. An untimed
`%wor` slot honestly says the moment is unknown; the evidence artifact is where
the measurement survives.

Neither `end_clamped_coverage_only` nor `end_clamped_boundary_from_words`
records identify an alignment defect. They are routine: the bullet's
inherited coverage was reconciled against the words that were actually
measured, and no word timing changed (`end_clamped_boundary_from_words` may
move a word's CONTAINER, i.e. the bullet, without moving the word itself).
`end_clamped_interleaved_words` is different: segmentation and word timing
genuinely disagree, and the output no longer contains every admitted word
interval on the previous utterance. BA3 keeps
that distinction in the decision reason and `needs_review`; the FA evidence
sidecar retains the original and clamped ends for controlled listening rather
than attributing every case to UTR. `%wor`, when written, is ALWAYS
regenerated after monotonicity resolves, never before, on every path: fresh
alignment, `CompleteWorDocument` with no audio, and per-utterance partial
reuse via `FaApplied::also_touched`. `TimedWorTier` performs the production
write after ordering. A word clamped by
`end_clamped_interleaved_words` can never be left stale on `%wor` while the
main tier (or vice versa) shows the uncut value, on any of those paths. The
write phase also does not trust its own candidate list: it re-derives, from
each utterance's CURRENT words, whether there is anything timed to write at
all, so an utterance that lost every word to a clamp or a strip (Pass 1,
Pass 2, or `repair_bullets`'s LIS removal) gets no `%wor` tier, never an
untimed one (2026-09-01 review, item 9). The defect this classification
replaces: the pass used to move only the bullet end back to the next
utterance's start, after `%wor` had already been written, so the measured
words ended after their own bullet (in one 253-file corpus, 30,858 word slots
did) and, under the former any-speaker default, real cross-speaker overlap
was cut as well.

Which starts are accepted is planned for a whole segment at once (between
two kept bullets; with no kept bullet, the whole file), then carried out in
file order (`plan_segment` and `weighted_chain` in
`fa/orchestrate/start_order.rs`):

1. **Plan.** The unmarked starts kept form a chain whose starts do not go
   backwards, chosen to keep the most timings: the chain's own utterances,
   plus every `+<` utterance that would keep its timing next to it. A `+<`
   start below the chain start before it keeps its timing if a raise to that
   start leaves it something (its bullet and the latest end of its timed
   words reach past it: `RaiseReach`, the same rule the raise itself applies); a `+<` start
   above the next chain start does not. So one outlier start (a typed
   `600000` for `6000`) is the one stripped (`ahead_of_following_start`),
   where accepting the first start in document order made it the floor and
   stripped every utterance after it; two `+<` backchannels below a turn
   never outvote it; and one mistyped turn does not cost the backchannels
   above it their timing.
2. **Carry out.** Every start is then judged in file order against the
   greatest start accepted so far (the kept floor at first): a chain start is
   accepted; a start below the accepted one regresses (a `+<` start is
   raised, an unmarked one stripped; see below); a start above the next chain
   start is ahead and stripped; anything else is in order and accepted.

Ties: where chains keep equally many timings, nothing measured says which
start is wrong, and the one through the earlier utterances wins (two starts
out of order keep the first and strip the second, as before); the empty
chain wins a tie with any chain.

**Known limit.** The plan judges a `+<` start against the chain start before
it, but the file-order step judges it against the greatest start accepted so
far, which an accepted start between two chain starts can raise: an accepted
`+<` start, or an unmarked start the plan left out that turns out to be in
order. Then a `+<` start the plan counted as kept is raised further, and
stripped if its timing does not reach that far. Example, in file order:
`turn 1000, turn 2000, +< 1500-1600, +< 1550-1650, turn 3000`. The plan
leaves the 2000 turn out (keeping both backchannels, four timings); the
file-order step finds 2000 in order and accepts it, and both backchannels,
timed before the turn they mark as overlapping, are stripped: three timings
kept, the turn among them. The result is never worse than the greedy rule
this replaced, which kept the same three. Stripping such an in-order turn to
honour the plan was considered and rejected: it would drop a correctly
ordered turn for backchannels whose timing contradicts their own marker.
An exact plan would replay the file-order step for
every candidate chain, at a cost not justified until this appears in real
data.

A start regression (`reason="non_monotonic ..."`) is a genuine alignment
concern: the utterance's measured start precedes the previous accepted start,
which means time went backwards in the file. This happens when text and audio
order diverge (overlapping speech, post-hoc transcript restructuring). CHAT's
start-order rule (E362) forbids writing the earlier start on the later line,
and the line order is the contributor's, so Pass 1 resolves the regression by
the utterance's own overlap evidence (`StartRegression::resolve` in
`fa/orchestrate/start_order.rs`):

- **Marked `+<`** (the parsed model's `LazyOverlapPrecedes` linker): the
  transcriber said this turn starts while the previous one is still going, so
  an early measured start is overlap, not a misplaced request. The start is
  raised to the previous accepted start; words whose measured interval ends
  at or before it lose their timing (`words_dropped`, one record per word),
  the word straddling it is cut to begin there (`words_trimmed`, with its
  measured and kept extent), and the rest keep their measured times. The
  effect is `start_regression_raised`, strategy
  `start_raised_to_preceding_start`. For example, an adult's seven-word
  phrase measured to begin half a second before the child's turn it overlaps
  used to lose all seven timings to avoid one unwritable start; the raise
  keeps the six words with extent after the child's start.
- **Unmarked**: the transcriber placed this turn after the previous one, so
  the earlier start is more likely a model error. The utterance's timing is
  completely removed (`start_regression_stripped`, strategy
  `timing_stripped`), as before.
- **Marked `+<` with nothing after the previous start** (the bullet ends at
  or before it, or every timed word does): a raise would keep a bullet with
  no timed word inside it, so the utterance is stripped and recorded as a
  strip, with `cause=nothing_after_preceding_start` in the reason.

The pass binds actual utterance borrows once. A kept source has no mutation
target; revisable targets are consumed into accepted, regressing or yielding
states. Neither a terminal result nor a cloned diagnostic snapshot can repeat
the work. See the [ownership flow](../developer/adaptive-fa-admission.md#start-order-repair-owns-its-mutation-targets).

Every start-order decision has `needs_review=true`. A raised utterance's
start is the greatest accepted start, so what follows is judged against it
exactly as before.

These warnings are **not errors**: they indicate normal behavior on overlapping
or densely-annotated speech.  High volumes of start-regression warnings on a
file that previously aligned cleanly are a signal that the transcript was
restructured after the last alignment run.

See the [Monotonicity Invariant](#monotonicity-invariant) section for full detail.

### Post-processing

FA binds the model timings to the words they can update. Word postprocessing
consumes this projection and writes the settled inline timings before main-bullet
projection. Before `%wor` is written, finalization also imposes kept authority,
runs optional repair, and resolves monotonicity and overlap. These policies can
narrow the intermediate coverage. See the
[policy reference](bullet-policies.md).

```mermaid
flowchart TD
    bind["Bind model tokens to editable CHAT words"] --> postprocess["Heal and settle pending intervals"]
    postprocess --> words["Write surviving inline word bullets"]
    words --> source{"Main-bullet policy and source"}
    source -->|Kept| retain["Keep the submitted bullet or its absence"]
    source -->|Derive from word evidence or replace UTR hint| span["Use the word hull"]
    source -->|Preserve compatible prior coverage| prior["Use word hull and retained coverage"]
    retain --> finalize["Impose source limits and run ordering and repair"]
    span --> finalize
    prior --> finalize
    finalize --> wor["Write the final word tier if requested"]
```

**Why `BulletSource` matters:** utterance bullets can come from two very
different origins with opposite desired behaviors after FA:

- **Authoritative bullets** (hand-linked by the researcher, or set by a
  previous FA run) may cover content that FA cannot align, a leading filler
  (`&-uh`) that FA returns `None` for, or a trailing gesture (`&=laughs`) that
  has no alignable word. Overwriting these bullets with the FA word span would
  silently shrink them and lose the hand-annotated timing context. The **union**
  ensures the bullet covers at least as much as before.

- **UTR hint bullets** (`BulletSource::Utr`) are rough grouping estimates
  derived from ASR token streams. They are provisional, their purpose is to
  give FA a window to work in, not to define the final timing. Once FA produces
  precise per-word timings, the hint should be discarded and the bullet set
  directly from the FA word span. Positive word timings define a local hull,
  but do not guarantee that it is acoustically right or compatible with other
  utterances. Complete output still has to pass finalization and validation.

`BulletSource` is a non-serialized field (`#[serde(skip)]`), it never appears
in CHAT output and has no effect on the file format. The distinction lives only
in memory during the align pipeline.

**Order matters:** `ProjectedUtterance::finish` settles word timings before the bullet update
so the policy acts on word evidence before projecting utterance coverage.
An onset-only final word may use a retained transcript boundary, not a
provisional UTR hint, to extend its end.

#### Kept main bullets (`--main-bullets keep`)

Everything above describes the default, `MainBulletPolicy::DeriveFromWords`,
where the utterance bullet is a projection of its words. Under
`MainBulletPolicy::KeepGiven` a bullet the input carried is read-only for the
whole projection. The policy is not a raw cache-key dimension and does not
change primary grouping. Pre-grouping passes (narrow-bullet rescue,
edge-filler expansion and partial `%wor` refresh) may still widen the working
windows. Full and incremental FA may collect one retry over the complete
original utterance and exact positive, recording-contained supplied window.
It has its own request key and normal model/memory admission and cannot borrow
padding. Primary projection and kept-bullet imposition run once. An exclusive
`SuppliedRetrySession` then derives actual missing slots and their retained
neighbour bounds from that working document. Only a pending missing population
can release its preparation claim. `resolve_attempt` consumes its
`AwaitingSuppliedRetry`; a source reference alone cannot enter that producer,
and the consumed attempt cannot run again. Complete primary output, including
gap healing, grants no retry preparation or inference.

Each observation returns the next session together with its diagnostic trace.
After every needed attempt has been observed, `CompletedSuppliedRetries`
applies the answers to missing slots only and finalizes the same exclusively
borrowed document. Accepted primary timings are preserved. Schema-13 evidence
retains actual retry observations, including unsuccessful answers or answers
that fill no admissible slot. The reader still accepts older `complete_primary`
records; current complete output produces no retry observation. The active
pipeline does not yet jointly assess primary and alternative observations.
Cache-only recovery never infers. See
[bounded supplied-window recovery](../user-guide/commands/align.md#bounded-recovery-inside-a-supplied-bullet).

**Capture at the parse.** The given bullets cannot be read off the working
document later: working passes can change them, while UTR supplies separate
search anchors. A working `BulletSource` cannot establish an original supplied
window. So
`MainBulletAuthority::bind` runs at the single parse in the align dispatch,
before UTR, and the result travels with the model (`FaWorkingDocument`, then
whichever route it takes: `CompleteWor` or `ActiveAlignment`). Each
input bullet is admitted as Chatter's `MediaTiming` (start before end, by
construction) and kept as a `KeptBullet` holding it. Input validation (E362)
refuses an empty or backward main-tier bullet, so admission at the binding
cannot fail for an admitted document; if it ever does, the file fails with
`GivenBulletError::NonPositive`, an internal fault naming the utterance, its
line and the written offsets, never a bullet read as some other interval.
Recovered, unparsed source is the same kind of fault,
`GivenBulletError::Unparsed`; it cannot enter kept numeric timing. Later verification likewise refuses unparsed
working bullets, including where the input required a kept absence.
`FaProjection::new` pairs the authority with the `FaProjectionPolicy` (which
does not itself carry the main-bullet choice).

```mermaid
flowchart TD
    parse["align dispatch: single parse"] --> bind["MainBulletAuthority::bind<br/>(admit each input bullet as MediaTiming;<br/>a failure is an internal fault)"]
    bind --> utr["UTR pre-pass, rescue, filler expansion<br/>(may widen bullets for grouping)"]
    utr --> resolve["Resolve primary FA observations"]
    resolve --> apply["Project the resolved groups<br/>Kept main bullets grant no write target"]
    apply --> impose["then_impose<br/>restore kept bullets and clamp words<br/>-> ImposedBullets"]
    impose --> session["SuppliedRetrySession<br/>exclusive document + actual missing slots"]
    session --> missing{"Unobserved missing target<br/>inside an original supplied window?"}
    missing -->|"yes"| retry["Consume AwaitingSuppliedRetry<br/>one exact-window attempt<br/>normal cache/model admission"]
    retry --> observed["ObservedRetry<br/>next session + retained trace"]
    observed -->|"next distinct target"| session
    missing -->|"none"| completed["CompletedSuppliedRetries<br/>apply answers only to missing slots"]
    completed --> repair["bullet repair (optional)<br/>requires ImposedBullets"]
    repair --> mono["monotonicity<br/>requires ImposedBullets"]
    mono --> wor["%wor written (main-tier cuts folded in)"]
    wor --> held["restore_and_verify: restore given bullets<br/>of utterances not in the recording,<br/>then KeptBulletsHeld or KeptBulletError<br/>(fails the file)"]
```

The ordering is carried by types, not comments. Repair and monotonicity each
require the `ImposedBullets` proof that only `MainBulletAuthority::impose`
returns, and their guards compare the LIVE bullet with the `KeptBullet` they
carry, so a drifted kept bullet is an error at the first phase to see it.
`FaFinalized` carries the `KeptBulletsHeld` proof from `verify_held`, which runs
after the `%wor` write on every route (full, incremental, `%wor` fast path,
partial reuse, with or without repair, `--nowor`, CA).

The phases, and what each does with a kept bullet:

| Phase | Default | Kept bullet |
|---|---|---|
| Narrow-bullet rescue | Widen, record `narrow_bullet_rescued` | Widen the grouping window only, record `kept_bullet_window_widened` with `scope=grouping_only` |
| Bullet update after post-processing | Union with (or rebuild from) the word hull | Not run |
| `impose` at the head of finalization | Nothing | Restore the given bullet; `clamp_words_within` cuts each word on the main tier and on `%wor` to it (a straddling word to the edge; a word wholly outside or left with no extent loses its timing), recorded as `words_clamped_to_kept_bullet`. Main-tier cuts are folded into the `%wor` plan; under a suppressed `%wor` write the existing tier has already been clamped in place |
| Bullet repair | Gap fill, boundary averaging, LIS removal | Never a gap-fill target, never averaged; a fixed LIS anchor, with the LIS solved on the revisable entries between consecutive anchors |
| Monotonicity pass 1 (start order) | Keep the planned chain of in-order starts; judge every other start against the greatest accepted start (raise a `+<` start below it, strip an unmarked one; strip a start ahead of the next chain start) | Kept starts are a fixed skeleton: a revisable bullet below the accepted start or above the next kept start is stripped (the latter recorded as `yielded_to_kept_start`); a kept start below an earlier kept start is recorded as `kept_bullet_left_unresolved` |
| Monotonicity pass 2, revisable earlier, kept later | May move the later start (`BoundaryFromWords`) | `BoundaryFromWords` becomes `InterleavedWords`, cutting only the earlier side; a zero-width strip of the earlier side cites `yielded_to_kept_start` |
| Monotonicity pass 2, kept earlier, revisable later | Cut or strip the earlier bullet | `KeptEndYield`: the later start moves forward to the kept end (cutting leading words that reach back before it), or the later timing is stripped if nothing would remain; effect `YieldedToKeptBullet` |
| Monotonicity pass 2, both kept | Cut or strip the earlier bullet | Left in place, recorded once per pair as `kept_bullet_left_unresolved` |

A bullet the input gave an utterance not in the recording (`[+ diary]`) is
bound as `GivenSlot::OffRecord`, not `Kept`: input admission has removed it
from the working model, `impose` leaves it out, every phase above sees no
bullet there (one appearing is `KeptBulletError::OffRecordBullet`), and
`restore_and_verify` puts it back exactly as given only after the `%wor`
write, so it is never a fixed point a neighbour is cut, stripped or ordered
against, and then checks it like any kept bullet. If timing aligned around it
then conflicts with it (start order, or a same-speaker overlap), the output
cannot be valid: the file is refused as `KeptOffRecordBulletConflict`
(validation, HTTP 400), naming the utterances, and nothing is written. The
gate decides, not a copy of its rules: the output is judged again without
those bullets, and only if that passes is the refusal theirs.

An `Empty` kept bullet (start equals end) is written exactly as given with every
word untimed, and always recorded. The provenance stamp records
`main_bullets=keep|exact|derive`.

**Kept absence (`--main-bullets exact`, `MainBulletPolicy::KeepExact`).** The
one difference from `KeepGiven` is what `bind` makes of an input utterance
without a bullet: `GivenSlot::KeptAbsent` instead of `GivenSlot::Unbulleted`.
Before `impose`, `given_mutability` answers `GivenMutability::ReadOnly` for
both kinds of kept slot, so the bullet update after post-processing is not run
for a kept absence either. `impose` then removes any bullet a pre-pass wrote,
and untimes every word on both tiers with `clamp_words_within` over an empty
bound (which no word fits), recording `words_untimed_for_kept_absence` when
the aligner had timed any. The words stay in the FA group: removing them would
change what the aligner hears around the neighbours. After `impose`,
`ImposedBullets::mutability` takes the LIVE bullet (repair and monotonicity
only ask about bulleted utterances), so a kept absence there has gained a
bullet and is `KeptBulletError::GainedBullet`; `verify_held` checks the same
at the end and counts the absences held (`KeptBulletsHeld::kept_absent`).

#### Word end times for an onset-only engine

Whisper FA returns onset times only: each token has a start time and no end
time. An end must therefore be derived, and the only end available is the next
word's onset, so the parser chains them: each word's end = the next word's
start.

The chaining always runs for an onset-only engine; there is no setting that
turns it off and no other treatment. When two words share an onset, the first
would end where it starts. A span with no duration is the absence of a timing,
not a timing, so it is not admitted: that word stays in the transcript
untimed, and the file reports it (see
[A word with no positive timing](#a-word-with-no-positive-timing)).

The **last word** of each utterance has no next word to chain to. In the
parser it takes a named fallback (`LAST_WORD_FALLBACK_MS`, 500 ms).
When the actual decode ends before the nominal request, BA3 can cap this
assumed duration at the decoded end rounded up to a whole millisecond.
The resulting origin identifies the decoded-audio clamp. If the cap is at
or before the onset, the word has no positive timing and stays untimed.
Measured ends and ends derived from a following onset use their original
evidence.

Post-processing can extend an assumed end to a retained transcript bullet
within its producing limit. A measured decoded limit applies even if the
initial estimate fit before repair. A provisional runtime UTR hint helps
select an audio window and provides no authority to extend a word.

The postprocessing pass admits a private `TranscriptBoundary` only
from `BulletSource::Authoritative`. Both last-word extension and transcript
clamping consume that same source distinction, preventing one branch from
treating a provisional hint as authority while another correctly excludes it.
This does not claim that retained transcript bullets are human ground truth;
serialized CHAT does not preserve the runtime source marker.

A compound filler can combine tokens from more than one request. The earliest
part supplies its start limit and the latest part supplies its end limit.
When endpoints tie, the tighter observed limit wins. Healing stays within
those limits, including when a retained transcript bullet extends beyond the
last producing audio request.

A neighbour repair moves one shared boundary. It applies only when both
words' producing limits admit the new position. If one refuses it, both
intervals keep their original boundaries. A healing step that leaves an
endpoint in place also keeps its existing origin.

#### Word timing clamping policy

After end-time chaining, `ProjectedUtterance::finish` optionally clamps
word timings to the utterance bullet range. This clamping is intentionally
**restricted** because two very different sources can produce an utterance
bullet, with opposite implications for whether clamping is safe.

**The two bullet sources:**

- **`BulletSource::Authoritative`**: the bullet was parsed from CHAT text.
  It may originate from a previous FA run or manual linking, but parsing alone
  cannot distinguish those origins or prove that it covers the full speech.
  Compatibility clamping treats it as a retained boundary, not acoustic gold.

- **`BulletSource::Utr`**: the bullet was injected by UTR at runtime
  (never serialized to disk). UTR's estimates are rough grouping hints, not
  confirmed boundaries. A UTR bullet may be far narrower than the actual speech.
  Rev.AI, for example, can produce a 220 ms hint for a 3-second utterance when
  it only matched the first word. Clamping FA word timings to a UTR hint would
  discard every correctly-aligned word beyond the first.

**The `BulletSource` persistence problem.**  `BulletSource` is a runtime-only
field, it is not serialized to CHAT text. When a file goes through the
`transcribe` + `utseg` pipeline, UTR injects utterance bullets, those bullets
are serialized to CHAT text, and then on the next `align` run they are parsed
back as `BulletSource::Authoritative`. Even though they originated from UTR
timestamps, there is no record of that fact after re-parsing.

After `transcribe` + `utseg`, ASR-derived bullets may be as narrow as the ASR
engine's first-word match, a systematic property of Rev.AI and similar engines
that emit short tokens only for the words they are confident about. If `align`
clamped FA word timings to these narrow ASR-derived bullets, it would silently
drop timings for every word after the first, producing output that appeared
aligned but missed most of the utterance.

**The `%wor` discriminator.** The presence of a `%wor` tier distinguishes
first-time alignment (post-transcribe, no `%wor`) from a presumed re-alignment.
This is a compatibility heuristic, not a provenance certificate: a `%wor`
tier can be stale or edited, and its presence proves neither a correct prior
alignment nor a main bullet wide enough for the speech.

Under `--existing-wor-boundaries preserve`, this ordinary rerun clamp is
eligible when BOTH conditions hold (with the detailed edge-healing rules still
applied):

1. `bullet.source == BulletSource::Authoritative`: not a runtime UTR hint, AND
2. `utterance.wor_tier().is_some()`: this is a re-alignment, not a first-time alignment.

`rebuild-from-evidence` bypasses that prior-boundary clamp. When the clamp is
ineligible, other word postprocessing and final overlap resolution still apply;
this is not unconditional acceptance of every model interval. Moreover,
`--main-bullets keep` or `exact` imposes its captured input boundary independently
of this `%wor` heuristic. The subsequent main-bullet update may preserve wider
retained coverage or replace a provisional hint with a word hull. Neither
choice proves acoustic accuracy or complete-file validity.

**Source:** `crates/batchalign/src/chat_ops/fa/postprocess.rs:37`,
`ProjectedUtterance::finish`.

## What is fast today vs later

Today the implemented fast paths are:

- skip FA entirely when `%wor` already provides complete reusable word timing
- **per-utterance partial `%wor` reuse on plain reruns**: when the whole-file
  check fails (e.g. a user edited a few utterances), detect which utterances
  still have clean `%wor`, refresh those, and only send stale FA groups through
  workers. Groups where all utterances are reusable are preserved without cache
  lookup or worker call. Remaining groups resolve through raw-evidence replay,
  a derived-timing compatibility fallback, or an authorized inference miss.
- skip UTR when every utterance already has timing
- use a unique exact-subsequence UTR match when the transcript and ASR word
  streams line up without ambiguity
- use score-viable packed joint profiles when an exact/ASCII-case-insensitive
  legal-order band exceeds its work cap and the alternative proof fits the
  unchanged limits; this preserves all optimal matches and omissions

Retained anchors already partition UTR into independently admitted regions.
Within each region, the source-bound monotonic or joint correspondence proof
remains the correctness baseline. The packed witness reduces preliminary score
work; the optional packed joint producer also reduces score/proof storage and
work while preserving that graph. Further subdivision would need proof that no optimal candidate or
missing-word possibility crosses a new boundary.

## Why Two Steps

FA models (both Whisper and Wave2Vec) work best on short audio segments. Feeding
a 30-minute recording directly into the model produces poor alignment because
the attention/emission matrix gets too large and diluted. Chunking is necessary.

To chunk correctly, you need to know where each utterance sits in the audio.
That is what UTR provides. For already-timed input, the existing bullets serve
the same purpose.

## Untimed Utterance Handling

Recovery and search-window routes for untimed utterances are distinct from
observed final word timing:

```mermaid
flowchart TD
    start{Untimed<br/>utterances?} -->|No| done([All timed: skip UTR])
    start -->|Yes| engine{UTR engine<br/>configured?}

    engine -->|Yes| backend{Recognition engine}
    backend -->|Whisper| gaps{Every missing run bounded and padded union shorter?}
    gaps -->|Yes| replay{Eligible whole cache hit?}
    gaps -->|No| full[Whole-recording ASR evidence]
    replay -->|Yes| full
    replay -->|No| partial[Window ASR evidence]
    backend -->|Tencent| ratio{More than half timed and audio over 60 s?}
    ratio -->|Yes| partial
    ratio -->|No| full
    backend -->|Rev.AI| full

    partial --> inject["inject_utr_timing()<br/>Common endpoint hints only"]
    full --> inject

    engine -->|No| interp["Require source-bound localization<br/>Otherwise refuse without a request"]

    inject -->|"unmatched > 0"| interp
    inject -->|"all matched"| done2([Proceed to FA])

    interp --> done2

    done2 --> fa_fail{FA failed?}
    fa_fail -->|Yes + untimed| fallback["Tier 3: Fallback UTR<br/>run_utr_pass() once<br/>before next retry"]
    fallback --> retry([Retry FA])
    fa_fail -->|No| output([Output])
```

1. **UTR with local partial windows:** Source-bounded gaps and measured audio
   determine whether recognition can cover less audio. An untimed overlap,
   unbounded gap, or whole-recording padded coverage uses the whole recording.
   The schedule is carried into execution. Geometry bounds the amount of audio
   submitted and does not predict inference time or matching accuracy.
2. **Whole-recording UTR:** Rev.AI, ineligible partial plans, and admitted
   local whole-recording replays use whole-recording evidence. Cache hits
   avoid inference while correspondence search and any required FA still run.
3. **Explicit localization refusal:** When UTR is disabled (`--no-utr`) or
   unavailable, an untimed utterance without source-bound search evidence
   receives no request. Word counts and neighbouring bullets do not authorize
   proportional placement. Supported portions remain processable.
4. **Fallback UTR:** When FA fails with a retryable error and untimed
   utterances were not recovered, UTR is attempted once before the next retry.
   A localization refusal itself is not a failed model request and does not
   trigger that retry.
5. **Recording admission:** Grouping requires a measured, nonempty recording;
   absent duration is not an optional route that silently skips words.

BA3 skips UTR when all required utterances are already timed. Retained bullets
can bound recovery for remaining regions; an unmatched or budget-refused
utterance does not receive invented timing. A grouping proposal may still be
admitted for FA, whose actual observations must satisfy final timing acceptance.

### Utterances not in the recording

An utterance marked `[+ diary]` is a written diary note set into the
transcript; it is not speech in the recording (ruling of 2026-10-07), so align
leaves it untimed. The CHAT manual defines no fixed set of postcodes
("postcodes can be designed to fit the needs of your particular project") and
gives `[+ diary]` no meaning of its own; where it speaks of diary material
(`@Bck`, the `Diary-` `@Comment`s, gems marking diary entries) it treats it as
written notes, not transcribed speech, which is what the ruling records. No
other postcode excludes an utterance: membership is a closed set
(`OffRecordPostcode`), one recorded ruling per postcode.

`RecordingPresence::of` (`crates/batchalign/src/chat_ops/fa/presence.rs`)
reads the postcode from Chatter's typed model (`main.content.postcodes`), never
from the line's text, and is the one owner of the rule. For such an utterance:

- Input admission removes its bullet, inline word timing and `%wor` from the
  working document, after the main-bullet policy and the timing obligations
  were bound to the input as parsed, so no stage reads that timing as an
  anchor, a window or reusable word timing.
- UTR offers none of its words for matching and takes no anchor from it, so
  speech in the recording that happens to share its words is matched to the
  spoken utterance it belongs to. The timed/untimed count and the
  partial-window search treat it as needing no timing: a file whose only
  untimed utterances are diary notes runs no UTR.
- Interpolation gives it no share of a gap, and grouping makes no alignment
  request for it, so its neighbours are placed exactly as if it were absent.
- The incremental path (`--before`) does not copy a prior `%wor` onto it.
- Completion lists it as an exclusion, never as a shortfall: an intentional
  exclusion does not count against the file (ruling of 2026-10-07). Its words
  are not required words, so it is not in the `timing_incomplete` account,
  and a file whose only untimed utterances are notes is clean (`done`, exit
  0). The file's `exclusions` list carries
  `{"kind": "not_in_recording", "excluded_utterances", "excluded_words",
  "first_excluded"}`, each first entry `{utterance, words, postcode}` (at most
  20), shown as "left out of alignment by design: ...". A file with untimed
  speech beside a note is still `diagnosed` for the speech alone, and lists
  the note as an exclusion beside its shortfall.

A bullet the input gave such an utterance follows the main-bullet policy:
`derive` (the default) recomputes each bullet from the utterance's aligned
words, and a diary note has none, so it is written without one; `keep` and
`exact` keep every given bullet exactly as given, this one too, but never use
it as evidence for another utterance: it is restored only after every phase
that orders or cuts bullets has run (`MainBulletAuthority::restore_and_verify`;
see [Kept main bullets](#kept-main-bullets---main-bullets-keep)). Completion
enforces both: a timed word on a diary note, or a bullet other than the given
one under `keep`/`exact` (any bullet under `derive`), is an internal fault
(`OffRecordUtteranceTimed`) and nothing is written. A kept note bullet that
conflicts with timing aligned around it refuses the file as
`KeptOffRecordBulletConflict` (see the kept main bullets section); rerun with
`--main-bullets derive`, or correct the bullet.

A linked transcript whose only timing was on notes (the speech untimed, a note
with a bullet) is CHAT-valid as input, since Chatter sees the note's timing,
but align has no timing it can use. Admission records the obligation itself
(`TimingObligationOrigin::OffRecordTimingOnly`) when no note keeps a bullet
the output will carry: the speech must gain timing, and if none is aligned the
file is refused as unavailable evidence, before inference when every window is
refused, with a message that names the note and the remedies. It used to fail
at the output gate with a generic E544 reported as an internal fault. See
[What align accepts](#what-align-accepts).

## Engine Selection

| Engine | Model | Response format | Languages | Default? |
|--------|-------|-----------------|-----------|----------|
| `wav2vec` | MMS_FA CTC forced alignment over each word's reading ([below](#what-the-mms-aligners-hear)) | `WordLevel` (word text + start/end ms) | any; Han is read only for `zho`, `cmn` and `yue` | Yes |
| `whisper` | Whisper large-v2 cross-attention DTW | `TokenLevel` (token text + onset seconds) | any | No |
| `cantonese` | the same aligner and reader as `wav2vec` (kept for existing commands) | `WordLevel` | any; as `wav2vec` | No |
| `qwen3_fa` | `Qwen/Qwen3-ForcedAligner-0.6B-hf` | `WordLevel` | `yue`, `zho`, `cmn`, `eng` | No |

### Who chooses the engine, and how

The engine is chosen per run, and only in these ways:

1. **The default**, `wav2vec` (`FaEngineName::DEFAULT`), when nothing else
   says otherwise. The CLI flag and a deserialized request take their default
   from the same constant.
2. **`--fa-engine <name>`** on the `align` command.
3. **An `fa` engine override** (`--engine-overrides '{"fa": "<name>"}'`),
   which takes precedence over `--fa-engine` (`AlignOptions::effective_fa_engine`).

There is no per-language routing: `align` never picks an engine from
`@Languages`. A language-restricted engine (`qwen3_fa`) is checked against
every declared language before any work, and an unsupported one refuses the
file with the names of the language-general engines; it is never swapped for
another engine silently. The Cantonese engine runs only when chosen.

Within a run, one thing can change the engine for part of a file: a `wav2vec`
or `cantonese` group that fails with a recoverable CTC error is retried on
`whisper` for that group alone (see
[Wave2Vec to Whisper CTC fallback](#wave2vec--whisper-ctc-fallback)). Those
words then have onset-derived ends, and the fallback is recorded in the FA
evidence.

### When to choose which

- **`wav2vec`** (default): measures each word's start and end. Use it unless a
  measurement on your material says otherwise.
- **`whisper`**: reports token onsets only, so every word's end is derived
  (below). Its aggregation preference differs from Wave2Vec; neither preference
  is a fixed single-utterance duration limit. Choose it when
  measurement on your material shows it locates more words; on the one
  measurement recorded below it located fewer.
- **`cantonese`**: since 2026-12-09, the same as `wav2vec`, which itself
  reads `yue` Han as jyutping. Kept so existing commands keep working.
- **`qwen3_fa`**: for `yue`, `zho`, `cmn` and `eng` only; measures start and
  end.

### What each engine reports, and what `%wor` can say

| Engine | Reports | `%wor` word end |
|---|---|---|
| `wav2vec`, `cantonese`, `qwen3_fa` | each word's start AND end | measured by the engine |
| `whisper` | each token's ONSET only | derived: the next word's onset; the utterance's last word gets an assumed end, kept visible as assumed |

So a `%wor` tier from `whisper` carries real word starts and derived ends: a
word's span runs to its successor's start and includes any pause after it. See
[Word end times for an onset-only engine](#word-end-times-for-an-onset-only-engine).

### What the MMS aligners hear

The MMS_FA model has a 28-symbol dictionary: the blank, `a` to `z`, the
apostrophe and a wildcard `*`. It was trained on text romanized by uroman,
lowercased, keeping only those letters (Pratap et al. 2023, "Scaling Speech
Technology to 1,000+ Languages", arXiv 2305.13516, section 3.1.4), and
TorchAudio's multilingual alignment tutorial romanizes with uroman before
aligning. So `wav2vec` reads every word into those letters before aligning
it (`batchalign/inference/mms_reading.py`):

| Word | Reading |
|---|---|
| Latin script, any language | the word as written, as before; the model's dictionary already covers it |
| Han, worker language `zho` or `cmn` | toneless pinyin through uroman (`想要` is `xiangyao`) |
| Han, worker language `yue` | jyutping through PyCantonese (characters it cannot map stay, as wildcards) |
| Han, worker language `jpn` | **no reading**: uroman reads kanji with Chinese readings (its own documented limitation), so the word is not aligned |
| Han, any other worker language | **no reading** |
| Kana, Hangul, Greek, Georgian, Cyrillic and other scripts | romanized through uroman (`クッキー` is `kukkii`) |

Whether a reading is heard is decided by the loaded model's alphabet
(`MmsAlphabet` in `batchalign/inference/fa_ctc_resources.py`), the only code
that mints one. A word with no reading, or whose reading leaves no dictionary letter (a word
of only digits, say), still occupies one wildcard slot, whatever its length, so its audio has
somewhere to go, but **it gets no timing**: where a wildcard falls in the CTC
path is not a measurement of the word. Its text stays in `%wor` without a
bullet, like any other word the aligner could not place (below).

Until 2026-12-09, every character outside the dictionary was sent as the
wildcard and the word was timed like any other, so a Mandarin, Japanese or
Korean word timed by `wav2vec` was placed by wildcards alone. Those timings
are not measurements. The engine identity changed with this
(`wave2vec-fa-mms-v3-script-read`, which also names the uroman version) and
is now reported by both the `wav2vec` and `cantonese` selections, and both
selections' cache keys now include the worker's language, so no earlier
entry is reused.

Not measured: no human-timed transcripts in these languages have yet been
used to say how close the romanized timings are. Romanization makes the
aligner able to hear the word; it does not show that the timing is right.

This project uses the universal romanizer software 'uroman' written by Ulf
Hermjakob, USC Information Sciences Institute (2015-2020). (Ulf Hermjakob,
Jonathan May and Kevin Knight. 2018. Out-of-the-box universal romanization
tool uroman. In Proceedings of the 56th Annual Meeting of the Association
for Computational Linguistics, Demo Track.)

### A word with no positive timing

A word timing is admitted only with a positive extent (`WordTiming::new`
requires end after start); there is no zero-length word timing in the
program. A word the aligner could not place, placed outside the audio it was
given, or gave no width (two equal onsets) keeps its text and gets no bullet.
The file is still written, with every timing that was measured, and is reported
`diagnosed` with a `timing_incomplete` record: how many required words are
untimed, and the first utterances with their cause (no request was made
because the utterance's audio window was refused; no request was made because
the audio left for a run of untimed utterances could not contain their words;
the run measured the words' intervals and then removed them itself while
enforcing timing order, with the rule and every removed interval named;
requests covered it and no positive interval resulted, with what those
requests yielded counted; or nothing the run recorded explains it). It is never certified as completely aligned, and it is
never discarded.

#### A word the run itself untimed

Timing order enforcement ([Monotonicity Invariant](#monotonicity-invariant)) can
remove a measured interval after the aligner answered: Pass 1 strips a whole
utterance whose start precedes an earlier start (or, when the utterance is
marked `+<`, raises its start to that earlier start and drops only the words
wholly before it), Pass 2 drops the words of a
same-speaker utterance that lie at or past the next utterance's start, and
under `--main-bullets keep` a derived bullet that cannot fit beside a kept
one is stripped or loses its leading words. Such a word is reported as
`removed`, never as "no positive interval from its requests": the request
answered, and the finalizer took the answer away. The cause is recorded
where the removal happens. Every stripping effect carries `words_dropped`,
the measured intervals it removed (the end clamp already did), and the
completion account reads those effect records before it consults what the
requests yielded, so the misstatement has no route left. Each `removed`
cause lists its removals, one per effect, each with the rule, the boundary
it enforced, the line that supplied the boundary, and the intervals taken
away; the report renders it as, for example, `measured 3500-4200 dropped at
the same-speaker bound 3000 (line index 7)`, `measured 2 intervals
2000-3300 removed, utterance stripped: its start 2000 precedes the INV start
5000 (line index 7)`, or `measured 26774-27174 dropped before the CHI start
27333 (line index 7), to which the utterance's start was raised from 26774
(+< overlap); first kept word trimmed 133 ms`. Line indices count every line
of the file from 0, headers included, as the decision records do.

### One measurement: `wav2vec` and `whisper` on the same file

One German child-speech recording of 1,011 utterances (382 with utterance
bullets), aligned in place by the same build with the FA cache bypassed, each
engine locating words only where an utterance window existed. Of 4,797
required words, `wav2vec` timed 2,075 and `whisper` 973. This is one file
under one set of conditions, not a general law about the two engines; on that
material the measuring engine located more than twice as many words.

### Engine names

Select one with `--fa-engine <name>`. The names above are the canonical ones,
the spellings `--help` advertises. Each engine also answers to its historical
spellings (`wav2vec_fa`, `wave2vec`, `whisper_fa`, `cantonese_fa`,
`wav2vec_canto`, `wav2vec_fa_canto`); `qwen3_fa` additionally answers to
`qwen3-fa` and `qwen3`, which is a convenience for that one engine and not a
house style.

Every fact in that table is declared in one place, `FA_ENGINES` in
`crates/batchalign/src/types/engines.rs`, one row per engine. The set of
accepted spellings is derived from those rows rather than written out
separately, so it cannot fall behind them.

Two different mechanisms keep that declaration honest, and it is worth being
precise about which does what:

- **A new FIELD is a compile error in every row.** `FaEngineSpec` requires every
  field and has no `Default`, so nothing can be left blank.
- **A new VARIANT is a compile error in the pairing list.** The `spec()` lookup
  and `FA_ENGINES` are both generated by the `fa_engine_table!` macro from one
  line per engine, and the match it generates is exhaustive over the engine
  enum. A variant missing from that list does not compile, and a variant in it
  is necessarily in the table.
- **Three further properties are checked while the crate compiles**, in a
  `const` block beside the table: no engine has two rows, no spelling is
  accepted by two rows (the resolver is first match, so a duplicate would
  silently belong to whichever row is listed earlier), and every fallback target
  is language-general.

All of them return chunk-relative timestamps. The Rust orchestration
(`parse_fa_response`) handles offset addition for every format.

### `qwen3_fa`: the Qwen3 aligner on its own

`qwen3_fa` is the SAME model the Qwen3-ASR engine already loads to produce its
own word timestamps (`Qwen/Qwen3-ForcedAligner-0.6B-hf`, the forced-alignment
companion of the Qwen3-ASR family). Selecting it here runs that aligner against
a transcript you already have, instead of one the ASR just produced. Both paths
call one shared module,
`batchalign/inference/qwen_forced_alignment.py`, so there is no second copy of
the aligner call to drift.

It reports a word's start AND its end, so its durations are measured rather
than derived from the next word's onset (`FaTimingResolution::WordIntervals`).

**Languages, and it is EVERY declared language, not just the primary.** Only
the four ISO-639-3 codes above, because those are the codes
`QWEN_LANG_LABELS` maps to a label the model accepts. A file declaring any
other language is refused at admission, by name, with the engines that would
work listed in the message; it is never silently realigned with a different
engine.

Admission reads the WHOLE `@Languages:` header. The first code is the
transcript's primary language, but the rest are not decoration: an utterance
switches to one with a `[- deu]` precode and a single word with `word@s:deu`,
and those words travel to the aligner in the same groups as the primary
language's, under the same single language label. So `@Languages: eng, deu`
is refused for `qwen3_fa` exactly as `@Languages: deu, eng` is. Until
2026-09-07 admission read `languages.first()` only, which admitted the first
spelling and refused the second over identical content, and aligned every
German utterance under the English label. A declared entry that is not a
parseable ISO 639-3 code is also refused for this engine, because we cannot
show it is supported; the language-general engines ignore the header entirely
and are unaffected by either rule. That holds for the FIRST entry too: when it
will not parse, `--lang` supplies the primary but the entry itself stays in
the declaration and still has to be supportable, so `@Languages: not-a-code,
eng` and `@Languages: eng, not-a-code` are refused alike. Resolving the header
against `--lang` is `DeclaredLanguages::from_header`, its only constructor, so
the align dispatch cannot resolve a primary that disagrees with the header it
validated.
The upstream checkpoint advertises a wider set (French, German, Italian,
Japanese, Korean, Portuguese, Russian, Spanish), and Japanese and Korean
additionally need optional tokenizer packages, so widening our map is a
measurement rather than a typo fix. The two lists that have to agree are
`QWEN_LANG_LABELS` (Python) and the `language_support` field of the engine's
row in `FA_ENGINES`, `crates/batchalign/src/types/engines.rs`.

**A word the engine declines to time is REPORTED.** A `qwen3_fa` group can
come back with some words timed and others not: a CHAT word whose characters
the aligner's tokenizer keeps none of owns no unit and so has no span. Those
words are counted as `untimed_by_host` on the FA warn line, beside the counts
of timings we rejected. They reach the output the same way a rejected timing
does, with no bullet, so without their own field an operator could not tell
"the engine declined three words" from "the engine timed everything".

**Tokenization, and the fold.** The aligner segments the transcript itself and
does not negotiate: CJK characters individually, space-delimited words
otherwise, and every character its rule does not keep (it keeps letters,
digits, apostrophes and CJK) silently dropped WITHOUT ending the current
token. So the CHAT word `你好` is two aligner units, and `black+bird` is one
unit spelled `blackbird`, because `cleaned_text()` keeps `+` and non-filler
`_` and the aligner keeps neither.

Its units and our CHAT words are therefore two different spaces, and the
engine aligns on ITS units and then FOLDS them back onto ours
(`WordSegmentation.fold` in `batchalign/inference/qwen_forced_alignment.py`).
A word's timing is its first constituent unit's start and its last one's end.
The fold is exact rather than heuristic: each word is segmented with the
aligner's own tokenizer, and the concatenation is checked against the whole
transcript's segmentation, so a language whose tokenizer is not
word-decomposable (Japanese and Korean run a morphological analyser over the
whole string) is refused loudly instead of mis-attributing spans.

Measured on `05b_clip.wav` (`scripts/prove_qwen3_fa.py`, 2026-09-07): the same
audio and words written as 26 single characters gives 26 units and 26 timings;
written as 11 multi-character words it gives the same 26 units folded onto 11
timings, with `咁搞笑` spanning 560-880 ms, exactly its three characters'
560-640, 640-720 and 720-880.

Until that fold existed the engine required the aligner's segmentation to EQUAL
our word list, which is true only of a character-tokenized transcript. It
refused most real CJK, and it refused ordinary English containing `+` or `_`.

**A word the fold cannot reach is UNTIMED, never padded.** A CHAT word the
aligner's tokenizer keeps no character of owns no unit, so it comes back with
no timing and a named reason (`UntimedReason.NO_ALIGNABLE_CHARACTERS`) rather
than borrowing a neighbour's span. The rest of the group is timed normally.
The reason is typed on the Python `QwenWordFold`; the worker wire carries only
"no timing" for that word (`indexed_timings[i] = None`, which is the same slot
every other unaligned-word path uses), because
`IndexedWordTimingResultV2` is shared by all four FA backends and the only
consumer downstream of it leaves an untimed word without a bullet whatever the
reason was. What crosses is an honest UNKNOWN, never a fabricated span.

**No CTC fallback, and that is a decision.** Two halves. The three CTC failures
that send a wave2vec group to Whisper (target length, blank index, window
shorter than the feature extractor) are unreachable for this model. And its own
characteristic failure, a word it can time no part of, is no longer a
group-level failure at all: the fold times the rest and reports that one word
untimed. Retrying the whole group on Whisper would replace measured Qwen3
timings with Whisper ones for every word that DID align, and the wire records
timings per word without recording which engine produced each, so the
substitution would be invisible afterwards. One untimed word is the smaller and
the honest loss. The `FaFallbackPolicy::NoFallback` row in
`crates/batchalign/src/types/engines.rs` states this, and `fa_group_retry` in
`crates/batchalign/src/fa/transport.rs` reads it.

## Offset Handling

This is the most critical correctness invariant in the pipeline.

Every FA model receives an audio chunk extracted from position `audio_start_ms`
to `audio_end_ms` in the full recording. The model returns timestamps relative
to the chunk start (time 0 = `audio_start_ms` in the full recording).

Before injecting timestamps into the CHAT AST, the offset must be added:

- **TokenLevel** (Whisper): `absolute_ms = time_s * 1000 + audio_start_ms`
- **WordLevel** (Wave2Vec): `absolute_ms = start_ms + audio_start_ms`

A Whisper onset `time_s` is an `AudioPositionSeconds` from the worker's
response onward (`WhisperTokenTimingV2`, then `FaRawToken`): a point in the
window, finite and non-negative by type, never a length. The PyO3 parser
admits it with the type's own constructor, which also refuses the NaN and
infinite onsets its old `< 0.0` comparison let through.
`AudioPositionSeconds::whole_millis` (truncating) turns it into the
`WindowMs` that `FaWindow::to_file` offsets; it is the only conversion.

```mermaid
flowchart LR
    py["Python host<br/>(text, time_s: float)"] -->|"AudioPositionSeconds::try_from<br/>refuses negative, NaN, infinite"| wire["WhisperTokenTimingV2<br/>time_s: AudioPositionSeconds"]
    wire --> raw["FaRawToken<br/>time_s: AudioPositionSeconds"]
    raw -->|"whole_millis()"| win["WindowMs"]
    win -->|"FaWindow::to_file"| file["FileMs<br/>(transcript timing)"]
```

Failing to add the offset produces timestamps that are internally consistent
(words are correctly spaced relative to each other) but placed at the wrong
absolute position in the recording.

## Caching

Two independent cache layers affect alignment:

### UTR ASR cache

UTR ASR results are cached in the analysis cache (`CacheTaskName::UtrAsr`).
Two cache key schemes are used:

```mermaid
flowchart LR
    subgraph full ["Full-file cache key"]
        ff_input["BLAKE3(utr_asr_v2 | ASR provider | audio_identity | lang)"]
        ff_input --> ff_entry["Single AsrResponse"]
    end

    subgraph partial ["Segment cache keys"]
        seg_input["BLAKE3(utr_asr_segment_v2 | ASR provider | audio_identity | start_ms | end_ms | lang)"]
        seg_input --> seg_entry["Per-window AsrResponse"]
    end
```

Rows are read and written under a namespace (`UtrAsrCacheNamespace`) naming
their producer, the UTR engine and its pinned models. For stock Whisper the
producer is its word-timestamp revision plus the decode decision its worker
is given for the language (`WhisperDecodeLanguageV2`, serialized as on the
wire), so a change to that decision for a language moves exactly that
language's rows; Rev.AI and Tencent take no client-side decoding decision.

One recognition pass resolves its language, cache access and producer namespace
before executing its requests. A windowed attempt gets its backend and bounds
from the same admitted plan. The optional local whole-cache probe, each window,
and any whole-recording fallback share that pass's immutable preparation. A
later FA retry opens a new pass and reads the rows available at that time.

```mermaid
flowchart TD
    prepare[Bind measured recording and resolve recognition configuration]
    prepare --> whole[Whole-recording request]
    prepare --> partial[Admitted window plan with its backend]
    partial -->|Local engine| probe{Eligible whole response available?}
    probe -->|Yes| converted[Convert response against its own window]
    probe -->|No| requests[Read or recognize each admitted window]
    partial -->|Paid engine| requests
    requests -->|Completed| converted
    requests -->|Stopped with fallback| whole
    whole --> converted
    converted --> proof[Search against the bound transcript]
```

Whole-recording and window keys identify distinct requests. A local Whisper
pass with an admitted window schedule can consume an eligible whole-recording
row directly, preserving the full request and the response actually observed.
Each window still requires its own key when using partial recognition.
Provider identity is mandatory in both key constructors. Old normalized entries
without provider identity are retained on disk but are not automatically replayed;
they cannot establish which ASR backend produced their tokens. Separately retained
raw Rev evidence still has its own provider-aware request identity.

The current outer cache lookup also checks the FA worker's engine-version
partition. This conservative extra partition can cause an ASR miss when only FA
changes; it is not an attestation of the loaded ASR model revision. Retain model
provenance when comparing runs.

`--override-media-cache` bypasses lookups but still stores results for future use.

### FA cache

FA keeps two per-request layers under one semantic request key:

- an immutable worker-protocol response, preferred on reads and replayed
  through the current Rust timing projection, inside an envelope that proves
  the requested engine, selected-worker version, semantic key, and word count;
- a derived `WordTiming` vector in a second versioned envelope, retained as a
  compatibility fallback when raw evidence is absent or refused. Historical
  bare vectors are no longer admitted because they do not identify the worker
  version or distinguish direct inference from fallback output.

The semantic BLAKE3 key binds audio identity, request window, source words,
text-shaping mode and engine. Output gap-healing policy is applied after
projection and does not change that inference identity. The
`--override-media-cache` flag bypasses lookups; completed direct evidence can
still be retained for a later run.

SQLite's primary key is the key alone, so the two layers must have distinct
physical addresses. Raw evidence retains its established semantic address;
derived timings use `fa-derived-v1:<semantic key>`, constructed only by the FA
storage owner. Consuming `ReplayableFaRawEvidence` supplies both its admitted
request key and engine namespace; writers cannot independently choose either.
Previously, writing raw evidence at the same physical key replaced the derived
row and removed its compatibility fallback.

New reads try the distinct derived address and read older timing-only rows at
the semantic address when that address is absent. They do not rewrite or delete
older evidence. Raw-first replay and all engine, request, cardinality and
payload admission checks remain in force.

```mermaid
flowchart TD
    admitted["ReplayableFaRawEvidence<br/>admitted request key + engine namespace"] --> storage["Consume through FA storage owner"]
    storage --> raw["Raw response<br/>semantic address"]
    storage --> derived["Derived timings<br/>distinct DerivedFaStorageKey"]
    raw --> replay["Raw-first admission and current projection"]
    replay -->|"absent or refused"| fallback["Admit derived-timing fallback"]
    derived --> fallback
    legacy["Older timing-only row<br/>semantic address"] -->|"new derived address absent"| fallback
```

Both caches use the same SQLite database (the analysis cache, see [Filesystem Paths](../reference/filesystem-paths.md#analysis-cache-sqlite)).

### What invalidates alignment cache?

| Change | UTR cache | FA cache |
|--------|-----------|----------|
| Edit transcript text | Stays cached (audio unchanged) | Groups with changed words re-run |
| Re-record audio | Re-runs (audio identity changed) | Re-runs (audio identity changed) |
| Change `--fa-engine` | May miss when the worker-version partition changes | Misses (engine is part of FA key) |
| Change `--lang` | Re-runs (lang is part of UTR key) | Re-runs (lang is part of FA key) |
| Change `--utr-engine` | Misses: ASR provider is part of the key | Reuse depends on resulting windows and words |
| Second run, nothing changed | Can reuse matching retained entries | Can reuse matching retained entries |
| Copy, move or rename the audio | Stays cached (same bytes) | Stays cached (same bytes) |

**Audio identity** is a BLAKE3 digest of every byte of the source recording
(for a converted container, the conversion fingerprint, which is that digest
under the name of the conversion recipe), so the same recording at any path,
under any name, shares its entries, and any change to its bytes misses. Entries written before 2026-12-04 were keyed by
canonical path, modification time and size; a run that reads the file at that
old path, unchanged, finds them through the carried key and copies them forward
under the digest key (see
[audio task cache](../../architecture/runtime/audio-task-cache.md#audioidentity-fa-and-utr)).

### Why fallback traces are live-run evidence today

The admitted in-memory response records the requested engine, effective
engine, and fallback reason together, so a successful Wave2Vec-to-Whisper
fallback is fully observable in that run's trace. It does not cross the cache
boundary. The primary Wave request namespace contains the selected Wave worker
version but not the effective Whisper model version; replaying it later would
therefore claim more provenance than the stored facts prove.

Only direct, version-identified FA evidence can construct the replayable
typestate used by both raw and derived cache writers. Fallback timings remain
valid for the current output, but a later run repeats inference. This is a
deliberate correctness tradeoff until the request identity can carry both the
primary and effective fallback capabilities.

When you specifically need to reproduce a **new live worker pass**, bypass both
FA cache layers for that run:

```bash
batchalign3 align \
  --override-media-cache-tasks forced_alignment \
  --debug-dir /tmp/ba-debug \
  -o output/ \
  file.cha
```

That forces a new FA inference pass and makes the fallback event observable in
the trace payload if the condition is reproduced.

## Diagnostics and trace inspection

`align` now has two useful diagnostic layers:

1. **Better terminal/server errors**: per-group FA parse failures are surfaced
   with group index and audio window instead of being swallowed and only
   appearing later as a generic missing-timings failure.
2. **Optional trace capture**: `--debug-dir PATH` enables `debug_traces`, which
   stores FA timeline traces including fallback events.

```mermaid
flowchart TD
    run["Run align with --debug-dir"]
    mode{"direct or<br/>server?"}
    direct["DirectHost<br/>exports debug-traces.json<br/>in job staging dir"]
    server["GET /jobs/{id}/traces<br/>returns JobTraces JSON"]
    fa_trace["fa_timeline"]
    fallback["fallback_events[]<br/>(group_index, from_engine,<br/>to_engine, reason,<br/>audio_start_ms, audio_end_ms)"]

    run --> mode
    mode -->|direct| direct --> fa_trace
    mode -->|server| server --> fa_trace
    fa_trace --> fallback
```

For explicit server mode:

```bash
curl http://127.0.0.1:8001/jobs/JOB_ID/traces | python3 -m json.tool
```

For direct mode, the CLI prints stable debug handles after submission; the trace
payload is exported as `debug-traces.json` in the job staging directory.

This is especially useful for confirming:

- whether a file succeeded entirely from cache,
- whether a Wave2Vec group retried with Whisper,
- which group/audio window triggered the fallback,
- whether the final output was produced after fallback or after a plain cache hit.

## Known Pitfalls

### Recording length is measured, never estimated

Every FA window, every recovered UTR token and every engine timing is checked
against one `Recording`, built from the media probe's `AudioDuration`
(`Recording::of_audio`). A window ending past it is refused
(`WindowFault::PastRecording`), the final group is extended to its end, and
timings past it are refused rather than written.

The bound is only as good as the length. Until 2026-09-30 it was ffprobe's
container duration, which for MP3 without a Xing header is an estimate from
the declared bitrate; on constant-bitrate MP3 with unpadded frames it is 0.23%
short, up to 30 s on a four-hour recording. The symptom was the final seconds
of every such recording refused as outside it, logged as
`ASR tokens discarded before UTR ... outside_window=N` and
`engine reported word timings past the end of the audio it was given`. The
probe now walks MPEG audio and ADTS AAC packet by packet and reads a stated
length only from containers measured to state it exactly; see
[Recording Duration](media-conversion.md#recording-duration-mediaprobe).

The initial UTR pass, fallback UTR and FA use the prepared file's retained
duration or probe refusal. Whole-file UTR takes an entire-recording window from
the positive duration. Partial UTR and FA use the same bound to admit their
individual windows. A refusal stops an operation that needs the recording
bound and retains the original reason. Timing-only refresh and pass-through
can finish without asking for that bound.

```mermaid
flowchart TD
    timing["Timing-only refresh or pass-through"] --> output["Write media-free output"]
    path["Operation needs a recording bound"] --> read["Read retained recording result"]
    read -->|Positive duration| recording["Recording"]
    read -->|Probe refused| refusal["Report the original probe refusal"]
    recording --> whole["Whole-file UTR window"]
    recording --> windows["Admit partial UTR and FA windows"]
```

If those warnings appear on a recording's final seconds again, compare the
probed length (logged at debug as `Probed audio duration` with its basis)
against a full decode before suspecting the engine.

The window keeps that proof all the way to the decode. `FaInferItem.window`,
`find_untimed_windows`, `extract_prepared_audio_segment_f32le`,
`extract_audio_segment` and `Transcode::window` all carry an `FaWindow` rather
than millisecond integers. When ffmpeg reports decoding errors, a windowed
transcode judges the decode against the window's own length, since the window
is proven inside the recording. A whole-file transcode can require source
duration to judge damage. Alignment conversion carries its admitted source
header into that calculation. `Transcode::window` documents the limits of
the window proof.
`FaWindow::within` also refuses an empty window (`WindowFault::Empty`), so
non-emptiness is decided in one place.

### Empty audio windows

An FA window can decode to zero PCM frames even when ffmpeg exits successfully.
A window outside the recording is one possible cause; a very short window
inside the recording can also produce no frames. Empty output alone does not
establish which cause applies.

`extract_prepared_audio_segment_f32le` checks `frame_count == 0` and returns
`PreparedArtifactErrorV2::EmptyAudioSegment`. The transport maps that owned
window/path evidence to `ServerError::EmptyFaAudioSegment`, leaves the group's
words unaligned, and continues with the next group. No empty descriptor is
sent to the model, where a convolution could fail on a zero-length tensor.

```text
WARN fa_transport: FA group decoded no audio samples; leaving words unaligned
     group=N start_ms=X end_ms=Y path=<audio file>
```

Inspect the reported window, actual recording duration and source timing before
changing the transcript. Do not infer a truncated recording from this warning
or shorten the recording as a workaround. Correct timing only when the source
evidence supports it; the conservative output keeps words whose timing is
unknown.

**Implementation:** `crates/batchalign/src/worker/artifacts_v2.rs`
(`EmptyAudioSegment`), `request_builder_v2.rs` (build-error mapping), and
`fa/transport.rs` (request skip in `infer_units_v2`).

### Whisper pipeline chunking

The HuggingFace Whisper pipeline processes long audio in 25-second chunks with
3-second overlap (`chunk_length_s=25, stride_length_s=3`). The pipeline is
responsible for converting chunk-relative timestamps to absolute. However, this
conversion has been unreliable in some configurations, notably when `batch_size`
is passed to the pipeline constructor. The `batch_size` parameter was removed
from the constructor to avoid this issue (inference uses `batch_size=1`
regardless).

### Untimed input vs timed input

For **timed input** (production CHAT from CLAN): UTR is skipped, FA uses the
existing bullets directly. This path is well-tested and reliable.

For **untimed input** (raw transcripts without timing): UTR must first discover
where each utterance lives in the audio. This depends on Whisper ASR producing
correct absolute timestamps, which depends on the HF pipeline's chunking
working correctly. This path is more fragile.

## Warning reference

Selected current warnings emitted during `align` are listed below. A recovered
warning does not itself abort the file, but a later error can still prevent
completion. Read the final job status and structured decisions as well as logs.

| Log source | Message pattern | Meaning and response |
|------------|----------------|----------------------|
| `fa/transport.rs` | `FA group decoded no audio samples` | Extraction returned zero frames. Inspect the window, duration and source timing; the group remains unaligned. |
| `fa/transport.rs` | `Worker process exited during FA group` | This request lost its worker. The exit alone does not prove OOM or bad input; review process evidence and the unaligned group. |
| `fa/transport.rs` | `FA engine hit a recoverable target constraint; retrying group on its fallback engine` | A recognized target constraint triggers the retry. `failed_engine` and `retry_engine` name both ends; the target comes from the failing engine's row, never from a literal in the log call. |
| `fa/transport.rs` | `fallback FA engine unavailable … leaving group words unaligned` | The retry worker lacks the loaded model named by `retry_engine`; review the group's missing timing. |
| `fa/transport.rs` | `FA engine constraint has no fallback` / `fallback FA engine could not align the request either` | Recognized engine constraint or missing fallback model; inspect the attached cause. Unclassified runtime failures instead reach bounded file retries. |
| `fa/mod.rs`, `fa/incremental.rs` | `FA cache batch lookup failed` | A cache read failed. Inspect the attached error before changing storage; inference may continue through cache misses. |
| `runner/dispatch/fa_pipeline.rs` | `FA failed with untimed utterances; attempting fallback UTR` | The pipeline attempts fallback UTR before retrying FA. |
| `runner/dispatch/fa_pipeline.rs` | `Fallback UTR recovered timing` | Fallback UTR produced timing for the FA retry; this is not final alignment success. |

Timing-clamp and timing-removal decisions are structured review evidence.
Inspect their `needs_review` flags and affected words rather than relying on a
historical log-message spelling.

## Comparison with BA2

Understanding what BA2 did is useful context for why the fallback machinery
exists and why it is currently incomplete.

### BA2 forced alignment

BA2 was a pure-Python pipeline.  Forced alignment used **separate, mutually
exclusive engine classes**: `WhisperFAEngine` and `Wave2VecFAEngine` in
`batchalign/pipelines/fa/`.  The dispatcher chose one engine at pipeline
creation time based on the user's `--engine` flag.  **There was no fallback.**
If the chosen engine failed on a group, the file failed.

| Aspect | BA2 (Jan 2026) | BA3 (current) |
|--------|---------------|---------------|
| Default FA engine | Whisper (cross-attention DTW) | Wave2Vec (word-level start+end) |
| Wave2Vec available | Yes, via `--engine wave2vec_fa` | Yes, via `--fa-engine wav2vec` |
| Both models loaded simultaneously | No, one at a time by design | No, one at a time, same reason |
| Wave2Vec CTC overflow → fallback | **None**: file failed | Retry that group with Whisper |
| CTC overflow handling | User had to rerun with `--engine whisper_fa` | Automatic per-group retry |
| Silent file drop on CTC overflow | No, file errored visibly | No, affected groups leave words unaligned; file completes |
| Fallback telemetry | None | `FaFallbackEventTrace` in job traces |
| FA result caching | Per-file Python shelve | Per-group BLAKE3 SQLite cache |

### What BA3 improved

The Wave2Vec CTC fallback (added March 2026) handles three real-world failure
modes that BA2 users had to manually work around: groups with very long word
sequences, groups with characters that map to the CTC blank token (typically
hyphenated or cross-linguistic tokens), and groups shorter than ~25 ms that
crash Wave2Vec's convolutional feature extractor.

BA3's per-group Whisper retry means a single difficult utterance no longer
aborts an entire file, 90+% of a file that previously failed can now complete.

### What BA3 regressed

The fallback implementation has a critical gap: it assumes Whisper is always
available as a fallback model, but the worker loads only one FA model at
startup.  When Wave2Vec is the primary engine and CTC overflow occurs, the
Whisper fallback dispatch returns `ModelUnavailable`, which currently propagates
as a file-level failure.  BA2 users who selected Wave2Vec would see an explicit
error; BA3 users see a silent file drop, a regression in observability.

`is_whisper_model_unavailable()` in `fa/transport.rs` provides the
graceful-degradation behavior BA2 had via its explicit-error path: the affected
utterances lose word-level timing, but the file completes.

### Default engine and timing resolution

The two forced-alignment engines do not report the same thing, and the
difference decides what a `%wor` tier can express:

| engine | reports | word duration |
|---|---|---|
| Wave2Vec | word start AND end | measured by the engine |
| Whisper FA | token ONSETS only | derived from the next onset |

Because Whisper FA reports only when a word starts, each word's end is
derived from its neighbour's onset, always (see
[Word end times for an onset-only engine](#word-end-times-for-an-onset-only-engine));
a word whose derived span would have no duration is left untimed rather than
written as zero-length. A measured end is better than a derived one, so
Wave2Vec is the default and Whisper FA an explicit choice via
`--fa-engine whisper` (see [Engine Selection](#engine-selection), including the
one recorded measurement of the two on the same file).

The CTC fallback described above still catches genuine Wave2Vec refusals, which
are rare: a merged group is capped at 448 label bytes, and MMS_FA offers one
20 ms frame per target, so reaching the ceiling takes more than 50 label bytes
per second against the 12 to 15 that speech produces.

## Design Rationale

We evaluated simpler alternatives:

- **Single-pass full-audio FA**: Would avoid the UTR dependency, but FA models
  degrade on long audio. Not viable for recordings over ~30 seconds.
- **Lightweight boundary detection (VAD + text alignment)**: Would be cheaper
  than full Whisper ASR for UTR, but more complex to implement and less
  accurate. The current design works correctly for production data (which is
  already timed), and UTR only runs on the uncommon untimed case.
- **Single Whisper pass for both timing and alignment**: Would halve compute
  time, but Whisper ASR output has different characteristics than Whisper FA
  output (ASR may hallucinate or miss words; FA is constrained to the known
  transcript).

The current two-step design (UTR for boundaries, FA for word timing) is the
standard approach in the field. It works correctly when both steps produce valid
absolute timestamps.

## Monotonicity Invariant

Chatter's complete validation requires nondecreasing starts of utterance-final
main-tier bullets in document order (E362), independently of its per-speaker
E701 check. Equal starts are allowed. This is a start-order rule, not a ban on
cross-speaker end overlap and not a within-`%wor` ordering rule. No claim about
player behavior is needed to state the validator's contract.

### The fundamental limitation

The alignment engine is a **monotonic matcher**: it assumes that words appearing
later in the transcript also appear later in the audio.  This assumption holds
for most CHAT files, but breaks down when the transcript's text order diverges
from the audio's temporal order.

The most common cause is **overlapping speech** annotated with `&*` markers.
CHAT convention embeds one speaker's words inside another's utterance:

```text
*PAR:  I'm hoping to play here &*INV:yeah in a month or two .
```

In the audio, INV's "yeah" occurs *between* PAR's words.  But in the text,
INV's word is interleaved into PAR's utterance.  When the monotonic matcher
tries to align this against the ASR's flat temporal word sequence, it cannot
represent the crossing -- INV's word in the ASR sits between PAR's words that
are on the same text line.  The matcher must either skip the interleaved word
or lose sync with subsequent words.

When this happens across many utterances in a dense overlapping region, the
matcher loses sync entirely and leaves whole blocks of utterances untimed.

### What `align` does about it

UTR's DP alignment preserves LCS ordering: if CHAT word at reference
position *i* matches ASR word at payload position *p*, then reference position
*j > i* can only match payload position *q > p*.  When text and audio order
diverge, some utterances get no UTR timing. FA requires a supplied interval or
source-bound search evidence; it no longer guesses a proportional window.
Even an evidence-supported earlier timestamp is not independently certified
by its position relative to transcript order. See the
[localization boundary](../../architecture/alignment/proportional-fa-estimation.md).

**Post-FA enforcement pass**: After all utterances have been
force-aligned, `enforce_monotonicity()` (at
`crates/batchalign/src/chat_ops/fa/orchestrate.rs:213`) walks
utterances in text order, tracking the last accepted start
timestamp. Any utterance whose start precedes the previous accepted
start has its timing stripped entirely, utterance bullet, inline
word bullets, and the `%wor` tier are all removed (the structured
`timing_stripped` decision records the event; an utterance marked `+<` is
raised to the previous start instead, see the
[Monotonicity warnings table](#monotonicity-warnings)). The
utterance is left as plain untimed text, identical to how it would
look before alignment.

This is the conservative choice: no information is corrupted, only
alignment coverage is reduced. The correctly-timed surrounding
utterances retain their full word-level alignment.

**Pre-serialization validation gate**: As an additional safety net,
the post-validation walk at the end of
`process_one_fa_file()` (in
`crates/batchalign/src/runner/dispatch/fa_pipeline.rs`) checks the
full output against the talkbank-model validators (including E362
monotonicity) before serialization. The walk is warn-only, output
is always serialized so it can be inspected, but the warnings are
the early signal that the post-FA enforcement layer above missed
something.

### Real-world impact

In testing on hand-edited APROCSA aphasia protocol files with dense overlapping
speech, alignment loss reached 36.5% of utterances (232 of 636), clustered in
large contiguous blocks of up to 25 consecutive untimed utterances.  The
severity scales with the density of `&*` markers and the degree of
text/audio order divergence.

Files most affected:

- Aphasia protocols with frequent backchannels and completions from
  investigators and relatives
- Conversation analysis transcripts with dense turn overlap annotation
- Any file where a reviewer has restructured utterance order after ASR

Files least affected:

- Single-speaker or low-overlap recordings
- Transcripts in temporal order (most CLAN-produced files)
- Files re-run through `align` without structural editing

### What users should do

See the [troubleshooting guide](../user-guide/troubleshooting.md#some-utterances-lose-timing-after-align)
for practical guidance on identifying and working around untimed utterances.

### Roadmap

Two improvements are under consideration:

1. **Backbone extraction**: stripping `&*` segments before UTR alignment and
   interpolating their timing afterward.  This is cheap to implement and helps
   for moderate-overlap files, but does not solve the worst cases where
   transcript restructuring (not just `&*` markers) is the dominant divergence.

2. **Per-speaker UTR**: running ASR per speaker channel and matching each
   speaker's utterances independently.  This is the correct solution for
   heavily restructured transcripts but requires diarization infrastructure
   and is more complex to implement.

See [Overlap-Aware Alignment Improvements](../developer/backchannel-aware-alignment.md)
for the design proposals and honest impact estimates. A complementary
unimplemented "trouble-window" approach would preserve existing
timing during re-runs on hand-edited files; today, that workflow is
covered by `align --before` (incremental alignment that reuses
unchanged utterances).

## Known limitations

- **Short utterances can lack usable timing.** Frame resolution and engine
  behavior can leave a brief backchannel or interjection untimed. The earlier
  claim of a universal 200 ms recovery limit is not established by the checks
  documented here. Missing localization is reported without a guessed window.
- **Supplied or recovered placement can still be wrong.** Proportional placement
  is removed, but supplied bullets and ASR correspondence remain fallible.
  Positive intervals, CHAT validation and complete timing coverage do not
  independently establish acoustic accuracy.
- **Empty audio windows leave words unaligned.** A very short window or one
  outside the recording can produce no PCM frames. The prepared-audio extractor
  returns `EmptyAudioSegment`, and the group is skipped with all-`None` timings.
  Review the window and original recording before changing timing. Keep the
  words untimed when no source-supported correction is available.
- **The start-order plan can over-count backchannels.** The plan that picks
  which out-of-order starts to strip can count a `+<` backchannel as kept
  that the file-order step then strips, when an in-order start between two
  chain starts is accepted after all (see "Which starts are accepted" above
  for the worked example). The result is never worse than the earlier greedy
  rule; correctly ordered turns are never stripped to match the plan.
- **Same-speaker overlap windows can lose timing.** If two utterances
  from the same speaker overlap (E704), `strip_e704_same_speaker_overlaps()`
  drops the earlier one's timing rather than emit a contradiction.
  The later utterance keeps its timing.
