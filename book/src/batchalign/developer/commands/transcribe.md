# transcribe: Developer Reference

**Status:** Current
**Last updated:** 2026-11-05 19:37 EST

Implementation guide for the `transcribe` command. For user-facing
documentation, see [User Guide: transcribe](../../user-guide/commands/transcribe.md).

---

## Implementation map

| Layer | Location | Responsibility |
|-------|----------|----------------|
| CLI args | `crates/batchalign/src/cli/args/commands.rs`: `TranscribeArgs` | Typed ASR and speaker engines, diarization, lang, num-speakers, speaker roster (read by `cli/speaker_roster.rs`) |
| Options builder | `crates/batchalign/src/cli/args/options.rs:195-243` (inline dispatch) | Maps `TranscribeArgs` → `CommandOptions::Transcribe(TranscribeOptions)` |
| Catalog entry | `crates/batchalign/src/recipe_runner/catalog.rs` | the `CatalogEntry` for `transcribe` |
| Stage recipe | `crates/batchalign/src/recipe_runner/recipes.rs` | `TRANSCRIBE_RECIPE` |
| Pipeline orchestration | `crates/batchalign/src/pipeline/transcribe.rs`: `run_transcribe_pipeline()` | ASR, optional dedicated diarization, post-process, speaker projection, pre-CHAT utseg, CHAT assembly, optional morphotag, serialize |
| Per-file dispatch | `crates/batchalign/src/runner/dispatch/transcribe_pipeline.rs` | Concurrent file orchestration bounded by semaphore |
| ASR post-processing | `crates/batchalign-transform/src/asr_postprocess/mod.rs` | 8 stages: compound merge, MWT split, number expand, Cantonese norm, long-turn split, retokenization, disfluency, retrace detection |
| Pre-CHAT utterance segmentation | `crates/batchalign/src/pipeline/transcribe/preprocessing.rs`: `process_asr_with_prechat_segmentation()` | Runs for eng/cmn/zho/yue when enabled: admitted BERT evidence and selected policy applied to prepared chunks before `build_chat` |
| CHAT assembly | `crates/batchalign-transform/src/build_chat/mod.rs:41`: `build_chat()` | Assembles `ChatFile` AST from `TranscriptDescription` (typed bridge) |
| Speaker projection | `crates/batchalign/src/chat_ops/speaker/projection.rs`: `project_speakers_onto_chunks()` | Returns source-bound observations; explicit best-effort admission permits extraction together with retained evidence |
| CHAT assembly stage | `crates/batchalign/src/pipeline/transcribe/assembly.rs` | Retains producer-derived speaker caveats and admits the typed document |
| Speaker evidence cache | `crates/batchalign/src/transcribe/evidence_cache.rs` | Separate raw/derived identities and envelopes, per-key lease, typed miss authorization, durable commits, fakeable inference boundary |
| Shared speaker operation | `crates/batchalign/src/transcribe/infer.rs`: `resolve_speaker_evidence_for_audio()` | Constructs the exact request/model identity and owns cache-or-infer resolution for both integrated `transcribe` and standalone `diarize` |
| Standalone dispatch plan | `crates/batchalign/src/runner/dispatch/plan.rs`: `MediaAnalysisDispatchPlan::Diarize` | Carries an already-resolved backend, optional expected count, and cache policy; execution cannot invent or change them |
| Speaker plan | `crates/batchalign/src/transcribe/types.rs`: `SpeakerPlan`, `SpeakerCount`, `SpeakerSeparation` | `SpeakerCount::admit` (`Known(NonZeroU8)` or `Auto`) and `SpeakerPlan::admit` run once at submission and again at dispatch, against the pair (separation, count): a dedicated diarizer with a count of one is refused; with a dedicated diarizer the recognizer is asked for no separation of its own (`NotRequested`) whatever the count, since the dedicated engine's labels replace the recognizer's and that engine infers an `Auto` count; `Auto` is refused only by a recognizer that is the run's one speaker engine and whose integrated diarization must be given the count (`AsrBackendV2::separates_speakers`, the one table). The plan carries the derived `ProviderDiarizationV2` the worker request is handed; the ASR plan holds no count |
| Same-job turn retention | `crates/batchalign/src/runner/debug_dumper.rs`: `dump_speaker_turns()` | When `--debug-dir` is set, writes the exact dedicated turns used by transcribe or returns a typed failure |
| Canonical turns schema | `crates/batchalign/src/runner/dispatch/diarize_turns.rs` | Serializes chatter-compatible turns with backend-derived provenance |
| ASR worker IPC | `batchalign/inference/asr.py` | Python-hosted ASR engines; Rev is Rust-owned |
| Raw Rev evidence cache | `crates/batchalign/src/revai/evidence_cache.rs` | Provider-media identity, exact transcript JSON or typed legacy envelope, miss authorization (submit, or resume a recorded unfinished job), durable commit, pending-job record, fakeable Rev boundary |
| Rev job wait | `crates/batchalign/src/revai/poll.rs` | Typestate `SubmittedJob -> Polling -> PollEnd`: a `PollPolicy` (deadline, transient budget, interval schedule) is the only way to start a wait; a transient poll failure consumes budget, a terminal one ends the wait, and an unfinished job comes back by name (`Awaited::Unfinished`) for the cache to record. Failure verdicts come from `RevAiError::classify`, the client's one table. Tested at the socket against `revai/scripted_server.rs` with a virtual clock |
| Speaker worker IPC | `batchalign/inference/speaker.py`: `infer_speaker_prepared_audio()` | Exhaustive dispatch over pyannoteAI and local Pyannote, returning a backend-specific evidence variant |
| Local Pyannote graph | `batchalign/inference/local_pyannote_model.json` + `pyannote_local.py` | One validated manifest pins the pipeline, segmentation, and embedding commits; Rust hashes the same manifest into the evidence revision |
| pyannoteAI adapter | `batchalign/inference/pyannote_ai.py` | Typed prepare, upload, submit, complete lifecycle for exclusive diarization with the provider keys the executor passes, merged into the request body unchanged (built in Rust: Precision-3 asks for turn-level confidence and the frame-level scores, Precision-2 for neither) |

---

## Taiwanese Qwen route

For `nan`, transcription retains ASR punctuation and speaker boundaries through
the private `SegmentationRoute::AsrBoundaries` variant inside
`TranscribeSegmentation`.
It does not run a Mandarin boundary model. The diagram below shows the general
model-backed path; the native route bypasses text-model utterance segmentation.
See [Qwen Recognition States and Timing](../qwen-recognition.md) for the worker
loading transition, exact punctuation/alignment pairing and regression map.

## Current evidence-to-CHAT topology

This diagram is the whole transcribe path after the v0.3 evidence work. It
separates evidence acquisition from deterministic local projection and makes
the two utterance-segmentation passes visible. Dashed arrows are retained
research/debug artifacts, not CHAT dependent tiers.

```mermaid
flowchart LR
    MEDIA["Inference media"]
    ROUTE{"Execution source"}
    REV["Rev request identity<br/>raw cache / authorized provider call"]
    OTHER["Non-Rev ASR worker"]
    REPLAY["Fingerprint-admitted legacy<br/>projected replay"]
    ASR["Typed AsrResponse"]
    SPKQ{"Dedicated diarization?"}
    SPK["Speaker request identity<br/>raw cache / authorized inference"]
    TURNS["Validated exact turns"]
    PROJ["Project speakers onto<br/>timed ASR words"]
    PREP["Deterministic ASR cleanup<br/>and prepared chunks"]
    PREUT["Pre-CHAT boundary model<br/>+ selected policy"]
    CHAT["Build CHAT AST<br/>(always with %wor where timed)"]
    POSTUT["Optional post-CHAT utseg<br/>+ independently selected policy"]
    MOR["Optional morphosyntax"]
    WOR{"--wor?"}
    STRIP["Remove %wor tiers,<br/>judge again"]
    OUT["Validated final CHAT"]
    RAWE["Raw Rev causal evidence"]
    SPKE["Raw/derived speaker<br/>causal evidence"]
    UTE["Pre/post-CHAT utseg<br/>evidence + local receipts"]
    RUN["Replay/run receipt"]

    MEDIA --> ROUTE
    ROUTE -->|"live Rev"| REV --> ASR
    ROUTE -->|"live other ASR"| OTHER --> ASR
    ROUTE -->|"offline replay"| REPLAY --> ASR
    ASR --> SPKQ
    SPKQ -->|"yes, live"| SPK --> TURNS
    SPKQ -->|"yes, replay"| TURNS
    SPKQ -->|"no"| PREP
    TURNS --> PROJ
    ASR --> PREP --> PROJ --> PREUT --> CHAT --> POSTUT --> MOR --> WOR
    WOR -->|"yes"| OUT
    WOR -->|"no (default)"| STRIP --> OUT
    REV -.-> RAWE
    SPK -.-> SPKE
    TURNS -.-> SPKE
    PREUT -.-> UTE
    POSTUT -.-> UTE
    REPLAY -.-> RUN
    OUT -.-> RUN
```

Disabled optional stages are identity edges: without dedicated turns, speaker
projection preserves the ASR chunks; without utseg, the prepared chunks go
directly to CHAT construction; without morphosyntax, post-CHAT output goes to
final validation. A replay state carries no Rev or speaker inference
capability, so reaching either paid boundary requires an explicit exhaustive
match change.

### Word timing: built always, written on request

The CHAT builder (`build_chat::build_word_utterance`) writes a `%wor` tier on
every utterance whose words the recognizer timed, and takes no option to do
otherwise. `--wor` decides only what the written file keeps:
`TranscribeOptions::wor` is a `WorTierPolicy`, read once, in
`transcribe_output`, which calls `ProducedOutput::without_word_tiers` for
`Omit`. That removes every `%wor` tier and judges the document again, so the
file's findings are those of the file as written, and the donor evidence is
drawn from that same file.

The order matters because post-CHAT utterance segmentation times each piece of
a split utterance from that utterance's `%wor` partition, and gives a piece no
bullet rather than invent one when there is none. Until 2026-12-09 one bool
(`write_wor`) decided both whether the builder wrote `%wor` and whether the
file kept it, so a run without `--wor` had no word times when it split, and
the split pieces came out untimed (measured on three cached recordings: 28 of
853 utterances untimed without `--wor`, none with it). Do not reintroduce an
option on the builder: a later stage that needs word times cannot know whether
it would have been set.

### Word speaker assignments: explicit best-effort admission

`SpeakerProjection` owns prepared chunks and their observations; it has no
public chunk field or unchecked parts constructor. Extraction consumes explicit
`BestEffortWithReviewEvidenceV1` admission. Pipeline states `Postprocessed`,
`ChatReady` and the completed pipeline retain a required outcome: `AsrOnly`
when no dedicated operation ran, or admitted dedicated evidence. Empty dedicated
evidence is not `AsrOnly`: it retains the ASR coordinates explicitly.

The acoustic choices are unchanged: greatest accumulated overlap per label,
lexical-label overlap ties, nearest-segment gap fallback (original segment order
for ties), preceding then following assignment for untimed or invalid intervals,
and first lexical label if a chunk has no resolved word. These are policies,
not proof of speaker accuracy. No strict refusal policy is implied by admission.

With `--debug-dir`, `<stem>_speaker_projection.json` is an atomic, required
native debug artifact. Failure to retain requested evidence refuses the
postprocessing transition. This artifact is separate from `_speaker_evidence.json`
(model/cache lineage) and `.turns.json` (diarization intervals). Live transcription and admitted offline replay use the same
projection producer.

Its schema version is **2**:

| Field | Meaning |
| --- | --- |
| `policy` | `best_effort_with_review_evidence_v1`; explicitly admits the current assignment choices with caveats |
| `needs_review` | Derived from assignments; true if any token slot is not supported by overlap with exactly one label |
| `summary` | Derived counts: `words`, `directly_supported`, `contested`, `inferred`, `defaulted`, `retained_asr` |
| `evidence.input_chunks_blake3` | Domain-separated fingerprint of exact prepared chunks, ASR indices, text, timing presence/values and word kinds |
| `evidence.preparation_revision` | Rules that produced the prepared token stream. Older receipts predate this field. |
| `evidence.segments_blake3` | Domain-separated fingerprint of the exact ordered admitted intervals and model labels |
| `evidence.speaker_boundaries` | Chunk boundaries introduced by a change of projected speaker |
| `evidence.assignments[]` | One record per original prepared token slot, before speaker/utterance splitting |

An assignment carries `source: {chunk, word}` (zero-based prepared-input address),
`coordinate: {space, index}` (`asr` or `diarization`), and tagged `timing` and
`basis` observations. Timing distinguishes `not_observed`, `untimed`,
`invalid_interval`, `gap` (segment ordinal and distance) and `overlap` (number
of positive labels, number of tied winners and winning accumulated milliseconds).
Each `overlap` carries `labels[]`, ordered by `diarization_index`. Each label
has `total_overlap_ms` and its contributing `segments[]`, in original input
order. Each contribution records the zero-based `segment` ordinal, the
intersection's `start_ms` on the recording clock and its positive
`overlap_ms` duration. The end is `start_ms + overlap_ms`. Ordinals are into
the ordered input bound by `evidence.segments_blake3`, after speaker
evidence normalization. They are not ordinals in the original provider reply
or the grouped `.turns.json` artifact. The totals sum the individual intersections, including any coincident time in distinct segments.
Gap records keep the nearest original ordinal and distance.
Basis distinguishes `direct_overlap`, `nearest_segment`, `previous_word`,
`following_word`, `first_label_default` and `retained_asr`. A neighbor witness
points directly to a timed assignment in the same prepared chunk and to
the same diarization track. `previous_word` points to an earlier source
token and `following_word` to a later one. Direct overlap and nearest-segment
fallback can both supply a witness, with their original support preserved.
Inherited and default assignments cannot supply a witness. A contested
winner remains contested even if its overlap is greater than every alternative.
The same pass measures gaps and intersections. The first positive intersection
moves the token into an overlap-only selection state, so gap candidates cannot
replace it. The observation and selected coordinate move together into the
prepared-token record.

Projection visits tokens in prepared-input order. Before the first timed
assignment it holds only the unresolved prefix's addresses and timing reasons.
The prefix's words already occupy the first output run. Once a timed witness is
available, subsequent words go directly into the output run and evidence
ledger. An inherited assignment carries the timed witness and cannot issue a
new one. The producer records each outcome and updates its counts in the same
operation, so logs, CHAT warnings and receipt writers share those counts.

```mermaid
flowchart TD
    Start["Prepared chunk"] --> Prefix["Buffer unresolved prefix evidence"]
    Prefix -->|First timed assignment| Active["Emit prefix with following witness and retain timed witness"]
    Prefix -->|Chunk ends with no timed assignment| Default["Emit prefix with first-label fallback"]
    Active -->|New timed assignment| Active
    Active -->|Unresolved token| Inherit["Emit token with preceding timed witness"]
    Inherit --> Active
    Active -->|Chunk ends| Output["Projected words and counted assignment evidence"]
    Default --> Output
```

The coordinate, timing support and basis on the wire come from one assignment
variant. The standalone projection and donor receipt retain their schema
versions.

Counts include punctuation and other untimed slots: they are **not lexical
accuracy percentages**. An inherited punctuation assignment therefore also
requires review. When review is needed, CHAT receives a derived `@Comment`
warning even without debug output. Complete CHAT construction admission still
certifies structure, not acoustic correctness or named-person identity.

The contracts retain historical assignment choices, source fingerprint changes,
wire summary derivation, full offline replay and a deterministic evidence-write
failure. No sleeps, live model downloads or clock-dependent assertions are
needed for these boundary tests.

Transcribe boxes its stage futures and the recognition-to-output continuation at
the live and replay entry points. The bounded-stack replay fixture checks the
actual polling path on a 512 KiB thread.

### Fresh transcribe donor receipt

`transcribe --debug-dir` publishes `*_transcribe_donor.json` (schema 3)
after the primary CHAT writer has settled its destinations. The debug route
takes a private file-backed snapshot and hashes the same stream it copies.
Audio preparation and inference use that snapshot. Ordinary transcription
does not take the extra snapshot or collect PCM digests.

```mermaid
flowchart TD
    Supplied["Supplied recording"] --> Snapshot["Owned recording snapshot and BLAKE3"]
    Snapshot --> Inference["ASR and optional dedicated diarization"]
    Inference --> Prepared["Prepared tokens with source addresses"]
    Prepared --> Timed{"Observe each timed token against the ordered segments"}
    Timed -->|Positive intersection| Overlap["Group measured intersections by diarization label"]
    Timed -->|No positive intersection| Gap["Keep nearest original segment and distance"]
    Overlap --> Projection["Carry selections and resolve unscored tokens from timed witnesses or the default"]
    Gap --> Projection
    Projection --> Rewrite["Split chunks and join abbreviations"]
    Rewrite --> Emit["Emit CHAT words with token ancestry and the selected speaker index"]
    Emit --> Slots["Project lexical slots and speaker codes from the final CHAT model"]
    Slots --> Publication{"Writer records disposition for each destination"}
    Publication -->|Written current or retained exact| Verify["Check projected speaker codes against the exact render"]
    Verify -->|Match| Receipt["Publish receipt bound to the render's BLAKE3"]
    Verify -->|Mismatch| Refuse["Report receipt failure"]
    Publication -->|Retained different| Unavailable["Destination has no current receipt binding"]
```

| Field | Wire contract |
| --- | --- |
| `supplied_recording_blake3` | Lowercase BLAKE3 hex of the full submitted recording snapshot, before any container conversion or provider presentation. |
| `output.current_chat_blake3` | Lowercase BLAKE3 hex of the exact judged CHAT render, including its processing stamps. A destination is eligible only when its `output.primary` or `output.staged` disposition is `written_current` or `retained_exact`. `retained_different` means that destination has no binding for the current run. A single destination reports the same disposition in both roles. |
| `ba3_build`, `asr`, `rev`, `speaker_producer` | Build, effective ASR identity, and existing producer/request traces as available. Rev's `provider_transcript_blake3` hashes exact retained provider JSON when available. The original observations and the current cache outcomes have separate fields. |
| `position_units`, `asr_audio` | Assignment intervals and gaps use milliseconds. The prepared PCM record, where available, carries BLAKE3 of exactly the raw PCM view submitted to the worker or passed to native Whisper, plus format, channel count, sample rate in Hz, frame count and byte length. Worker-owned decode and hosted decode are explicitly unobserved. |
| `speaker_producer.producer.invocation.prepared_pcm` | Same PCM clock and digest for the audio passed to the dedicated speaker worker, when retained by its original inference. This is the worker input, even if it later calls a hosted service. Earlier cache rows and runs without capture can lack this field. |
| `slots[]` | Zero-based main-tier utterance index and zero-based word index within that utterance, in CHAT model traversal order. Count words inside retraces, including their original word in replacements, and exclude separators and terminators. The coordinates are independent of `%wor`. A slot has `one_to_one` with one local `source`, `many_to_one` with ordered `sources`, or `no_correspondence`. One source can contribute to more than one written slot. |
| `utterance_speakers[]` | One row per final main tier in write order. Each row contains the same zero-based `utterance` coordinate used by `slots[]`, the exact `speaker_code` without the CHAT tier delimiters, and `source`. An observed source has `{"kind":"observed","coordinate":{"space":"diarization","index":0}}` (or `"space":"asr"`). If no carried index survives, source is `{"kind":"unobserved"}`. If surviving words carry different source coordinates, source is `{"kind":"conflicting"}`. |
| `speaker_projection` | The original admitted speaker projection when performed. Join slot contributors to `evidence.assignments[]` by exact `{chunk, word}`. Each observation keeps its original support and fallback, including neighbor witnesses. A join supplies no aggregate speaker assignment. |
| `withheld_standalone_hyphens[]` | Optional observations with zero-based `monologue` and `element`, original `raw` text, and nullable `start_s` and `end_s` in seconds. The positions identify the input to lexical preparation. On windowed Whisper, these are elements of the reconciled response. The observations supply no written word slots. |
| `whisper_window_seams[]` | Optional review evidence from fresh Whisper reconciliation. Each record has `seam_ms` and `support`. A `tracked` record has the dropped raw `{window, span}`, a `selected_anchor` and `other_compatible` observations, each carrying the raw address and zero-based `response_token`. A retained observation's `mapping` is `written_main_words` with one or more `descendants` in the same coordinates as `slots[]`, or `no_surviving_main_word`. A seam without recorded correspondence has `support: unlocalized` and the original `dropped_from_window`. |

Verify a destination's disposition and both byte digests before joining slots.
A retained file with differing bytes cannot acquire a new binding even when
the difference is confined to processing provenance. Reruns that replay
provider evidence can produce a new output binding with the original observation
identity. An observed utterance coordinate records the producer's selection
and can differ from the numeric suffix of the written code. Word-level
support, including contested overlap and fallback, still comes from the
prepared-token observations. An inherited witness names a timed assignment
in the same prepared chunk, in the recorded direction. Direct overlap and
nearest-segment fallback can supply that witness, and they retain their
distinct kinds. Inheritance and defaults cannot supply witnesses.

Schema 1 receipts retain the slot contract. Schema 2 adds
`utterance_speakers[]`. Schema 3 preserves those fields and uses the
schema-2 speaker projection. The earlier nested projection schema supplies
aggregate overlap counts. Consumers need schema 3 to read the individual
label and segment contributions.

The selected seam anchor supplies the review interval. The other compatible
observations remain possible matches. One observation can lead to several
written words, and several observations can lead to the same word. A receipt
without seam evidence supplies no correspondence. The recorded coordinates
refer to main-tier words, including untimed words. Locating a corresponding
`%wor` word requires separate corroboration.

The authored Whisper seam writer journey checks both output modes against the
same recognition. Two same-time seam events reference A/B and B/C among
three `go` words. Both display in the same generated `%com` while the shortfall
and receipt retain separate events. The timed export corroborates all three
intervals at the same main-tier addresses as the export without `%wor`. When
`BA3_DONOR_FIXTURE_DIR` is set for the test, it writes each CHAT, WAV, and receipt
under `whisper-seam-wor/` or `whisper-seam/`.

The authored `fbi_rev.json` and
`rev_cold_and_replayed_transcribe_bind_the_fbi_donor_receipt` journey exercise
the real writer, with a mock Rev response and speaker inference. The first
written slot is `FBI`. It joins three prepared addresses with contested overlap,
nearest-segment fallback and direct single-speaker overlap, respectively.
For `F`, index 0 has 90 ms across projection segments 0 and 2, and index 1 has
60 ms from segment 1. `B` is 40 ms from original segment 3.
The same fixture writes `*PAR7:` for diarization index 0 and `*PAR3:` for
index 1 on both runs. It verifies exact recording and CHAT hashes, older
retained CHAT, and the separate untimed `today` slot that inherits from `I`.

To export the authored writer fixture for consumer testing, set
`BA3_DONOR_FIXTURE_DIR` to an existing empty output directory and run
`cargo test --locked -p batchalign --lib rev_cold_and_replayed_transcribe_bind_the_fbi_donor_receipt`
with FFmpeg on `PATH`. The export includes `sample.wav`, each run's
`.cha` and `.json` pair and ordered `-segments.json` input, along with
the `other.wav` and `retained-different.cha` rejection controls.

---

### Reprojecting retained English Whisper words

`batchalign3 eval transcribe-replay reproject-whisper` is a model-free
reprojection of a previously written English stock Whisper result. It
uses the exact submitted recording, source CHAT and its schema-3 donor
receipt, the saved ASR response, and a SQLite speaker cache with a prior
Precision-2 donor receipt or its saved `speaker_producer` object. The output
directory is new. It contains the reprojected CHAT and the donor receipt
from the same writer.

```text
batchalign3 eval transcribe-replay reproject-whisper \
  --media recording.mp3 \
  --source-chat original.cha --source-receipt original_transcribe_donor.json \
  --asr-response recording_asr_response.json \
  --speaker-cache cache.db --speaker-witness precision2_speaker_trace.json \
  --output reprojected
```

Omit `--num-speakers` when the retained Precision-2 request estimated the
count. Give the original requested count when the cache was populated
with a fixed count. Export the entire `speaker_producer` object when using
a saved trace. BA3 reads the cache without an inference permit.

The default, `--speaker-evidence producer-witnessed`, matches the saved
request, producer and ordered turn digest. It can use a validated derived
row or normalize a retained raw row in memory.

For historical traces with an `unrecorded` producer, explicitly select
`--speaker-evidence comparison-only-legacy-turns`. This requires both
rows under the recorded request. The derived turns and the independently
normalized raw turns must both match the prior ordered segment digest.
The receipt records `speaker_qualification: verified_legacy_turns_comparison_only`
and retains the historical producer as `unrecorded`. These artifacts can
compare timing and assignment. A job ID present in the current raw cache
does not establish its historical producer binding or speaker identity.

For an explicitly approved legacy comparison, use
`--clip-terminal-speaker-turn ORDINAL` with the zero-based ordinal of the
archived final turn. BA3 checks both original cache rows against the witness
before changing the projection. The named turn must extend beyond the
enclosing clock millisecond and leave a positive interval when its end is
clipped to the last whole millisecond inside the exact PCM clock. Earlier
turns must fit the clock. A wholly outside turn, a wrong ordinal, or an
overrun on any earlier turn causes refusal.

`whisper_replay.terminal_speaker_turn_clip` records the original ordinal
and intervals plus the archived and projected ordered-turn BLAKE3 digests.
Both digests use the segment digest revision in `speaker_producer`. That
earlier trace still identifies the unchanged archived turn population.
The comparison does not write the cache or change the earlier donor.

```mermaid
flowchart TD
    Recording["Capture and hash exact submitted recording"] --> Container["Admit the observed container"]
    Container --> Native["Use the captured audio"]
    Container --> Conversion["Regenerate or capture the retained intermediate WAV"]
    Native --> Prepare["Match Whisper PCM and clock"]
    Conversion --> Prepare
    Native --> Request["Match the historical speaker request and input digest"]
    Conversion --> Request
    Witness["Earlier Precision-2 receipt or trace"] --> Request
    Request --> Strict["Match historical producer and turns"]
    Request --> Legacy["Match legacy derived turns and independently normalized raw turns"]
    Words["Prepare timed words under the receipt's revision"] --> Digest["Match ordered prepared-word digest"]
    Authority["Match exact captures against correction authority"] --> Words
    Prepare --> Write["Project speakers and bind exact CHAT bytes"]
    Digest --> Unchanged["Carry historical words into unchanged replay"]
    Unchanged --> Write
    Digest --> Correct["Apply the named lexical repairs to approved captures"]
    Correct --> Lineage["Bind changed words and timing to the captured pieces"]
    Lineage --> Write
    Strict --> Write
    Legacy --> Clock["Verify the clock or clip the explicitly named final turn"]
    Clock --> Write
```

The new receipt labels its `whisper_replay` qualification
`verified_prepared_words`. It carries the earlier writer's build,
receipt digest, CHAT digest, and prepared-word digest, plus the earlier
Precision-2 witness kind and digest. The observed
Whisper model and actual source PCM evidence follow it into the new
writer. The former worker invocation is recorded as `unrecorded` because
the prior receipt did not bind that ID or the debug response bytes.
Unbound diagnostics from the saved dump are excluded from this replay.
The current writer records its own build, exact output digest and
speaker projection evidence, including competing tracks and fallback
assignments.

Replay uses the same observed-container route as managed transcribe.
WAV and MP3 can pass through. An MP4 uses a temporary WAV without publishing
a conversion cache entry. If the current conversion cannot reproduce the
previous WAV bytes or prepared PCM, pass `--retained-wav original-conversion.wav`
along with the exact original MP4 as `--media`. BA3 verifies that the source
requires conversion, captures the retained WAV read-only, and independently
matches its bytes to the historical speaker request and its decoded PCM to
the Whisper receipt. A matching PCM digest alone cannot satisfy the speaker
request. The receipt records the converted WAV digest and whether BA3
regenerated or retained it.

A receipt with no `preparation_revision` uses the historical preparation
rules. Receipts that name a preparation revision replay under that revision.
Fresh speaker projection receipts record `standalone_hyphen_v5`.
Unchanged replay matches the original prepared-input digest, including any
numeric and standalone hyphen observations collected by that revision. Historical words can
still produce a diagnosed transcript. Replay omits optional text models.

#### Corrected comparison from an approved capture

Add `--correction-authority FILE` to produce a separate comparison from an
explicitly authorized saved response. The JSON object must have
`correction_authority.sources` containing an array of records. Each record
provides all four identities for one approved input:

| Field | Scope |
| --- | --- |
| `historical_chat_sha256` | Exact source CHAT bytes |
| `original_writer_receipt_sha256` | Exact source donor receipt bytes |
| `retained_asr_response_sha256` | Exact saved ASR response bytes, including its JSON serialization |
| `historical_prepared_words_blake3` | Ordered prepared-word digest in the original writer receipt |

The authority file is supplied by the operator. Keep it with the comparison's
evidence. BA3 checks for one matching record, then verifies the historical
prepared words under the revision that wrote them. Only then can it apply
the Unicode ellipsis and leading-hyphen repairs under `lexical_hyphens_v2`.
Both preparations share the ordered normalized pieces from before the
lexical split. A different capture can reproduce the old prepared-word
digest while changing timing that the old rules discarded. The exact
capture check prevents it from supplying corrected timing.

The receipt labels this route
`comparison_corrected_from_captured_response`. It keeps the historical
preparation revision and digest in `whisper_replay` and records the new
revision and digest in `speaker_projection.evidence`. Its
`whisper_replay.lexical_correction` records the SHA-256 of the authority
file and captured response, the corrected BLAKE3 digest, and a ledger of
changed groups. Each group names the repair and identifies its normalized
pre-split pieces by zero-based address. It lists the historical and
corrected prepared coordinates, text, and optional start and end times in
milliseconds. Those coordinates are pairs of chunk and word indices. Use
the written slot's source records to join the pieces that survived CHAT
construction, including slots with no emitted word timing. A prepared mark
or fragment can remain in the ledger even when no written slot refers to
it. Its captured timing stays evidence about that piece.

Timing in the ledger is marked `derived_from_capture`. The original
worker invocation remains `unrecorded`. The writer binds the new receipt
to the new CHAT. The original recording, CHAT, receipt, and response
stay available as captured evidence. Use the same speaker and media
qualification options as for unchanged replay. The correction cannot
change the diarization clock policy or authenticate ancillary seam
diagnostics, and its CHAT can still have construction diagnostics.

## ASR post-processing chain

All ASR post-processing runs in Rust (`crates/batchalign-transform/src/asr_postprocess/`). The pipeline is deterministic and language-aware.

### English numeric observations

For single-language English, `numeric_observations_v3` and later revisions
classify a whole leading-hyphen number or apostrophe-number shape before
boundary-quote cleanup. Its raw input identifies the monologue and element by zero-based
ordinals and retains the exact token and each observed position in seconds.
A preceding plain cardinal is context only when it is the immediately
preceding element in the same monologue and the two admitted positive
intervals share their observed boundary. Missing timing, a gap, an overlap,
or an intervening element leaves the marked token standalone.

An intact provider token such as `12-34` can use the existing number reader.
Separate elements such as `12` and `-34.` retain their own clocks and an
unresolved relation. An apostrophe, digits and straight double quote carry
the potential measurement notation. The standalone and adjoining forms are
distinct observations. The display word can omit the straight quote
because the original character remains in the source observation. The
sentence mark is handled separately and contributes no lexical timing.
The numeric fragment is held for review, so later number expansion cannot
supply a guessed reading. Normal cardinal, decade and compound readings
still use the existing generator.

```mermaid
flowchart TD
    Elements["Ordered ASR elements and optional times"] --> Classify["Classify before quote cleanup"]
    Classify --> Ordinary["Ordinary lexical pieces"]
    Ordinary --> Expand["Use the existing number reader"]
    Classify --> Marked["Admit unresolved marked digits"]
    Marked --> Context["Carry original marks, component times and numeric context"]
    Marked --> Review["Carry a review word and a separate sentence mark"]
    Expand --> Build["Prepare and write CHAT"]
    Review --> Build
    Context --> Build
    Context --> Fingerprint["Bind observations to the dedicated speaker input"]
    Build --> Receipt["Bind optional donor receipt to written CHAT bytes"]
    Fingerprint --> Receipt
```

Opening `@Comment` lines display these observations even without a debug
directory. The CHAT still reports unresolved word forms as construction
findings. A donor receipt adds `unresolved_numeric_observations` in raw ASR
order. Those coordinates address the source elements, while the receipt's
word slots address the final written CHAT. The original preparation
fingerprint includes the numeric evidence when present. A replay that
changes raw marks while reproducing the same review spelling therefore
fails admission. Authorized lexical-only corrections still use
`lexical_hyphens_v2`.

### Quoted sentence endings

`quoted_sentence_end_v4` recognizes a final ASCII apostrophe immediately
after a period, question mark, or exclamation mark in the same ASR element
as the preceding lexical material. For example, `Q.'` supplies the letter
and a period. The closing mark creates no lexical piece. The letter keeps
the full observed interval and the period is untimed. A contraction,
elision, or possessive stays in the lexical path. The rule also leaves an
apostrophe in a separate element for ordinary processing. Earlier prepared
word fingerprints replay under their recorded scanner.

### Standalone hyphens and generated comments

`standalone_hyphen_v5` admits a recognizer element containing just the ASCII
hyphen as source punctuation. The supplied spelling, element address and
optional times enter `withheld_standalone_hyphens` and an opening `@Comment`.
The boundary stays in order through text normalization. It closes any pending
lexical predecessor before the next fragment and allocates no word, timing
or sentence terminator. Neighboring lexical intervals keep their own bounds.
Older preparations use their recorded revision and digest domain.

The CHAT writer admits at most one generated `%com` per spoken utterance.
Display puts dropped-token messages first and seam messages second, in each
list's original order. Both lists remain separate records, and one seam's
word lineage can overlap another's. If no main
tier survives, the records appear as speaker-attributed `@Comment` lines.

### 8-stage pipeline

```mermaid
flowchart LR
    Raw["Raw ASR token and timing"] -->|Standalone ASCII hyphen| Barrier["Keep a fragment-join boundary"]
    Raw -->|Other element| Split["Separate words from marks"]
    Barrier --> Source["Retain the original source position and optional times"]
    Barrier --> Hyphens
    Source --> Prepared
    Source --> Header["Write an opening comment"]
    Header --> Write
    Split --> Words["Interpolate lexical timing"]
    Split --> Quote["Admit a closing apostrophe after a sentence mark"]
    Quote --> Mark["Carry an untimed ellipsis or observed terminator"]
    Split --> Mark
    Words --> Hyphens["Admit lexical joins at shared timing boundaries"]
    Mark --> Hyphens
    Hyphens --> Prepared["Prepare and fingerprint the ordered speaker input"]
    Prepared --> Write["Project speakers and build CHAT"]
    Reviews["Dropped-token and seam records"] --> Write
    Write --> Comments["Admit one generated comment tier per utterance"]
    Write --> Receipt["Bind individual observations to the written CHAT"]
```

The prepared-input digest covers the normalized pieces, their timing and
any admitted source observations before speaker projection. Changing this
preparation can change the
digest and addresses of affected chunks. The earlier donor receipt
identifies its original BA3 build and original digest.

```mermaid
flowchart LR
    source["Ordered recognizer elements"] --> walk["Walk once with one-element lookahead"]
    walk -->|Unchanged| original["Borrow original element and its position"]
    walk -->|Admitted timed pair| merged["Own the compound covering both positions"]
    original --> review["Apply the revision's source review"]
    review --> extraction["Emit timed lexical input or a join barrier"]
    merged --> extraction
    tracked["Sparse response observations"] --> extraction
    extraction --> script["Normalize the monologue and split lexical words"]
```

1. **Compound merging**: rejoin compound words split by ASR
   - One English list (`data/compounds.json`, 3,584 pairs); the merged word
     is timed from the first word's start to the second word's end, and a
     pair with an untimed word is kept as two words
   - The compound walk emits either a borrowed original element with its
     raw position or one timed pair covering two original positions. The
     pair carries its admitted millisecond interval into lexical extraction.
     Only the diagnostic snapshot projects that interval back to seconds. Lexical
     extraction consumes each piece in order. Only an original element can
     supply a verbatim numeric or punctuation observation. Sparse Whisper
     lineage follows all covered response positions through the same walk.
   - Diagnostic snapshots can retain the intermediate compound output before
     lexical cleanup. Ordinary preparation needs no intermediate copy.

2. **Han-script normalization** (`yue`: simplified→HK traditional + domain replacements; `nan`: simplified→Taiwan traditional)
   - One pass over the whole monologue, before anything splits it: the engines
     report one word per Han character, so a two-character replacement has to
     see both, and each word then gets back exactly its own characters
   - Uses the `ferrous-opencc` crate + the 31-entry replacement table
   - Implemented: `han_script::HanScriptNormalization::admit`, the only route
     to normalized text, applied by `prepare_words_pre_expansion()`
   - A conversion that changed the character count refuses the file rather than
     re-cutting words away from their timings

3. **Multi-word token splitting**: split tokens containing spaces, interpolate timestamps
   - Normalizes ASR outputs that glue multiple words together
   - Distributes timing proportionally by text length
   - ASCII `...` and Unicode `…` become the same untimed ending mark.
     A mark inside an ASR token separates its spoken pieces. Only their
     characters divide the original interval. An explicit CHAT `+...`
     remains an observed terminator.
   - A leading hyphen followed by letters can join an immediately preceding
     lexical piece when the two positive intervals share a millisecond
     boundary. A sentence mark clears the predecessor. Without an admitted
     join, the recognizer's fragment is written as `&+...` with its own
     prepared timing. The provider dump still holds the original spelling.

4. **Number expansion**: convert digit strings to word form
   - Cardinals, CJK numerals, English ordinals/decades, currency and
     dash-ranges: chatter's `talkbank_transform::num_words::expand_number`
     (tables at `num2lang.json` in the chatter repository)
   - Portuguese indicator ordinals and the per-language percent word:
     Batchalign's `num2text.rs`
   - **Runtime:** Pure Rust, no Python IPC. See
     [Number Expansion](../../architecture/number-expansion.md).

5. **Long-turn splitting**: chunk monologues >300 words
   - Prevents unbounded utterance lengths in downstream processing

6. **Retokenization**: punctuation-based utterance splitting
   - Splits by CHAT-legal sentence terminators (`.` `?` `!` `+...` etc.)
   - Handles long-pause splitting when ASR omits punctuation

7. **Disfluency replacement**: mark filled pauses and orthographic variants
   - Filled pauses: `"um"` → `"&-um"`, `"uh"` → `"&-uh"` (per-language wordlists)
   - Replacements: `"'cause"` → `"(be)cause"`, `"gonna"` → `"going to"` (CJK-aware)
   - Implemented: `cleanup::apply_disfluency_replacements()`

8. **N-gram retrace detection**: detect repeated n-grams, wrap in `<...> [/]` annotation
   - Identifies speaker self-corrections (rephrasings)
   - Implemented: `cleanup::apply_retrace_detection()` over shared
     `analyze_exact_retraces()` evidence

---

## Pre-CHAT utterance segmentation (lang-specific)

For **eng, cmn, zho, yue**, a BERT-based utterance segmentation model runs
**after ASR post-processing and dedicated speaker projection** but **before
CHAT assembly**:

- Implemented in `crates/batchalign/src/pipeline/transcribe.rs`:
  `process_asr_with_prechat_segmentation()`
- Called only when utterance segmentation is enabled and the resolved
  language's route is `UtsegRoute::BoundaryModel`
  (`crates/batchalign/src/utseg_route.rs`). That route answers which segmenter
  a language gets, reading availability from `UTSEG_BOUNDARY_MODELS` in
  `crates/batchalign/src/model_manifest.rs`, which is the one owner of which
  languages have a boundary model and of the revision each one is pinned to. It
  replaced a `matches!(lang.as_ref(), "eng" | "cmn" | "zho" | "yue")` here that
  was one of three copies of that set, the others being a list in
  `utseg_route.rs` and the key set of `_RESOLVER["utterance"]` in
  `batchalign/models/resolve.py`, which the worker used to decide whether to
  refuse and which no longer exists
- A language whose route is `StanzaFallback` takes the punctuation path here:
  there is no pre-CHAT Stanza segmenter, so an authorized fallback segments
  only after CHAT is built
- A language with no route at all cannot reach this function. For a resolved
  `--lang`, `TranscribeDispatchPlan::from_request` refuses the job before ASR is
  dispatched (`DispatchPlanRefusal::UtsegUnavailable`). Under `--lang auto` the
  language is unknown until ASR returns, so the same route resolution refuses
  here instead, which is as early as it can be known
- Workflow:
  1. Prepare ASR chunks (stages 1-8 above)
  2. If dedicated diarization ran, project its segments onto timed words with
     `project_speakers_onto_chunks()` and split chunks at speaker changes
  3. Call `infer_utseg_predictions_with_policy()` to get admitted per-chunk
     boundaries and retain their typed inference source, model evidence, and
     any local-policy receipt
  4. Apply `apply_prechat_segmentations()`: each chunk is analyzed for exact
     repetitions (`RetraceAnalyzedChunk::analyze`) and then cut at the
     admitted segmentation's boundaries, except inside a repetition; each
     piece carries the terminator its cut predicted
  5. When `--debug-dir` is enabled, atomically persist the versioned
     `pre_chat` evidence before it can be erased to assignments
  6. Convert to final utterances and finalize
- **Purpose:** Improve sentence boundary detection for languages with ambiguous punctuation
- For all other languages: skip pre-CHAT segmentation; use punctuation-based retokenization only

### The production two-pass topology

For a supported language, normal transcribe execution runs the utterance model
twice: once over prepared timed ASR words before CHAT construction, and once
over main-tier words after CHAT construction. `TranscribeUtsegExecution` owns
this topology as a closed state:

- `Disabled` makes neither pass reachable.
- `PreChatOnly` is reserved for an explicit offline topology experiment.
- `PreAndPostChat { pre_chat, post_chat }` is the production shape and records
  the decision policy for each pass separately.

Changing the first pass can change the contexts seen by the second. A result
from a one-pass replay is therefore not a clean measurement of a decoder
policy against production.

The pre-CHAT pass indexes its prepared requests once. Dispatch and evidence
use those same words, text and ordinals. Offline replay reconstructs its
requests with the same builder. Each pass builds a trace only when evidence
was requested and its destination is available through the enabled sink.

```mermaid
flowchart TD
    E["Retained ASR + speaker evidence"] --> C["Prepared timed chunks"]
    C --> X{"TranscribeUtsegExecution"}
    X -->|"Disabled"| H["Build CHAT"]
    X -->|"PreChatOnly<br/>offline experiment"| P1["Pre-CHAT model + policy"]
    X -->|"PreAndPostChat<br/>production"| P2["Pre-CHAT model + policy"]
    P1 --> PE1["Persist pre_chat evidence when requested"]
    PE1 --> H
    P2 --> PE2["Persist pre_chat evidence when requested"]
    PE2 --> H2["Build CHAT"]
    H2 --> Q["Post-CHAT model + independently selected policy"]
    Q --> PE3["Persist post_chat evidence when requested"]
    PE3 --> O["Final CHAT"]
    H --> O
```

`batchalign3 eval transcribe-replay run` replays retained ASR and speaker
evidence without provider inference. Its `--utseg-passes` choices are:

| Choice | Meaning |
|---|---|
| `both` | Apply the selected policy on both production passes. |
| `pre-chat-only` | Apply it before CHAT and omit the post-CHAT pass. This changes topology. |
| `policy-on-pre-chat-only` | Keep both passes; apply the selected policy only before CHAT. |
| `policy-on-post-chat-only` | Keep both passes; apply the selected policy only after CHAT. |

The last two choices isolate a policy while holding production topology and
the other pass fixed. Replay receipts record the exact pre- and post-CHAT
policies. The replay-only `--no-utseg` option disables both passes and cannot
be combined with a policy or pass selection.

Post-CHAT splitting consumes a closed `SplitMainTimingEvidence` state. A
`PartitionedWorTiers` value exists only after Chatter proves equal
policy-selected counts and canonical lexical correspondence, so a same-count
edit cannot enter the partition operation. `CompletePerChildMainTiming` then
exists only when Chatter's sequence assessment yields one complete positive
word-timing hull for every retained child; the transform assigns those hulls
to the corresponding main tiers. All other shapes become
`SplitMainTimingEvidence::ParentOnly`, which gives no child a main-tier bullet
at all. The parent bullet measures the whole parent utterance, so it is not any
one child's span: its start is where the first child began and its end is where
the last one finished, and nothing measured the boundary between them. Carrying
it onto the last child, which is what this did until 2026-09-16, presents an
unmeasured span as a measured one. The single exception is a split that kept one
child, which holds the parent's whole content and therefore does have the
parent's span; `SoleChildSpan` is that span's only constructor and admits
exactly that case. This all-or-nothing transition prevents stale or partially
timed evidence from presenting a mixture of measured and guessed child spans as
if they had the same status.

---

## Worker IPC: ASR task (V2 protocol)

```text
execute_v2 request:
{
  "task": "asr",
  "prepared_audio": { path, start_ms, end_ms, sample_rate },
  "engine": "whisper" | "whisper_hub" | "tencent" | ...,
  "language": "eng",
  "num_speakers": 2
}

execute_v2 response:
{
  "tokens": [
    { "word": "hello", "start_s": 0.12, "end_s": 0.45,
      "speaker": "SPEAKER_00", "confidence": 0.98 },
    ...
  ]
}
```

The speaker field is optional and depends on the worker backend. Rev.AI does
not use this Python worker request: Rust resolves, validates, and durably
caches raw Rev evidence at its own paid-service boundary before projecting an
`AsrResponse`.

## Worker IPC: speaker task (V2 protocol)

When `--diarization enabled` is set, a second worker call runs after ASR:

```text
execute_v2 request:
{
  "task": "speaker",
  "prepared_audio": { path, ... },
  "backend": "pyannote_ai_precision_3" | "pyannote_ai_precision_2" | "pyannote",
  "speakers": { "kind": "exactly", "count": 2 }
}

execute_v2 response:
{
  "evidence": {
    "kind": "pyannote_ai",
    "job_id": "provider-job-id",
    "output": { "exclusiveDiarization": [ ... ] },
    "warning": null
  }
}
```

Local Pyannote responses use the `pyannote` evidence variant, with its
model-native millisecond segment list.
The FFI rejects a response whose evidence variant does not match the backend
in the request.

The typed CLI selector `SpeakerEngineName` maps exhaustively to
`SpeakerBackendV2`. Integrated enabled diarization defaults to `PyannoteAi`;
standalone `diarize` deliberately defaults to local `Pyannote` but can select
`PyannoteAi` explicitly. Both consumers call
`resolve_speaker_evidence_for_audio()`, so neither can bypass the evidence
cache or construct a different model revision. The cloud adapter uses explicit lifecycle
states: `PreparedWav`, `UploadedMedia`, `SubmittedDiarizationJob`, and
`CompletedDiarizationJob`. Only a completed job can cross the worker boundary.
It requests `exclusive: true`; the versioned Rust normalizer prefers
`exclusiveDiarization`, which is the provider output designed for ASR
reconciliation.

Before that worker call, `SpeakerEvidenceRequest::from_audio()` hashes the full
inference media source and combines the digest with the preparation revision,
backend, expected speaker count, speaker-model revision, and evidence schema.
The model revision is a dedicated `SpeakerEvidenceModelRevision` newtype whose
only production constructor, `for_backend`, derives it from the speaker
backend. The raw speaker-evidence cache task accepts only that namespace type,
so no other identity, the ASR engine's included, can scope speaker evidence.

`resolve_speaker_evidence()` owns the production decision:

1. Acquire the process-local lease for the semantic cache key.
2. Validate and replay derived segments when present.
3. On a derived miss, validate retained raw evidence, normalize it under the
   current `SpeakerNormalizationRevision`, and commit a new derived envelope.
4. Only when raw evidence is also absent, produce a typed
   `SpeakerEvidenceMiss` and consume it into `SpeakerInferenceAuthorization`.
5. Split the authorization into a single-use run and commit permit; reread and
   verify the source digest, producing `VerifiedSpeakerEvidenceRun`.
6. Prepare worker PCM from the verified run's owned bytes and cross the
   `SpeakerEvidenceInference` boundary exactly once.
7. Validate provenance and durably commit raw evidence, then derived segments,
   before releasing the lease.

`SpeakerWorkerInference` is the production implementation. Tests use the same
resolver with a call-counting fake, which proves how many times the billable
boundary is crossed. `infer_speaker()` itself is private behind the adapter.
Concurrent identical requests wait on the same lease and re-check SQLite after
the first request commits.

Cache corruption and cache-write errors fail the file. They never become a
miss, because that would make broken local state authorize a surprise paid
call. `--override-media-cache` deliberately constructs a forced-refresh miss,
then replaces the entry after successful inference.

`--require-media-cache` selects `CachePolicy::RequireCache`. On a raw miss,
speaker and Rev lookup return `ServerError::RequiredEvidenceUnavailable`
carrying a typed speaker or Rev cache identity rather than
`SpeakerEvidenceMiss` or `RevAsrEvidenceMiss`; consequently no
`SpeakerInferenceAuthorization` or `RevAsrInferenceAuthorization` can exist.
Warm raw evidence remains replayable, and a derived-speaker miss can still
travel through the raw-hit transition and run the local normalizer.

FA closes the same route at the worker boundary. Cache partitioning produces
raw miss indices, but only `plan_fa_inference()` can turn them into
`FaInferenceAuthorization`, which is required by `FaWorkerBatch`. Required
cache plus any unresolved group returns the same server error with a typed,
non-empty forced-alignment group set instead. This applies to both
full-file and incremental FA; neither can assemble a worker batch directly
from a miss vector.

The normalized UTR cache is derived evidence. A required-cache Rev UTR miss may
therefore continue to the raw Rev resolver, where retained provider evidence
can be projected again but a raw miss fails before provider inference. For
local UTR backends, which have no separate raw-evidence layer, a required
normalized-cache miss fails.

The raw envelope stores `SpeakerInferenceEvidenceV2`; for pyannoteAI this
includes the completed job ID, complete provider output object, and optional
warning. A separate envelope stores normalized `SpeakerSegmentV2` values and
is keyed by the raw fingerprint plus `SpeakerNormalizationRevision`. Changing
only the local projection therefore cannot authorize a new paid call. The
pyannoteAI raw key uses its visible model alias (`precision-3` or `precision-2`); the provider does not
expose an immutable backend build hash. That limit is documented rather than
hidden behind an overclaim of perfect invalidation.

Rev.AI transcription follows the same stronger pattern through
`resolve_rev_asr_evidence()`. Its durable `CompletedRevAsrEvidence` retains the
resolved language and provider-shaped `Transcript` before token conversion.
`RevAsrService` cannot perform provider work without
`RevAsrInferenceAuthorization`, and generic ASR accepts `NonRevAsrBackend`, so
`RustRevAi` cannot bypass the cache gate through that function.

The raw key's provider-media digest is semantically load-bearing. Controlled
MP3-versus-decoded-PCM16 submissions have produced broad lexical, timing, and
Rev speaker-boundary differences, so no normalization layer may replace it
with a decoded-waveform or perceptual-equivalence key. A future configurable
Rev media-preparation policy must identify its exact prepared bytes and recipe;
it cannot reuse evidence from another encoding merely because the source
recording is the same.

The legacy batch preflight shortcut is disabled for transcribe, benchmark, and
align because it submitted before evidence lookup. Cold calls currently use
normal per-file concurrency. A future cache-aware parallel preflight must use
plan variants that contain either validated evidence or an authorized miss;
an optional untyped job ID is not an acceptable replacement.

`project_speakers_onto_chunks()` treats those segments as authoritative before
utterance segmentation. Each timed ASR word receives the label with the
greatest summed overlap. The operation then splits prepared chunks at label
changes. It reports contested words, unattested words, and inserted boundaries;
untimed tokens inherit adjacent evidence, and timed gaps take the nearest
dedicated segment. Once the dedicated segment set is nonempty, the projection
type cannot emit an ASR-origin label.

`DiarizationLabelCoordinates` is the sole coordinate map from model-native
labels to anonymous speaker indices. Both CHAT projection and canonical turns
serialization consume this type. This prevents a valid but false state where
`PAR0` in CHAT identifies a different voice from `PAR0` in the retained turns
artifact.

When `--debug-dir` is enabled, `stage_speaker_diarization()` calls
`DebugDumper::dump_speaker_evidence()` and
`DebugDumper::dump_speaker_turns()` before moving the segments into pipeline
state. The first persists a resolver-bound causal record: source digest,
request and model semantics, both cache identities, normalization revision,
cache outcome, named segment projection, and a versioned content digest of the
validated timing/label sequence. The second persists the exact normalized
turns consumed downstream. Its result is
`SpeakerTurnsDumpOutcome::Disabled` or
`SpeakerTurnsDumpOutcome::Written(PathBuf)`. Enabled failures are typed as
`SpeakerTurnsDumpError` and fail the file. Provenance is derived exhaustively
from `SpeakerBackendV2` through `SpeakerTurnsSource`; callers cannot attach an
arbitrary source string.

The Rev resolver captures a private trace seed from the exact
`RevAsrEvidenceRequest` and returns it bound to the resolved cache outcome.
The resolved evidence also carries a typed fidelity: strictly decoded,
byte-preserving provider JSON for a new response, or a legacy typed projection
migrated from storage schema 2. The
Rev branch of `stage_asr_infer()` adds the named ASR projection and calls
`DebugDumper::dump_rev_evidence()` before discarding raw evidence identity.
The dump is atomic, collision-resistant for nested input identities, and
fail-closed. This is intentionally distinct from `_asr_response.json`: the
latter contains projected tokens, while the Rev sidecar proves which media,
provider presentation, cache entry, and projection produced them.

Utterance-boundary inference has its own typed admission and evidence path.
Python returns a closed semantic action for each classified word, a fixed-point
sentence-end probability, and both the raw and adjacency-policy-applied action.
Normalization omission and short-input bypass are variants rather than magic
scores. `AdmittedUtsegPrediction` in Rust refuses ambiguous success payloads,
assignment-length mismatches, evidence-length mismatches, and missing model
identity before an applicable transform response can exist.

`UtsegEvidenceTrace` retains the exact request words, admitted assignments,
inference-source variant, and model evidence. Transcribe writes distinct
`pre_chat` and `post_chat` artifacts through `UtsegEvidenceSink`; disabled and
enabled sinks are explicit states, and an enabled serialization or durable
write failure fails the file. The ordinary standalone `utseg` command still
projects admitted predictions to the legacy assignment response deliberately;
it does not claim to have written a transcribe debug artifact.

---

## Language resolution flow

When the user specifies `--lang auto`, language detection happens in two phases:

### Phase 1: ASR-level detection
- ASR worker returns detected `lang` field in response (e.g., "spa", "fra", "eng")
- This becomes the **resolved language** for CHAT headers and NLP stages (utseg, morphosyntax)
- Implemented: `resolved_asr_language()` in `crates/batchalign/src/pipeline/transcribe.rs:362-385`

### Phase 2: Per-utterance code-switching detection (if lang=auto)
- During `build_chat()`, each utterance text is analyzed with `lang_detect::detect_utterance_language()`
- Detected language stored in `Utterance.lang` field
- Used to emit `[- lang]` code-switching precodes in CHAT tier (if different from resolved language)
- Implemented: `build_chat()` stage lines 629-657

For fixed languages (not auto):
- No per-utterance detection; entire file uses specified language
- No code-switching precodes emitted

---

## Rev.AI `skip_postprocessing` gate

For `lang == eng || lang == fra`, Rev.AI is called with
`skip_postprocessing=true`. This suppresses Rev.AI's built-in punctuation
so that BA3's BERT utseg model handles sentence boundary detection. For all
other languages, Rev.AI post-processing is applied. Gate implemented in
`batchalign/inference/asr.py`: `_revai_request()`.

---

## `transcribe_s` vs `transcribe`

`transcribe_s` is not a separate CLI command. It is an internal command
variant triggered by `--diarization enabled`. Both share the same
`transcribe_pipeline.rs` orchestrator; the only difference is whether the
dedicated speaker stage runs.

---

## Testing

```bash
# Fast unit tests (no ML models)
make test

# Transcribe golden tests (real ASR models, only on Fleet/Large-tier hosts)
cargo test -p batchalign --features ml-golden --test ml_golden transcribe::

# Python ASR inference tests
uv run pytest batchalign/tests/test_asr.py -m golden
```

---

## Related developer documentation

- [Command Flowcharts: transcribe](../../architecture/command-flowcharts.md#transcribe), detailed runtime flowchart
- [ASR Token Pipeline](../../architecture/asr-token-pipeline.md), post-processing details
- [Cantonese and CJK, Architecture](../../../architecture/language-and-multilingual/cantonese-and-cjk.md), Tencent, Aliyun, FunASR engine dispatch
- [Number Expansion](../../reference/number-expansion.md), per-language Rust expansion
