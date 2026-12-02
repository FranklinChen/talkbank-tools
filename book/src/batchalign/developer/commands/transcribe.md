# transcribe: Developer Reference

**Status:** Current
**Last updated:** 2026-11-05 19:37 EST

Implementation guide for the `transcribe` command. For user-facing
documentation, see [User Guide: transcribe](../../user-guide/commands/transcribe.md).

---

## Implementation map

| Layer | Location | Responsibility |
|-------|----------|----------------|
| CLI args | `crates/batchalign/src/cli/args/commands.rs`: `TranscribeArgs` | Typed ASR and speaker engines, diarization, lang, num-speakers |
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
| pyannoteAI adapter | `batchalign/inference/pyannote_ai.py` | Typed prepare, upload, submit, complete lifecycle for Precision-2 exclusive diarization |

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
    CHAT["Build CHAT AST"]
    POSTUT["Optional post-CHAT utseg<br/>+ independently selected policy"]
    MOR["Optional morphosyntax"]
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
    ASR --> PREP --> PROJ --> PREUT --> CHAT --> POSTUT --> MOR --> OUT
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

## ASR post-processing chain

All ASR post-processing runs in Rust (`crates/batchalign-transform/src/asr_postprocess/`). The pipeline is deterministic and language-aware.

### 8-stage pipeline

1. **Compound merging**: rejoin compound words split by ASR
   - One English list (`data/compounds.json`, 3,584 pairs); the merged word
     is timed from the first word's start to the second word's end, and a
     pair with an untimed word is kept as two words
   - Implemented: `compounds::merge_compounds()`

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

```mermaid
flowchart TD
    E["Retained ASR + speaker evidence"] --> C["Prepared timed chunks"]
    C --> X{"TranscribeUtsegExecution"}
    X -->|"Disabled"| H["Build CHAT"]
    X -->|"PreChatOnly<br/>offline experiment"| P1["Pre-CHAT model + policy"]
    X -->|"PreAndPostChat<br/>production"| P2["Pre-CHAT model + policy"]
    P1 --> PE1["Persist pre_chat evidence"]
    PE1 --> H
    P2 --> PE2["Persist pre_chat evidence"]
    PE2 --> H2["Build CHAT"]
    H2 --> Q["Post-CHAT model + independently selected policy"]
    Q --> PE3["Persist post_chat evidence"]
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
  "backend": "pyannote_ai" | "pyannote",
  "num_speakers": 2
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
pyannoteAI raw key uses its visible `precision-2` alias; the provider does not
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
