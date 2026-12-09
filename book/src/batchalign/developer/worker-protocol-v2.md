# Worker Protocol V2

The developing FA request contract now has required candidate, preparation and
execution phases. See [FA preparation and adaptive admission](adaptive-fa-admission.md)
for its owning states, input binding, compatibility requirements and remaining
qualification. An allocation report is not an execution permit.

**Status:** Current
**Last verified:** 2026-08-31 07:13 EDT
**Last updated:** 2026-11-05 23:04 EST

**Speaker attribution (2026-09-16).** `AsrMonologueV2.speaker` is a tagged
`SpeakerAttribution` rather than a bare string, and `ProviderMediaInput`
carries a typed `ProviderDiarization` rather than a bare `num_speakers`. The
pair exists so the bridge can tell two absences apart: a provider that named no
speaker because its engine separates nobody (admitted as `undiarized`) from one
that named none although the request asked it to separate (refused by name).
A bare string could express neither, so every undiarized engine wrote `"0"`,
which downstream became a `PAR0` tier indistinguishable from a real first
speaker. A diarization count of one has no representation anywhere in this
protocol, and that is now a property of the types rather than of one caller's
discipline: `ProviderDiarization::Integrated` holds a `SeparatedSpeakers`, which
is at least two by construction and refuses less both through its only
constructor and on deserialization, so such a count can be neither built nor
received. Submission still refuses it first, with the message that explains the
contradiction to an operator.

**The same tagged value crosses into Python.** The bridge builds the provider's
`AsrBatchItem` with a `diarization` field carrying `ProviderDiarization`
verbatim, serialized by the derive this document's schema is generated from and
parsed once by the Pydantic model. Until 2026-09-16 it flattened to an integer
kwarg whose ZERO meant "do not separate", while the Python field defaulted to 1,
so one closed union had two representations and absence had two spellings, one
of them the contradiction above.

This document is the implementation spec for the live typed worker boundary
currently named `worker_v2`.

**See also:** [INTERFACE_MAP.md](https://github.com/FranklinChen/talkbank-tools/blob/main/INTERFACE_MAP.md) section "1. Worker Protocol Dispatch"
for the unified reference to all protocol-related files, Python implementations, and
shared schema definitions.

The `v2` suffix is still intentional. The older JSON-lines `worker` /
`batchalign/worker/_types.py` surface remains in-tree as a frozen compatibility
contract, so the Rust module (`crates/batchalign-types/src/worker_v2/`), schema
directory (`ipc-schema/worker_v2/`) and hand-written models
(`batchalign/worker/_types_v2.py`) stay versioned together until V1 is removed
as a whole.

## Startup identity handshake

The [Python launch admission](../../architecture/runtime/batchalign-workers.md#python-launch-admission)
checks the target, transport and serving mode before startup. The default
stdio transport requires a positive supervisor PID. TCP accepts port zero
for automatic selection. Malformed launch arguments exit with an argv
diagnostic before a ready record can exist. A valid echo launch can omit a
target, and two selectors are rejected even for echo.

The JSON ready envelope precedes V2 task dispatch and is a separate startup
control boundary. Current stdio workers emit `ready`, `pid`, `transport`, and a
schema-1 `runtime` object. Runtime evidence contains Python version plus full
SHA-256 identities for the resolved interpreter, installed `batchalign`
package tree, the exact loaded `batchalign_core` native extension, and sorted
distribution inventory. It deliberately contains no local paths. The native
extension digest is required because a distribution version and Python-source
tree cannot distinguish two locally built `.so` or `.pyd` files containing
different Rust code.

Rust admits this through `WorkerRuntimeIdentity`; malformed schema revisions,
empty Python versions, shortened digests, uppercase digests, and non-hex text
cannot construct the typed identity. `ReadySignal.runtime` is required: a
current stdio worker without content identity cannot cross the ready boundary.
The handle and pool retain the identity for `/health` even while the worker is
busy or after it exits. The first identity pins the server process. Any later
worker whose identity differs is refused before job admission, so a health
receipt identifies all local stdio work from that server rather than merely
listing several possible producers. Synthetic worker fixtures must emit a
valid identity instead of weakening the production schema for test
convenience.

```mermaid
flowchart LR
    P["Python computes package<br/>and source-tree digests"] --> J["Ready JSON with RuntimeIdentityV2"]
    J --> V{"Rust validates closed schema<br/>and digest syntax"}
    V -->|"invalid"| R["Refuse worker startup"]
    V -->|"valid"| I["WorkerRuntimeIdentity"]
    I --> S{"Server identity state"}
    S -->|"unbound"| B["Pin first admitted identity"]
    S -->|"same identity"| A["Admit replacement worker"]
    S -->|"different identity"| X["Refuse mixed runtime"]
    B --> H["Expose pinned receipt at /health"]
    A --> H
```

The relevant files are `batchalign/worker/_runtime_identity.py`,
`batchalign/worker/_protocol.py`,
`crates/batchalign/src/worker/runtime_identity.rs`, and
`crates/batchalign/src/worker/handle/protocol.rs`.

The Python cutover is complete. Audio tasks and text-only NLP tasks
(`morphotag`, `utseg`, `translate`, `coref`) now use typed V2 requests. Text
commands preserve cross-file batching by freezing one prepared-text artifact per
miss batch and sending one batched `execute_v2` request per task.

A `boundary_model` utseg item carries `boundary_model_evidence`. Its model ID is
nonempty, its model revision is REQUIRED and is a hub commit rather than free
text, so a worker that cannot say which revision it loaded refuses instead of
reporting one, and its `word_evidence` vector is parallel to the request words. Each word is a
discriminated classified, normalization-omission, or model-short-circuit
state. Classified words carry closed raw/applied action enums and a validated
integer probability in the inclusive range 0 through 1,000,000. Rust
revalidates the complete shape against the dispatched request before an
applicable segmentation response can exist; schema validity alone is not
sufficient admission.

Speaker results use a discriminated `SpeakerInferenceEvidenceV2` union:

- `pyannote_ai` carries the completed provider job ID, output object, and
  optional warning before normalization; and
- `pyannote` carries local Pyannote segments.

The request's `SpeakerBackend` names the engine and, for pyannoteAI, the
model: `pyannote_ai_precision_3`, `pyannote_ai_precision_2` or `pyannote`.
That is the live wire only. What is persisted (the speaker cache key and the
speaker trace) is written by its own record type in
`crates/batchalign/src/transcribe/evidence_cache.rs`, `SpeakerBackendRecord`,
which keeps Precision-2's spelling from before Precision-3 existed
(`pyannote_ai`): a key is a hash of that text, so renaming it there would
orphan every Precision-2 entry already paid for.

`SpeakerBackend::host_call` is the one place a backend is split into the host
that runs it and what that host is told. One hosted host, which loads nothing,
serves both pyannoteAI models and is told the job's options with each call.
`PyannoteAiModel::job_options` is the only constructor of a
`PyannoteAiJobOptions`, which holds a `PyannoteAiJobAsk`: Precision-3 asks
for turn-level confidence and the three frame-level scores; Precision-2 asks
for neither and has no frame-score choice at all, because pyannoteAI refuses
the scores there. So a job cannot ask for something its model's choice does
not. The runner receives the options as the provider's own request keys
(`{"model": "precision-3", "turnLevelConfidence": true, "speechProbability":
true, "crosstalkProbability": true, "speakerProbability": true}`, or
`{"model": "precision-2"}`), which the Python client merges into the diarize
body without interpreting. The same
options derive the speaker cache namespace (one exhaustive match over every
model and confidence pair) and are recorded in the provider-turn dump, so
what was asked, where its evidence is keyed and what the dump says it asked
cannot drift apart. The local pyannote host is told nothing beyond the audio
and the count. So the hosted
runner cannot be handed the local engine and the local runner cannot be
handed a paid model: neither has an argument that could carry one. The host
a worker loaded is named by a `SpeakerRuntime` (`pyannote_ai` or `pyannote`),
fixed by its Python class (`LoadedHostedDiarization`,
`LoadedLocalDiarization`), and the FFI admits it against the request's.

```mermaid
flowchart LR
    backend["SpeakerBackend\n(wire: engine + model)"] -->|host_call()| call{"SpeakerHostCall"}
    call -->|"PyannoteAi(options)"| hosted["hosted runner(audio, sr, count,\noptions.provider_keys())"]
    call -->|Pyannote| local["local runner(audio, sr, count)"]
    backend -->|"SpeakerBackendRecord::of"| record["cache key and trace\n(persisted spelling)"]
    backend -->|namespace| cache["speaker evidence cache"]
    backend -->|source label| turns["turns.json source"]
```

The Rust FFI checks that the response variant matches the runtime selected by
the request. Rust then owns versioned normalization and the separate raw and
derived cache envelopes. This boundary is intentional: Python retains only
irreducible runtime/provider behavior, while a future normalizer revision can
replay paid provider evidence without another remote call.

The goal is simple:

- Python should be only a thin model host.
- Rust should own preprocessing, postprocessing, caching, incremental logic,
  document mutation, and workflow orchestration.

That requires replacing the current worker protocol, not just trimming more
helper code.

## Why V1 Is No Longer Enough

The current worker protocol in:

- `types/worker.rs` (re-exports from `batchalign-types/src/worker.rs`)
- `\_types.py`
- `\_protocol.py`
- `\_protocol_ops.py`

is a good fit for small JSON payloads. It is not a good fit for the target
architecture where Rust should own local audio preparation and Python should
receive only model-ready inputs.

Current V1 problems:

- it is JSON-lines over stdio, which is convenient but weak for large and
  structured binary-heavy inputs
- local-model tasks still encourage Python-side audio loading/chunking because
  the easiest payload is a file path
- request shapes are task-level (`InferTask`) but not engine-input-level
- the direct Python pipeline path still exists as a separate conceptual surface
- the control plane and data plane are conflated

The redesign should therefore replace:

- the old process-path worker orchestration model that used to be primary
- JSON-shaped local-model payloads as the canonical boundary
- Python-owned preprocessing

## Design Principles

1. Rust owns all workflow semantics.
2. Python owns only irreducible runtime/model semantics.
3. Large binary inputs must not ride inside generic JSON request bodies.
4. The protocol should describe model-ready inputs, not CLI commands.
5. Cache formats may change freely; old cache compatibility is not required.
6. The legacy config file remains important.
   Provider credentials in `~/.batchalign.ini` still matter until specific
   providers move fully into Rust.

## Target Shape

```mermaid
flowchart LR
    rust["Rust control plane"]
    prep["Rust media and text prep"]
    cp["Control plane\nMessagePack envelopes"]
    dp["Data plane\nprepared artifact refs"]
    py["Python worker"]
    sdk["Model runtime or SDK"]
    raw["Raw model output"]
    post["Rust postprocess and CHAT ops"]

    rust --> prep --> cp
    prep --> dp
    cp --> py
    dp --> py
    py --> sdk --> raw
    raw --> cp --> post
```

The boundary becomes two-plane:

- control plane: typed envelopes over stdio
- data plane: explicit references to prepared artifacts owned by Rust

## Protocol V2 Overview

### Transport

Control-plane transport:

- length-prefixed MessagePack frames over stdio
- one request, one response, no JSON-lines framing
- request/response/event envelopes carry a stable `request_id`

Data-plane transport:

- explicit artifact descriptors
- first implementation: file-backed prepared artifacts in a per-worker temp
  directory, designed so Rust can later switch specific paths to shared memory
  without changing the logical request schema

This keeps the first migration practical and cross-platform while still
stopping the abuse of JSON payloads for local-model inputs.

### Phase 1 Status

The staged schema and drift-test guardrails now exist:

- Rust schema: `crates/batchalign-types/src/worker_v2/` (re-exported by `crates/batchalign/src/types/worker_v2.rs`)
- Python schema: `batchalign/worker/_types_v2.py`
- shared fixtures: `tests/fixtures/worker_protocol_v2/`
- Rust drift test:
  `crates/batchalign/tests/worker_protocol_v2_compat.rs`
- Python drift test:
  `batchalign/tests/test_worker_protocol_v2_types.py`

Those fixtures are still JSON because the current task is schema drift
prevention, not transport rollout. The production transport can move to
MessagePack framing later without losing the shared logical contract.

## Envelope Types

### Boot and Metadata

`HelloRequest`

```text
{
  protocol_version: 2,
  worker_kind: "infer"
}
```

`HelloResponse`

```text
{
  protocol_version: 2,
  worker_pid: u32,
  runtime: {
    python_version: string,
    free_threaded: bool
  }
}
```

There is no V2 capabilities exchange. A worker's capability report
(`infer_tasks`, and `engine_versions`, which names only the FA engine) travels
over the older `capabilities` control op (see "Control channel" below, and
[Capability Discovery](../../architecture/python-rust-boundary/python-rust-boundary.md#capability-discovery)).
V2 capabilities request, response and per-task types were once staged here,
but nothing used them beyond the schema generator and the compatibility tests,
so they were deleted from Rust, Python, the shared fixtures and `ipc-schema`.

### Execution

`ExecuteRequest`

```text
{
  request_id: string,
  task: InferenceTask,
  payload: TaskRequest,
  attachments: [ArtifactRef]
}
```

`ExecuteResponse`

```text
{
  request_id: string,
  outcome: Success | Error,
  result: TaskResult | null,
  elapsed_s: float
}
```

`elapsed_s` is required: every response is one a worker sent, and the Rust
side holds it as a plain `NonNegativeSeconds`. Every value is a reading the
worker took. A task executor reports its own execution time; a response the
Python dispatcher builds itself (a payload whose `kind` does not match its
task, a task not wired into the live worker, a test echo) reports the time from
receipt to reply, measured in `execute_request_v2`. The server composes no responses
of its own. A reply that cannot answer a waiting request (on the shared GPU
path: a reply the protocol refuses, or an `op=error` line) becomes a
`WorkerError` for that request, exactly as on the sequential path; see "Failure
replies on the two worker paths" below. Every `ExecuteResponseV2` value
therefore has a wire form, and its `Serialize` cannot fail.

`ProgressEvent`, by scope

```text
ProgressEvent =
  { scope: "load", stage: string, measure: LoadMeasure }
      // a model load's progress (startup, ensure_task, a download inside one):
      // no request owns it
  | { scope: "request", request_id: string, stage: string, progress: UnitProgress }
      // one request's work; request_id is never empty

LoadMeasure =
  { kind: "download_growth", grown_kib: u32 }        // a model download's growth so far
  | { kind: "phase", edge: "begin" | "complete" }   // a named phase boundary

UnitProgress = { completed: u32, total: u32 }       // completed <= total
```

`stage` is the stable stage name (for a phase, without any edge suffix). The
scope decides what the number can be, so units in a load, growth in a
request, request progress with an empty id and a count past its total are all
refused at the wire. A loading wait's stall window re-arms on a load's growth
past its stage's mark and on a phase boundary seen for the first time, never
on request progress; request progress reads only `request` events; the shared
GPU reader routes a `load` event to the waiting load by its scope. See the
time-transparency chapter's "Progress as liveness" section for the rule and
its reasons.

### Deadline ownership

RunningWait consumes its operation's ResponseWait into one closed owner.
FixedBudget retains an immutable deadline and exposes no renewal operation.
LoadingWindow owns its deadline together with the progress history that can
renew it. Callers receive an immutable wait API with source-specific observation.
The former shared deadline and independent kind fields have been removed.
Each loading stage retains one StageEvidence value, carrying a positive download
mark, a nonempty observed phase set, or both. Zero growth adds no fact. Completed
observations update that same stage record. Repeated packets allocate no new
stage key, and growth and phase history share one map.

The timed effect itself returns its operation-bound Timeout or Stalled error
when its actual deadline elapses. Startup, sequential stdio/TCP and shared
control readers propagate that result. They cannot independently ask an active
wait to manufacture an expiration error. Download marks and phase observations
retain their existing semantics. Request progress leaves both deadlines alone.

```mermaid
flowchart TD
    operation["Consume operation-specific ResponseWait"] --> kind{"Closed deadline owner"}
    kind -- fixed budget --> fixed["FixedBudget owns immutable deadline"]
    kind -- loading window --> loading["LoadingWindow owns deadline and observed history"]
    event["Actual load progress"] --> observation{"New stage growth or phase edge"}
    observation -- advances --> loading
    observation -- repeated --> retained["Retain current deadline"]
    request["Request progress"] --> retained
    fixed --> effect["Await actual effect against its owned deadline"]
    loading --> effect
    effect -- completed --> value["Return actual effect output"]
    effect -- elapsed --> expired["Private expiration edge issues Timeout or Stalled"]
```

`ShutdownRequest`

```text
{
  request_id: string
}
```

### Error Contract

Worker protocol errors should be typed, not free-form strings:

```text
ProtocolErrorCode =
  unsupported_protocol
  invalid_payload
  missing_attachment
  attachment_unreadable
  model_unavailable
  runtime_failure
  model_output_invalid
  provider_quota_exhausted
  model_access_denied
  unsupported_language
  model_download_failed
  device_out_of_memory
```

Domain/model errors can still carry human-readable detail, but the top-level
category should be machine-stable.

Current classification on the live `execute_v2` path is intentionally split:

- `invalid_payload` means the request or prepared artifact metadata was invalid
  before the model host could do useful work
- `missing_attachment` / `attachment_unreadable` mean the referenced prepared
  artifact was absent or unreadable
- `model_unavailable` means the selected backend is not loaded in this worker
- `runtime_failure` means the model host accepted the request but then crashed
  or reported an unclassified failure; some result adapters also use this for
  malformed results that do not yet have a typed output-admission exception
- `model_output_invalid` means a model ran but its generated data was rejected
  by a named output-admission boundary. Qwen alignment rejects non-finite,
  negative, reversed, out-of-window or backwards spoken intervals; recording
  assembly rejects overlapping/backwards chunk placement. Zero-width reports
  remain explicitly unavailable instead of supplying word endpoints. FunASR rejects malformed
  segments and unit/timestamp disagreement. This is a final file failure,
  with the original diagnostic preserved, rather than an invalid client request
- `provider_quota_exhausted`, `model_access_denied` and `unsupported_language`
  are raised by the model host as typed Python exceptions and keep their own
  codes, so the server can tell an account condition, a credential condition
  and a language the worker has no pipeline for from a crash
- `model_download_failed` and `device_out_of_memory` are failures a later
  attempt can get past (a download that failed in transit, an accelerator
  out of memory); the server retries both, wherever the model runs

What a model host RAISES is classified in one place: every executor calls its
runner through `LoadedRunner::call1` (`batchalign-pyo3/src/worker_execute.rs`),
which classifies the exception by its class, most specific first. A runner is
taken from the loaded host the executor is handed: `admit_loaded_host` reads
the host's `backend` and `runner`, refusing a request for another backend as
`model_unavailable`, and a text or model-free task's executor wraps the runner
Python passes (`LoadedRunner::of_host`). No executor receives an absent
runner: Python resolves the request's load in its load registry once, before
calling, and refuses an absent load there as `model_unavailable`.

| Python class | Protocol code |
| --- | --- |
| `ModelAccessDeniedError` | `model_access_denied` |
| `ProviderQuotaExhaustedError` | `provider_quota_exhausted` |
| `ModelOutputInvalidError` (including Qwen segmentation and placement refusals; Qwen timing defects are untimed, never raised) | `model_output_invalid` |
| a download that failed in transit (`is_model_download_failure`) | `model_download_failed` |
| `torch.OutOfMemoryError` (`is_device_out_of_memory`) | `device_out_of_memory` |
| `UnsupportedLanguageError` | `unsupported_language` |
| `NotImplementedError` | `model_unavailable` |
| pydantic `ValidationError` | `invalid_payload` |
| anything else, including a plain `ValueError` | `runtime_failure` |

A plain `ValueError` is a runtime failure because models raise it for input
they cannot process (a forced-alignment window too short for its transcript),
and the server recognises those engine constraints only among runtime
failures. `UnsupportedLanguageError` subclasses `ValueError` and lives in its
own module (`batchalign/worker/_language_errors.py`) so the classifier can
import it without loading Stanza. The two transient questions belong to
`batchalign/inference/_transient_failures.py`, which the Python request loops
ask as well, so a download that fails inside a request (an `auto` utseg
worker loading the request language's Stanza pipeline) and one that fails in
`ensure_task` are classified alike; see the failure-classification chapter
for the classes it recognises.

On the server, `ExecuteFailureRead::into_server_error` decides each code's
category; the text-task readers (`worker/text_result_v2.rs`) keep the code in
`TextResultRefusal::Failed` until then, rather than flattening it into a
message. `unsupported_language` becomes the same deterministic bootstrap
failure the language raises when a worker starts.

## Artifact References

The data plane is the critical change.

`ArtifactRef` should be a tagged union:

```text
ArtifactRef =
  PreparedAudioRef
  PreparedTextRef
  InlineJsonRef
```

### PreparedAudioRef

This is the main local-model boundary.

```text
PreparedAudioRef {
  id: string,
  kind: "prepared_audio",
  path: string,
  encoding: "pcm_f32le",
  channels: 1,
  sample_rate_hz: u32,
  frame_count: u64,
  byte_offset: u64,
  byte_len: u64
}
```

Rules:

- Rust creates the artifact.
- Rust owns decode, mixdown, resample, chunk extraction, and hashing.
- Python only memory-maps or reads the prepared PCM window.
- Python must treat the descriptor as immutable input.

### PreparedTextRef

Used when the request needs large normalized text or token arrays without
stuffing them into the main envelope.

```text
PreparedTextRef {
  id: string,
  kind: "prepared_text",
  path: string,
  encoding: "utf8_json",
  byte_offset: u64,
  byte_len: u64
}
```

### InlineJsonRef

Kept only for small structured payloads.

```text
InlineJsonRef {
  id: string,
  kind: "inline_json",
  value: object
}
```

## Task Model

The current `InferTask` enum is too coarse for the next boundary. V2 should
keep a top-level task enum, but the request/response shape should be explicit
per task family.

### Task Families

```text
InferenceTask =
  Morphosyntax
  Utseg
  Translate
  Coref
  WordSegmentation
  Asr
  ForcedAlignment
  Speaker
  Opensmile
  Avqi
```

> **Removed 2026-04-26: `ExpandNumbers`.** Number expansion was migrated
> entirely into Rust (`asr_postprocess::expand_number`, then
> Batchalign's own `ordinal_year_eng` composer, since superseded by
> chatter's generator); the IPC types `ExpandNumbersRequestV2`,
> `ExpandNumbersResultV2`, `NumberExpansionModeV2`, and the
> `InferenceTaskV2::ExpandNumbers` enum variant no longer exist.
> See [Number Expansion](../architecture/number-expansion.md).

### ASR

#### Request

```text
AsrRequest {
  lang: iso639_3,
  backend: AsrBackend,
  input: AsrInput,
  models: AsrRequestedModels,
  decode_budget_seconds: f64 | null
}
```

`models` is the composition the control plane pinned for this request: one
required entry per role the engine needs, so a Qwen request cannot omit its
forced aligner and a Paraformer request cannot omit its voice-activity and
punctuation models. Each entry is an id plus a requested revision, which is an
exact commit, a published tag (ModelScope exposes no commit behind one), a
provider parameter, or explicitly `unpinned` for a checkpoint this build does
not pin. `unpinned` is a real state rather than a gap: the worker must then
report the commit it loaded, and such a composition can never build a cache
key.

The worker loads exactly these and reports back what it observed. The pinned
composition also reaches the worker on the spawn argv, not only here, because
loading happens once per worker while requests arrive many times; the argv
carries it because it is a pure function of the worker key's own target,
language and engine overrides, so injecting it there keeps the capability key
and the execute key equal by construction instead of by coincidence.

`decode_budget_seconds`, added 2026-09-02, is the request's own wall-clock
decode budget, derived once by Rust from the audio's duration and a named
realtime factor (`DecodeBudgetSeconds`,
`crates/batchalign-types/src/worker_v2/requests.rs`). `null` means Rust could
not derive one for this request (a `ProviderMediaInput` whose caller could
not measure the duration; the caller measures it once and passes the budget in,
the request builder does not probe); the receiving engine then derives its own, exactly the
pre-existing fallback. Two consumers read it from one value rather than
computing two independent numbers that can drift apart: Python's native
Qwen3-ASR decode loop (`_qwen_chunking.DecodeBudget`) bounds decode time with
it, and Rust's own worker-transport read timeout
(`TaskRequestV2::transport_timeout`, a `PositiveSeconds`) is the same value plus
a fixed margin, so the transport ceiling can never be shorter than the budget it just
sent.

```text
AsrBackend =
  local_whisper
  hk_tencent
  hk_aliyun
  hk_funaudio
  revai
```

```text
AsrInput =
  PreparedAudioInput { audio_ref_id: string }
  ProviderMediaInput { media_path: string, diarization: ProviderDiarization }

  ProviderDiarization =
    | { kind: "not_requested" }                  // one track; do not separate
    | { kind: "integrated", speakers: u32 >= 2 } // separate into exactly this many

  // One monologue's speaker, on the result side:
  SpeakerAttribution =
    | { kind: "attributed", label: string }     // the provider's OWN label
    | { kind: "undiarized" }                    // this engine separates nobody
  SubmittedJobInput { provider_job_id: string }
```

Rules:

- `local_whisper` must use `PreparedAudioInput`
- cloud providers may keep `ProviderMediaInput` temporarily if Rust has not
  replaced their transport yet
- `revai` is expected to stay Rust-owned in production and should eventually
  disappear from the Python protocol

#### Result

Python should return only raw provider/model output, not shared normalized ASR.

```text
AsrResult =
  WhisperChunkResult
  HkMonologueResult
  ProviderTranscriptResult
```

Every ASR result carries a required `model`: the composition the worker
actually loaded, each member with the revision it was observed at. It is
required rather than optional because a transcript whose models are unknown
cannot be stamped honestly or cached safely, and an optional field would let a
producer forget while still compiling.

Requested and observed are kept apart on purpose. An exact commit must come
back as that same commit; a tag may come back unexposed, because ModelScope
publishes no commit behind one; a provider parameter can only come back
unexposed, because a cloud service reports nothing about what it ran; and an
unpinned model must come back with a commit, which is the entire point of
leaving it unpinned rather than refusing the job. The bridge admits the
reported composition against the request's pin and refuses a disagreement by
name, and for provider backends it does so before calling the provider, so a
mismatch costs no paid request. A worker that recorded no identity at all is
refused per engine; an identity is never inferred from the request, because
that would record what was asked for as though it had been seen.

Rust remains responsible for:

- shared normalization
- timestamp harmonization
- Cantonese postprocessing
- utterance segmentation
- CHAT generation

### Forced Alignment

This is the first major migration target because it still depends on
Python-side audio chunk loading.

#### Request

```text
ForcedAlignmentRequest {
  backend: FaBackend,
  payload_ref_id: string,
  audio_ref_id: string,
  text_mode: "space_joined" | "char_joined",
  pauses: bool
}
```

Rules:

- Rust writes the word arrays into a prepared JSON payload artifact
- Rust prepares the audio span before the request
- Python receives only model-ready PCM plus token text
- worker code should not call `load_audio_file()` for FA

#### Result

```text
ForcedAlignmentResult =
  WhisperTokenTimingResult
  IndexedWordTimingResult
```

Rust still owns:

- token-to-word reconciliation
- retry/fallback policy
- injection into CHAT
- incremental eligibility

### Speaker

```text
SpeakerRequest {
  backend: SpeakerBackend,
  input: SpeakerInput,
  speakers: SpeakerCount
}
```

```text
SpeakerCount =
  { kind: "estimate" }
  | { kind: "exactly", count: 1..255 }
  | { kind: "at_least", count: 1..255 }
```

The count is required and tagged: "estimate" is its own kind, never an absent
field, so a missing count cannot be read as any number. Each engine maps the
kind to its own parameters (`batchalign/inference/pyannote_ai.py`:
`numSpeakers` or `minSpeakers`; `batchalign/inference/speaker.py`:
`num_speakers` or `min_speakers`). The speaker-evidence cache key keeps the
earlier `expected_speakers` field for estimate and exact counts, so rows
written before the change still match, and adds `minimum_speakers` only for a
lower bound.

```text
SpeakerInput =
  PreparedAudioInput { audio_ref_id: string }
```

Current implementation status:

- `batchalign/worker/_speaker_v2.py` now executes live speaker requests through
  `execute_v2(task="speaker")` using Rust-prepared audio attachments only
- `crates/batchalign/src/worker/speaker_request_v2.rs` now builds typed
  speaker requests on the Rust side from prepared audio artifacts
- speaker results carry typed evidence by backend. Local results carry segments
  and can report the three SHA-256 digests owned by the loaded Pyannote graph.
  The production local host always supplies this graph. An older worker reply
  or the echo fixture can omit it. Hosted results carry the provider job ID and
  completed job payload. The
  [speaker receipt](../architecture/observability.md#speaker-invocation-and-cache-evidence)
  preserves the observation through cache replay
- the old legacy `batch_infer(task="speaker")` route is no longer part of the
  live worker dispatch table
- `speaker` remains a low-level infer-task name rather than a CLI command;
  both integrated `transcribe_s` and standalone `diarize` compose this task
- `opensmile` and `avqi` now use the same `execute_v2(...)` envelope family with
  Rust-owned prepared-audio attachments and dedicated Rust request builders

### Morphosyntax, Utseg, Translate, Coref

These tasks now share one batched text-V2 pattern:

- Rust normalizes the whole cross-file miss set into one `PreparedTextRef`
- the request payload carries `payload_ref_id` plus `item_count`; a translate
  request also names its `engine` (`TranslateBackendV2`), which the pool key
  is derived from, and since 2026-09-22 carries one item per request so the
  control plane can pace and retry per utterance
- Python reads the artifact, runs the model batch, and returns one typed batched
  result whose morphosyntax, translate and coref items are tagged outcomes
  (`kind`), each carrying only what that outcome needs (table below)
- the PyO3 bridge (`worker_text_results.rs::normalize_item`) parses each host
  item through the Rust wire type. A host error wins, and an item that does not
  parse becomes that item's `failed` outcome, so one bad item never fails the
  rest of the batch; a count mismatch still refuses the whole batch
- Rust keeps preprocessing, postprocessing, caching, repartitioning, and CHAT
  mutation. Provenance names the identities on the results a file applied. The
  identity travels per item, not in a capability snapshot, because the process
  that ran the item is the only honest witness

| Task | Outcomes |
|---|---|
| morphosyntax | `analyzed` (`raw_sentences`, the `model` that produced them, and the `repairs` it made to their UD relations), `no_words` (no identity, nothing repaired), `failed` (`error`) |
| translate | `translated` (`raw_translation` plus `engine`), `blank_input` (no identity), `provider_status` (`status`, optional `retry_after_s`, `error`: the provider answered a status; the control plane decides whether to wait it out), `no_response` (`error`: a transport failure before any reply), `failed` (`error`, final) |
| coref | `resolved` (`annotations` plus `engine`), `no_sentences` (no identity), `failed` (`error`) |

For morphosyntax, the prepared request keeps the exact input batch through
transport and reply admission. The attachment serializer borrows the
items and MWT lexicon. The pool and `doctor` use the same admission, with
positional items on the existing wire. See [request ownership](../architecture/morphotag-invariants.md#request-ownership-through-reply-admission).

`model` (`MorphosyntaxModelIdentityV2`) names the Stanza version, the language
and the pipeline variant that ran: `standard`, `mandarin_retokenize`, or
`cantonese_pycantonese_pos`. `engine` and `stanza_version` are
`ReportedEngineName` values (non-blank, no surrounding whitespace, none of `|`,
`;`, `]` or a line break). An item where no model ran carries no identity
rather than an invented one.

`InlineJsonRef` still exists for small metadata payloads, but the live text NLP
tasks no longer use inline JSON as their primary boundary.

### Word Segmentation

`word_segmentation` groups the one-character Han words a recognizer returns
into words, during `transcribe`, for the languages
`WordSegmenter::for_language` names (today `nan`, segmented by taibun). It is
an IO-profile task: the runner is a pure function with no loaded model, so the
PyO3 executor (`worker_text_exec.rs::run_word_segmentation`) requires no host.

- the request names its `segmenter` (`WordSegmenterV2`) and carries the runs
  inline (`InlineJsonRef`, `{"items": [run, ...]}`) with their `item_count`;
  the runs are small and exist only for this request
- the result (`word_segmentation_result`) is the segmenter's reported
  identity (`ReportedEngineName`, `taibun@<version>`) and one token list per
  run, in order. The executor admits only its wire shape
- that there is one list per run, each re-spelling its run, is checked once,
  where the words are merged, by `SegmentationPlan::apply` in
  `batchalign-transform`. The plan owns the monologues' words between the
  request and the answer, so token lists can only be applied to the words
  they were computed from, and `PlannedSegmentation::new` returns
  `NothingToSegment` rather than a plan when there is no run, so an empty
  request is never sent

### `ud_pieces`: dividing transcriber words before analysis

Added 2026-12-04, for `morphotag --retokenize` on a language with a dividing
model (`UdPiecesModelV2::for_language`; `stanza_japanese_combined` for `jpn`
today). It returns, for each utterance, the Universal Dependencies words of
its transcriber words; Rust decides where to cut and cuts the words itself.

- the request (`UdPiecesRequestV2`) names its `model` and carries the
  utterances inline (`InlineJsonRef`, `{"items": [{"words": [...]}, ...]}`)
  with their `item_count`, one request per model
- the worker joins each utterance's words without spaces, separates
  utterances by a blank line (`tokenize_no_ssplit` keeps each one
  sentence), and runs Stanza `tokenize,pos` with a `tokenize_postprocessor`
  (`ForcedWordCuts` in `batchalign/inference/ud_pieces.py`) that cuts at
  every transcriber word boundary, so no piece can span two words. It
  reports `stanza_processing` progress per chunk of 64 utterances
- the result (`ud_pieces_result`, `UdPiecesResultV2`) is the tokenizer's
  identity (`stanza@<version>:<package>`) and one flat list of pieces
  (`text`, `upos`, optional observed `xpos`) per utterance, in order. The PyO3 executor
  (`worker_text_exec.rs::run_ud_pieces`) admits the wire shape and refuses a
  count mismatch. The UPOS stays a string on the wire and is admitted into
  `UniversalPos` in Rust, where an unknown tag withholds that utterance's
  division. Rust uses XPOS to distinguish bound affixes and independent
  particles within Japanese PART. An unclassified PART can keep its word
  whole with a finding.
- that each word's pieces re-spell it is checked once, by `UdPieces` in
  `batchalign-transform/src/retokenize/particles.rs`; the worker never sees
  CHAT

**Worker-pool routing reuses `InferTask::Morphosyntax`,** as
`speaker_embedding` reuses the speaker host: the division and the analysis
run in the same worker process, which holds the `tokenize,pos` pipeline
beside the analysis pipeline under its own cache key (`jpn:udpieces`),
loaded only when a division is first asked for.

### `speaker_embedding`: many spans of ONE prepared decode

Added 2026-09-02. It is the first task whose request names several regions of a
single attachment rather than one region per attachment, so it is worth reading
before adding another of that shape.

`SpeakerEmbeddingRequestV2` carries one `audio_ref_id`, naming the whole
prepared mono PCM view of a recording, plus a list of `SpeakerEmbeddingSpanV2`
entries. Each span is `{ span_id, start_frame, end_frame }`. The response,
`SpeakerEmbeddingResultV2`, echoes every `span_id` with one outcome:
`embedded` carrying a vector, or `too_short` carrying the frame count that
fell short.

Four decisions in that shape, each with a reason:

- **One attachment, many spans, not one attachment per span.** Vectors are only
  comparable when they come from the same decode: two embeddings computed from
  separately decoded files can differ for reasons that have nothing to do with
  who was speaking. Sharing one decode also turns N ffmpeg invocations into one.
- **Frames, not milliseconds.** The prepared PCM view is the only coordinate
  system the worker holds. A request in milliseconds would make the worker
  re-derive a frame index from a sample rate it was told about separately, which
  is the same number arriving by two routes. The single conversion lives on the
  Rust side, in `chat_ops::speaker_identity::frames::PreparedPcm::locate`, which
  is also the only place a span can be found to fall outside the recording.
- **`span_id` is echoed, so nothing pairs by position.** Two parallel sequences
  held together by index order is the shape that attributes one speaker's
  acoustic evidence to another utterance, and an arity check does not catch a
  reordering. The PyO3 executor compares the requested and answered id SETS and
  refuses any disagreement.
- **`too_short` is a variant, not an empty or zero vector.** Below its own
  minimum input length the pinned model returns a correctly shaped float array
  whose every component is NaN. Nothing downstream can tell that from a real
  embedding by inspecting its type, and a NaN compares false against every
  threshold, so it would read as a considered "not this speaker" rather than
  "not measurable". The worker checks the model's reported `min_num_samples`
  and refuses; the Rust `SpeakerEmbedding` constructor refuses a non-finite
  component again, in a different process and a different language.

`dimension` and `minimum_frames` are reported by the worker on every response
rather than assumed by the reader, because both are properties of the loaded
model file. A constant on the Rust side would be a second place the truth lives
and would go on agreeing with a model that had moved.

**Worker-pool routing reuses `InferTask::Speaker`.** A pool key names which
model host a request needs, and both tasks are served by the speaker host.
Splitting them would spawn a second process to hold a model the first could
have loaded. What makes that safe is that neither model is loaded at bootstrap:
a worker that only ever embeds never constructs the diarization pipeline, and
therefore never reaches the gated calibration artifact that pipeline pulls in.

**Model access.** Standalone embedding loads only the `embedding` node of the
pinned local model graph, through the same pinned-artifact loader, so it needs
no Hugging Face credentials at all. The gated-repository reclassification is
still wired (`classify_runner_error`, `ModelAccessDeniedError`) because a
future pin or a private mirror could reintroduce one.

**The measured hazard, stated as a measurement.** On the pinned model
(`hbredin/wespeaker-voxceleb-resnet34-LM`, the manifest's `embedding` commit),
`min_num_samples` is 1680 frames, which is 105 ms at 16 kHz. Handed 1679
frames it returns a `(1, 256)` float32 array whose every component is NaN, and
raises nothing; handed 1680 it returns a finite vector. Measured 2026-09-02 by
running the loaded model directly at 1679, 1680, 4000 and 16000 frames. That
is why the outcome is a variant rather than a vector, why the Python host
checks the length before calling the model, and why `SpeakerEmbedding` refuses
a non-finite component again on the Rust side.

**The consumer.** `speaker-identify` (`crates/batchalign/src/chat_ops/
speaker_identity/` for the decision graph,
`crates/batchalign/src/runner/dispatch/speaker_identity_pipeline.rs` for
dispatch). It decodes each recording ONCE and locates every enrollment span
and every utterance in that one decode: vectors from separately decoded files
can differ for reasons that have nothing to do with who was speaking.

## Why File-Backed Prepared Artifacts First

The ideal long-term design may use shared memory for the hottest local-model
paths. The first implementation should still use file-backed prepared
artifacts because:

- it is cross-platform
- it is easy to inspect and debug
- it keeps the protocol migration tractable
- it still removes Python-owned audio decoding and chunking

Once that design is stable, specific high-throughput paths can swap
`PreparedAudioRef.path` to a shared-memory handle model without changing task
semantics.

## What Gets Deleted

The redesign is intentionally not compatibility-first.

The following surfaces should be treated as disposable:

- the current JSON-lines worker framing
- process-path worker orchestration as an architectural center
- Python-side local-model audio preparation
- the old Python-owned pipeline orchestration that used to live in `pipeline_api.py`
- old cache formats that depend on Python-shaped intermediate results

## Incremental Processing Impact

Incremental processing does **not** justify a wider Python boundary.

Incremental logic remains Rust-owned:

- cache-key computation
- change detection
- reusable chunk selection
- per-command invalidation rules
- partial reinjection

Python workers should see only the final narrowed subset that Rust chooses to
recompute.

## Cross-crate implications

This redesign may justify additional Rust-side changes outside the
worker-pyo3 crate layout. Likely implications:

- the `batchalign` crate will want a dedicated prepared-artifact
  subsystem rather than ad-hoc temp-file helpers
- the `batchalign` crate may gain more raw provider normalization
  helpers
- the `talkbank-*` core crates (model / parser / transform) may need
  ergonomic Rust-side hooks if `batchalign` benefits from shared
  document or audio-domain utilities there

No current internal API should be treated as fixed.

## Rollout Plan

### Phase 1. Protocol spec and fixtures

Deliverables:

- this document
- canonical request/response examples
- Rust and Python golden fixtures for V2 envelopes
- drift tests that compare fixture decoding on both sides

Status:

- implemented

### Phase 2. Rust prepared-artifact subsystem

Deliverables:

- file-backed prepared-audio writer/reader
- lifecycle cleanup policy
- worker-facing descriptor types

Current implementation status:

- the first file-backed store exists in
  `crates/batchalign/src/worker/artifacts_v2.rs`
- it can write prepared PCM audio descriptors, prepared text descriptors, and
  inline JSON attachments
- production dispatch does not use it yet

### Phase 3. Forced alignment migration

Deliverables:

- FA requests use `PreparedAudioRef`
- FA requests use a Rust-owned prepared text payload artifact
- Python FA no longer loads audio from file paths
- Rust owns all chunk extraction before worker dispatch

Current implementation status:

- `crates/batchalign/src/fa/transport.rs` now narrows full-file and
  incremental FA orchestration behind a shared transport adapter instead of
  letting each path assemble legacy `batch_infer(task="fa")` payloads inline
- `crates/batchalign/src/worker/request_builder_v2.rs` now builds staged
  V2 FA requests from existing `FaInferItem` values
- that builder writes the transcript arrays into a prepared text artifact
- that builder extracts the model-ready PCM window into a prepared audio
  artifact
- `crates/batchalign-pyo3/src/worker_artifacts.rs` owns prepared text JSON
  and PCM audio reading, descriptor admission and attachment failure codes
- `crates/batchalign-pyo3/src/worker_fa_exec.rs` now owns the live V2 FA executor control plane,
  while `batchalign/worker/_fa_v2.py` stays as a thin Python host wrapper
- `crates/batchalign/src/worker/fa_result_v2.rs` now maps those typed V2
  FA results straight back into the established Rust FA alignment domain
- `crates/batchalign/tests/worker_v2_fa_roundtrip.rs` now proves the
  staged Rust request builder, Rust-owned FA executor control plane, and
  staged Rust result adapter already form one coherent cross-language seam
- `batchalign/worker/_execute_v2.py` now exposes a live `execute_v2` stdio
  handler that routes forced-alignment requests into the typed V2 executor
- `crates/batchalign/src/worker/handle/` (mod.rs + spawn.rs +
  ipc.rs + lifecycle.rs + protocol.rs) and
  `crates/batchalign/src/worker/pool/mod.rs` now carry that `execute_v2`
  op across the long-lived worker process boundary
- live full-file FA and incremental FA now use the V2 execute path in
  production, with the legacy V1 transport retained only as a narrow fallback
  seam

### Phase 4. ASR migration

Deliverables:

- local Whisper requests use `PreparedAudioRef`
- Cantonese provider ASR requests use typed `provider_media` inputs instead of the
  legacy batch-infer bag
- no Python-side local audio loading/chunking
- shared raw-result schema remains Rust-normalized after return

Current implementation status:

- `crates/batchalign/src/worker/asr_request_v2.rs` now builds typed ASR
  V2 requests with either Rust-owned prepared full-file audio artifacts or
  typed provider-media inputs
- `crates/batchalign-pyo3/src/worker_asr_exec.rs` now owns the live V2 ASR executor control
  plane, while `batchalign/worker/_asr_v2.py` stays as a thin Python host
  wrapper for local Whisper, Tencent, Aliyun, and FunASR
- `crates/batchalign/src/worker/asr_result_v2.rs` now maps typed V2 ASR
  responses back into the established Rust `AsrResponse` domain
- `batchalign/worker/_execute_v2.py` now routes all live Python-hosted ASR
  through the `execute_v2` stdio boundary
- `crates/batchalign/src/transcribe/` (directory module) now uses
  that live V2 path for all Python-hosted ASR; only Rev.AI bypasses
  Python and stays Rust-owned

### Phase 5. Speaker migration

Deliverables:

- complete the move from transitional media-path input to prepared audio once
  the speaker backends can consume Rust-prepared artifacts directly
- remove or isolate remaining global runtime overrides

### Phase 6. Remove legacy orchestration

Deliverables:

- keep the released worker surface infer/execute-only; no generic process-path runtime remains
- do not regrow a Python-side document-orchestration layer; the previous
  `pipeline_api.py` facade was removed and stays removed
- remove V1 worker protocol once all production tasks are migrated

## Acceptance Criteria

The redesign is successful when all of the following are true:

- Python no longer decodes, resamples, or chunks local audio for ASR or FA
- Python no longer owns shared result normalization or document-facing shaping
- the worker boundary is typed per task family, not a generic JSON bag
- the remaining Python code is mostly model loading, runtime calls, and thin
  transport adapters
- old cache compatibility is not preserved just for its own sake

## Immediate Next Implementation Step

The next concrete step after the live FA migration should be:

1. move the remaining Cantonese provider ASR engines onto typed V2 request shapes
   instead of the legacy batch-infer bag
2. stop sending one FA request per miss group once the typed path is stable;
   add a batched or multiplexed V2 execute shape if profiling shows the
   per-group roundtrips matter
3. remove the legacy FA transport once the V2 path has soaked

## Concurrent dispatch (GPU profile)

GPU profile workers support multiple in-flight V2 requests via request_id
multiplexing. This restores the model-sharing throughput of batchalign-next's
`ThreadPoolExecutor` while keeping the subprocess boundary.

### Python side

A worker launched with `--serving concurrent` runs
`_serve_stdio_concurrent(max_threads=K)` (K from `--gpu-thread-pool-size`)
instead of the sequential `_serve_stdio()`. The Rust pool decides the mode
(`worker/serving.rs::WorkerServing`) and routes by the same value; the worker
never derives it. The main thread reads stdin and submits each
request to a `ThreadPoolExecutor`. PyTorch releases the GIL during CUDA
kernels, enabling real concurrent GPU inference across threads sharing the
same loaded model weights.

```python
# Simplified concurrent serving loop
pool = ThreadPoolExecutor(max_workers=4)
stdout_lock = threading.Lock()

for line in sys.stdin:
    message = json.loads(line)
    pool.submit(_handle_and_respond, message, stdout_lock)
```

Responses are written under a stdout lock so JSON lines never interleave.

### Rust side

One transport, `SharedGpuChannel<W>` (`crates/batchalign/src/worker/pool/shared_gpu/channel.rs`),
serves both kinds of shared GPU worker and replaces the exclusive
`CheckedOutWorker` for GPU profile dispatch. It is generic over the writer;
`SharedGpuWorker` (`stdio.rs`) wraps it over a spawned child's stdio and owns
the process, and `SharedGpuTcpWorker` (`tcp.rs`) wraps it over a registry
daemon's TCP connection. Dispatch, the sequential ops, routing and liveness
are therefore one implementation:

```mermaid
flowchart LR
    subgraph Rust
        t1["Task 1: FA file A"]
        t2["Task 2: FA file B"]
        t3["Task 3: FA file C"]
        sem["dispatch_semaphore\n(Semaphore K=gpu_thread_pool_size)"]
        chan["SharedGpuChannel"]
        reader["Reader task"]
        p1["PendingDispatches: id=1"]
        p2["PendingDispatches: id=2"]
        ctl["ControlSlot"]
    end
    subgraph Python
        stdin["stdin reader"]
        pool["ThreadPoolExecutor\n(max_workers=K)"]
        th1["thread 1"]
        th2["thread 2"]
    end

    t1 -->|"acquire permit"| sem
    t2 -->|"acquire permit"| sem
    t3 -. "wait at gate\n(no timeout yet)" .-> sem
    sem -->|"register, write"| chan
    chan -->|"writer mutex"| stdin
    stdin --> pool
    pool --> th1
    pool --> th2
    th1 -->|"response(id=2)"| reader
    th2 -->|"response(id=1)"| reader
    reader --> p1
    reader --> p2
    reader --> ctl
```

Key components:
- **`dispatch_semaphore`** caps in-flight `execute_v2` calls per worker at
  `gpu_thread_pool_size`, so Rust dispatch concurrency matches Python's
  `ThreadPoolExecutor` capacity. **The permit is taken before the dispatch
  registers and before its timer starts**, so a caller waiting for a slot does
  not spend its per-request budget on queue-wait; see "The dispatch semaphore
  contract" below.
- **`writer: Mutex<W>`**: serialized writes so JSON lines don't interleave.
  Requests are serialized from the same `WorkerRequest` envelope the
  sequential handles use.
- **`PendingDispatches`** (`routes.rs`): the dispatches waiting for a reply,
  keyed by the typed `WorkerRequestIdV2`. `register` returns a
  `DispatchReceipt` whose `reply_within(limit)` yields a
  `DispatchReply = Result<ExecuteResponseV2, WorkerError>` (the worker's
  response, or the error its reply amounted to; see "Failure replies on the
  two worker paths"), or `None` at the time limit, ending caller interest. The pending owner
  retains its request/model leases, owned executor permit and job registration
  through terminal reply or stream retirement. An identical retry can rejoin a
  detached reply before new admission. Active duplicate IDs and changed input
  are refused. A consuming write guard retires an interrupted stream.
- **`ControlSlot`** (`routes.rs`): the one sequential op (capabilities,
  `ensure_task`, shutdown) waiting for its reply. Arming it
  (`arm_capabilities`, `arm_ensure_task(task)`) mints a `ControlRequestId`
  that the request carries, and the waiter holds a sender typed for its own
  reply (`WorkerCapabilities`, `EnsureTaskResponse`). A line answers the
  waiter only when it names it: a reply of the waiter's op (for
  `ensure_task`, about the waiter's `InferTask`), or a failure tagged with
  the waiter's id. So an op that timed out cannot have its late reply or its
  late failure taken as the next op's answer, and a task is remembered as
  loaded only from a reply about that task. A control gate is held for the
  complete round trip, so at most one op waits; shutdown, which does not take
  the gate, supersedes a waiting op and then waits only for its own
  acknowledgement.
- **Reader task** (`reader.rs`): reads every line and routes it to its owner
  (below).
- **Liveness**: both routes are state machines that CLOSE when the stream
  ends: at EOF, on a read error, after `MAX_RESPONSE_STDOUT_NOISE_LINES`
  consecutive noise lines (by the line rule every reader applies,
  `WireLine`: a JSON object is a message, anything else is noise), when the
  reader task stops any other way (its close-on-exit guard), or at
  shutdown. Closing answers every waiter through its own reply with the
  reason (`StreamClosed`: `ProcessExited` for a stream that ended, the
  retryable `OutputNoise` for noise, and at a stop the pool's reason:
  `PoolShuttingDown` when the pool shuts down, the retryable `WorkerRetired`
  when the pool retires this one worker and keeps serving) and
  refuses every later registration at once. `check_available` reads that
  state, for both transports: the GPU slot replaces a closed stdio worker,
  and `WorkerPool::live_gpu_tcp_worker` drops a closed daemon connection so
  dispatch falls back to a spawned worker and the next discovery sweep
  connects afresh (discovery replaces a closed entry and keeps a live one).
- **Loaded-task cache** keeps TaskLoad identities and their lease-owning
  Loaded proofs. `ensure_task` checks before and after taking the control gate,
  skipping IPC and another model-load lease on a hit. Both paths return the
  actual shared proof. A worker reply retains its own status and elapsed time
  in the log, while a cache hit creates no response measurement.

### The dispatch semaphore contract

**Architectural rule: Rust-side dispatch concurrency matches Python-side
serving capacity.** Python serves V2 requests through a
`ThreadPoolExecutor(max_workers=gpu_thread_pool_size)`. The Rust
`dispatch_semaphore` carries the same `K = gpu_thread_pool_size` permit
count, so at most `K` `execute_v2` calls are in flight per worker on
either side. The two sides are kept in sync by a single config knob.

The permit is acquired before `pending.insert()` and before the
`tokio::time::timeout` wrap, so each caller's timer ticks only during
the work that has been issued to the worker. A caller waiting for a
permit holds no timer. The owned permit transfers to submitted work, so a
caller timeout cannot falsely advertise executor capacity while the worker
still runs. Rejoining an identical detached request takes neither a new slot
nor another model/request lease. Stream retirement is the local ownership
boundary for an external daemon.

Tuning rule by underlying device:

| Device | `gpu_thread_pool_size` | Why |
|---|---|---|
| CUDA / real GPU (releases GIL on native calls) | 2-4 | True parallel inference inside one Python process |
| Apple Silicon CPU (MPS excluded for batchalign3) | 1 | GIL-bound CPU Whisper inference; higher values cause core contention |

The regression test for the contract:
`tests/gpu_concurrent_dispatch.rs::gpu_concurrent_dispatch_does_not_charge_queue_wait_against_per_request_timeout`
uses `test_delay_ms = 200`, `gpu_thread_pool_size = 2`, and
`audio_task_timeout_s = 1` to assert that N=16 concurrent callers all
succeed: each caller's per-request budget governs work-time only,
never queue-wait.

Verified source files:
`crates/batchalign/src/worker/pool/shared_gpu/channel.rs`,
`crates/batchalign/src/worker/tcp_handle.rs` (carries
`gpu_thread_pool_size` on `TcpWorkerInfo`),
`batchalign/worker/_protocol.py` (`_serve_stdio_concurrent`).

### Request/response correlation

`ExecuteRequestV2.request_id` and `ExecuteResponseV2.request_id` are the
multiplexing key. The reader routes each line to its owner:

| Line | Owner | Owner receives |
|---|---|---|
| `execute_v2` that decodes | the dispatch its `request_id` names | the response |
| `execute_v2` that does not decode | the dispatch its raw `request_id` names | `WorkerError::Protocol` |
| `op=error` with `request_id` | the sequential op whose request carried that id, else that dispatch | the reported failure's error, or `Protocol` if the envelope does not decode |
| `op=error` without `request_id` | the waiting sequential op | the failure |
| `capabilities` / `ensure_task` / `shutdown` | the waiting sequential op of that op (and, for `ensure_task`, that task) | the reply, or a refusal if it does not decode |
| `health` (no shared GPU op asks for it) | the waiting sequential op | a refusal |
| an op the protocol does not name | the dispatch it names, else the sequential op | a refusal |

**A line's failure reaches only its owner.** A line whose owner is not
waiting (its dispatch already timed out, or no sequential op is waiting) is
logged and goes nowhere else: it is never handed to another dispatch, a
dispatch-tagged error never reaches the control slot, and a reply or failure
of a sequential op that timed out never answers the next one. A line that names no
request fails no dispatch; the dispatches in flight are answered by their own
replies or by the stream closing. A response whose dispatch is gone is logged
at `WARN` as having no pending dispatch. The expected steady-state rate is
zero; the typical cause is a shutdown race. A burst of them during normal
operation indicates the in-flight cap is wrong, e.g. a `gpu_thread_pool_size`
mismatch between the Rust pool config and the daemon's spawn arguments.

### Failure replies on the two worker paths

The sequential handle (`WorkerHandle::execute_v2_with_progress`) and the shared
GPU reader turn the same failing line into the same `WorkerError`, through the
same `ReportedFailure` mapping, so `classify_worker_error` and the retry loop
in `infer_retry.rs` treat both paths alike:

| Worker line | Both paths return | Category | Retried? |
|---|---|---|---|
| `execute_v2` response the protocol refuses (for example success with no result) | `WorkerError::Protocol` | `WorkerProtocol` | No: the file fails |
| `op=error`, `kind` `runtime` | `WorkerError::WorkerResponse` | `ProviderTransient` | Yes, up to the retry budget |
| `op=error`, `kind` `bootstrap` | `WorkerError::Bootstrap` (worker `Exits`) | `WorkerBootstrap` | No: the file fails |
| `op=error`, `kind` `download` | `WorkerError::ModelDownload` (worker `Exits`) | `ProviderTransient` | Yes, on a fresh worker: the download may get through later |
| `op=error`, `kind` `out_of_memory` | `WorkerError::DeviceOutOfMemory` (worker `Serves`) | `MemoryPressure` | Yes, after a backoff |
| `op=error`, `kind` `invalid_request` | `WorkerError::RequestRefused` | `WorkerProtocol` | No: the same request is refused again |
| `op=error` envelope the protocol refuses (no `error` text, no or unknown `kind`) | `WorkerError::Protocol` | `WorkerProtocol` | No |

The sequential ops read the same mapping for their own kind of answer:
`ensure_task` through `ReportedFailure::into_ensure_task_error` and
capabilities through `into_worker_error`, on both transports.

**Worker restart is the one deliberate difference.** A sequential handle that
fails to decode a reply is discarded, because its single-flight stdout cannot
be trusted to be positioned at the next reply (`RequestFlight`). The shared GPU
worker is kept: its reader consumed the whole line and routes by `request_id`,
so the other dispatches in flight are still answerable. It is replaced when
its stream closes, which `check_available` observes.

### Profile routing

`WorkerPool::dispatch_execute_v2()` asks `WorkerPool::serving(target)`:
- `SharedConcurrent` (GPU with `force_cpu` off and a pool above 1) →
  `dispatch_gpu_execute_v2()` → `SharedGpuWorker::execute_v2()`
- `OneRequestPerProcess` (GPU with `force_cpu` or a pool of 1; Stanza in
  every runtime; IO) → `checkout()` → consuming `TrackedCheckout::run()` → admitted handle exchange,
  scaled to `max_workers_per_key` processes per key.

### Typed sequential control completion

Health, capabilities, infer, batch-infer and ensure-task each carry their
request-specific expected terminal and wait policy. The shared progress reader
returns an admitted ControlCompletion. Stdio reuse follows that proof, including
an explicit reported failure. Foreign or malformed terminals leave the exchange
in flight so checkout retirement handles uncertainty. Ensure-task completion
also checks the loaded task before confirming the original memory grant.
The existing infer and batch-infer wire pathways remain supported.

Text adapters admit the actual response population against the collected item
owner before application. Missing or extra results produce a worker-protocol
failure instead of indexing missing results or discarding extras.
