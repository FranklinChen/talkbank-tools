# Observability Architecture

**Status:** Current
**Last updated:** 2026-11-05 21:04 EST

## Release boundary

This page describes the current source tree, not whichever build happens to be
running on a particular host. Treat `/health` runtime identities and the
reported build hash as the authority for a live server. A health response is
evidence about that executable and its admitted Python workers; it is never
evidence that an unverified checkout, wheel, or documentation tree was
deployed.

## Overview

The batchalign3 server processes jobs through a unified runner shared by
direct mode and the embedded/local server. Both modes produce the
same `FileStatus` records, use the same error classification, and persist
to the same SQLite store. Fixing observability in the runner fixes it for
all modes.

The current experiment architecture has two deliberately distinct entry
lanes. Live execution resolves raw paid-service evidence before projecting it.
Offline transcribe replay admits fingerprinted *projected* artifacts; it does
not mislabel an older `_asr_response.json` as raw Rev evidence.

```mermaid
flowchart TB
    subgraph LIVE["Live paid-evidence lane"]
        M["Inference media"] --> Q["Typed Rev and speaker requests"]
        Q --> C{"Validated durable cache lookup"}
        C -->|"hit"| E["Completed raw evidence"]
        C -->|"miss"| A["Single-use inference authorization"]
        C -->|"miss + require-cache"| R["Typed precondition refusal<br/>Rev / speaker / FA identity retained"]
        C -->|"corrupt"| F["Fail closed"]
        A --> S["Provider or model service"]
        S --> V["Validate + required durable commit"]
        V --> E
        V -->|"invalid or commit failure"| F
        E --> P["Deterministic ASR / speaker projection"]
        E --> CE["Causal Rev / speaker evidence sidecars"]
        P --> PA["Projected ASR + exact turns artifacts<br/>(when debug evidence is enabled)"]
    end

    subgraph REPLAY["Fingerprint-admitted offline lane"]
        PA --> MF["Immutable replay manifest"]
        MF --> AD{"Verify media and artifact digests"}
        AD -->|"valid"| LR["AdmittedLegacyTranscribeReplay"]
        AD -->|"drift or malformed"| RF["Refuse batch before output or model load"]
    end

    P --> LP["Local speaker projection + two-pass utseg + CHAT construction"]
    LR --> LP
    LP --> UTE["Pre-CHAT and post-CHAT decision evidence"]
    LP --> CHAT["Final CHAT + replay receipt"]
```

The layers answer different questions: raw caches prevent duplicate paid work;
causal sidecars prove what request and cache resolution produced a result;
projected artifacts support the present offline replay boundary; segmentation
evidence supports decoder-policy analysis; and final CHAT is the user-visible
product. None can silently stand in for another.

## Current source-tree behavior

### Selected-worker engine identity

Task availability and execution identity are different facts. A pool-wide
capability snapshot can say that forced alignment is installed, but it cannot
say which model served an engine-specific worker key. Current dispatch therefore
queries capabilities from the exact worker selected by command, language, and
typed engine recipe. Cache lookup and commit use that selected worker's live
engine version.

Lazy-profile workers retain the engine recipe in `WorkerKey` even though they
load the model on demand. Wave2Vec and Whisper requests therefore cannot share
a task-only worker or reuse its `already_loaded` state. The lazy load completes
before the selected worker reports the version used for cache identity. Shared
stdio and TCP workers serialize control operations across the entire
request/response round trip, so an `ensure_task` response cannot be delivered
to a concurrent capability request.

The pinned ASR composition is NOT part of `WorkerKey`. It is injected at the
single spawn-argv site instead, and the reason is the key's own contract: the
composition is a pure function of the target, the language and the engine
overrides, which are exactly the three things the key already carries. Adding
it to the key would fragment the key without distinguishing anything, because
two keys that agreed on those three fields could never disagree on the
composition. Deriving it separately for the capability probe and for execute
would be worse still: those two derivations could drift, and the invariant that
the capability key equals the execute key would hold only by coincidence.
Injecting once at spawn keeps that equality a consequence of where the value is
computed rather than a property somebody has to remember, and the worker then
loads the composition once per process rather than re-reading it per request.

```mermaid
flowchart LR
    J[Typed command options] --> K[WorkerKey<br/>target + language + engine recipe]
    K --> W[Exact selected worker]
    W --> L[ensure_task for this recipe, every mode]
    L --> C[capabilities]
    C --> I[Selected engine version]
    I --> R[PipelineServices]
    I --> H[Cache lookup and commit]
    P[Pool-wide availability snapshot] -.->|never cache identity| H
```

### GPU workers are keyed by the job's model plan

A GPU-profile worker (ASR, forced alignment, speaker) hosts every task of its
profile, so one job's requests for different tasks belong on one worker. Its
key is therefore not derived from each request. Each command family's
dispatch plan (`FaDispatchPlan`, `TranscribeDispatchPlan`,
`BenchmarkDispatchPlan`, `MediaAnalysisDispatchPlan`) states the job's GPU
engines as a `GpuModelPlan` (`crates/batchalign/src/worker/pool/model_plan.rs`):
the worker-hosted ASR backend with its engine extras, the FA engine, and that
engine's fallback. Rust-hosted ASR (Rev.AI, whisper.cpp) is never a worker
resource and cannot enter a plan.

Routing builds the family plan before the capability probe; a refused plan
fails the job before any worker is probed. The probe and pre-scaling key the
command's worker with `WorkerKey::for_command`, which for a GPU command is the
plan's key (`GpuRoute::worker_key`), and every GPU request travels on a
`GpuRoute` the pool mints from the same plan. Under the profile bootstrap
modes every primary task of one plan has the same key, so an align job's UTR
and FA requests, or a transcribe job's ASR and diarization requests, reach one
worker, the one the probe selected. Under task mode (small hosts) a worker holds one
task's model, so each task keeps its own key. An FA group retried on its
engine's fallback goes to a worker keyed by the fallback engine alone, since
the job's main worker does not host it.

Two refusals keep the plan the only route. A request whose engines differ from
its route's plan fails with `PlanMismatch`, because its builder and the plan
chose separately. A GPU request sent through the request-keyed
`dispatch_execute_v2` fails with `UnroutedGpuRequest`; that path serves only
text and IO tasks.

```mermaid
flowchart LR
    F[Family dispatch plan] -->|gpu_models| G[GpuModelPlan]
    G -->|worker_key| K[Plan worker key]
    K --> P[Capability probe and pre-scale]
    G -->|gpu_route task, language| R[GpuRoute]
    R -->|dispatch_routed_v2| W[One GPU worker per plan]
    P --> W
    Q[Request-keyed dispatch] -.->|refuses GPU tasks| W
```

This distinction matters for experiments: a cache row labeled with another
worker's engine version is false provenance even if payload validation later
prevents the wrong engine from consuming it.

The one-time SQLite compatibility migration follows the same rule. Schema-2
FA evidence embeds the selected-worker version and may repair its row label
from that owned fact. Schema-1 evidence does not; a row whose requested engine
family contradicts its stored version family is copied byte-for-byte into
`cache_quarantine` with reason
`legacy_fa_raw_evidence_engine_namespace_unprovable`, then removed from live
lookup and never relabeled. Cache statistics therefore stop reporting the
known historical misnamespace without claiming a producer version the
evidence did not record, while the original row remains available for audit.
`batchalign3 cache stats` exposes the quarantined total and counts grouped by
that stable reason separately from live-entry counts.

### Rev paid-boundary identity

The current source tree makes the media identity used for a raw Rev cache
decision the same identity used at upload. `PreparedRevProviderMedia` records a
BLAKE3 digest, revisioned preparation recipe, and normalized upload filename.
`RevAsrEvidenceRequest` combines those with multipart MIME, language, expected
speaker count, request-policy revision, model alias, and request-identity
revision.

A cache miss is not merely a Boolean. It owns an inference lease and becomes a
single-use `RevAsrInferenceAuthorization`; consuming that authorization yields
one `AuthorizedRevEvidenceRun` and one private evidence-commit permit. The run
rereads and verifies the bytes before either Rev language ID or Rev
transcription can see them. Auto language legitimately makes both requests
inside that one run. A changed file fails as `ProviderMediaDrift`. The
old parallel pre-submission module and its optional provider-job-ID plumbing
have been removed, so no second path can submit before cache authorization.

For Rev transcribe and Rev-backed align UTR runs, `--debug-dir` now exports
that identity as a versioned, fail-closed `*_rev_evidence.json` causal record.
It joins source and prepared digests, recipe, exact multipart presentation,
request/model revisions, raw evidence key, cache outcome, transcript fidelity,
and ASR projection revision. It deliberately omits credentials and
machine-local source paths. UTR records carry their own named projection
revision and a stable
raw-key-derived logical identity, so multiple partial windows cannot overwrite
each other.

### Speaker invocation and cache evidence

Both `diarize` and dedicated speaker inference in `transcribe` use the same
resolver. A cache miss holds the request, the cache that authorized it, and
its single-flight lease. Executing the miss consumes it. The resolver verifies
the source bytes against the request digest, sends those bytes through worker
audio preparation, and commits the correlated reply to the same cache.
A hit carries the admitted result and has no inference authority.

```mermaid
flowchart TD
    Request["Speaker request and cache lookup"] --> Miss["Miss owns request, cache and lease"]
    Miss --> Verify["Verify source bytes and dispatch once"]
    Verify --> Reply["Correlated worker reply"]
    Local["Local loader verifies and retains three SHA-256 digests"] --> Reply
    Hosted["Hosted provider returns the completed job ID"] --> Reply
    Reply --> Fresh["Normalize and admit fresh speaker segments"]
    Fresh --> Raw["Persist raw result and its producer"]
    Request -->|Raw hit| SavedRaw["Admit and normalize the retained raw result"]
    Raw --> Derived["Persist derived segments and the same producer"]
    SavedRaw --> Derived
    Request -->|Derived hit| SavedSegments["Admit retained segments and producer"]
    Derived --> Receipt["Write receipt with current cache outcome and original producer"]
    SavedSegments --> Receipt
    Older["Older derived row without producer evidence"] -->|Unrecorded| SavedSegments
```

With `--debug-dir`, `*_speaker_evidence.json` uses trace schema 2. In addition
to source BLAKE3, preparation and normalization revisions, backend and expected
speaker count, it carries the raw and derived BLAKE3 cache keys, the outcome of
this lookup, and a versioned BLAKE3 digest of the exact projected segments.
The existing `model_revision` field records the request's model configuration.
The separate `producer` field records the worker request ID and dispatching
server build, together with what the backend observed:

- Local pyannote retains SHA-256 digests of the verified upstream pipeline
  configuration, segmentation checkpoint, and embedding checkpoint. The loader
  carries these observations on the handle it passes to inference.
- pyannoteAI retains the completed provider job ID. The hosted service does
  not expose a digest of the weights used for that job.

Re-normalizing a raw hit and replaying a derived hit both retain their original
producer. Older raw entries can supply backend evidence without a worker
invocation. Older local replies can leave the graph unreported. An older
derived entry without producer metadata explicitly reports `unrecorded`.
Cache identities stay compatible with existing entries.

The receipt omits the source path. The companion `<stem>.turns.json` retains
the normalized segments used for CHAT projection. Requested writes continue
to fail closed. A fresh run and its durable replay can have the same segment
digest and producer while recording different cache outcomes. This receipt
covers the speaker stage. Complete command provenance across all stages and
published outputs requires a separate completion receipt.

### Utterance-boundary decision evidence

Utterance segmentation has two observably different locations in transcribe.
Supported languages run a boundary model over timed, speaker-projected chunks
before CHAT construction; the optional `utseg` stage can run again over CHAT
main-tier words. `UtsegEvidencePhase::{PreChat, PostChat}` keeps those states
distinct, and the debug directory uses separate filenames for them.

Python's typed evidence preserves raw and applied semantic actions plus a
fixed-point sentence-end probability for every classified word. Omitted and
short-circuited words are explicit variants. The worker result carries model
ID, optional exact revision, and a vector parallel to the request words. Rust
admits the result into one of three source states only after checking payload
exclusivity and all vector lengths: boundary model with evidence, direct
assignments without evidence, or constituency projection. Only admitted
predictions can be applied.

An enabled `UtsegEvidenceSink` serializes a complete schema-2 trace before
opening its destination, writes through a same-directory temporary file,
fsyncs file and directory, and publishes atomically. It returns a typed error
instead of allowing a research run to succeed after losing requested evidence.
The trace keeps exact input words and assignments together with the source and
model evidence. This permits policy replay and confidence analysis without
another model invocation, while keeping the final CHAT free of dependent-tier
debug clutter.

### UTR word-alignment evidence

`UtrResult` retains the exact typed alignment plan used by UTR. Each
utterance is `matched`, `unmatched`, `excluded_marked_overlap`, or
`no_alignable_words`; a matched state owns a nonempty ordered match collection
and either a positive or nonpositive timing proposal. Deliberate first-pass
exclusion cannot masquerade as failure to match. Each word match records stable
utterance/word and ASR-token addresses plus an exact, case-insensitive, or
fixed-point fuzzy relation. Global and two-pass results are different variants,
so a timing-only overlap recovery cannot masquerade as a global word match.

Global projection consumes a source-bound prepared pass owning the transcript
borrow and its census, plan, anchors and retained timing bounds. A hint that
conflicts with preceding/following non-overlap timing is narrowed or refused,
without changing the selected plan. Review-required `projection_exhausted`
decisions retain the proposal and floor/ceiling; counts describe actual
mutation, not every selected match. Marked-overlap exemptions and original
bullets are preserved. Offline replay returns lexical evidence only, so it
does not demonstrate that production projection accepted a hint.

`UtrResult` fields are read through accessors rather than public construction.
UTR evidence construction lives in a dedicated module whose address
constructors remain private to the UTR implementation. Distinct utterance,
word, and ASR-token ordinal types prevent cross-domain index substitution.
The no-run constructor can represent only zero injected, zero unmatched, and
the observed already-timed count. Two-pass completion derives final counts
from a population-checked before/after bullet transition instead of balancing
increments and decrements. A population change is a typed refusal that makes
two-pass select the separately computed global result. A successful recovery
also removes the superseded pass-one unmatched decision. The serialized
summary and decision evidence therefore cannot disagree through those
construction paths.

The regular `_utr_result.json` debug artifact serializes this plan. The
offline `eval utr-alignment` action can reconstruct the same global plan from
an exact `_utr_input.cha` and `_utr_tokens.json` pair without model or provider
inference, after complete named CHAT admission with no tier exemptions. Its
report fingerprints both inputs and records the build identity; selected
correspondence does not by itself establish uniqueness or acoustic correctness.
For renamed snapshots, `--source-name` supplies the original transcript filename
without disabling filename checks. Schema 3 records its checked stem and
caller-declared basis separately from the replay input path and hash.
Schema 6 also records `interleaving`: bounded, read-only two-speaker lexical
observations for adjacent different-speaker turns. Each speaker's word order
is preserved and reference assignments are exclusive across both speakers.
The producer retains one selected optimum, every possible match, whether each
word can be omitted on an optimum, and correspondences common to all optima.
Cell-budget refusal is separate from completed ambiguous evidence.

Schema 7 retains that diagnostic relaxation and separately records the production
`local_interleaving` plan. Its whole-source DAG jointly selects singleton turns
or disjoint episodes of one turn and a following other-speaker overlap run, reserving reference words across
the transcript. Extending beyond the first adjacent turn requires typed-source
overlap continuations, not a guessed timing or text scan. It does not promote
independent pair observations. Search
envelopes produced by this proof include an `interleaved` scope with original
same-speaker `floor_ms`/`ceiling_ms` bounds; monotonic document envelopes retain
their existing encoding. Selection remains distinct from admitted common
correspondence. A pre-selection proof refusal is `refused` with a
`budget_exhausted` reason naming its anchored region and budget, not
`unmatched`: no unbounded monotonic rematch is performed just to populate an
inspection path. The refusal covers that region only; a timed utterance in it
is `retained_unsearched` (schema 9). See
[the bounded order model](../developer/backchannel-aware-alignment.md#bounded-partial-order-correspondence-kernel).

Schema 11 separates monotonic diagnostic inspection from common proof. An
independent 64,000,000-work-unit or 1,048,576-score-cell limit produces
`inspection_refusal` (`kind`, `limit`, `used`, `required_at_least`) rather than
publishing a partial `matches` population. Completed common proof still supplies
`admitted_matches`, proposals and anchors in `matched`/`interior_only` states.
An utterance without admitted common matches is `uninspected`, not `unmatched`;
if common proof is also refused, its existing refusal and the independent
inspection refusal are both recorded. Caller interruption produces no completed
observation. Ordinary completed selection retains its existing evidence fields.

The diagnostic relaxation uses the entire retained ASR lexical stream for
each pair; it does not reserve other turns' words or establish acoustic speaker
identity. It is **not itself authority for production timing or FA search**. Its
common matches cannot construct admitted UTR matches, anchors, timing hints
or output permission. The separate whole-source producer owns those reservations
and timing bounds; a plausible earlier repeat is not sufficient evidence to
select that location. Neither lexical analysis establishes acoustic accuracy.
This is intentionally separate from CHAT: BA3 does not restore `%xalign`, and
an observation sidecar does not authorize a production bullet or `%wor`
change.

```mermaid
flowchart LR
    CHAT["Clean typed CHAT"]
    TOK["Retained UTR tokens"]
    PLAN["UtrAlignmentPlan"]
    MATCH["Nonempty word matches<br/>and lexical relations"]
    PROP["Positive / nonpositive proposal"]
    RESULT["UtrResult debug evidence"]
    EVAL["eval utr-alignment<br/>offline replay"]

    CHAT --> PLAN
    TOK --> PLAN
    PLAN --> MATCH --> PROP --> RESULT
    CHAT --> EVAL
    TOK --> EVAL
    EVAL --> PLAN
```

### Forced-alignment decision evidence

When `align --debug-dir DIR` is enabled, BA3 writes a versioned, fail-closed
`<stem>_fa_evidence.json` causal trace. Version 0.3.0 writes schema 2. Version
0.4.0 writes schema 3,
which adds stable utterance ordinals to numeric monotonicity decisions while
retaining the schema-2 input-line coordinates for debugging.

The two coordinates deliberately name different spaces. `line_idx` addresses
the exact input `ChatFile::lines()` collection. It must never be used to index the
final document: provenance serialization may insert an `@Comment` header and
shift every following line without changing any utterance. The utterance
ordinal survives that header-only transformation. Research tooling therefore
derives and corroborates the ordinal from the exact input, then resolves it in
the output while checking speaker identity and normalized spoken tokens.

```mermaid
flowchart LR
    I["Exact input CHAT"] --> L["Input line index<br/>debug coordinate"]
    I --> O["Input-derived utterance ordinal<br/>stable coordinate"]
    L --> D["Typed FA decision"]
    O --> D
    D --> E["Schema-3 evidence sidecar"]
    I --> P["Alignment + provenance projection"]
    P --> H["Possible @Comment insertion"]
    H --> F["Final CHAT"]
    E --> C{"Corroborate ordinal,<br/>speaker, spoken tokens"}
    F --> C
    C -->|"all agree"| R["Resolved output utterance"]
    C -->|"drift"| X["Refuse the evidence join"]
```

This is an observability contract, not a claim that the trace is a complete
repair history. Current FA evidence retains pre-injection timings, scores,
origin chains, and typed decisions, but final post-processing still lowers
word timings into CHAT before a group-shaped evidence value can own them. The
resulting CHAT remains necessary when evaluating final word boundaries.

FA evidence schema 8 distinguishes an anchored piece's owned `first_word` and
`last_word` from its `context` word range and nominal ownership window. The
piece's `start_ms` and `end_ms` name the actual model audio request. Contexts
may overlap; their endpoints must not be interpreted as a shared acoustic cut.
Schema-7 pieces remain readable without `context`. A consumer that assumes
nonoverlapping request windows must explicitly refuse schema 8 until updated.

FA evidence schema 9 gives every stripping timing decision
(`start_regression_stripped`, `zero_duration_clamp_stripped`, and a
`yielded_to_kept_bullet` whose outcome is `stripped`) a `words_dropped` list
of the measured word intervals the strip removed, the records
`end_clamped_interleaved_words` already carried, and `dropped_word_timings`
includes them with the start or end the utterance conflicted with as
`bound_ms`. A schema-8 artifact has no such lists and does not read as a
schema-9 one; a consumer that joins removed intervals to the completion
account's `removed` causes must refuse schema 8 by name.

FA evidence schema 10 adds the `start_regression_raised` timing decision: a
start regression on an utterance marked `+<` is raised to the preceding start
instead of stripped. It carries `words_dropped` (the words wholly before the
new start) and `words_trimmed`, a list of the words cut to begin at the new
start, each with `measured_start_ms`/`measured_end_ms` and the kept
`start_ms`/`end_ms`. The matching removal effect, also
`start_regression_raised`, appears in `dropped_word_timings` (with the
preceding start as `bound_ms`) and in the completion account's `removed`
causes. In the same bump the `words_trimmed` count on
`end_clamped_interleaved_words` and on a `yielded_to_kept_bullet`
`start_moved` outcome becomes a list of the same records. Schema 10 also adds
the `search_corridor` decision and its `search_corridor` field on the decision
record: the window an order corridor gave an untimed utterance (`start_ms`,
`end_ms`) with the provenance of each edge (`floor`, `ceiling`: a
`measured` edge with its `ms` and the `utterance` that supplied it, the
`recording_edge`, `marked_overlap_unbounded` on a floor whose utterance is
itself marked `+<`, or `following_overlaps` on a ceiling, with the marked
utterance that stopped the chain). A schema-9 reader has no arm for the new kinds and reads a
count where a list now is, so it must refuse schema 10 by name.

### Submit-path retries

`BatchalignClient::submit_job` (`crates/batchalign/src/cli/client.rs`)
goes through the shared `request_with_retry` helper. The contract is narrow on
purpose and load-bearing for fleet-scale runs:

- **Retry class:** transient `reqwest::Error::is_connect()` or `is_timeout()`
  only. These cover the daemon's accept-gap class, the brief window
  during job finalization when the local server is restarting and a
  new submission gets `Connection refused`.
- **No retry on HTTP 4xx/5xx.** A deterministic server rejection (413
  payload too large, 400 validation failure, 409 conflict, 5xx panic-catch)
  is surfaced immediately as `CliError::ServerHttp { status, detail }`.
  Re-sending the same payload cannot fix it, and retrying would hide real
  configuration bugs. A content submission is split to the server's
  reported `max_body_bytes_mb` before sending
  ([HTTP body limits](../developer/http-body-limits.md#the-client-splits-to-fit)),
  so a 413 means the limit changed after the health check.
- **One serialization.** A request body is a `JsonBody`, serialized once;
  each attempt sends the same bytes.
- **Attempts and backoff:** `RETRY_ATTEMPTS = 3` total, exponential backoff
  starting at `RETRY_BACKOFF = 2.0 s` with `0.5×, 1.5×` multiplicative jitter.
- **Per-attempt timeout:** submission passes 120 s (large request bodies);
  health and result GETs pass 30 s. This is a parameter on
  `request_with_retry`, so the choice is explicit at the call site.

Regression tests live next to the implementation in `client.rs::tests`:
`submit_job_retries_transient_connect_errors` (points at reserved port 1,
asserts elapsed ≥ one retry × backoff × min-jitter) and
`submit_job_does_not_retry_413_length_limit_exceeded` (raw TCP listener
answering 413, asserts exactly one connection attempt).

The following sequence shows a submission against a daemon with a transient
accept pause, and the alt branch for a deterministic 413 rejection:

```mermaid
sequenceDiagram
    participant Cli as "BatchalignClient::submit_job\n(batchalign/src/cli/client.rs)"
    participant Retry as "request_with_retry\n(batchalign/src/cli/client.rs)"
    participant Daemon as "axum POST /jobs\n(routes/jobs/mod.rs::submit_job)"

    Cli->>Retry: method=POST, url=/jobs, body=JobSubmission\nper_attempt_timeout=120s

    Note over Daemon: accept-gap at finalize_job\n(store/queries/execution.rs)
    Retry->>Daemon: attempt 1 (reqwest send)
    Daemon--xRetry: ECONNREFUSED\nis_connect() = true
    Retry->>Retry: tokio::time::sleep(2.0s × jitter)

    Retry->>Daemon: attempt 2
    Daemon--xRetry: ECONNREFUSED\nis_connect() = true
    Retry->>Retry: tokio::time::sleep(4.0s × jitter)

    Retry->>Daemon: attempt 3
    Daemon-->>Retry: 201 Created\nJobInfo JSON
    Retry-->>Cli: Ok(Response)

    alt Deterministic rejection (no retry)
        Retry->>Daemon: attempt 1
        Daemon-->>Retry: 413 Payload Too Large
        Retry->>Retry: read_http_error_detail(resp)
        Retry-->>Cli: Err(CliError::ServerHttp{status=413, detail})
        Note over Retry: 4xx/5xx never retried, \ndeterministic rejection
    end
```

Diagram verified against:
`crates/batchalign/src/cli/client.rs` (`submit_job`, `request_with_retry`,
`read_http_error_detail`, constants `RETRY_ATTEMPTS`/`RETRY_BACKOFF`),
`crates/batchalign/src/routes/jobs/mod.rs` (`submit_job` handler),
`crates/batchalign/src/routes/mod.rs` (`RequestBodyLimitLayer`),
`crates/batchalign/src/types/config/server.rs`
(`default_max_body_bytes_mb`).

### Per-file progress

Each file tracks: status (queued/processing/done/diagnosed/error), stage,
current/total counters. `diagnosed` is terminal written output that carries its
admission findings and shortfalls, bounded (see the developer page on CHAT
validation failures); a job with diagnosed files is not a clean success
(`diagnosed_files` on the job list, CLI exit code 7).
While a worker startup or a model load of the file is queued for host
memory, its stage is `waiting_for_host_memory` ("Waiting for host memory");
while any of its worker checkouts waits on a saturated pool, it is
`waiting_for_worker` ("Waiting for a worker"); otherwise it is the stage its
pipeline last reported, with its counts: the store keeps the open waits and
the reported stage as two facts and derives what the file shows. The wait has no deadline: it is logged and
reconciled once per report interval, and ends as `PoolAccountingBroken` only
when a group it waits on counts the same workers nothing holds at two
consecutive intervals (see
the batchalign-workers page, saturation safeguards). Published via `RunnerEventSink::set_file_progress()` to the store
and broadcast over WebSocket to the dashboard.

### Batch-inference progress

For the batched-text commands (morphotag today; utseg / translate / coref have
the same shape and are not wired yet), the Python backend reports utterance
counts as it works, and those counts reach the UI as **per-file** progress on
the same channel every other command uses: `progress_current` /
`progress_total` on the file's status entry, under `FileStage::Analyzing`.

There is deliberately **no job-level aggregate**. One existed
(`BatchInferProgress`, with a REST field, a dashboard panel and a CLI summary
line) and it was retired on 2026-07-30 because it could not be made honest.

| Concern | Where it lives |
|---|---|
| Provenance-carrying report from a backend | `BackendProgress` (`runner/util/batch_progress.rs`) |
| Declared work + completions per file | `BatchProgressLedger`, projected as `SourceProgress` |
| Publishing cadence and shutdown | `BatchProgressReporter` (`execution/morphotag/progress.rs`) |
| Per-file handle threaded to the dispatch site | `BackendProgressPort` |
| Progress authority after the whole declaration is queued | `DeclaredBatchProgress`, `DeclaredGroupProgress` and `DeclaredChunkProgress` |

**Two scope rules, both learned by getting them wrong.**

1. **Each batch declares all of its language groups before dispatch.**
   The reporter receives the declaration as one message, including the totals
   for groups that will start later. Only an accepted declaration can issue
   group progress authority. If the report queue is full or closed, the batch
   still runs and sends no chunk counts. A finished first group cannot make
   a multilingual batch appear complete while other groups are waiting.
2. **Completions are keyed (source, group, chunk) and summed.** A language group
   is split into up to `max_workers_per_key` chunks, each its own request with
   its own counts, so aggregating them by language alone displayed `453/274`
   (165%) before this feature was removed in May. The chunk index is the key,
   not the request id, because a retry reissues the same chunk under a fresh id.

```mermaid
flowchart LR
    plan["Admitted batch and all language groups"] --> announce{"Queue the full declaration"}
    announce -->|Accepted| batch["Declared batch progress"]
    batch -->|Select declared language| group["Group progress authority"]
    group -->|Bind submitted item count| chunk["Chunk progress authority"]
    chunk -->|Admit matching counts| ledger["Per-file progress ledger"]
    announce -->|Full or closed| silent["Run without chunk progress"]
```

**Why the job-level aggregate went.** Its denominator only covered files that
had already been dispatched, and files are dispatched `num_workers` at a time.
So "1250/1500 utterances (83%)" meant "83% of the handful of files in flight",
rendered next to `0/740 files`, drifting up toward truth over hours. Under the
pooled batching it was written for, the same field was honest: everything was
pooled up front, so the denominator really was the job. Making it honest again
would require parsing every file before dispatch, which is exactly the up-front
work that was deliberately removed for interfering with per-file processing. A
file's own total, by contrast, is exact the moment its payloads exist.

If a job-level view is wanted later, the honest form is a rate or ETA computed
from COMPLETED files, not a mid-flight utterance percentage.

Provenance comes from the dispatch site, which knows the file, the language and
the chunk for certain. The wire event's `stage` field is ignored:
`batchalign/worker/_text_v2.py` writes `stage="stanza_processing"` on every
event, so it identifies nothing. Only a `request`-scoped event's counts are
reach the chunk's count admission. The event must agree with the submitted
chunk size. A load event or a count with a different total leaves the last
admitted utterance count in place.

```mermaid
sequenceDiagram
    participant Py as "Python backend\n(worker/_text_v2.py, 1 event/s/request)"
    participant Port as "BackendProgressPort\n(one per input file)"
    participant Group as "DeclaredChunkProgress"
    participant Drain as "Reporter drain task"
    participant Ledger as "BatchProgressLedger"
    participant Store as "Job store"

    Port->>Drain: BatchTotals {source_id, all groups and totals}
    Port->>Group: bind declared group and actual chunk size
    Drain->>Ledger: record()
    Drain->>Store: set_file_progress(0 / total)
    Py->>Group: progress_v2 {scope: request, progress: {completed, total}}
    Group->>Drain: Chunk {source_id, group, chunk, completed}
    Drain->>Ledger: record()
    Note over Drain,Ledger: publishes on a 2s cadence when changed,\nand republishes after 120s of silence
    Drain->>Store: set_file_progress(completed / total)
```

Shutdown is an explicit `CancellationToken`, not "the channel closed": every
port holds a sender clone, so inferring shutdown from the channel would make
`finish()` hang whenever a caller held a port a moment too long.

Verified against: `batchalign/worker/_text_v2.py`,
`crates/batchalign/src/execution/morphotag/progress.rs`,
`crates/batchalign/src/morphosyntax/worker.rs`,
`crates/batchalign/src/runner/util/batch_progress.rs`.

#### History, because this surface misled readers for months

- `15c88de2` (2026-04-28): a working drain loop existed in the legacy
  batched-text dispatch, plus a designed replacement that nothing constructed.
- `e8235c13` (2026-05-03): the working loop, the channel and
  `RunnerEventSink::set_batch_progress` were all removed. From then until
  2026-07-29 the type, the REST field, the dashboard panel and the CLI line all
  existed with **no producer**: `batch_progress` was permanently `null`.
- `c2236ab3` (2026-05-06): morphotag stopped accepting a job-level `--lang`. The
  golden tests covering this feature still sent one, so every one of them failed
  at submission with HTTP 400 and the coverage went dark three days after the
  feature did.
- An earlier revision of this page claimed a per-language "tagger" had FIXED the
  `453/274` overflow. It had not; the tagger addressed a different bug (all
  languages collapsing onto the shared `stage` label) and could not address the
  overflow, which comes from aggregating CHUNKS by language.
- 2026-07-30: producer restored, then the aggregate retired for the scope reason
  above. What survives is one honest per-file number.

### Job status authority: the local store

The observability contract for **job status** is now simpler: the local
SQLite store is authoritative for the local server control plane.

A file or utterance transitions through `Queued → Running → Completed`
inside one daemon's runner, and the store is mutated synchronously with the
transition. Conflict detection on resubmission reads that same store, so
status freshness depends on normal shutdown/recovery behavior rather than on a
second orchestration system.

When the server restarts mid-job, persisted rows can move through
`Running → Interrupted → Queued` during recovery. That state machine is the
observable source of truth for whether work should resume.

### Worker capability admissions

`GET /health.worker_capability_admissions` lists, per worker key that has
reported, the latest outcome of admitting its capability report
(`WorkerPool::record_capabilities`): `admitted` with the infer tasks the worker
supports, or `refused` with a typed reason naming the task:
`missing_engine_report` (an advertised task with no entry),
`unadvertised_engine_report` (an entry for a task that was not advertised) or
`engine_named_for_non_fa_task` (an engine name for a task other than forced
alignment, whose entries must be `null`). A refused worker is not used for
dispatch until it reports again and is admitted, and this list is where an
operator sees why, rather than only in a log line.

### Refused registry daemons

`GET /health.refused_registry_workers` lists the registry daemons the latest
discovery sweep found alive and refused to adopt because their registry entry
names another build, or no build (`worker/registry.rs`). Each entry gives the
daemon's worker key as its registry entry names it, its pid, and a typed
reason:

```json
{"worker_key": "profile:stanza:eng", "pid": 4242,
 "reason": {"kind": "foreign_build", "reported_build": "<their build>", "server_build": "<this build>"}}
{"worker_key": "profile:gpu:eng", "pid": 4343,
 "reason": {"kind": "unreported_build", "server_build": "<this build>"}}
```

A refused daemon is neither reaped nor removed from the registry, because it
may belong to a server of its own build. The remedy is to restart it with this
server's build: `batchalign3 worker stop`, then `batchalign3 worker start` for
its profile and language. Each sweep replaces the list.

### Content-addressed Python worker identity

`GET /health.worker_runtime_identities` reports the one Python runtime pinned
by this server process. A current stdio worker computes the identity once
before its ready signal and reports:

- Python semantic version;
- SHA-256 of the resolved Python executable bytes;
- SHA-256 of the executable `batchalign` package tree (relative names and file
  bytes, excluding bytecode caches, hidden/generated files, and the package's
  test subtree);
- SHA-256 of the exact loaded `batchalign_core` native extension bytes; and
- SHA-256 of the sorted installed-distribution name/version inventory.

The ready envelope contains no executable, environment, or package paths. Rust
parses it into `WorkerRuntimeIdentity`, whose private representation can exist
only after schema-version, nonempty-version, and lowercase full-digest checks.
The pool pins the first admitted identity rather than deriving identity from
the instantaneous idle-worker list, so the evidence remains visible while a
worker is checked out and after a crash. A later worker with a different
identity is destroyed before it can receive a job and produces a terminal
`RuntimeIdentityMismatch`; the server cannot silently mix code identities.
The websocket health snapshot carries the same field. Consequently the array
has exactly zero or one element, never a history of incompatible workers.

Package-tree admission is a typed operation rather than an open-ended `rglob`
inside the digest loop. Each admitted `RuntimePackageFile` owns both its
filesystem path and relative digest identity. Parallel-test scratch is outside
that type, so xdist can create or remove test files without changing or
crashing the worker identity handshake. If an admitted runtime file itself
vanishes while being read, observation fails with a controlled
`RuntimeIdentityError`; it does not publish a digest over a partial tree.
Changing an admitted runtime source or native/data file still changes the
identity. A regression test covers both halves of this policy.

The PyO3 extension has a separate admitted state, `LoadedNativeExtension`.
Construction requires the loaded module's `__file__` to name an existing file
with one of Python's recognized native-extension suffixes. A worker therefore
cannot become ready with only a package-version proxy for its Rust execution
path, and it cannot substitute an arbitrary file for the extension receipt.

An empty list has a precise meaning: this server has not yet observed a local
Python worker. It is normal before the first Python-hosted task, and a
Rust-owned Rev.AI-only workload may never start a Python worker. The current
stdio ready schema requires the identity, so a spawned local worker cannot
silently turn “identity missing” into an apparently complete health snapshot.
External TCP workers have their own registry and transport boundary and are not
represented as local stdio runtimes.

Implementation boundaries:

- Python observation and process-local freeze:
  `batchalign/worker/_runtime_identity.py`;
- ready emission: `batchalign/worker/_protocol.py`;
- validating Rust wire type:
  `crates/batchalign/src/worker/runtime_identity.rs`;
- ready retention: `worker/handle/{protocol,mod,lifecycle}.rs`;
- server-lifetime registry: `worker/pool/mod.rs`; and
- HTTP/websocket projection: `routes/health.rs`, `types/response.rs`, and
  `websocket.rs`.

### Worker crash diagnostics

When a Python worker crashes, stderr is captured via an `mpsc` channel
and attached to `WorkerError::ProcessExited { code, stderr }`. The
user-facing error message includes the last 500 chars of stderr (the
Python traceback tail). Persisted to `FileStatus.error` in SQLite.

### Heartbeat gap detection

The drain task warns if no progress heartbeat arrives for 120 seconds,
naming the stalled language groups. This catches stuck workers without
needing external orchestration.

Stall naming depends on the per-language tagger described above: without
the rewrite from `event.stage = "stanza_processing"` to the real language
code, every group would roll up under one key and `incomplete_groups()`
would always return `[]`. The per-language stage rewrite is a
load-bearing prerequisite for heartbeat-gap diagnostics.

### Language group timeouts

Each language group dispatch is wrapped in `tokio::time::timeout`
(default: `audio_task_timeout_s`, minimum 1800s). Timed-out groups
produce empty responses and a clear error, the batch continues with
other languages.

### Semaphore diagnostics

The bounded-concurrency semaphore in `batch.rs` logs:
- Total groups vs max concurrent before `join_all`
- Available permits on each acquire
- Language and item count per group

### Daemon log persistence

Daemon logs are appended on restart (not truncated). Previous session
diagnostics survive across daemon restarts.

### CLI failure hints

The failure summary shows the last 5 lines of worker stderr per file
and hints at the daemon log path.

## Known Observability Gaps

### Model loading is invisible

When a worker spawns, it loads ML models (Stanza, Whisper, Wave2Vec)
which can take 30-120 seconds. During this time, the job shows
"processing" with no progress. The worker emits a `ready` signal when
done, but this doesn't propagate to job-level progress.

**Needed:** A "loading models" stage at the job level. The worker pool
already knows when workers are spawning vs ready. This state should be
surfaced through `FileStatus.progress_stage` or a new job-level field.

**Files:** `worker/handle/mod.rs` (ready signal), `worker/pool/mod.rs`
(spawn tracking), `runner/util/file_status.rs` (stage reporting)

### Parse/validate phase is invisible

For batched commands, `run_morphosyntax_batch_impl` parses ALL files
sequentially before dispatching any workers. On 500 files with
validation warnings, this can take minutes. The job shows "0/N
processing" throughout.

**Needed:** A "parsing" stage with per-file progress during the parse
phase. Emit `set_file_progress` with `FileProgressStage::Parsing` as
each file is parsed.

**Files:** `morphosyntax/batch.rs` (parse loop at lines 49-83)

### Parsing is sequential

The parse/validate loop in `batch.rs` processes files one at a time.
For 500 files, this is slow. Parsing is CPU-bound (tree-sitter) and
could be parallelized with `rayon` or `tokio::spawn_blocking`.

**Architectural note:** Parallelizing parsing requires thread-safe
`TreeSitterParser` handles or per-thread instances. The parser is
not `Send` (tree-sitter limitation), so `rayon` with thread-local
parsers is the right approach.

**Files:** `morphosyntax/batch.rs` (parse loop)

## Source File Inventory

| File | What it observes |
|------|-----------------|
| `runner/util/file_status/` | `RunnerEventSink` trait, `set_file_progress` (split: `event_sink.rs`, `file_stage.rs`, `supervision.rs`, `tracker.rs`, `tests.rs`) |
| `runner/util/batch_progress.rs` | `ProgressReport`, `BackendProgress`, `BatchProgressLedger` and its `SourceProgress` projection |
| `execution/morphotag/progress.rs` | `BatchProgressReporter` (owns the ledger, publishing cadence, stall republish) and `BackendProgressPort` (per-file handle) |
| `execution/morphotag/mod.rs` | Drain task, heartbeat gap, progress publishing |
| `morphosyntax/batch.rs` | Language group dispatch, semaphore, timeouts |
| `worker/handle/lifecycle.rs` | Stderr capture, ready signal |
| `worker/error.rs` | `ProcessExited { code, stderr }` |
| `runner/util/error_classification.rs` | Error → user-facing message translation |
| `store/queries/file_state.rs` | Store methods for progress + WS broadcast |
