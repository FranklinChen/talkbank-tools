# align: Developer Reference

**Status:** Current
**Last updated:** {{git-dates:page}}

Implementation guide for the `align` command. For user-facing documentation,
see [User Guide: align](../../user-guide/commands/align.md).

The [current FA decision contract](../../reference/forced-alignment.md#current-decision-contract-and-evidence-limits)
distinguishes request feasibility, model output, durable serialization and
acoustic accuracy. The localized-population constructor requires supplied timing
or source-bound UTR search evidence before request admission, without a
proportional fallback. Passing structural admission must never
be described as proof that the supplied words occur in the requested audio.

---

## Implementation map

| Layer | Location | Responsibility |
|-------|----------|----------------|
| CLI args | `crates/batchalign/src/cli/args/commands.rs`: `AlignArgs` | UTR/FA engine flags, strategy, fuzzy, buffer params |
| Options builder | `crates/batchalign/src/cli/args/options.rs`: `build_typed_options` | Maps `AlignArgs` → `CommandOptions::Align(AlignOptions)` and anchors CLI media roots |
| Command declaration | `crates/batchalign/src/recipe_runner/catalog.rs` and `recipes.rs` | Catalog metadata and `ALIGN_RECIPE`; the FA pipeline owns input admission |
| FA pipeline | `crates/batchalign/src/runner/dispatch/fa_pipeline.rs` | Per-file FA orchestration: UTR → grouping → FA → injection |
| UTR dispatch | `crates/batchalign/src/runner/dispatch/utr.rs` | Resolved strategy construction and per-recording grouping context |
| UTR library | `crates/batchalign/src/chat_ops/fa/utr.rs` | `run_utr_pass()`, `inject_utr_timing()`, partial-window logic |
| FA library | `crates/batchalign/src/chat_ops/fa/` | Grouping, extraction, DP alignment, injection, postprocessing |
| Worker boundary | `batchalign/worker/_fa_v2.py` + `crates/batchalign-pyo3/src/worker_fa_exec.rs` | Rust owns request validation and V2 response shaping; Python hosts model callbacks |
| Model callback | `batchalign/inference/fa.py` | Whisper token onsets or indexed Wave2Vec word intervals with optional model score |
| Durable evidence | `crates/batchalign/src/types/traces.rs`, `runner/debug_dumper.rs` | Versioned, fail-closed FA evidence sidecar when `--debug-dir` is enabled |

Whisper's processor pads short audio to a fixed encoder capacity. The model
callback binds attention to the waveform's sample count, extractor hop length
and twofold encoder stride before normalization, median filtering and DTW.
Only the admitted observed prefix may produce token times. It rejects empty
or unsupported extents and a DTW index outside that prefix; padded silence is
not recording evidence. The same private alignment-window owner validates the
tokenizer prefix and terminal label against the attention rows, excludes
conditioning rows before normalization and DTW, and pairs every retained row
with its label during timed-token projection. Prefix labels retain zero times;
the terminal label remains an acoustic end sentinel. Missing or reordered DTW
rows cannot be zipped into a plausible partial response. This follows the
[upstream conditioning exclusion](https://github.com/huggingface/transformers/blob/main/src/transformers/models/whisper/generation_whisper.py)
without adding a transcript crop or inventing a word interval.
The caller still applies normal label reconciliation,
word-interval admission and output checking. Restricting the grid is not a
proof of acoustic accuracy or permission to clamp failed timings into place.
The reported FA identity includes this callback's algorithm revision; earlier
padded-grid or conditioning-contaminated evidence remains stored but cannot hit
the `whisper-fa-large-v2-lexical-window-v2` namespace.
Postprocessing without an utterance bullet retains the admitted producer end
and its provenance, including recording clamps, rather than applying the
onset-only fallback duration a second time. A missing boundary is not new evidence.

---

## Media-root admission

`AlignOptions::media_dir` retains a `MediaRootDeclaration`, serialized as the
same optional JSON string as before. This is unadmitted request/storage metadata,
not permission to search the filesystem. Historical relative declarations remain
deserializable, so one old job cannot prevent the job database from loading.

The CLI anchors relative roots to its submission cwd and returns a typed
`InvalidCommandOptions` refusal if that cwd cannot be read. Empty roots fail;
absolute roots and absent roots need no cwd lookup. Direct API submissions must
already declare an absolute root: `JobSubmission::validate` refuses ambiguous
values before job staging creates directories or writes files.

The selected alignment request retains the original root declaration.
`FaDispatchPlan::from_request` admits it and owns an `AbsoluteMediaRoot`. Its checked constructors preserve Unicode, symlinks and
`..`; they do not canonicalize, normalize, replace invalid bytes lossily or
claim existence. Unadmitted historical roots produce an explicit plan refusal,
never execution against a daemon-selected cwd. `FaFileContext` and media search
accept only the admitted root, not raw strings or declarations. Search order,
recording-name policy and subsequent media/inference admission are unchanged.

## Complete timing before normal output

CHAT validity and restored media linkage are not proof of completed alignment.
Input admission captures `RequiredFaTiming` from that source's typed lexical
words. Retry attempts share immutable obligations, not independently chosen
counts. Compound filler model labels are grouped under their original CHAT word;
replacement targets and nonalignable content do not invent new obligations.

After finalization, the same source owner measures the result against the
source: `RequiredFaTiming::admit` returns `FaCompletion::Complete` when every
required word retains a positive interval, or `FaCompletion::Partial` with an
`UntimedAccount` naming each utterance with untimed words, the words, and the
cause (`WindowRefused`, carrying the refused window grouping recorded, or a
resource constraint the planner met at a piece's smallest cut, such as host
memory with what the piece needed and what the host can ever offer;
`NotPlaced`, a run grouping could place in no request; `LocalizationUnavailable`;
`Removed`, carrying every `WordTimingRemovalTrace` the finalizer recorded for
the utterance, each the closed `RemovalEffectTrace` that removed measured
word timing and the intervals it removed; `Requested`, counting what the
requests that covered the utterance yielded from the run's group evidence;
or `Unrecorded`, when no decision names it and no request covered it, said
as such rather than given a cause the run did not observe). The removals are
read first, from `FaResult::timing_decisions` through
`FaTimingDecisionTrace::word_timing_removal`, which names every effect that
cannot remove word timing and yields a removal only when the effect removed
at least one measured interval, so a word the run answered and then removed
is never described by the request counts. The intervals themselves are
captured at the strip: `strip_utterance_timing` returns `StrippedTiming {
words_dropped }`, which every stripping `MonotonicityEffect` carries.
Both carry a second, separate account: the `ExclusionAccount` of every
utterance the transcript marks as not speech in the recording (`[+ diary]`),
made after admission checked that the output gave none of them timing (a
preserved source, which is not aligned, has none). A word of such an utterance is not a
required word, so it can never appear in the untimed account: the ruling of
2026-10-07 is that an intentional exclusion must not count against a file,
and the two accounts being different types is what keeps a note from ever
diagnosing one. It observes written `%wor` when present and the typed
main-word timing surface for a no-`%wor` projection; retained `%wor` does not
depend on a caller refreshing a second representation. `AdmittedFaResult`
lowers the completed account into its diagnostics before publication. Its
preserved and aligned document routes carry the same reporting and run-evidence
envelope, outside the document variant. The aligned route retains Chatter's
admitted model and its timing census until stamping.
Full and incremental alignment, retained `%wor` reuse and no-group paths share
this boundary. An empty lexical population has no word-timing obligation.
Declined alignment instead retains the separately admitted unchanged source,
as described below.

A partial result is written, never discarded: measured timing is kept, untimed
words stay in the transcript without bullets, and `AdmittedFaEvidence::shortfalls`
derives one `timing_incomplete` shortfall from the account (totals plus the
first 20 utterances), so the file is reported `diagnosed` (CLI exit code 7),
never clean. The complete account is logged once. A document in which no word
could be timed is written and diagnosed the same way. The exclusion account
leaves on its own channel. The stamped result returns an
`AlignedOutput { document, shortfalls, exclusions }` and `ChatOutput` carries the
exclusions beside the shortfalls. The writer retains them in both private
`WrittenOutcome` variants inside its `WrittenOutput` receipt.
`OutputReport::of` decides clean versus diagnosed from findings and shortfalls
alone. The receipt carries its actual input name through consuming completion.
`AlignmentCompletionFailure::SourceChanged` refuses output whose speaker,
recording designation or lexical slots no longer match the submitted
utterance. It remains an internal producer fault (HTTP 500). The same
applies to `OffRecordUtteranceTimed` when an utterance outside the recording
comes out with a timed word or a bullet the policy does not keep (see
[Utterances not in the recording](../../reference/forced-alignment.md#utterances-not-in-the-recording)). Complete timing does not prove acoustic identity or
accuracy: UTR missing/misplaced counts, FA assumptions and review decisions
remain evidence.

## `@Options: NoAlign`: strict pass-through

Files containing `@Options: NoAlign` are **returned completely unchanged**.
The pipeline performs zero modifications: no timestamps are added, removed,
or adjusted, no `%wor` tier is generated or updated, and no legacy decision
tiers (`%xalign`, `%xrev`) are stripped.

The rationale is that a researcher who sets `@Options: NoAlign` has explicitly
opted this file out of all alignment processing.  Batchalign must respect that
decision for valid inputs, including for cleanup passes that might seem benign
(such as monotonicity enforcement). Invalid retained CHAT must be refused;
the option does not authorize writing invalid input unchanged.

If a file with `@Options: NoAlign` carries validation errors from a previous
FA run, the correct fix is to repair the file manually or remove the option,
re-run align, and re-add the option if still needed.

Implementation: `read_fa_source_named` pairs the original source with its parse and
completely admits a `NoAlign` document before issuing its unchanged-output
capability. UTR and FA inference are skipped for that admitted branch.
`FaAdmission::pass_through` consumes the capability, not independent text and
model arguments. The writer retains the original bytes without serialization.
Media preparation remains a separate dispatch step; this is not a promise to
skip every media-access check. See the authoritative
[command admission contract](../../architecture/command-contracts.md).

"Zero modifications" includes the `[fc-ba3 align ...]` provenance comment. Until
this became a transition on the typed proof
(`PostValidated::with_provenance_injected`), the dispatch seam stamped that
comment onto NoAlign and dummy documents too, so the sentence above was false by
one line. A pass-through is now returned untouched by the provenance stamp.

---

## Input admission

`fa/input.rs` selects a source-bound retain/reuse-versus-regenerate plan before
media preparation or inference. Chatter completely admits the original document
to retain valid `%wor`, including partially reusable timing. If that fails,
only concrete word-tier candidates may be removed. Retained structure must pass
all normal checks, except that discarding its only recorded timing may issue an
explicit pending linked-media timing obligation rather than complete validity.
That source-bound obligation travels with the working model and each retry
until UTR/FA establishes timing and full checked output admission succeeds.
It cannot authorize unchanged output, and headers are not edited to excuse it.
A source with linked `@Media` and no timing at all, the state before a first
alignment, is admitted the same way: Chatter's timing-regeneration validation
runs every rule and returns E544 as the pending obligation, under the origin
`NeverTimed`, so its messages speak of alignment rather than regeneration.
A third origin is established by align itself, not by Chatter:
`OffRecordTimingOnly`, a linked source whose only timing was on utterances
not in the recording. Chatter admits it as timed, but input admission removes
the notes' timing from the working document (`strip_off_record_timing`), and
when nothing is left and no note keeps a bullet the output will carry
(`MainBulletAuthority::restores_off_record_bullet`; `derive` keeps none),
`off_record_timing_only` records the same obligation against the admitted
`@Media` declaration's span (`AlignableMedia` carries it). Its messages name
the note and the remedy (`OffRecordTiming::BulletNotKept` adds
`--main-bullets keep`; `WordTimingOnly` does not). `OutstandingTiming` holds
the declaration's span and the origin, so both kinds share
`require_output_timing` and `admit_grouping`. A
`NoAlign` or dummy file keeps its E544 refusal, since align would write it back
unchanged. Admission also decides the `@Media` declaration of every actively
aligned source (`AlignableMedia`): absent, `missing` or `notrans` is refused as
input before any work, with the header change named, and so is a pending
obligation under `--main-bullets exact`, which could never meet it. The table
is in the [forced-alignment reference](../../reference/forced-alignment.md#what-align-accepts).
The source-admission owner also observes attempted output timing before final
construction admission: an inference request or response alone does not discharge
the obligation. If no timing survived, it reports `evidence_unavailable`; other
output defects still require complete checking and remain internal failures.
Main-tier, header, morphology,
grammar and other retained faults remain refusal grounds. Producer/internal
failures are never regeneration permission.

CA selects preservation, without a word-tier exemption. `NoAlign` requires
complete original-source admission and retains byte-exact output proof. The
working disposition owns the admitted model across retries. Only its active
payload can receive UTR, and each attempt carries the same source admission
and matching anchors. There is no free model-plus-diagnostics constructor or
generated-CHAT reparse. After mutation, all output paths still require complete
typed construction admission. See [command contracts](../../architecture/command-contracts.md).

An active incremental run admits the declared prior through `RetainedFaPrior`
before media preparation or UTR. The immutable proof survives retries, and
`process_fa_incremental` reads its admitted model without reparsing. Unreadable
or invalid priors refuse the file instead of silently falling back to a full
run. See [Command Contracts](../../architecture/command-contracts.md) for the
authoritative policy and current enforcement scope.

---

## Cache key structure

FA group keys are BLAKE3 hashes over:

- audio identity (BLAKE3 of the source recording's bytes; see
  [audio task cache](../../../architecture/runtime/audio-task-cache.md) for how
  rows keyed by the earlier path, mtime and size are carried forward)
- file-relative audio window (`start_ms`, `end_ms`)
- normalized word sequence
- typed FA engine
- response-schema discriminator where required
- for onset-only engines, the text/healing mode that affects parsed timings

The cache backend namespaces that key by task (`forced_alignment`) and the FA
engine the worker keyed by the file's declared language reported, admitted at
the per-language capability gate (`FaWorkerAdmission`, once per language per
job, one memo cell per language so a language's probe, which may include a
first model download, never holds up another language's files) and carried as
`FaCacheNamespace` byte for byte, so evidence cached by
earlier builds stays admissible. A worker that supports FA but names no engine
cannot align: every file of that language fails naming the task rather than
inventing a namespace.
Word-interval keys carry
`model_score_v1`: this intentionally retires historical interval entries that
deserialize correctly but predate score retention. Whisper has no interval
score to recover and keeps its established cache namespace.

UTR ASR results are cached separately per audio segment (file path + start_ms
+ end_ms). Segment cache hits avoid re-running ASR on already-processed
windows during the partial-window optimization. Full-file and segment entries
both live under the UTR engine's own namespace (`UtrAsrCacheNamespace`,
`utr-asr-v1:<engine wire name>:<composition>` followed by one
`|<role>=<id>@<revision>` per model), not under the FA engine's version, so
changing the FA model no longer discards UTR ASR results, and changing a
recovery model no longer silently reuses rows produced by the previous one.

The `[fc-ba3 align | ...]` stamp records `fa=` (the reported FA engine),
`main_bullets=` (`derive`, `keep` or `exact`, always written) and, when a
timing-recovery pass actually ran (the pre-pass or the retry fallback),
`utr=` with the recovery engine's name (`rev`, `whisper`, `tencent`) and
`utr_model=` with the models its ASR responses reported. A file whose
utterances were all timed, so that no pass ran, records neither. The record is
a `UtrContribution` on `AlignAudioTask`, updated from each pass's
`UtrPassOutcome`: `NothingUntimed` records nothing, `Recovered` records a
`UtrProducer` (engine and `UtrModels`, folded over every window's response in
a partial pass).

Cache implementation: `crates/batchalign/src/cache/` (hot: moka,
cold: SQLite). Bypass with global `--override-media-cache`.

`align` has two independently resolved cache tasks. `FaParams::cache_policy`
governs `forced_alignment`; `FaDispatchPlan::utr_cache_policy` governs both
the initial and fallback `utr_asr` passes. Do not collapse the latter into
`FaParams`: selective refresh and replay experiments depend on changing one
policy without changing the other. `--require-media-cache` resolves both to
`RequireCache` and prevents either unresolved boundary from authorizing
inference.

`FaParams` carries the admitted `AlignBoundaryOptions` value through
dispatch. Gap healing, existing `%wor` boundaries, end overlap and main
bullet authority stay together as they were decoded. The CLI and stored
job use the same option type. `FaParams::projection_policy()` combines the
engine-derived `WordEndPolicy` with the typed existing-word and end-overlap
policies. Full, incremental, all-`%wor`, and empty-group paths
consume that single `FaProjectionPolicy`, preventing execution shape from
changing the local interpretation of the same evidence. The local policies are
deliberately absent from `cache_key()`: changing any of them must replay the
same evidence, not create a new inference identity.

`MainBulletPolicy` is not part of that value: the dispatch binds it to the
input's own bullets at the single parse (`MainBulletAuthority::bind`, before
the UTR pre-pass can write bullets of its own), carries the result with the
model through the route decision (`FaWorkingDocument`, then `CompleteWor` or
`ActiveAlignment`), and each path pairs it with the projection policy in one
`FaProjection` that every projection entry point takes. See the
forced-alignment reference, "Kept main bullets", for what each phase does with
a kept bullet and the proofs that order them.

The final phase is also typed. Fresh injection produces `FaApplied`; a
no-injection path can only enter through `finalize_without_injection`. Both
must produce `FaFinalized`, which runs `BulletRepairPolicy` first and
`EndOverlapPolicy` monotonicity second. Only `FaFinalized` can enter
`FaDecisions`. This prevents the former incremental defect where monotonicity
clamped away a small overlap before optional repair could average it, and the
former reuse defect where no-injection paths silently selected the default
overlap policy.

Each `ResolvedGroup` keeps its source group, answer and trace inputs together.
One traversal binds utterance ordinals to editable utterances and source line
coordinates. Each group captures its pre-injection evidence before handing its
timings to a cursor that moves them into CHAT word slots. In each
utterance, `ProjectedUtterance` binds those tokens to the actual mutable CHAT
words, carrying each word's role and pending timing together. It finishes
healing and clamping before writing each settled interval once. That write
also computes the word hull and leading filler coverage. Only a revisable
main bullet has a mutable destination, and it consumes that coverage without
rescanning the utterance. Decision records use the bound coordinates.
Only successful projection returns the original evidence along with the
working CHAT state.

Gap healing scans the spoken-word slots in reverse. The successor state is
a timed adjacent word, an untimed slot, or the utterance end. An untimed
word or untranscribed material blocks a bridge, including sound-bearing
tokens that have no `%wor` slot. Omitted words do not block adjacency. Only
the final spoken word can inherit a retained utterance end for an onset-derived
interval. A shared-edge rebalance first checks that the original meeting
point is covered by the producing bounds of both edges, then checks the
proposed replacement against those same bounds. A temporary touch from
healing beyond one request's limit cannot authorize moving the other word.
The independent request-end clamp still settles the healed interval.

```mermaid
flowchart LR
    group["Resolved group owns its answer"] --> snapshot["Capture the original timing evidence"]
    snapshot --> cursor["Move timings into one model-token cursor"]
    cursor --> slots["ProjectedUtterance owns mutable CHAT words"]
    source["Observe the utterance bullet and prior word tier"] --> slots
    slots --> heal["Heal adjacent timings and stop at untimed spoken words"]
    heal --> repair["Corroborate the original shared edge against both requests"]
    repair --> move["Admit the replacement edge against the same limits"]
    move --> settle["Settle each interval within its producing limits"]
    settle --> result["Write words, tally origins and retain word coverage"]
    result --> main["Derive only a revisable main bullet"]
    main --> final["Apply kept limits, ordering and final word-tier policy"]
```

On the audio route, `refresh_submitted_wor()` assesses reuse against the
working document after UTR and applies the admitted slots together. It uses
compatibility preservation so submitted bullets can continue to localize
the same audio for cache lookup. The affected utterances join the same
`FaApplied` write phase as fresh injection through `FaApplied::also_touched`.
That phase writes `%wor` once after `EndOverlapPolicy` resolves. The
refresh producer keeps the applied intervals for preparation. Later stages
use those slots directly and derive the write targets from the same records.
Before candidate-cache reads, each source group either owns admitted reuse or
enters planning. An unchanged group carries that decision to the ledger. New
geometry from a resource partition crosses reuse admission once with its own
word slots. Each utterance's model population must match its retained slots.
Covered groups create no reply slots. If a split reveals usable transcript
timings, the file has partial output even when the host cannot fit any fresh
request. The host-memory refusal remains attached to the unaligned ranges.

Refreshing a `%wor` tier and injecting fresh inference use different slot
domains. A compound filler occupies a single CHAT word slot. The model request
can split the same filler into several parts, which fresh projection merges.
The refresh state admits intervals with Chatter's canonical `%wor` membership
and writes each interval to the same word. It never feeds those intervals to
the model-token cursor.

The all-reusable route keeps its admitted transcript and selected intervals
in `CompleteWorDocument`. The local task consumes that model and applies the
selection once, with no recording, grouping or model requests. `NoAlign`
likewise moves its unchanged source directly into writeback. These routes
skip the worker retry loop and its per-attempt progress forwarder. The same
file writer publishes either route. For refresh, the finalization phase
enforces ordering and writes the affected word tiers. The explicit projection
policy applies after evidence collection. Only the recording route can
enter worker admission, obtain a cache namespace and retain per-request
worker evidence. `FaExecutionEvidence::TranscriptOnly` carries no such
payload. The refresh stamp records `timing=refreshed_from_wor`, and its
debug receipt omits the optional `engine_version`. In the production write phase,
`WorPlan` consumes the accumulated injection, refresh, retry and ordering
targets. It deduplicates the worklist in place and writes each affected
`%wor` in one forward walk from the ordered document. A suppressed plan
does not accumulate or visit those write targets.

```mermaid
flowchart LR
    I["Admitted CHAT + existing %wor"] --> S{"Every required word has reusable timing and no forced rerun?"}
    S -->|Complete| CR["CompleteWorDocument retains source and admitted slots"]
    CR --> CF["Consume the admitted model in one local refresh"] --> PHASE
    S -->|Needs audio| W["Admit the worker and its cache namespace"]
    W --> R["Assess working CHAT after UTR and refresh admitted slots"]
    R --> G["Stable group windows<br/>and raw cache keys"]
    R --> OBS["Carry the applied CHAT slots from refresh"]
    G --> E{"Evidence state"}
    OBS --> E
    options["Admitted AlignBoundaryOptions"] --> params["Carry the complete boundary policy in FaParams"] --> P
    E -->|raw hit| GR["ResolvedGroup owns source and answer"] --> P["FaProjectionPolicy"]
    E -->|wor reuse| WR["Group owns admitted transcript slots through planning"]
    WR --> WRITE["Ledger projects retained timings without opening replies"] --> P
    condition["Resource partition reveals transcript coverage"] --> WR
    E -->|required miss| F["EvidenceUnavailable refusal"]
    P -->|Preserve prior bounds| C["Compatibility word projection"]
    P -->|RebuildFromEvidence| H["Admitted word hull projection"]
    C --> PHASE["FaApplied or typed<br/>no-injection projection"]
    H --> PHASE
    PHASE --> B{"BulletRepairPolicy"}
    B -->|Disabled| O{"EndOverlapPolicy"}
    B -->|Enabled| RPR["Gap fill, live overlap repair and ordered timing withdrawal"] --> O
    O -->|"PreserveCrossSpeaker (default)"| X["Same-speaker: 3-way resolution\nfrom measured hulls;<br/>cross-speaker: untouched"]
    O -->|ClampAllAdjacent| COMP["3-way resolution for EVERY\nadjacent pair, any speakers"]
    X --> WOR["Consume deduplicated WorPlan<br/>in one forward write pass"]
    COMP --> WOR
```

---

### Optional bullet repair

Optional bullet repair retains the observed entry in each gap fill or timing
withdrawal. Its reported decision comes from applying that entry once. Small
overlaps bind the two editable utterances and the live file-order successor
before changing either target. Later pairs see earlier edits. Repair visits
speaker streams in first-appearance order, and the timing withdrawal pass
reads the updated bullet population after overlap repair.

```mermaid
flowchart LR
    snapshot["Observe current bullet entries"] --> fill["Consume admitted gap fills"]
    fill --> pair["Bind live editable overlap pairs and their successor"]
    pair --> reread["Observe the resulting starts again"]
    reread --> segment["Admit revisable segments between kept anchors"]
    segment --> withdraw["Consume selected timing withdrawals"]
    withdraw --> evidence["Report withdrawals in source speaker order"]
```

Whole-utterance timing withdrawal uses the same CHAT word walk as evidence
collection. Taking an inline bullet gives the recorded interval. Parser
cleanup follows Chatter's container API into quotations, retraces and other
groups, so a later pass cannot read a nested timing that the run withdrew.

## Four-state evidence resolution

Each FA group is checked for reusability in priority order before inference:

**Tier 1: Reuse from `%wor` tier**

If all utterances in a group have clean `%wor` timing from a previous run,
those word timings are used directly without re-processing. This is the fastest
path and requires no worker inference.

**Tier 2: Raw-evidence replay**

If Tier 1 doesn't apply, prefer the immutable worker-protocol response. BA3
re-admits it against the current request facts, then runs the current Rust
projection. It checks that the resulting slots fit the request before using
them in place of preparation. This lets local reconciliation change without
running the model again.

**Tier 3: Versioned derived-timing fallback**

When raw evidence is absent or refused, an admitted derived timing envelope can
still satisfy the group. It must prove the requested engine, selected-worker
version, semantic key, word cardinality, and containment in the request
window. Historical bare vectors cannot prove direct-versus-fallback
provenance. A refused row follows the normal preparation path when permitted.

**Tier 4: Authorized inference**

Only a miss at all three earlier states reaches the worker. `RequireCache`
cannot construct the authorization value needed by the worker batch. A direct,
version-identified worker response is stored in both raw and derived layers;
fallback output is valid for the live run but deliberately remains uncached.

```mermaid
flowchart TD
    G["Current FA group<br/>audio window + words + engine"]
    W{"Complete, corroborated<br/>%wor timing?"}
    R{"Admitted raw worker<br/>evidence?"}
    RP["Replay through current<br/>Rust timing projection"]
    RG{"Replayed slots fit<br/>this request?"}
    D{"Versioned derived timings<br/>fit this request?"}
    CACHED["Retain checked cache result<br/>for this request scope"]
    P{"Cache policy permits<br/>inference?"}
    A["Typed inference authorization"]
    I["Worker inference"]
    V{"Direct version-identified<br/>evidence?"}
    C["Commit direct raw evidence<br/>and versioned derived timings"]
    L["Use fallback/unaligned result<br/>for this run only"]
    F["Fail closed:<br/>required evidence missing"]
    O["Apply current CHAT/%wor logic"]

    G --> W
    W -->|yes| O
    W -->|no| R
    R -->|yes| RP --> RG
    R -->|absent or refused| D
    RG -->|yes| CACHED
    RG -->|geometry refused| D
    D -->|yes| CACHED
    CACHED -->|Match to its reply ticket| O
    D -->|no| P
    P -->|UseCache or SkipCache| A --> I --> V
    V -->|yes| C --> O
    V -->|no| L --> O
    P -->|RequireCache| F
```

Implementation: `crates/batchalign/src/fa/mod.rs` and
`crates/batchalign/src/fa/transport.rs`.

---

## Worker IPC: FA task (V2 protocol)

```text
Client → Worker: execute_v2 request (abridged)
{
  "task": "fa",
  "request": {
    "backend": "wav2vec" | "whisper" | "wav2vec_canto",
    "audio_ref_id": "...",
    "payload_ref_id": "...",
    "text_mode": "char_joined" | "space_joined" | "char_spaced"
  },
  "attachments": ["prepared audio", "prepared text payload"]
}
```

Worker → Client is one of two typed results:

- Wave2Vec/Cantonese: one indexed optional interval per requested word,
  `{start_ms, end_ms, confidence?}`. Rust validates the count and applies the
  intervals directly; there is no DP remapping.
- Whisper: token text plus onset time. Rust uses DP alignment to reconcile
  those returned tokens with CHAT words and derives word ends because the
  engine did not measure them.

The Python Wave2Vec callback duration-weights token-span scores into a word
score before crossing the V2 boundary. Rust validates that optional score as a
finite value in `0..=1`, stores it quantized to millionths, and keeps it
separate from boundary provenance. The score is not treated as a calibrated
probability.

---

## UTR strategy resolution

### Source-bound recovery and retry

The recording route retains its admitted CHAT model and counts timed and
untimed utterances from the submitted census. The paid-work pre-pass, initial
recovery and fallback reuse those counts from the same source. Only a source with an
untimed utterance in the recording can supply `SourceBoundUtrInput` to the
recognizer. A fully timed source with untimed diary notes can still be
force-aligned, but its recovery step never calls recognition. FA attempts
edit copies of the retained source.

Recovery prepares one request plan from the source, measured recording, engine
and language. For a windowed plan, a forward scan of the submitted spoken
bullets opens an untimed run and closes it at the next timed utterance or
recording edge. It pads, merges, and admits the windows against the measured
recording. The executable window plan requires a first bounded window.
Collapsed windows leave the whole-recording fallback available.

The paid-work pre-pass borrows the plan to count whole recordings
or windows. Initial recognition and an authorized fallback borrow the same plan
and check its input identities before cache or inference work. A partial
attempt consumes its execution authority and borrows the admitted windows in
order. The first successful response opens the completed-window ledger.
Each pending window owns its cache key and response coordinates. Progress
comes from the responses this attempt actually completed. If a window stops
the attempt, whole-recording recovery carries the planned bounds, stop
reason, and only the completed responses from that attempt.
If duration measurement failed, the pre-pass counts an unavailable recording
and recovery reports the retained probe refusal. If window planning chooses
whole-recording recovery, the plan carries the reason into both passes.

Evidence preparation consumes either one whole-recording response or the
completed window ledger. A whole-recording pass preserves provider token order
and owns one current response. A whole-recording fallback can also carry the
abandoned attempt. A completed windowed pass keeps its responses in request
order and sorts their accepted tokens by recording time before normalization.
Both derive the model summary from the responses used by that pass. These
transitions construct the existing schema-3 sidecar shape.

The global search selects one `AnchorChain` from its utterance census.
It partitions the search with that chain, then returns the correspondence
plan and the selected chain together. Projection consumes the selected
chain into an utterance-indexed lookup for its bounds. A source bullet
outside the selected chain can keep its timing without constraining the
projected hints. The two-pass strategy uses the same global search and
projection for its first pass.

An audio-backed source becomes `ReadyAlignment` when it either finishes the
initial recovery decision or explicitly skips it. The ready state owns the
current anchors and one recovery history for that source. Each successful
slot owns the exact source-checked observation, producer and input responses.
The recovery branch carries the plan with that ready state. A
fallback consumes the source's one permit and holds an exclusive borrow until
the observation is recorded in the fallback slot. An observed history always
has an initial slot. Publication takes the latest successful producer and
emits failures in initial-then-fallback order, deriving their labels from
the slots. A successful fallback therefore keeps any initial failure in
the diagnostics. Cancellation and internal faults stop recovery at admission.
Each FA attempt takes a snapshot of that history, sharing the retained
observations. The schema-3 sidecar serializes only successful slots and
uses each slot's role. If only the fallback completed, its entry still says
`fallback` even though it is the first element of `completed_passes`.

```mermaid
flowchart LR
    input["Admitted audio-backed source"] --> frozen["Carry the submitted bullet census and timing count"]
    frozen --> decision{"Untimed speech and a recovery engine?"}
    decision -->|Skip| skipped["Ready without recovery"]
    decision -->|Run| measure["Use measured duration and engine policy"]
    measure -->|Windowed| windows["Scan spoken bullets, pad and merge, then admit bounded windows"]
    windows --> plan["Retain request geometry or the planning refusal"]
    measure -->|Whole or duration refused| plan
    plan --> count["Borrow the plan for the paid-work count"]
    plan --> initial["Spend initial recovery authority on the plan"]
    initial --> partial["For windowed recovery, count completed responses in this attempt"]
    partial -->|All windows complete| windowEvidence["Keep responses in request order and sort accepted tokens by recording time"]
    partial -->|Window stops| full["Retain partial evidence and try whole-recording recovery"]
    initial -->|Whole recording| full
    full --> wholeEvidence["Keep one current response and its provider token order"]
    windowEvidence --> search["Global search returns its plan with the selected anchor chain"]
    wholeEvidence --> search
    search --> projection["Consume the same chain to bound projected hints"]
    projection --> ready["Ready with the plan and source-checked recovery history"]
    skipped --> attempt["Issue an editable FA attempt from the retained source"]
    ready --> attempt
    attempt -->|Retry with permit| fallback["Consume fallback permit and run the same plan with a fresh cursor"]
    fallback -->|Observed| report["Fill the sole fallback slot beside the initial outcome"]
    fallback -->|Cancelled or internal fault| stop["Stop the file"]
    report --> ready
    attempt -->|Success| result["Carry the attempt's recovery history to publication"]
    result --> stamp["Stamp the latest successful producer"]
    result --> diagnostics["Report failed slots in attempt order"]
    result --> sidecar["Write requested evidence from successful slots with their labels"]
```

### Checked timing projection

UTR learns `PositiveUtrInterval` at the timing producer. Its fields and
constructor are private to recovery; readers use `start_ms()` and `end_ms()`.
`UtrTimingProposal::Positive` owns this payload instead of unchecked scalar
fields. Serialized evidence still uses the same `status`, `start_ms` and
`end_ms` fields, with no extra nested object.

Global and local recovery share endpoint admission against the source lexical
census. `EndpointBoundUtrWordMatches` can be constructed only when both the first
and last alignable CHAT words are bounded: each has a common-to-every-optimum
correspondence, or the joint interleaving producer observed that it is matched
in every optimum (it can never be missing) and supplies `EndpointExtents`, the
extent of every token it may match. Two turns ending and beginning with the same
word across an overlap are the usual case: neither boundary word has one token
in every optimum, but each lies inside its candidates' extent, so the hull
including that extent crops none of its speech. The monotonic producers observe
common correspondences only and pass `EndpointExtents::UNOBSERVED`.
Only this payload can produce an utterance timing hull. Nonempty interior-only
evidence retains eligible FA anchors but emits no hint (`incomplete_boundary`
review decision), so grouping follows its existing unhinted recovery path rather
than cropping unresolved prefix/suffix speech to an interior token. Missing
interior words alone do not prevent endpoint-proved recovery. An endpoint word
some optimum leaves unmatched (absent from the provider stream, or written
there differently) bounds nothing, and its utterance gets no hint. Existing
bullets are preserved. This lexical proof is not proof of acoustic identity.

A region's plan pairs each searched utterance's evidence with its search
envelope (`LocalRegionPlan`, built only by `LocalRegionPlan::from_searched`
from a `PerSearched` value made by mapping that region's `SearchedCensus`), so
a plan cannot be shorter than its region, its evidence and envelopes cannot
differ in length, and `UtrAlignmentPlan::assemble` reads each plan's own span.

The matched-timing producer admits every admitted
provider token as a positive interval, then takes their temporal hull
(minimum start, maximum end). Token ordinal order does not establish time
extrema: an earlier or interior token may extend beyond the last token. Only
matched tokens contribute; unrelated ASR text inside the ordinal range cannot
widen a proposal. Coarse tokens retain their measured interval when several
lexical words share it. An invalid matched interval leaves a `non_positive`
proposal naming that token's original endpoints; surrounding valid tokens
cannot manufacture a positive span around it. The wire shape is unchanged.

Global projection preserves existing bullets and the existing marked-overlap
exemption. A non-overlap proposal may be clipped to the preceding committed
end only while a positive observed interval remains. An exhausted proposal
stays untimed with a `projection_exhausted` review decision; it cannot become
`start + 1`. Injection counts reflect applied hints, not pre-clipping matches.
The two-pass local recovery producer returns the same checked interval type,
so zero/reversed local spans cannot reach its writer either. These are still
provisional recovery hints, not recording-containment or output-validity proofs.
FA and complete construction admission remain responsible for final output.

Both writers consume the admitted interval's `into_hint()` operation. Local
overlap recovery, like global recovery, therefore writes `BulletSource::Utr`,
not an original transcript boundary. Final-word postprocessing cannot inherit
a provisional local hint's end as a measured or retained duration; FA-derived
timing and its review provenance remain responsible for the final word end.

This does not solve lexical correspondence under dense reordered overlap and
does not change strategy selection. Refusal of an unsupported interval must
not be confused with a successful timing recovery.

### Submitted strategy

`ResolvedUtrStrategy::from_options()` in
`crates/batchalign/src/runner/dispatch/options.rs` resolves the submitted policy.
The two-pass variant owns its tuning and travels through both initial and
fallback recovery. `resolve_strategy()` in `runner/dispatch/utr.rs` adds the
recording grouping limits without replacing the submitted configuration:

**Auto strategy (default):** Always returns `GlobalUtr` regardless of language or overlap markers.

The previous auto-detection logic (which selected `TwoPassOverlapUtr` for English
files with `+<` or CA overlap markers) was **disabled 2026-03-30** due to:
1. Operator-reported alignment regressions on real files
2. At the time, `enforce_monotonicity()` corrected only start regressions and
   left end overlap unexamined. Current code clamps adjacent ends, but a clamp
   that cuts retained word timing is now evidence for review rather than proof that the
   overlap-aware segmentation was wrong.
3. Two-pass algorithm was only tuned on 4 corpora, not broadly validated

**Explicit overrides:**
- `--utr-strategy global` → `GlobalUtr` (single-pass monotonic recovery)
- `--utr-strategy two-pass` → `TwoPassOverlapUtr` (experimental; overlap-aware,
  gated until its segmentation and downstream overlap policy are validated)

When both the recording and `FaAggregationTarget` are available, a `GroupingContext` is
passed to `TwoPassOverlapUtr` so it can detect and avoid the wider-window regression
on non-English files. This is only consulted on explicit `--utr-strategy two-pass`;
`Auto` does not reach this code path.

---

## Incremental processing (`--before`)

When `--before PATH` reaches active alignment, `ComparedFaAttempt` owns the
submitted attempt, admitted prior and their diff. For a stable lexical match,
BA3 validates the prior `%wor` against the destination's words before it
installs the tier or changes the destination's timing. The admitted refresh
owns the checked intervals and the destination until it applies them. Missing
or rejected prior timing leaves the submitted tier available for the usual
reuse check. Both input models are indexed once for the adoption pass.

See [Incremental Processing](../../architecture/incremental-processing.md).

---

## FA grouping preferences and resource admission

`group_utterances()` proposes source-bound requests. Its positive
`FaAggregationTarget` comes from the selected engine's row. It bounds joins and
trailing padding; an individual utterance above it remains one unchanged,
unpadded candidate. The target cannot authorize a model refusal. The historical
values are retained as aggregation preferences, with no claim that they were
measured model capacities.

The working alignment attempt shares its immutable submitted census with
other attempts from the same source. The census retains one cleaned form
and its model-word treatment per CHAT lexical slot, as well as speaker,
recording designation, utterance location and original bullet. Before grouping, BA3 checks the
working utterance against that record. Adding or removing `[+ diary]`
refuses binding before BA3 can form a request. Once the utterance is
admitted, grouping uses the submitted recording designation for inclusion.
Splitting a compound filler also refuses binding, even when its FA labels
are identical. Completion shares the same census and checks the written
utterance before crediting its intervals.

```mermaid
flowchart TD
    Submitted["Admitted submitted CHAT"] --> Census["Retain speakers, recording designations, word slots and original bullets"]
    Submitted --> Working["Create a working timing attempt"]
    Census --> Check{"Working speaker, location, recording designation and word slots agree?"}
    Working --> Check
    Check -->|Refused| Error["Report the differing utterance"]
    Check -->|Admitted| Group["Group bound utterances marked as speech in the recording"]
    Group --> Labels["Expand compound fillers into FA labels"]
```

The 448-byte `LabelBytes` rule is also a merge preference. It neither discards
nor arbitrarily cuts a single utterance. Actual model labels are produced by
that loaded backend's tokenizer/shaping operation and checked against its own
configuration. UTF-8 bytes are not an admission proof for tokenizer labels.

Loaded-model preparation, input binding and a host-memory lease govern execution.
See [FA preparation and adaptive admission](../adaptive-fa-admission.md) for
implemented typestates, backend derivations, diagrams and the remaining adaptive
partition integration. Source-bound anchor/context and partial-partition tests
remain controls; passing them alone does not establish that the production
resource planner is connected. Cache keys must be frozen only after final
request geometry is known.


---

## Pre-grouping preparation steps

Before FA grouping, the AST undergoes two surgical modifications to prepare utterance
bullets for inference:

**Narrow bullet rescue** (enabled always)  
When `transcribe` writes a bullet that is too narrow to contain its words (e.g., 22
words in 380 ms = 58 wps, physically impossible), the rescue pre-pass detects and
expands that bullet into the trailing inter-utterance gap. This gives FA a wide-enough
audio window to find the actual speech. After FA finishes, `update_utterance_bullet`
overwrites the rescued range with the FA word span (tighter), so the rescue is
self-healing and auditable.

Implementation: `crates/batchalign/src/chat_ops/fa/mod.rs:247-267`. Decisions (which utterances
were rescued) are recorded in structured evidence rather than injected into CHAT.

**Edge filler expansion** (enabled always)  
UTR-assigned bullets may be too narrow to include trailing or leading fillers whose
audio lives in inter-utterance gaps. This step expands utterance bullets to cover
those edge fillers, ensuring they are included in the FA group.

Implementation: `crates/batchalign/src/chat_ops/fa/mod.rs:269-272`.

## Compound filler splitting

CHAT underscore-joined fillers (`&-you_know`, `&-sort_of`) are split at
underscores before being sent to the FA engine because ASR models return them
as separate words. After alignment, the N timings are merged back into one span.
Only `WordCategory::Filler` words are split, regular compounds (`ice_cream`)
are unchanged.

See `crates/batchalign/src/chat_ops/fa/COMPOUND_FILLER_ALIGNMENT.md`.

---

## Decision evidence and CHAT cleanup

The align pipeline records structural decisions internally. It projects them
into structured evidence and never generates `%xalign` or `%xrev`. The legacy
`review_level` values remain accepted for wire compatibility but do not change
this presentation policy.

**Decision sources** (in order):
1. **Narrow bullet rescue**: utterances whose bullets were pre-expanded before
   grouping (see "Pre-grouping preparation steps")
2. **FA word timing injection**: word boundaries, timing drops, speech gaps
3. **Experimental bullet repair**: only if `--bullet-repair` flag is enabled
4. **Monotonicity enforcement**: start-time regressions stripped, end-time overlaps clamped

All previous `%xalign`/`%xrev` tiers are stripped, including on clean re-runs
with no new decisions.

Implementation: `crates/batchalign/src/chat_ops/fa/mod.rs:506-537`. The injection layer is in
`crates/batchalign-transform/src/decisions.rs`.


### Submitted word timing across audio attempts

The route check corroborates submitted `%wor` slots and their timing geometry
in utterance order. A complete selection goes directly to refresh without
recording access. The first refusal instead yields an audio route with the
accepted prefix and the first unexamined ordinal. The media resolver borrows
`PendingAlignRecording` to find the audio. Preparation then consumes that
state with the retained measurement outcome to produce `ActiveAlignment`.
Under `derive`, a supplied main bullet past the measured end becomes
`BeyondRecording` in the source census and leaves an empty main bullet in the
working model. Grouped source-window traces keep `original_bullet.kind` as
`beyond_recording`, with the submitted start and end and the measured
`recording_end_ms`. That evidence survives when UTR supplies a new window.
The same clock transition clears out-of-range submitted `%wor` word and
stretch intervals from the working copy. Its `WithheldWor` carries the
edited utterance ordinals to the pending partial refresh. Consuming that
evidence invalidates the affected saved prefix entries and yields a
`RecordingWorAssessment`. The suffix is still assessed once on the
clock-checked working copy. An FA attempt can refresh only through that
assessment.
The same frozen recovery population serves the paid prepass, local-window planning,
and the actual run. `keep` and `exact` retain their supplied-anchor behavior.
With no measured clock, the existing duration failure remains with the media.
Initial and fallback UTR attach anchors and observations to this source
without writing into its working CHAT.

```mermaid
flowchart TD
    Input["Admitted submitted CHAT"] --> Route{"Forced realignment?"}
    Route -->|Yes| Force["Audio route without submitted reuse"]
    Route -->|No| Scan["Assess submitted word tiers up to the first refusal"]
    Scan -->|Complete selection| Refresh["Refresh without a recording"]
    Scan -->|Audio needed| Partial["Retain accepted slots and first unexamined ordinal"]
    Force --> Pending["PendingAlignRecording"]
    Partial --> Pending
    Pending --> Measured["Resolve media and bind the duration result"]
    Measured --> WordGate["Withhold out-of-clock word slots and invalidate their saved refreshes"]
    WordGate --> Active["ActiveAlignment with one frozen timing population"]
    Active --> Anchors["UTR can add anchors to the same source"]
    Active --> Rejected["Carry withheld interval and measured clock into source-window traces"]
    Anchors --> Full["First full audio attempt completes the assessment once"]
    Full --> Attempt["Apply accepted slots to a pristine attempt"]
    Attempt --> Retry["Retry uses the same assessment"]
    Anchors --> Prior["Incremental adoption uses its own prior-tier decision"]
```

The full audio route resumes lexical and timing admission at the unexamined
suffix and retains the result. Retrying can still apply the intervals to a fresh
attempt, with submitted timing origins on both boundaries. It can use the same
admission without rechecking an accepted tier or the first refused tier.
An incremental comparison that falls back to full alignment can consume this
assessment as well. When incremental adoption edits the working CHAT, it
consumes that attempt and proceeds with its own retained timing entries.


For an utterance with a submitted `%wor`, the main-tier projection decides
whether lexical timing is in scope and then goes directly into binding the
sidecar. A complete binding supplies its own main-tier source for matching
optional stretch markers. Without a submitted tier, a streaming walk stops
as soon as it finds a lexical word that needs timing. An utterance made up
only of stretch markers incurs no lexical timing obligation.

```mermaid
flowchart TD
    Speech["Utterance in the recording"] --> Tier{"Submitted word tier present?"}
    Tier -->|Yes| Projection["Project the lexical slots once"]
    Projection -->|No lexical slots| Skip["Skip the utterance"]
    Projection -->|Lexical slots| Binding["Consume the projection into sidecar binding"]
    Binding -->|Corroborated and reusable| Refresh["Retain intervals and their source"]
    Binding -->|Refused| Audio["Require audio for lexical timing"]
    Tier -->|No| ScanWords["Stream until the first lexical word"]
    ScanWords -->|No lexical word| Skip
    ScanWords -->|Lexical word found| Audio
```

### Durable alignment evidence

The writer joins main-tier leaf coordinates to corroborated lexical slots.
It carries the lexical slot order for completion and the corresponding
position in the written `WorTier::words()` iterator for the debug receipt.
The main-tier leaf walk includes `xxx`, `yyy` and `www`. The write gate
retains each written stretch's kind, interval and position among words in
the same ordered projection it uses for word timings. Later output edits
must preserve that projection. Moving a stretch across a word or changing
its interval invalidates admission even when every lexical word is
unchanged. The receipt and completion account read the lexical view of
that projection, so stretches do not shift their word indexes.

CHAT decision tiers are no longer a projection surface. With `--debug-dir`,
`FaResult::into_timeline_trace` produces the authoritative research record in
`<stem>_fa_evidence.json` through `DebugDumper::dump_retained_fa_evidence`. The dump is
fail-closed when requested and includes:

- schema version, engine, and worker-advertised engine version;
- group windows, words, and stable word IDs;
- each group's `span` (schema 6): `single`, with the request's source
  (`wor_reuse`, `cache`, `raw_evidence_replay`, `inference`, or `unaligned`)
  and cache key, or `anchored`, with one piece per request (window, first and
  last word, source, cache key), plus explicit unrequested ranges (schema 7).
  Schema 8 adds each piece's overlapping lexical `context` and nominal
  ownership window; outer word indices remain disjoint owned output, whereas
  outer times are actual request audio, not shared acoustic cuts;
- pre-injection valid timings, optional model score, and exhaustive origin
  chains for both boundaries;
- the exact typed decision records retained independently of CHAT output;
- `dropped_word_timings`: every word timing the run discarded outright, one
  self-describing record each (line, utterance, speaker, tier, word position,
  measured span, and the bound it exceeded). Derived from the timing decisions
  at assembly time by `FaTimingDecisionTrace::dropped_word_timings`, so it
  cannot drift from them, and always written, empty when nothing was dropped;
- `refused_window` on each `window_refused` decision (schema 5): a
  `cause`-tagged object (`over_budget`, `empty`, `inverted`, `past_recording`,
  and from schema 6 `anchor_gap` and `anchors_unusable`) carrying that cause's own bounds and figures,
  so a refused window is data rather than prose in `reason`;
- `split_window` on each `window_split_at_anchors` decision (schema 6): the
  utterance window, the budget and the piece count;
- `search_corridor` on each `search_corridor` decision (schema 10): the window
  an order corridor gave an untimed utterance and the provenance of each of its
  edges (a measured neighbour's edge with its utterance, the recording's edge,
  or the overlap marker that withheld the bound);
- fallback events and post-validation violations.

Cache hits and worker replies arrive out of order and per REQUEST (dispatch
unit; `fa/units.rs`), while injection consumes timings per GROUP. The plan
holds each group's requests in the group's own shape, and the `UnitLedger`
holds each group's resolution in the same shape. A group covered by refreshed
`%wor` carries the shared interval proof through dispatch and creates no reply
slots. Assembly materializes those timings only when it needs them.
Each remaining slot is paired with the unit it awaits. Opening the ledger
selects the primary request scopes from those actual reply tickets.
`PlannedFaWork` consumes its preparation registry at that boundary. A ready
input selected by the ledger becomes a primary request owner. A ready input
with no primary ticket can stay available under its matching supplied-window
retry source. A retry whose scope has a primary owner can only use that
owner's settled result. The opened ledger also retains the initial reuse
count for reporting. `UnitLedger::assemble` is the one
place resolutions become group timings, concatenated in word order, refusing a
group with a missing request. It has no refusal path for a bad answer,
because none can reach it. `bind_timings` (`fa/units/resolution.rs`) is the
one check that an answer fits its request: one timing slot per request word,
every timing inside the request window. A live reply crosses that boundary at
its ticket (`fa/units/replies.rs`). A refused worker reply delivers an untimed
slot for each requested word and records the window as `refused`. Cache
evidence crosses the boundary earlier, before it may skip preparation.
`ScopedFaRequest` binds the cache key and transcript positions to the source
request. The cache registry carries one admitted answer or miss for each
scope, and only its matched lookup can pair an admitted answer with a reply
ticket. Preparation and supplied retry reuse that decision. Cache-only runs
report a missing request when all cache layers fail. Each `FaGroupEvidence`
comes from one group, its units'
sources and keys, and the pre-injection snapshot of the same timings, so a
trace cannot pair one group's timings with another's provenance.


An admitted contextual reply holds observations for every request word.
Assembly writes only the piece's owned range. The group trace pairs those
owned timings with the pieces' context ranges and keys. Looking up a raw
reply by its admitted request can recover the borrowed observations for
review. Two receiving slots can refer to the same model request, including
when one replays its evidence. That gives each slot its own projection
authority and provides one acoustic observation.

Live execution returns an `ExecutedFaAnswer` that keeps the prepared
artifacts alongside the worker reply until evidence admission. Its
`WindowDecodedFaAudio` carries the requested recording-clock window and
the measured PCM descriptor. Only a `DirectFaAnswer` can consume those
artifacts to try a fallback. The fallback obtains a new execution ID and
reuses the prepared audio. A fallback preparation refusal has no execution
answer. Trace logging can show the nominal window, frame count and sample
rate with the worker reply ID.

After admitting an executed reply, the `pcm_coverage` trace target can
count which projected word intervals fit a short decode. It uses the PCM
frame count and sample rate at the request's recording-clock origin. It
distinguishes intervals starting beyond the samples, reported ends beyond
the samples, and inferred ends beyond the samples. The observer reads the
admitted projection once per short execution. `ends_within_rounding` is
the subset of end overruns that fit when the physical end is rounded up to
a whole millisecond.

The nominal window admits all worker-reported times. A tighter rounded PCM
end can bound the terminal duration BA3 assumes when an onset-only reply
has no next onset. A clipped end retains its assumed duration and records
`decoded_pcm_end` as the bound. If the bound leaves no positive interval,
the word stays untimed. A terminal span carries its admitted limit into
repair and compound projection even if its first estimate fits. The limit
appears in timing provenance when it actually clips an end. Reported
endpoints and ends taken from a following onset use their worker evidence.

Raw FA cache schema 3 carries the decoded terminal offset for an onset-only
request with a tighter bound. The derived cache uses schema 3 for these
requests and carries the decoded end on the terminal timing. Cache
admission rebinds both forms to the matched request. Older raw evidence uses
the nominal window. An older derived timing with an applied decoded clamp
recovers that end limit during deserialization.

The model-free contextual replay fixture uses the production audio
extractor and compares actual decoded PCM under each reported interval.
It uses the same checked request view for independent crops and borrowed
slices from a single decode. Each view carries its recording-clock origin and
exposes only the frames supplied for that request.
The fixture consumes the prepared view and its reply ticket at submission.
It verifies the reply's execution ID before binding the observed timings.
The bound reply can be inspected before its ticket delivers the same timings
to the real ledger. A replay carries the original audio and invocation
identity. Comparisons are scoped to one decoder recipe.
Nominal overlap and equal source recording bytes alone allow independently
resampled crops to disagree. The fixture admits timing geometry only when
both requests cover the candidate intervals and supply equal sample bytes
there. A crop-edge difference can leave interior comparisons available.
If decoding ends early, the view retains the available frames and the
comparison still accepts candidates inside the shared decoded prefix.
The admission supplies a comparison of two observations. Writing timings
continues to use the owned projection.

```mermaid
flowchart LR
    admitted["Scoped preparation and retry sources"] --> planned["PlannedFaWork"]
    ledger["Open ledger and actual reply tickets"] --> bound["Consume planning state"]
    planned --> bound
    bound --> primary["Selected primary request owners"]
    bound --> residual["Unselected work available for retry"]
    primary --> decoded["WindowDecodedFaAudio and admitted worker plan"]
    decoded --> execution["ExecutedFaAnswer owns the artifacts and reply"]
    execution -->|Direct answer can retry| fallback["Consume DirectFaAnswer and retarget the same artifacts"]
    fallback -->|Executed| fallback_answer["Fallback ExecutedFaAnswer owns the same PCM"]
    fallback -->|Preparation refused or limited| declined["No fallback execution answer"]
    execution --> settled["Admit timing projection"]
    fallback_answer --> settled
    raw["Raw cache reply and decoded terminal offset"] --> replay["Bind offset to the matched request"]
    replay --> settled
    settled --> assume["Clamp only an assumed terminal end"]
    assume --> span["Positive WordSpan carries the admitted terminal limit"]
    span --> word["Consume the span into WordTiming"]
    word --> derived["Derived cache keeps the terminal limit"]
    derived --> reply
    word --> primary_retry["Retry with the same scope uses that result"]
    settled -.-> short["Trace coverage against measured PCM on short decodes"]
    word --> reply["Admitted reply carries every contextual slot"]
    reply --> owned["Only the owned slots reach group projection"]
    owned --> repair["Repair keeps the decoded end limit"]
```

```mermaid
flowchart LR
    crop["Independently decoded crops"] --> view["PreparedPcmView for each request"]
    shared["Borrowed slices of one decode"] --> view
    view --> prepared["Own the PCM view, recipe and reply ticket"]
    prepared --> submit["Consume the request through authored worker submission"]
    submit --> correlated{"Reply matches the execution ID"}
    correlated -->|No| refused["Leave the slot unresolved"]
    correlated -->|Yes| inputs["BoundObservedReply owns the admitted timings"]
    inputs --> delivered["Deliver through the original ticket"]
    inputs --> joined["Join observations with matching recipe and producer"]
    joined --> samples{"Both inputs cover the reported spans with equal PCM"}
    samples -->|Yes| matched["SampleMatchedTimings"]
    matched --> comparison["Compare the reported intervals"]
    samples -->|No| unavailable["Report missing coverage or different samples"]
```

`DebugDumper::evidence_stem` preserves the plain basename for a bare filename.
For a nested submitted identity it appends twelve hex characters from a BLAKE3
digest of the complete filename. This prevents equal basenames in different
corpus branches from sharing one evidence path.
Serialization completes before the destination is opened. The resulting bytes
are synchronized and atomically replace the destination, followed by a
directory synchronization on Unix. An interrupted write therefore cannot
leave a truncated JSON artifact or follow a pre-existing destination symlink.

Rev-backed UTR calls the same `dump_rev_evidence` boundary after raw evidence
resolution and before timed-word projection. It selects
`RevAsrProjectionRevision::UtrAsrResponseV1`; the closed revision type prevents
a caller from inventing a label or attaching transcribe's ASR revision by
string convention. `rev_utr_evidence_identity` combines the stable CHAT
filename with the raw evidence-key prefix, preventing full-file and
partial-window calls from overwriting each other while avoiding temporary
segment paths as identities.

Schema version 2 added `decisions` to retain post-inference clamping, repair,
and timing-removal outcomes. A typestate return from `retain_decision_evidence`
is consumed into the evidence trace, so the JSON cannot be assembled from a
different record set than the pipeline produced. The complete-`%wor` fast path
and a grouping-empty path retain any decisions they make as well; zero fresh
inference groups does not erase a monotonicity change or grouping refusal.
Schema version 3 adds stable current and neighbouring utterance ordinals to
every numeric monotonicity effect. The legacy `line_idx` fields name the input
`ChatFile::lines()` state and are retained for debugging, but they cannot alone
address final CHAT because provenance serialization may insert an `@Comment`
header. An utterance ordinal is invariant under header-only changes. Research
consumers should corroborate both coordinates against the exact input and
resolve the ordinal against output while checking speaker and spoken-token
identity; they must not index final `ChatFile::lines()` with the legacy value.
The debug sidecar also includes `written_timing`, which reuses the
final admitted timing census. `chat_blake3` fingerprints the stamped CHAT
candidate. The writer atomically persists the companion `_fa_output.cha`
before publishing the sidecar. Verify the digest against the bytes you read
because each file is replaced separately.
Utterance positions and `wor` word positions are in output order. A null
`wor` denotes an absent tier, and a null `interval` denotes an untimed word
in a present tier. An unchanged source uses its original admitted bytes.
Schema 2 adds `input_chat_blake3`, `compared_prior_chat_blake3` and
`writer_build`. The input hash is captured with source admission before any
timing transformations. The prior hash describes a comparison actually
performed, even if full alignment follows. A null prior means no comparison
ran. The writer build identifies the executable producing this receipt.
These fields bind CHAT snapshots. Media content and per-request producer
identity require their own evidence.
Use the digest join to inspect what was written, or compare written intervals
by slot across candidates with matching lexical scope. A separate
`prior_wor_adoptions` object (schema 1) appears when an incremental comparison
ran. Its `utterances` list contains the zero-based `prior_utterance` and
`submitted_utterance` coordinates of each tier installed before finalization.
Resolve them against the corresponding two input digests. An empty list
records a comparison with no adoption. The final projection records the
intervals that reached the output after repair. Proving which input supplied
each final boundary requires a carried origin through those edits.

`kept_word_edits` (schema 1) records the changes made when BA3 imposes kept
main bullets, before supplied-window retries and ordering. Each affected
utterance has an `extent`, `empty`, or `absent` bound and lists its trimmed
and dropped intervals. A trim carries both the previous and kept intervals.
`word_index` counts words on the indicated tier at the time of this pass.
The trace fields named `measured_*` identify the pre-edit interval, including
one supplied by CHAT. Final `%wor` coordinates come from `written_timing`.
One clamp result supplies both the main-tier rewrite targets and these
debug edits.

The kept-fit assessment reads those same before and after intervals. A
single-edge trim keeps one endpoint from the input to this pass. When a
single retained word needed both edges replaced, the assessment marks the
decision for review and includes `words_trimmed_at_both_edges`. The supplied
bullet and fitted word interval still govern CHAT projection. Two different
words each clipped at one edge do not trigger this review.

For each two-edge trim, `kept_word_edits` includes `review` with a
`written_wor_word_index`. A numeric value indexes the same utterance's final
`written_timing.utterances[].wor` array, bound to the companion CHAT digest.
The fit keeps its original tier and position. It binds an existing `%wor`
position to the main word before any rewrite, then corroborates that word
against the stamped output. The output index can differ from the fit index
when the main tier contains excluded words such as `xxx`. A null index
denotes an unavailable link, including a missing or uncorroborated final
tier. The link identifies the slot for review even if a later edit changed
its interval.

The fit carries the main-tier leaf for each located drop, including drops
originally observed on `%wor`. Completion corroborates that leaf against the
final written tier and checks that its required slot is still untimed.
The report includes the measured interval and the submitted extent, empty
bullet, or preserved absence that removed it. If both tiers supplied a drop
for the same slot, the report uses the `%wor` interval once. The debug record
keeps both observations and their original positions. A recovered slot or
an omitted `%wor` tier supplies no final drop attribution.
The dashboard timeline and the reserved `post_injection_timings` column
retain their existing schema.

`written_boundary_origins` (schema 1) accompanies the written timing census
for processed debug output. Its `utterances` array uses the exact same
utterance order. Each array of slots follows the corresponding
`written_timing.utterances[].wor` array, and a null tier means the file has
no `%wor` there. Verify the companion CHAT against `written_timing.chat_blake3`
before joining either array.

A `recorded` slot carries separate `start` and `end` entries. A `captured`
entry retains the `WordTiming` origin emitted by post-processing. An
`adjusted` entry gives the stage, original value and previous origin for
the changed boundary. The untouched boundary keeps its existing origin.
Accepted supplied-window retries carry their exact window and the answer
source. Slots without established timing are `untimed`. A timed slot with
no retained producer evidence, such as a pre-existing tier left alone,
is `unrecorded`. An observed late edit can also wrap an unrecorded origin.

Only durable debug output requests this evidence. The working record follows
the numeric fit events before a retry can fill a dropped slot. Then repair
and ordering apply their actual trim or withdrawal records. The consuming
writer uses the regenerated tier's canonical main-word correspondence, or
the edited existing tier's own positions. It checks the corresponding
final endpoints before publication. Audio-less pass-through continues to
publish the written census from the exact admitted CHAT bytes.

```mermaid
flowchart TD
    submitted["Admit exact input CHAT and retain digest"] --> working["Align or refresh working timing"]
    submitted -->|Declared pass-through| untouched["Retain admitted source bytes"] --> output
    prior["Compare admitted prior and submitted CHAT"] --> check{"Prior tier matches destination and passes timing checks"}
    check -->|Admitted| apply["Install prior tier and retain both utterance ordinals"] --> working
    check -->|Missing or rejected| keep["Check submitted tier for reuse"] --> working
    working --> fit["Fit kept main bullets and retain word edits"]
    fit -.-> review["Flag a word whose two endpoints were replaced"]
    fit --> repair["Apply retry and final timing repair"]
    working -.-> origins["Retain separate settled start and end origins"]
    fit -.-> edits["Carry fit, retry, repair and ordering edits by word slot"]
    origins --> edits
    repair --> edits
    edits --> writtenorigins["Bind origins to the final WOR slots"]
    repair --> admitted["Check CHAT and retain ordered written words and stretches"]
    submitted --> census["Share submitted speakers, recording designations and word slots"]
    census --> sourcecheck{"Written utterances match their source?"}
    admitted --> sourcecheck
    sourcecheck -->|Matched| completion["Complete or partial with diagnostics from the written timings"]
    sourcecheck -->|Changed| refused
    fit -.-> leaf["Bind fit drops to their original main words"]
    leaf --> loss["Match to required slots still untimed on written WOR"]
    sourcecheck -->|Matched| loss --> completion
    completion --> facts["Keep execution facts and compared input snapshots"]
    facts --> stamp["Build the align stamp and check the retained word and stretch timings"]
    stamp -->|Timing changed| refused["Refuse the changed output"]
    recovery["Recovery report retained by this FA attempt"] --> stamp
    recovery --> diagnostic["Report UTR shortfalls on the written file"]
    diagnostic --> output
    stamp -->|Timing preserved| owner["Stamped alignment owns checked census and final bytes"]
    owner --> output["Final CHAT proof"]
    output --> write["Primary output writer"]
    output --> debug["Requested FA debug sidecar"]
    writtenorigins --> debug
    review --> link["Corroborate the reviewed source word with final WOR"]
    output --> link --> debug
    debug --> projection["Reuse checked word census and fingerprint stamped bytes"]
    projection --> companion["Atomically persist companion CHAT"]
    companion --> receipt["Atomically publish the evidence sidecar"]
```

---

## Post-FA validation

Completion consumes `WritableFaResult`, which owns the construction-admitted
document and its run evidence together. `AppliedAlignOutput` captures one
`DurableFaTimingCensus` from the checked model. Completion uses its `%wor`
slots to compute coverage, and that same census travels through stamping and
into the debug receipt. Main-tier `Word.inline_bullet` fields remain working
timing and do not certify written endpoints.
No tier means no certified word coverage, including omitted-tier projections.
This reports actual behavior; it does not justify the inherited CA exclusion.
Source-word obligations and off-record exclusions remain separate from internal
timeline evidence. Synthetic tests inject timings, serialize/reparse exact CHAT,
and compare word identities and endpoints, including partial and omitted tiers.

The census records utterance and speaker order, lexical units, off-record
status, main bullets and exact `%wor` labels and intervals. The result builds
its align stamp from the producer's worker namespace, the source admission's
main-bullet policy and any comparison it actually retained. The file's
admitted language supplies `lang=`. The same observed recovery report feeds
the stamp and the file shortfalls. Pass-through publishes its original bytes
directly. The stamp transition checks the same census against the stamped
model one utterance at a time. The stamped type carries that census to the receipt and
passes the same serialized bytes to the primary writer. A changed projection
fails before either writer can receive the artifact.

Every FA path builds a draft, `FaResult<ChatFileEdit>`, and hands it to
`FaAdmission::finish`. The draft is the working edit opened from the admitted
source (`into_editable` on the valid file, or `edit_copy` on a source pending
timing), carried through `SourceBoundDocument`; the source is never released
to a bare `ChatFile` on the way. `finish` takes the edit through Chatter's
`reconcile_media_timing`, which completes it, against the declaration
admission proved usable
(`AlignableMedia::reconcile`, the only constructor of `ReconciledOutput`). The
result holds either an untimed document or a timed document with exactly one
usable, linked `@Media` declaration until the construction gate takes over.
The working model is released there. Later stages need only the admitted
document and `FaRunEvidence`, which holds no second copy of the CHAT model.
Dummy and `NoAlign` paths carry strict unchanged-source admission directly.
Because admission
decided the declaration, a `MediaTimingError` here can only mean the alignment
changed the header; it is reported as an internal fault.

`FaAdmission::finish` then requires Chatter's complete checked-construction
proof, including dependent-tier alignment. There is no caller-selected output
validity level or inherited-invalidity waiver. A failed output admission is a
tool failure, not evidence that the submitted CHAT was invalid; no CHAT output
is written. See [Command Contracts](../../architecture/command-contracts.md#completion-and-publication).

The proof the gate returns is what the writer carries. It reaches
`FileOutput::Chat` as a `PostValidated`, not a `String`, so the bytes written
are the bytes the gate serialized; the writer no longer parses the text and
manufactures a second, weaker proof of its own.

Implementation: `crates/batchalign/src/types/results.rs`,
`crates/batchalign/src/fa/mod.rs`, and
`crates/batchalign/src/runner/dispatch/fa_pipeline.rs`.

---

## Testing

```bash
# Fast unit tests (no ML models)
make test

# FA-specific tests with real models (only on Fleet/Large-tier hosts, ≥ 256 GB RAM)
cargo test -p batchalign --features ml-golden --test ml_golden fa::

# Incremental processing tests
cargo test -p batchalign --lib fa::incremental::tests::
```

Key test locations:
- `crates/batchalign/src/chat_ops/fa/`: unit tests for grouping, injection, UTR
- `crates/batchalign/tests/`: integration tests for the FA pipeline

---

## Related developer documentation

- [Command Flowcharts: align](../../architecture/command-flowcharts.md#align), detailed runtime flowchart with 3 diagrams
- [Forced Alignment](../../reference/forced-alignment.md), algorithm design, prerequisites
- [Dynamic Programming](../../../architecture/parser-and-grammar/dynamic-programming.md), Hirschberg aligner
- [Incremental Processing](../../architecture/incremental-processing.md), `--before` mechanics
- [Overlap Encoding](../../architecture/overlap-encoding.md), `+<` and CA marker handling
- [Command Contracts](../../architecture/command-contracts.md), pre/post validation gates
- [Adding Commands](../adding-commands.md), use `align` as the reference implementation for `PerFileTransform`
