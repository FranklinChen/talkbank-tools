# morphotag: Developer Reference

**Status:** Current
**Last updated:** 2026-12-05 19:21 EST

Implementation guide for the `morphotag` command. For user-facing
documentation, see [User Guide: morphotag](../../user-guide/commands/morphotag.md).

---

## Implementation map

| Layer | Location | Responsibility |
|-------|----------|----------------|
| CLI args | `crates/batchalign/src/cli/args/commands.rs`: `MorphotagArgs`, `MorphotagPolicyArgs` | I/O, tokenization, multilingual handling, lexicon, and analysis policy (`--no-l2-morphotag`, `--no-pos-hints`, `--ca-policy`) |
| Options builder | `crates/batchalign/src/cli/args/options.rs` (inline dispatch) | Maps CLI values to wire-compatible `MorphotagOptions` |
| Job dispatch | `crates/batchalign/src/execution/morphotag/mod.rs` | Bounded per-file fanout and durable writeback |
| Runtime policy | `crates/batchalign/src/types/params.rs`: `MorphotagExecutionPolicy` | Lowers wire booleans into typed L2, `$POS`, and CA policies |
| Input admission and CA policy | `crates/batchalign/src/pipeline/morphosyntax/states.rs`: `ParsedFile` | Consumes Chatter's header-aware source admission into whole-file pass-through or admitted analysis |
| Morphosyntax orchestration | `crates/batchalign/src/morphosyntax/` | Per-file collection, multilingual worker dispatch, result injection |
| Worker boundary | `crates/batchalign/src/execution/worker_gateway.rs` | Delegates each file to the consuming pipeline, without a separate language parse |
| Injection | `batchalign-transform::morphosyntax` | Writes `%mor`/`%gra` from matched typed UD annotations |
| Retokenization | `crates/batchalign-transform/src/retokenize.rs` | Character-level DP for Stanza word splits/merges |
| Payload collection & injection | `crates/batchalign-transform/src/morphosyntax/`: `collect_payloads()`, `clear_morphosyntax()`, `inject_results()`, `remove_empty_morphosyntax_placeholders()` | Cross-crate: analysis logic lives in batchalign-transform |
| Worker IPC | `batchalign/inference/morphosyntax.py`: `batch_infer_morphosyntax()` | Loads Stanza, returns raw `to_dict()` UD annotations |

Local submissions (auto-daemon or loopback `--server`) use `paths_mode=true`:
the CLI posts source/output path lists instead of CHAT bytes. See
[Submission Modes](../../reference/command-io.md#submission-modes-paths_modetrue-vs-paths_modefalse).

---

## Single-file phase ownership

The single-file path in `pipeline/morphosyntax.rs` uses consuming transitions:

```mermaid
flowchart LR
    P["One source-bound parse and header plan"] --> CA["Fully admitted CA pass-through"]
    CA --> CS["Strip legacy decision tiers and serialize"]
    P --> A["MOR/GRA removed; all retained CHAT admitted"]
    A --> B["Collected payloads and hint evidence"]
    B --> I["Inferred: matching responses or NoWork"]
    I -->|Source order| O["Borrow requested CHAT lines from the remaining suffix"]
    I -->|Caller order differs| D["Bind unique destinations in caller order"]
    O --> R["Apply morphology after all destinations bind"]
    D --> R
    R --> K["PostChecked"]
    K --> S["Provenance, placeholder cleanup, serialization"]
```

`Analysis<S>` owns the CHAT document and its per-file language. Each phase
exposes only the next operation: an unparsed or unadmitted document cannot
reach payload collection, and injection requires an inferred phase carrying
its payloads and matching response count. `HintPlan` contains captured evidence
when requested; there is no separate flag permitting a missing evidence value.
The shared transform boundary now owns `MatchedMorphosyntaxResponses`:
construction rejects missing or extra utterance responses. Before injection,
binding checks every destination and borrows its utterance exclusively. In
source order a cursor jumps directly to the next requested line and consumes
the skipped prefix. An incremental request can therefore bind sparse changes
without indexing the unchanged utterances. A caller that supplies a different
order uses indexed binding and keeps that order for writeback and evidence.
The existing `inject_results` entry point admits through the same type, while
the typed pipeline carries the admitted batch directly into its consuming
`inject` method. This prevents `zip` truncation and stale-index panics. Batch
admission is distinct from the existing per-token linguistic mismatch policy,
which still records diagnostics. Equal counts and valid indices do not prove
response ordering or linguistic correctness.

After checking the batch count, Rust pairs each reply with the corresponding
item in the prepared attachment. An analyzed reply must report the item's
effective language. A mismatch declines that item and leaves its siblings
available for writeback. The worker's ordering contract supplies the
association among replies in the same language.

An analyzed reply must contain exactly one sentence with at least one UD row.
Rust checks that shape before decoding the rows. The managed decoder uses the
worker's supplied lemma, POS and relation, and declines malformed rows such as
a missing lemma. Offline Stanza dumps still use the raw compatibility parser.
An explicit `no_words` reply can support CHAT synthesis. The primary writer
credits producer and repair evidence after installing the model analysis.
The secondary path carries that evidence through span merge and releases it
after the coordinated splice commits.

```mermaid
flowchart LR
    Reply["Count-checked worker reply paired with its submitted item"] -->|Analyzed| Model["Check reported model language against the item"]
    Model -->|Matches| Admit["Admit one populated UD sentence"]
    Model -->|Wrong language| Decline["Record local refusal"]
    Reply -->|No words| Empty["CHAT synthesis or local decline"]
    Reply -->|Failed| Decline
    Admit -->|Decoded| Sentence["Sentence owns model and repair evidence"]
    Admit -->|Wrong count, empty or malformed| Decline
    Sentence -->|Primary analysis| Primary["Install MOR and GRA"]
    Sentence -->|Secondary span| Secondary["Merge and commit the splice"]
    Primary -->|Installed| Stamp["Credit producer and repairs"]
    Secondary -->|Installed| Stamp
    Primary -->|Refused| Decline
    Secondary -->|Refused| Decline
```

Job-level language is excluded from the immutable run options. The two language
representations needed by the worker and model APIs are resolved once.

CA pass-through remains a separate policy outcome. It does not claim analysis
admission, resolve an inference language, or traverse six no-op analysis stages.
It does require complete retained-input admission. `PostChecked` means the
existing output gate and command-specific completion checks passed; it is
distinct from the complete input proof. Neither branch stores optional final
output. See [input admission ownership](../../architecture/morphotag-invariants.md#input-admission-and-replacement-ownership).

The shared generic `observe_stage` helper retains the existing start/completion
trace fields and duration measurement for transitions that execute. It accepts
and returns the transition's concrete types without boxing futures or building
an eight-stage dependency graph for every file. Other command pipelines still
use the dynamic planner and share the same observation helper.

---

## Per-file scheduling and inference batching

The dispatcher fans files out through the job's memory-aware worker limit and
writes each completed file independently. Each file's admitted utterances are
collected and batched for inference through the shared managed worker pool.
It does not pool the entire corpus into a single cross-file inference request.

---

## Repeated and incremental runs

Morphotag does not use the persistent audio-task cache. A repeated full run
sends every applicable utterance through Stanza again. To preserve existing
`%mor` and `%gra` on unchanged utterances, pass the prior CHAT tree with
`--before`. The incremental path checks diff candidates against the canonical
morphology input. An utterance with a compatible complete prior pair can skip
Stanza. An applicable utterance with changed inputs, missing analysis or only
a partial pair still needs inference. A reuse-only run needs no worker.
When a prior pair is used, its source supplies the attribution. A mixed run
can write a combined stamp once it has both sets of model facts. When prior
metadata is incomplete, BA3 keeps the original records and reports an
attribution shortfall alongside the output.

---

## Worker IPC: morphosyntax task

```text
batch_infer request:
{
  "task": "morphosyntax",
  "items": [
    { "words": ["hello", "world"], "lang": "eng",
      "terminator": ".", "special_forms": [] },
    ...
  ]
}

batch_infer response:
[
  [
    { "id": [1], "text": "hello", "upos": "INTJ", "lemma": "hello",
      "head": 2, "deprel": "discourse", "feats": {} },
    ...
  ],
  ...
]
```

The Rust injection layer (`inject_results()`) maps the UD annotation back to
the CHAT AST word by word, writing `%mor` (`pos|lemma` notation) and `%gra`
(`idx head deprel`) tiers.

### Retired upstream control-token filter

The Python strip-in-place filter for Finnish MWT control-token leakage was
removed with the Stanza 1.12.0 upgrade. Current workers do not run
`_control_token_filter.py`. The standalone upstream reproducer remains at
`batchalign/tests/pipelines/morphosyntax/test_stanza_fi_mwt_sos_leak.py`.
See [Defect 4](../../reference/stanza-limitations.md#defect-4-neural-lm-control-tokens-leak-into-document-output-finnish-mwt)
for the dated evidence and retirement decision.

Current FEATS padding repair is separate: Rust's `repair_feats` returns the
repaired features and typed evidence, and Python reports that evidence with
the analysis. See [Morphosyntax](../../reference/morphosyntax.md).

### Language-group failure propagation (Rust side)

A separate layer at the Rust orchestrator handles **pool-level** failures:
worker saturation, timeouts, worker crashes, and the now-retired
"would deadlock" bailout (replaced by idle-cross-group
eviction in `worker/pool/eviction.rs`). The typed
[`LanguageGroupFailure`](https://github.com/FranklinChen/talkbank-tools/blob/main/crates/batchalign/src/morphosyntax/outcomes.rs)
aggregator receives per-group outcomes, and
[`classify_file_for_injection`](https://github.com/FranklinChen/talkbank-tools/blob/main/crates/batchalign/src/morphosyntax/outcomes.rs)
routes every file whose utterance range intersects a failed group to
`TextBatchFileResult::err`, skipping `inject_results()` so no CHAT is
serialized with stripped tiers.

The retired Python token filter is not a recovery mechanism for worker
failure. Current response admission and dispatch live in
`crates/batchalign/src/morphosyntax/worker.rs`; the admitted morphotag workflow
and writeback live in `crates/batchalign/src/execution/morphotag/`.

See also: [Batchalign Workers, Saturation Safeguards](../../../architecture/runtime/batchalign-workers.md#worker-pool-saturation-safeguards).

---

## Pipeline stages: parse → clear → collect → infer → inject → serialize

Morphotag runs a re-entrant pipeline that must preserve CHAT round-trip
fidelity. The important stages in order:

```mermaid
flowchart TD
    parse["Parse CHAT\n(batchalign, tree-sitter)"]
    clear["clear_morphosyntax()\n(morphosyntax/payload.rs)\nreplace Mor in place with an EMPTY MorTier\n%gra stays in its slot (it cannot be empty)"]
    collect["collect_payloads() + collect_pos_hints()\nCapture typed $POS evidence before retokenization\nhas_mor requires Mor tier to be NON-EMPTY"]
    infer["Batch infer\n(execution/morphotag/mod.rs)"]
    inject["inject_results()\n(morphosyntax/injection.rs)\nwrites %mor and %gra into the SAME slots"]
    l2["L2 dispatch (if enabled)\n(morphosyntax/l2/*)"]
    poshints["Apply captured POS evidence (if enabled)\n(morphosyntax/pos_hints.rs)"]
    sweep["remove_empty_morphosyntax_placeholders()\n(morphosyntax/payload.rs)\nremoves an empty %mor with its %gra"]
    serialize["Serialize CHAT\n(talkbank-transform)"]

    parse --> clear --> collect --> infer --> inject --> l2 --> poshints --> sweep --> serialize

    clear -. "preserves tier position in dependent_tiers" .-> inject
    collect -. "skips only utterances whose Mor tier is non-empty" .-> infer
    collect -. "typed hint evidence survives main-tier retokenization" .-> poshints
```

Diagram verified against: `crates/batchalign/src/morphosyntax/batch.rs` (orchestration),
`crates/batchalign-transform/src/morphosyntax/injection.rs` (inject_results),
`crates/batchalign-transform/src/morphosyntax/payload.rs` (clear/collect/sweep),
`crates/batchalign-transform/src/morphosyntax/pos_hints.rs` (capture/apply),
`crates/batchalign/src/chat_ops/morphosyntax_ops/tests.rs` (tier-order regression tests).

### Tier-order preservation

`clear_morphosyntax` previously removed the `%mor` and `%gra` dependent
tiers outright. `inject_results` then called the old "remove-then-add"
pattern at the end of `dependent_tiers`, so regenerated tiers were
displaced to the tail of the list. On files whose source layout put
`%wor` last, very common, the round trip `parse → clear → infer →
inject → serialize` produced a large, spurious tier-order diff.

The current pattern:

1. `clear_morphosyntax` **replaces** the `%mor` entry in place with an
   empty `MorTier`. Since Chatter 0.35 a `%gra` tier holds at least one
   relation, so there is no empty `%gra`: the old `%gra` stays in its slot.
   The empty `%mor` is the one placeholder, and it marks the utterance as
   owing analysis. Original tier positions are retained.
2. `inject_results` writes `%mor` and `%gra` into the same slots,
   replacing the old `%gra`.
3. `remove_empty_morphosyntax_placeholders` is called before writing: an
   utterance whose `%mor` is still empty (no morphosyntax was produced)
   loses that `%mor` and its `%gra` together, since the `%gra` described
   the analysis that was cleared.
4. `crates/batchalign/src/chat_ops/fa/mod.rs::add_wor_tier` (line 244) uses
   `replace_or_add_tier` instead of the old `remove_wor_tier + push`
   sequence, applying the same preservation principle to `%wor`.

**Regression tests** (in `crates/batchalign/src/chat_ops/morphosyntax_ops/tests.rs`):

- `clear_then_reinject_preserves_tier_order_mor_gra_wor` (line 1185)
- `add_wor_tier_preserves_tier_order_wor_mor_gra` (line 1258)
- `collect_payloads_treats_empty_mor_placeholder_as_unprocessed` (line 1302), tier-order test covering the empty-placeholder sweep

### `collect_payloads` empty-placeholder fix

`collect_payloads` uses a `has_mor` check to skip utterances that have
already been annotated. The original check tested only for the presence
of the `DependentTier::Mor` variant, which meant the empty placeholders
left by `clear_morphosyntax` looked "already processed" and every
utterance was skipped.

Net effect before the fix: `collect_payloads` returned zero payloads
after clearing, the worker was never called, and `%mor` / `%gra` were
silently stripped from the entire file.

`has_mor` now requires the Mor tier to be **non-empty**: it returns
false for an empty placeholder. Regression test:
`collect_payloads_treats_empty_mor_placeholder_as_unprocessed`.

This is a single-call, four-regression-test cluster (three for
tier-order preservation plus this one) that together pin the round-trip
contract.

---

## Pre-validation gate

The authoritative contract is [input admission and replacement
ownership](../../architecture/morphotag-invariants.md#input-admission-and-replacement-ownership):
all retained CHAT must be valid, not merely Level 2. CA pass-through cannot
claim a regeneration exemption, and incremental tier reuse requires full
admission of the before-file.

---

## Language-group concurrency control

Multilingual CHAT files produce batch items with different per-item languages.
Each language group must be dispatched to a worker loaded with the correct Stanza
model, sending French text to an English MWT pipeline produces corrupt Range tokens.

Language groups are dispatched **concurrently** using a semaphore to prevent deadlock:
each language group acquires a semaphore permit before accessing the worker pool.
This ensures that we never try to start more language groups simultaneously than
the worker pool can support (`max_total_workers / max_workers_per_key`).

When a language group finishes and releases its permit, the next waiting group
acquires it and starts, no deadlock, full utilization, all groups eventually
complete. This is the same concurrency pattern the FA pipeline uses for per-file
parallelism.

Implementation: `crates/batchalign/src/morphosyntax/batch.rs:288-312`.

---

## Retokenization (`--retokenize`)

When `--retokenize` is set, `TokenizationMode::StanzaRetokenize` is passed to
the worker. Stanza may split or merge words on the main tier to match UD
tokenization. The retokenization is implemented in Rust
(`crates/batchalign-transform/src/retokenize.rs`) using a character-level
Hirschberg DP to map Stanza tokens back to original CHAT positions. Existing
`%wor` timing bullets become stale after retokenization.

---

## Per-utterance language routing

Individual utterances with `[- lang]` precodes are routed to the Stanza
pipeline for that language, regardless of the file-level `@Languages` header.
The routing table is built by `collect_payloads()` in the morphosyntax
orchestration layer.

See [Language Routing](../../../architecture/language-and-multilingual/language-routing.md#per-utterance-routing-into-stanza).

---

## L2 morphotag dispatch (default; opt out via `--no-l2-morphotag`)

By default the morphotag pipeline defers the legacy `L2|xxx`
blanking for `@s` words and instead routes them to a
secondary-language Stanza model, merges the response with the
primary model's structural analysis, and splices the merged result
back into the CHAT AST. `--no-l2-morphotag` restores the legacy
blanking behavior.

```mermaid
sequenceDiagram
    participant Orch as Orchestrator<br/>(morphosyntax/batch.rs)
    participant Primary as Primary Stanza<br/>(e.g. deu)
    participant L2 as L2 extractor<br/>(l2/extract.rs)
    participant Spans as Span planner<br/>(l2/plan.rs)
    participant Secondary as Secondary Stanza<br/>(e.g. eng)
    participant Merge as Merge algorithm<br/>(l2/merge.rs)
    participant Splice as Splice<br/>(l2/splice.rs)

    Orch->>Primary: Full utterance,<br/>L2 blanking deferred
    Primary-->>Orch: UD annotations for all words<br/>including @s words
    Orch->>L2: inject primary results
    L2-->>Orch: InjectionResult::l2<br/>(positions + unaligned utterances)
    Orch->>Spans: plan_dispatch_spans(positions)
    Spans-->>Orch: Ordered span plans with their CHAT positions
    loop For each target language
        Orch->>Secondary: infer_batch(retokenize=true)<br/>one sentence per span
        Secondary-->>Orch: Ordered UD replies
        loop For each span
            Orch->>Merge: merge_planned_secondary_span(span, sentence)
            Note over Merge: Secondary supplies category, lemma,<br/>features, and in-span relations.<br/>Check the external relation against<br/>the secondary root's category.
            Merge-->>Orch: MergedL2Span
        end
    end
    Orch->>Splice: splice_l2_into_chat(merged spans)
    Splice-->>Orch: SpliceOutcome<br/>(spliced / fallback / gra_upgraded)
```

**Module layout** (`crates/batchalign-transform/src/morphosyntax/l2/`):

| Module | Responsibility |
|--------|----------------|
| `alignment.rs` | `UdAlignment`, the one CHAT-word to UD-word alignment per sentence, lookups by UD id, typed refusals. |
| `extract.rs` | Aligns each primary sentence with a dispatchable `@s` word and records the primary's relation, head and dependents for each `@s` word; reports unaligned utterances. |
| `plan.rs` | Groups deferred positions into contiguous same-language spans that own them, and decides each span's `L2Attachment`. |
| `merge.rs` | Merges a span with its secondary analysis into a `MergedL2Span`: the secondary's items and in-span relations, PART for a phrasal particle, the external relation checked against the secondary root's category. |
| `deprel.rs` | `UdDeprel` newtype, relation-to-category check, relation inference from a category. |
| `splice.rs` | Prepares the replacement MOR/GRA pair, validates the proposed relations, then commits the admitted pair. |
| `crates/batchalign/src/morphosyntax/batch.rs` | Thin adapter that submits the planned secondary spans to workers and hands the results back to the transform-layer seam. |

**Dispatch wiring:** `crates/batchalign/src/morphosyntax/batch.rs::dispatch_secondary_l2`.
The secondary sentence is aligned to the span's words, so every span word
gets its sentence context (and phrasal-particle recognition) whatever
extra rows, such as the terminator, the sentence carries. A sentence that
does not align or map is an `L2MergeError` for the span, logged, and its
words stay `L2|xxx`.

See [L2 Morphotag: Per-Word Code-Switching Analysis](../../reference/l2-morphotag.md)
for the design rationale and merge algorithm details.

---

## Validation and normalization policy for `@s`

- E255 is now the hard-stop policy for whole-utterance same-language all-`@s`
  patterns. Morphotag does not auto-normalize those utterances; the transcript
  must use `[- lang]`.
- E254 is warn-only for explicit `@s:LANG` markers whose `LANG` is absent from
  `@Languages`. Dispatch still uses the explicit target language; the warning is
  about header drift, not routing failure.
- `chatter debug fix-s` is the companion repair tool. It rewrites qualifying
  whole-utterance `@s` runs to `[- lang]`, appends missing explicit languages to
  `@Languages`, and skips files that are already correct.

---

## Transcriber isolation evidence

Isolation records the breaks beside a payload word. Projection compares the
CHAT walk with the extracted payload from that utterance. Only a complete
projection supplies isolation for grammatical overrides or for comparing
morphology inputs. A mismatch or missing suffix discards the partial
observation. Morphology still follows ordinary analysis admission and only
uses the source-aware override when isolation is available.

```mermaid
flowchart LR
    Input["CHAT content and extracted MOR words"] --> Observe["Observe the next payload slot"]
    Observe -->|"Match with slots remaining"| Observe
    Observe -->|"Whole payload observed"| Complete["Complete isolation"]
    Observe -->|"Mismatch or early end"| Refusal["Refused projection"]
    Complete --> Use["Isolation-aware rewrite or reuse comparison"]
    Refusal --> Fresh["Fresh analysis without an isolation override"]
```

## Transcriber `$POS` hint post-pass (enabled by default)

With `--respect-pos-hints` (the default), morphotag captures each `$POS`
annotation at its original CHAT morphology position before retokenization.
Use `--no-pos-hints` to omit capture and application.

After primary writeback, a placed hint carries its target `%mor` item. For
a rewritten utterance, it takes the first token in the installed mapping
for the source word. If the mapping has no descendant, the hint has no
destination. Without a rewrite, the original morphology position is used.
The source-ordered path joins hint lines and rewrite traces with a forward
cursor. Reordered caller traces are indexed once, with the first trace for
a given utterance taking precedence.

```mermaid
flowchart LR
    Source["Original CHAT morphology positions"] --> Capture["Captured POS hints"]
    Primary["Installed primary rewrite mappings"] --> Place["Resolve MOR positions"]
    Capture --> Place
    Place --> Placed["Placed POS hints"]
    Placed --> Apply["Apply POS overrides"]
    Secondary["Secondary splices preserving item positions"] --> Apply
    Apply --> Check["Validate final morphology"]
```

Secondary analysis can replace the target item in place. The final pass
consumes the placed hints after secondary splicing and compares the hints
with the resulting POS categories. It preserves lemmas and morphological
features. Both full-file and incremental morphotag use this order.

`HintOutcome` counts considered, agreeing, overridden and unmapped hints.
Its `hints_skipped_no_mor` count also includes absent items and rewritten
source words with no mapped token.

Implementation is in `crates/batchalign-transform/src/morphosyntax/pos_hints.rs`.

---

## Morphosyntax alignment validation

After injection, the pipeline runs alignment validation to detect `%mor`/`%gra`
sync issues. The validator checks:
- Each `%mor` tier has a corresponding `%gra` tier
- Word counts match
- Dependency head indices are in bounds

Validation errors are **warnings only** (logged but non-fatal). Files are still
serialized so invalid files can be inspected for debugging. The validation gate
exists to catch corruption from upstream defects (e.g., Stanza control-token
leaks) that escape the ingress filter.

Implementation: post-injection alignment validation lives in
`crates/batchalign-transform/src/morphosyntax/injection.rs` (the module
top comment names the responsibility, and the typed
`DeclineCause::Misaligned` and `MisalignmentDiagnostic` paths fire at the result
sites in that file). The batchalign-side `morphosyntax/worker.rs`
calls the injection path and propagates the validation outcomes.

An utterance whose analysis cannot be admitted is declined, not the batch.
Each utterance's morphology is admitted before its one write
(`inject::admit_morphosyntax` / `admit_rewrite`, whose `AdmittedMorphology`
holds the utterance it writes), so a declined utterance is left exactly as it
was. The batch returns `InjectionParts::declined` (a `DeclinedUtterance` per
utterance, with a closed `DeclineCause`); `AppliedAnalyses` carries them to
the output's `PrimaryReport`, and the written file reports
`OutputShortfallRecord::PrimaryMorphologyIncomplete`, so it is recorded as
written with diagnostics. `InjectionError` now means only that the batch could
not be bound to the document.

The worker's answer for each item is typed before injection sees it:
`AdmittedUdResponse` holds a `UdAnalysis`, which is `Sentence`, `Empty`, or
`WorkerFailed(reason)`. A failure the worker reports for one item (its
analysis raised, or its output could not be parsed or admitted) is that
item's answer, not an error of the batch: `infer_batch` returns one response
per item with no per-item `Result`, injection declines that utterance with
`DeclineCause::WorkerFailed` and the worker's reason, and every other
utterance is analysed. A secondary (`@s`) span with a worker failure is
refused alone, as `SecondaryMorphologyFailureKind::Worker`, while the batch's
other spans are merged. Only a broken worker contract for the whole batch (a
response count that differs from the request, or a worker that did not
answer at all) still refuses the batch.

```bash
# Unit tests (no ML models)
make test

# Morphotag golden tests (real Stanza models, only on Fleet/Large-tier hosts with the models present)
cargo test -p batchalign --features ml-golden --test ml_golden morphosyntax::

# Retokenization unit tests
cargo test -p batchalign retokenize::
```

---

## Related developer documentation

- [Command Flowcharts: morphotag](../../architecture/command-flowcharts.md#morphotag), detailed runtime flowchart
- [Morphosyntax Pipeline](../../reference/morphosyntax.md), %mor/%gra format
- [Stanza Capability Registry](../../architecture/stanza-capability-registry.md)
- [Incremental Processing](../../architecture/incremental-processing.md), `--before` flag
- [Adding Commands](../adding-commands.md), use `morphotag` as the reference for `CrossFileBatchTransform`
