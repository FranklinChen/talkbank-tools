# Debugging Infrastructure

**Status:** Current
**Last updated:** 2026-11-18 10:13 EST

> Release note: this document describes the current source tree. The
> fail-closed FA/speaker evidence and content-addressed worker identity added in
> the same local batch are not present in the currently running Ming servers.

## Design Goal

Every worker pipeline failure should be **diagnosable from a single error
message and a dump file**, without requiring ad-hoc probing, injected print
statements, or multiple reproduction attempts. The system is designed so that
an engineer (or an AI assistant reading error logs) can identify the root cause
in one step.

## Architecture: Three Layers

### Layer 1: Enriched Error Messages (always on)

When a worker request fails, the error message itself carries enough context
to identify the problem:

```text
Failed to parse raw Stanza output for item 4
  (words: ["euh", "Lisa", "est", "au", "Mexique", ...]):
  sentence 0 word 3: missing field `lemma`.
  Diagnostics: sentence 0 word 3: field 'upos', field absent
    (keys present: ["end_char", "id", "start_char", "text"]).
    Stanza's processor likely failed silently for this token.
```

This tells you:
- Which batch item failed (item 4)
- What words were sent (so you can reproduce with the worker directly)
- Which word in the Stanza output is broken (word 3)
- What fields are present vs missing
- A likely cause ("Stanza's processor failed silently")

**Implementation:** `morphosyntax/worker.rs` calls `diagnose_parse_failure()`
from `stanza_raw.rs` on the error path and includes the diagnostics in both
the `tracing::warn!` and the user-facing error message.

### Layer 2: Always-On Failure Dumps (`~/.batchalign3/debug/`)

Critical failures write structured JSON dumps to `~/.batchalign3/debug/`
regardless of whether `--debug-dir` was specified:

| Dump file | Trigger | Contents |
|-----------|---------|----------|
| `failed_ipc_{timestamp}.json` | Any worker IPC failure (timeout, crash, protocol) | Full request JSON, error type/message, worker PID, label and launch record (`worker_launch`), response fragment |

These dumps are small (word lists, not audio) and the failure rate is low,
so disk impact is negligible. They accumulate until manually cleaned.

**Why always-on:** The cost of NOT having the dump (hours of ad-hoc debugging)
far exceeds the disk cost (~10 KB per failure). A production morphotag
incident motivated this: the failure was deterministic but required
manual package patching to capture the payload.

### Layer 3: Opt-In Debug Artifacts (`--debug-dir`)

When `--debug-dir /path/to/dir` is passed (or `BATCHALIGN_DEBUG_DIR` is set),
the `DebugDumper` writes detailed pipeline artifacts:

Today those stage producers are wired for `align` and `transcribe`. The global
CLI option being accepted by another processing command does not mean that
command has a `DebugDumper` integration. The path is a server-filesystem path;
it is reliable across direct/loopback/shared-filesystem execution, but a remote
server does not copy the resulting files back to the client.

| Artifact | Pipeline | Contents | DebugDumper method |
|----------|----------|----------|---------------------|
| `{stem}_pre_morphosyntax.cha` | Morphotag | CHAT before morphosyntax injection | `dump_pre_morphosyntax_chat` |
| `{stem}_utr_input.cha` | Align | CHAT before UTR timing injection | `dump_utr_input` |
| `{stem}_utr_tokens.json` | Align | ASR timing tokens | `dump_utr_tokens` |
| `{stem}_fa_input.cha` | Align | CHAT before FA | `dump_fa_grouping` (writes `_fa_input.cha`) |
| `{stem}_fa_grouping.json` | Align | FA group structure | `dump_fa_grouping` |
| `{stem}_fa_group_{n}.json` | Align | Per-group FA timings | `dump_fa_group_result` |
| `{stem}_fa_evidence.json` | Align | Versioned group source/cache identity, pre-injection timing score/provenance, and typed post-inference decisions; fail-closed when requested | `dump_retained_fa_evidence` |
| `{identity}_rev_evidence.json` | Rev transcribe / align UTR | Versioned provider-media/request/cache/projection identity; collision-resistant and fail-closed | `dump_rev_evidence` |
| `{stem}_asr_response.json` | Transcribe | Raw ASR output | `dump_asr_response` |
| `{stem}_post_asr.cha` | Transcribe | CHAT after ASR assembly | `dump_post_asr_chat` |

These are **zero-cost when disabled**: `DebugDumper` methods return
immediately without allocation when constructed without a directory.
The FA and Rev evidence artifacts use a collision-resistant stem: bare input filenames
keep the ordinary stem, while nested submitted identities append a short
BLAKE3 digest of the full filename. Older best-effort artifacts retain their
historical basename-only convention.

## Structured Diagnostics (`talkbank_transform::morphosyntax::stanza_raw::diagnose_parse_failure`)

Instead of relying on raw serde deserialization errors ("missing field
`lemma`"), the diagnostics function scans Stanza's raw `to_dict()`
output and produces structured, actionable reports. Source:
`crates/batchalign-transform/src/morphosyntax/stanza_raw.rs:50` for the
`StanzaWordDiagnostic` struct, `:76` for `diagnose_parse_failure`,
`:217` for `normalize_word_dict`. Consumed by the batchalign-side
worker at `crates/batchalign/src/morphosyntax/worker.rs:15,358`.

```rust
pub struct StanzaWordDiagnostic {
    pub sentence_idx: usize,
    pub word_idx: usize,
    pub field: String,
    pub issue: String,
}
```

Checks performed:
- **Missing required fields:** `text`, `lemma`, `upos`, `deprel`
- **Null values:** Stanza can emit `"lemma": null` when a processor fails
- **MWT Range tokens:** `id: [start, end]` tokens are expected to lack
  annotation fields, the diagnostics skip lemma checks for these
- **`<pad>` sentinels:** Stanza emits `"deprel": "<pad>"` for padding tokens
- **Type mismatches:** `id` as unexpected type, string fields as non-string

Each diagnostic includes a human-readable explanation of the likely cause,
not just the symptom. This is designed for an engineer (or AI) reading the
log to immediately understand what went wrong and where.

## How This Maximizes AI-Assisted Debugging

The debugging infrastructure is specifically designed for the scenario where
an AI assistant (Claude Code or similar) is analyzing a failure:

### 1. Single-Message Root Cause

The enriched error message contains all the information needed to identify the
root cause without any follow-up queries:

```text
words: ["euh", "Lisa", "est", "au", ...]
sentence 0 word 3: field 'upos' absent (keys: ["end_char", "id", "start_char", "text"])
```

An AI can immediately determine: "Word 3 is `au`, which in French triggers
MWT expansion (`à` + `le`). The range token has only positional fields.
The English MWT pipeline is being used for French text."

### 2. Machine-Readable Dump Files

The JSON dumps are structured, not log-grepped text. An AI can:
- Parse the dump
- Extract the exact batch items
- Construct a reproduction command
- Compare dumps across machines
- Track which items fail consistently

### 3. Reproducibility Without the Server

The `failed_ipc_{timestamp}.json` dump includes the full request JSON.
An AI can:
1. Read the dump
2. Extract the request
3. Pipe it to `python -m batchalign.worker --task morphosyntax --lang eng
   --serving sequential --supervisor-pid $$` (every stdio worker names the
   process it serves and must exit with; `$$` is the calling shell)
4. Compare the output to the dump

`batchalign3 replay` does this with the worker the dump records (below).

### 4. Pattern Recognition Across Failures

Because dumps accumulate in `~/.batchalign3/debug/`, an AI can scan all
failure dumps to identify patterns:
- "All failures are on `fra` language items with word `au`"
- "All failures have keys `[end_char, id, start_char, text]`: MWT range tokens"
- "Failures only occur in batches >50 items"

## Auto-Fix Potential

### What Can Be Auto-Fixed Today

The `normalize_word_dict()` function in `stanza_raw.rs` already auto-fixes
several Stanza output issues:

| Issue | Auto-Fix | When |
|-------|----------|------|
| `"lemma": null` | Default to surface text | Always |
| `"lemma": ""` | Default to surface text | Always |
| `"lemma"` absent | Default to surface text | Non-Range tokens |
| `"upos": null` | Default to `"X"` (unknown) | Always |
| `"deprel": null` | Default to `"dep"` | Always |
| `"deprel": "<pad>"` | Replace with `"dep"` | Always |
| Bogus lemma (punct for word) | Replace with surface text | When text has letters |
| `"id": [n]` (single tuple) | Unwrap to `n` | Always |

### What Could Be Auto-Fixed Next

Based on the MWT range token issue discovered on a worker machine:

| Issue | Proposed Auto-Fix | Risk |
|-------|-------------------|------|
| Range token missing annotation fields | Insert defaults (`upos="X"`, `deprel="dep"`, `lemma=""`) | Low, range tokens are display-only in CHAT |
| Non-Range token missing ALL annotation fields | Default all fields from surface text | Medium, may mask a deeper Stanza misconfiguration |

### What Should NOT Be Auto-Fixed

- **Wrong language pipeline used:** If French text is processed by the English
  pipeline, auto-fixing the output hides the routing bug. The correct fix is
  to route to the right pipeline.
- **Worker crash:** A crashed worker needs investigation, not retry masking.
- **Model version mismatch:** If Stanza 2.0 changes output format, patching
  individual fields hides the real problem.

The principle: **auto-fix known engine quirks, but surface routing and
configuration bugs as errors.** `diagnose_parse_failure()` distinguishes
between the two: known quirks (null lemma, pad deprel) produce diagnostics
with "Stanza's processor likely failed silently", while structural problems
(missing `id`, non-object word) produce diagnostics that indicate a deeper
issue.

## Planned Extensions

### `batchalign3 doctor`

Pre-flight diagnostic that validates the worker pipeline on the current
machine. Catches machine-specific issues (stale models, wrong pipeline,
missing processors) before they become production failures.

Doctor owns no worker client. Its two worker checks go through
`PoolConfig::spawn_standalone` (`worker/pool/standalone.rs`), which derives
the worker key a pool derives for the morphotag request
(`TaskLoad::worker_key`) and spawns through the pool's own config builder,
and `StandaloneWorker::execute`, which loads the task and sends the request
through the same `execute_v2` preparation, memory lease and stall windows a
pool dispatch uses. The probe is built by `collect_payloads` and
`build_morphosyntax_request_v2`, as a job builds it, and the reply is
admitted by `admit_morphosyntax_result`, the job's own decoder. The only
thing doctor decides is its verdict: every item must be analyzed into a
sentence with words.

```mermaid
flowchart LR
    Probe["probe transcript"] --> Collect["collect_payloads"]
    Collect --> Build["build_morphosyntax_request_v2"]
    Build --> Spawn["PoolConfig::spawn_standalone\n(pool's worker key and config)"]
    Spawn --> Exec["StandaloneWorker::execute\n(ensure_task lease, execute_v2)"]
    Exec --> Admit["admit_morphosyntax_result\n(the job's decoder)"]
    Admit --> Verdict["doctor's verdict"]
```

Its earlier private client drifted from the real path three times: it lacked
`--serving`, so the worker refused it; it read the reply at a path the worker
no longer used, so it passed with "0 words"; and it sent `batch_infer`, which
morphotag jobs no longer send. Its timeouts fired only when a line arrived,
so a silent worker hung it; the shared path's stall windows do not. One
consequence of sharing the path: on a busy host doctor waits for memory, as
a job would.

### `batchalign3 replay`

Takes a `failed_ipc_{timestamp}.json` dump and replays the exact request
against a fresh worker: the worker the dump records. Every dump carries
`worker_launch` (`WorkerLaunch`, built from the failing worker's
`WorkerConfig`: profile or task, language, engine overrides, force-CPU and
MPS flags, bootstrap mode, concurrent capacity), and the replay turns it back
into a `WorkerConfig` and spawns through the pool's own `WorkerHandle::spawn`
and command builder. The replayed worker is prepared as the pool prepares
every worker, in every bootstrap mode: asked to load the request's task first
(`ensure_task`, with the same overrides the pool derives in
`worker::pool::ensure_task_params`). So a Qwen3 ASR or Cantonese FA dump
replays on a worker with that engine, not on a default-engine worker for the
request's task. `--lang` replays under another language, as the operator's
stated choice. A dump written before the record existed is refused: it
cannot say which worker ran it.
Enables:
- Reproduction without the server
- Cross-machine comparison
- Post-fix verification

### Trace Store Integration

The FA pipeline already writes structured traces to an ephemeral trace store
accessible via `GET /jobs/{id}/traces`. The morphosyntax pipeline should
follow the same pattern: collect extraction items, UD responses, and
diagnostics into a `MorphosyntaxTrace` that the dashboard can display.

## File Reference

| File | What |
|------|------|
| `crates/batchalign-transform/src/morphosyntax/stanza_raw.rs` | `normalize_word_dict()`, `diagnose_parse_failure()`, `StanzaWordDiagnostic` |
| `crates/batchalign/src/morphosyntax/worker.rs` | Enriched error path with diagnostics (imports `diagnose_parse_failure` from `talkbank_transform::morphosyntax`) |
| `crates/batchalign/src/morphosyntax/batch.rs` | Error-path batch handling |
| `crates/batchalign/src/runner/debug_dumper.rs` | `DebugDumper` and per-artifact dump methods (see Layer 3 table) |
| `crates/batchalign/src/worker/handle/protocol.rs:155` | `dump_failed_ipc_request()` for all IPC failures (called from `worker/handle/ipc.rs`) |
