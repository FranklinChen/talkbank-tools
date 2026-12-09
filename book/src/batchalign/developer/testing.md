# Testing

**Status:** Current
**Last updated:** {{git-dates:page}}

## Philosophy

Keep typed admission failure details in tests: do not convert a `Result` into
an `Option` before asserting success. A failed fixture should show the producer's
refusal, especially for source-bound retokenization and alignment. Formatting
or lint success is not model-quality evidence or a replacement for these tests.

## Synthetic speech for alignment tests

Choose the audio source according to the claim the test needs to support.

| Source | What it can establish |
| --- | --- |
| Separately synthesized words, such as eSpeak NG, and exact digital edits | The input contains a known repeat, clipped word, muted region, or sample-identical overlap. These controls exercise matching and timing behavior under a deliberate perturbation. |
| Whole turns synthesized with neural text-to-speech (TTS) | An acoustic experiment with more natural rhythm and transitions between words. Have a speaker of the language check whether the audio actually preserves the intended fillers, repeats, cutoffs, and repairs. Record what they hear separately from the synthesis prompt. |
| Permitted natural recordings with human annotation | A reference for whether an algorithm improvement transfers to the speech it will process. Record ambiguous words and boundaries as uncertain. |

For a window comparison, generate the source once and crop all conditions from
that WAV. Require identical PCM on their shared interval so a timing change
can be attributed to the window or the recognizer's response to it. Retain the
model and voice identifiers, exact text or markup, synthesis settings, WAV
digest, sample rate, and crop offsets on the source clock. Retain the original
WAV for a hosted run so a provider update or a fresh synthesis cannot change
the inputs to a replay.

A track's insertion point includes any leading silence in the track. Measure
the actual samples for clipping and muting controls. Provider word offsets
describe the synthesis and can guide inspection. A listener's annotation is
the independent reference for what was spoken and where its boundaries can be
placed. An ASR match establishes textual correspondence within its evidence,
and a forced fit reports how the requested text maps to the audio. A fit can
span competing occurrences or assign timings to a word absent from the audio.

```mermaid
flowchart LR
    request["Authored text, voice and settings"] --> retained["Retain exact source WAV"]
    retained --> crop["Derive windows and verify shared samples"]
    retained --> review["Verify sample edits or record listening annotations"]
    crop --> measure["Run ASR and forced alignment"]
    review --> compare["Compare on the source clock"]
    measure --> compare
```

Run hosted synthesis ahead of time using authored text and stock voices.
Model and CLI tests can replay the resulting pinned bytes offline. Use a live
hosted call only for a test of the provider interface itself.

## Worker policy and native-effect fixtures

Queue mutation and return require private actual capacity owners. Retained
allocation observations are consuming and source-bound. Pure selector matrices
use borrowed key/count snapshots or Measured logical values, with zero native
worker setup. CPU matrices carry a single declared host observation. Startup
reservation matrices use typed engines and declared host tiers. Model routing
uses closed ASR compositions and admitted command requirements. Footprint hides
its measured components and GpuRoute keeps its key private.

Native adapter contracts retain real pipe bytes, executable failure, kernel RSS,
registry file locking and cancellation teardown. The invalid-PID contract runs
in an isolated child process group. It tests zero rejection through the actual
signal wrapper. Unsigned overflow is qualified through pure admission and the
compiler boundary, avoiding unsafe raw signal probes. Dynamic queue membership
is exercised by sampling an actual idle allocation, checking it out, then
consuming the old observation and refusing removal.

## Registry adoption fixtures

The registry producer consumes admitted metadata into a unique daemon claim.
Private connected, probed, report-ready and admitted owners carry the original
source and socket. Compiler qualification must reject fabrication, detached publication
and repeated consumption. Socket, process and registry-file effects retain
native contracts because types cannot establish the peer's actual bytes or
ongoing liveness.

The discovery journey runs concurrent scans for one external sequential echo
daemon. It then rescans, sends a request through the retained connection and
observes that the original registry entry and live process remain present. Pool and process
cleanup precede assertions. Its earlier control exposed a scan deleting that
live entry. Shared TCP EOF retains its focused reader-task retirement contract.
A loopback probe contract cancels pending health I/O, observes EOF and starts
a fresh probe. A foreign capability reply retires the fresh socket and preserves
the registry row.

## Shared echo worker fixtures

An integration binary has one slot for the profile echo worker and one for the
morphosyntax bootstrap echo worker. The closed fixture choice selects both the
slot and its launch. Tests cannot supply a second launch configuration, change
the transport or attach another host's load preparation. A Stanza catalog probe
owns a separate worker and shuts it down after capturing its report.

On first use, the fixture admits the worker interpreter and hands initialization
to the shared reactor. The slot serializes startup until the worker is ready.
The shared reactor owns publication, so a test that stops awaiting initialization
leaves the startup with its existing owner. Later checkouts lease the live
child and its load preparation together. Only the lease exposes exchanges.

```mermaid
flowchart TD
    scenario["Profile or morphosyntax echo scenario"] --> slot{"Scenario's worker slot"}
    slot -- empty --> admit["Admit the worker interpreter"]
    admit --> start["Shared reactor owns startup and publication"]
    start -- ready --> own["Slot holds child and its load preparation"]
    start -- refused --> slot
    slot -- already ready --> own
    own --> lease["Exclusive exchange lease"]
    lease -- drop lease --> own
```

The native fixture contract closes one caller reactor and uses its original
child from another. It observes process identity and the Python health bytes
for both launch choices. Capability reports and legacy single and batch infer
payloads retain separate wire contracts. The V2 malformed-task check borrows
the same admitted load context for all its replies.

## Python worker launch contracts

The bootstrap matrix checks the original argv and environment through the
parser. It covers the default device policy, explicit force-CPU and MPS
opt-in. The native launch cases pair the profile, serving mode and device
selection before spawning the echo worker. A fresh interpreter refuses model
imports and exercises the actual ready, health and shutdown lines.

The supervisor contract waits for a marker from the entered request handler
before it kills the supervisor. The test holds the request at that handler
with an event. The actual pipe reports EOF when the worker exits.

```mermaid
flowchart TD
    launch["Spawn supervisor and separate worker group"] --> ready["Match parent announcement with worker ready PID"]
    ready --> busy["Observe request-handler entry"]
    busy --> kill["Kill the owning supervisor"]
    kill --> eof["Observe the last writer close the pipe"]
```

The registry lock contract opens the independently named Rust lock path to
check actual kernel exclusion and release. Separate cases observe published
file modes, the directory descriptor passed to fsync, and the exact Windows
lock and unlock operations through a platform double.

## Prepared artifact fixtures

The store journey writes PCM and JSON in a single scoped runtime, checks their
file bytes and descriptors, then observes cleanup. A raw incomplete audio frame
still exercises the writer's admission boundary. Inline JSON uses the wire
union's inline variant and needs no artifact store.

The native decode fixture owns a WAV path and one duration measurement from
that file. Its selection borrows the measured source, keeping the path paired
with the admitted bounds. The test decodes the original window, replaces the
file with shorter audio, then observes the decoder's zero-frame refusal for
the same selection. The constructor establishes the original association.
The decode observes whatever bytes are present at that path when it runs.

```mermaid
flowchart TD
    wav["Write WAV and measure its duration"] --> source["Fixture owns measured recording and path"]
    source --> window["Admit window from that recording"]
    window --> decode["Decode window using the paired path"]
    decode --> pcm["Publish descriptor for observed frames"]
    pcm --> replace["Replace the WAV at the same path"]
    replace --> retry["Decode the original selection against changed bytes"]
    retry --> empty["Report zero frames and leave no artifact"]
```

## Response-budget fixtures

Fixed and loading waits have separate private deadline owners. Transport callers
receive actual expiration through the timed effect's Result. Compiler exclusions
qualify arbitrary deadline replacement, raw owner reconstruction and premature
expiration. A pure LoadAdvances matrix covers concrete per-stage growth, zero,
repeat, regression and phase-edge choices without creating a clock. One paused
Tokio contract qualifies actual deadline renewal, fixed-budget expiry and request
progress through the same owning API used by startup and control readers.
Eight old clock fixtures consolidate into these two residual contracts.

## Connected hundred-test reviews

Review test declarations in connected windows of one hundred. Select shared
producers, consumers, fixtures and effect adapters, then seal the identities,
body hashes and source hashes before inspection. The final remainder retains
its actual count. Graph scope follows the real dependency path across adjacent
modules and review windows.

Read every selected body and shared setup before deciding which tests survive.
Design the whole ownership graph first, including branches, joins, reuse,
retry, cancellation and release. Carry completed computations and provenance.
Each retained test names the exact external bytes, real effect or semantic
choice beyond that graph. Shared typed observations and doubles own decision
matrices. Remove unreachable-state checks and obsolete fixture paths with the
consuming implementation that replaces them.

Track source inspection, pending graph decisions and completed adjudication
separately. Bind renamed or consolidated tests to their original identities.
Report tests removed, cases consolidated, resource setup retired and duplicated
work eliminated separately from rubric annotation. Qualification follows the
affected transition and real adapter boundaries.

```mermaid
flowchart TD
    source["Current test inventory and source identities"] --> batch["Seal connected hundred-test window"]
    batch --> inspect["Inspect every selected body and shared setup"]
    inspect --> ownership["Design full producer, consumer and effect graph"]
    ownership --> implement["Implement consuming ownership through real callers"]
    implement --> residual["Retain concrete external or semantic obligations"]
    implement --> prune["Remove unreachable setup, checks and duplicated work"]
    residual --> qualify["Qualify exact sources and boundaries"]
    prune --> qualify
    qualify --> reconcile["Reconcile every selected identity and count actual reductions"]
    reconcile --> next["Select the next connected window"]
    ownership --> adjacent["Trace adjacent owners and link their review window"]
    adjacent --> ownership
```

Worker-capacity fixtures enter through ReservedWorkerSlot and normal
publication. Keep the original reservation alive when exercising admission or
congestion. Actual process and TCP adapters publish their real handle with
that owner. Independent total setters, bulk-refund simulations and emptied
checkout reuse retire with their consuming production APIs. Compiler exclusions
qualify those unavailable operations. Native contracts retain actual future
cancellation, queue wakeup, executable refusal, pipe/EOF and process teardown.

Startup fixtures consume the same affirmative, transport-specific ready proof
as real spawners. Wire contracts retain malformed, false, mismatched and missing
runtime bytes, progress ordering and actual silence. Field-access and repeated
consumption probes belong to compiler qualification.

Execution fixtures use the sealed declared load-effect producer when no model
is needed. Route decisions instantiate the same pending-owner graph with an
observation-only owner. Real invocation contracts retain actual memory-ledger,
pipe, cancellation, deadline, partial-write and request/reply correspondence
claims. Keep those resource effects separate from pure routing matrices.

Control fixtures describe an observation with ExpectedLoad, ExpectedInfer or
ExpectedBatch. They cannot send an unleased request. The same consuming reader
admits operation-specific terminals, retaining progress order, timeout policy,
actual decoded failures and model-load observations. A controlled ResponseSource
runs the decision matrix without spawning pipe writers. Keep one native pipe
contract for foreign-terminal retirement and reported-failure reuse.

Worker-plan contracts check engine filtering, task/profile bootstrap, command
recipe selection and registry normalization. They enter through the production
plan producers. A plan's private key/preparation and key/load association is
qualified with compiler exclusions. Launch contracts inspect actual argv and
explicit environment entries from local Commands. Explicit synthetic account
sources pass the production admission readers without consulting real keys.

Text contracts inspect source bytes, real output judgment, provenance stamping,
localized segmentation and externally observed result counts. Pure batch
observations need no pool or cache. Single-file normal-entry contracts retain
the local service handles required by that API and replace inference with an
owned response double. Raw application proofs and matched-file constructors
remain inaccessible to fixtures.

The test suite is split into tiers by design. The following diagram shows
the tiers, their resource requirements, and how to invoke each.

The manually dispatched Coverage job runs Rust coverage once over the workspace,
including `batchalign-pyo3`, and excludes the experimental desktop shell:

```bash
cargo llvm-cov --no-fail-fast --workspace --exclude batchalign-dashboard-desktop --locked --lcov --output-path lcov-rust-workspace.info
```

The desktop shell needs GTK/WebKit on Linux and is outside the headless CI
package set. This exclusion does not remove PyO3 coverage; the former separate
PyO3 step repeated tests that the workspace command already selects. Coverage
remains an explicit measurement job, not an inner-loop test command.
Its native compile restores the dashboard artifact produced by the same
workflow before compiling the embedded server assets. It installs `protoc` and
the pinned ffmpeg (below) before the instrumented build, because coverage also
exercises real media boundaries. PyO3 uses the same virtual-environment
interpreter as the installed wheel.
The instrumented Rust coverage job sets `RUST_TEST_THREADS=1` on its small
runner. Independent CLI tests otherwise reserve host memory as separate
servers: a 16 GB runner reached 8.25 GB of pending reservations with 7 GB
available, blocking another worker for 120 seconds and timing out other jobs.
This is an execution budget for coverage, not a disabled memory guard or a
skipped test. Explicit concurrency inside a test still runs. Ordinary local
and push tests retain their existing scheduling. Reproduce the affected suite
with `cargo test -p batchalign --test cli_integration_suite --locked -- --test-threads=1`.

Coverage uses `--no-fail-fast` to collect failures across test executables in
one run. The ordinary Rust gate runs the entire fast `contract_suite` once,
replacing two filtered invocations that omitted most contracts. Reference-corpus
parity locates fixtures through the pinned Chatter test-support dependency, so
it checks the same release as the linked parser without a sibling checkout.
Directory and file read failures are fatal; only parser-rejected fixtures are
excluded from this valid-content parity measurement.

Coverage caches `target/llvm-cov-target` under its own shared key and saves
compiled dependencies after failed tests. The ordinary build's full cache hit
cannot stand in for those instrumented artifacts; sharing that immutable key
previously forced the dependency graph to rebuild on each coverage retry.

The memory-tier architecture test scans Rust files in process and parses the
embedded runtime TOML. It requires no `rg` subprocess or workspace-root search;
unreadable source files fail the check. This keeps ordinary test and coverage
environments equivalent without adding a search executable to every runner.

### Media preparation and publication checks

Use real filesystem entries to test name resolution and keep independent
roots in one owned fixture. A late writer belongs after output verification
and before publication. A path admitted as absent conveys no promise about
future writes. For export, keep one regular source, the final destination
roles and the encoder's source-bound observation together. Decode or inspect
published bytes independently when asserting actual codec, sample layout or
audio duration.

Worker intervals remain typed through the turns writer. The retained JSON
contract checks actual backend strings, track numbering, interval order and
the exact fields Chatter reads. Corrupt interval bytes belong at worker
admission.

### Worker process checks

Raw launch errors belong at the actual Python subprocess boundary. Use admitted
targets for valid fixtures. Use the real subprocess only when the claim needs
argument bytes, Python import isolation, native supervision, Rust/Python
framing or process retirement. Routing cases join futures that borrow the pool
and keep each echo payload with its own route and reply assertion. Retirement
uses typed worker IDs captured from that pool's structured status. Separate
tests own a worker only when they must drop, kill or observe the process.

```mermaid
flowchart TD
    launch["Carry the admitted interpreter into a private pool"] --> probe["Bind the route and payload in one echo probe"]
    probe --> join["Join requests while they borrow the pool"]
    join --> pods["Observe positive worker PIDs in structured status"]
    pods --> retire["Drop or shut down the owning pool"]
    retire --> exitCheck["Confirm native process exit"]
```

The pre-ready failure and mid-request failure contracts start at different
boundaries. The latter signals its actual child only after the child reads
the batch frame. Startup serialization has its own check. The wrapper
records any overlap while a worker owns the startup window and the Python
startup hook releases that window after publication.

The protocol matrix reads the shared manifest once, selects the decoder from
a closed schema discriminator, and keeps every decoded execute value with
its source filename. The separate Rust and Python roundtrip checks still
exercise each language's serializers against the original JSON.

The opt-in Stanza pool sweep takes `STANZA_PER_KEY` and `STANZA_DISPATCHES`.
Keep the same dispatch population across sweep points, above the largest
tested per-key limit. A measurement needs every requested result, and timing
includes cold startup.


### Media tests run against one pinned ffmpeg

The media tests generate audio with ffmpeg's encoders and compare what ffprobe
states with what ffmpeg decodes, so their expected values are properties of the
ffmpeg RELEASE. Releases differ: ffmpeg 6.1 ignores an MP4 edit list's
duration and decodes a 20.3 s AAC tone 17.5 ms long (its untrimmed end
padding), where 9.0 decodes it to exactly 20300 ms. Tests written on one
release and run on another fail for reasons that have nothing to do with the
code under test.

So there is one release, named with its source hash in
`scripts/ffmpeg-pin.sh`:

```mermaid
flowchart LR
    pin["scripts/ffmpeg-pin.sh\nversion + source SHA-256"]
    install["install-pinned-ffmpeg.sh\nbuilds ffmpeg.org's tarball"]
    action[".github/actions/pinned-ffmpeg\ncached by the pin's hash"]
    check["check-ffmpeg-pin.sh\nfirst step of batchalign-ci-rust"]
    tests["media tests"]
    pin --> install --> action --> check
    pin --> check --> tests
```

- CI never uses the distribution package. The composite action builds the
  pinned release from its hash-checked source tarball once and caches it by
  the pin, so later runs restore it in seconds.
- `make batchalign-ci-rust` (the target CI and the pre-push gate both run)
  starts with `scripts/check-ffmpeg-pin.sh`, which refuses any other `ffmpeg`
  or `ffprobe` on `PATH`. A Homebrew upgrade on a developer machine therefore
  fails the gate with the reason, rather than moving a test's expected value.
- The tests enforce the pin themselves, so a bare `cargo test` cannot
  escape it. In this crate's test builds, `MediaTool::command()` and
  `async_command()` check the release once per process before the first
  spawn, which covers every unit test that generates or decodes audio,
  including the production code under test, with no call to remember.
  Integration tests link the non-test build and call
  `MediaTool::require_pinned_release()` (which reads `scripts/ffmpeg-pin.sh`
  at compile time) before spawning.
- Tests that need ffmpeg REQUIRE it. They used to return early when it was
  missing, which read as a pass; now a missing or wrong release fails with
  the pin's own message.
- Oracles are content, where the content is known. The probe tests compare a
  stated length with the length of the tone they generated, not with a decode.

Bumping the pin: install the new release locally, run the media tests,
re-measure anything they report, then change both lines of the pin together.
`scripts/verify-pinned-ffmpeg-linux.sh` builds the pin in an Ubuntu 24.04
container (the runner's distribution) and checks the AAC fixture, so the
installer is proven before CI runs it.

Processing-command subprocess tests own a `CliHarness`, which seeds an isolated
HOME with setup configuration. They must not inherit the developer's setup:
coverage runners correctly start without it. The detached-server worker test
checks the running child's actual `--workers` arguments, then checks that a
completed job respects that ceiling. Granted workers may be lower because CPU
and memory admission remain active. The daemon binds an OS-selected port and
publishes its handshake, so a startup failure is a failure rather than a skipped
port-collision test. Its echo daemon owns a separate memory ledger and declares
a minimal positive headroom floor, so unrelated live-model tests do not consume
its synthetic reservations. Zero is not used: YAML maps that legacy value back
to automatic sizing. An owned daemon session stops the process on both normal
completion and unwinding; failures include its log.

Both the Python wheel job and standalone PyO3 build cache the root Cargo
workspace's `target` directory. The extension lives at
`crates/batchalign-pyo3`; the former `pyo3` workspace path no longer exists.
The cache action's default root mapping follows the actual Cargo workspace
without maintaining a second, stale crate layout.

```mermaid
flowchart TD
    fast["Tier 1: Fast Tests\n(make test / cargo test)\nUnit + protocol + test-echo integration\nNo models, no GPU\n~5s, safe, fully parallel"]
    ml["Tier 2: ML Golden Tests\n(make batchalign-test-ml-golden)\nReal Whisper + Stanza + pyannote\nSkips are FAILURES, not passes\nSerialized (profile test-threads=1)\n~5min, 8-12 GB peak RAM"]
    pygolden["Tier 3: Python Golden\n(make batchalign-test-python-golden)\nreal Stanza models\n~2min on ming, 1-2 GB"]

    fast -->|"focused correctness checks"| safe(["Safe on any machine"])
    ml -->|"opt-in only\n(pre-release, inference changes)"| danger(["Serialized, never\nrun with bare cargo test"])
    pygolden -->|"opt-in only\n(PyO3 changes)"| safe
```

1. **Fast tests**: unit tests, protocol tests, test-echo integration tests.
   These target model-free boundary and effect contracts. Choose focused checks
   for the changed graph, retaining the declared host and resource gates. The
   final candidate receives the required release qualification.

   Managed HTTP echo tests cover job submission and result retrieval. The
   runner returns fixture results before command-specific projection. Use the
   model-free fixtures that call the real projection and writer to qualify
   exact alignment timings and evidence.

2. **ML tests**: golden snapshots, audio transcription, parity checks,
   profile verification. These spawn real Python workers that load Whisper,
   Stanza, pyannote, etc. Each worker consumes 2-5 GB RAM. They are slow,
   expensive, and dangerous on developer machines.

   Every processed output carries a provenance stamp (`@Comment:` with
   `[fc-ba3 ...]`) naming the models that ran, the build that ran them and
   the wall-clock time they ran. The ML harness treats these differently.
   Golden snapshots (`assert_golden_snapshot!`) keep the stamp, so a change in
   which model or pipeline variant produced the output is a visible snapshot
   change, but pin its timestamp to `<timestamp>` and its `build=` field to
   `<build>` so a snapshot can be accepted at all. BA2
   parity (`assert_ba2_parity`) drops stamp lines, because BA2 wrote none and
   the parity question is about tiers. Both recognize a stamp with
   `provenance::extract_provenance`, the codec the writer uses, never a text
   pattern, and both fail the test on a stamp that does not parse.

**ML tests are excluded by default.** You must opt in explicitly, and only
when you have a reason: a change to worker dispatch, a new language, an
inference module edit, a pre-release check. Never as part of routine
edit-compile-test.

This mirrors the Python side, where `uv run pytest` excludes the `golden`,
`slow`, `integration`, `cantonese_integration` and `live_models` markers by
default.

## Rust test executable topology

The ordinary Rust integration tests are compiled into three shared targets:

- `contract_suite` for wire formats, manifests, workflow helpers, and other
  fast contracts;
- `cli_integration_suite` for CLI and server behavior using the shared test
  server fixture;
- `worker_integration_suite` for worker protocol, routing, lifecycle, and pool
  behavior.

Four targets keep their own processes because isolation is part of their
contract: `relative_output_dir` mutates the process working directory,
`stress` controls concurrent server pressure, `turmoil_net` owns a simulated
network, and `gpu_concurrent_dispatch` performs parent-process worker cleanup.
The feature-gated `ml_golden` target remains a separate, opt-in executable.

### Every test target is assigned to a CI job

CI once ran a hand-written list of test commands, and every integration
binary the list left out ran nowhere: `cli_integration_suite` was red for four
days in December 2026 with CI green, and a host-knob change broke four
`gpu_concurrent_dispatch` tests that only a local affected-crate run noticed.
The list is now a table in `xtask/src/test_targets.rs` (`REGISTRY`), and CI
runs from it:

```mermaid
flowchart LR
    meta["cargo metadata<br/>(every target cargo test runs)"] --> check{"xtask test-targets check<br/>(make lint)"}
    reg["REGISTRY"] --> check
    src["tests/ sources"] --> check
    wf["workflow job, Makefile recipes"] --> check
    reg --> rust["test-targets run rust<br/>Batchalign Rust job"]
    reg --> worker["test-targets run worker<br/>worker integration job"]
    reg --> gate["make batchalign-test-live-models<br/>local pre-push gate only"]
```

Each library, binary and integration target is assigned to the job whose
environment it needs: the Rust job (cargo, protoc, the pinned ffmpeg,
`PYO3_PYTHON`) or the worker job (the same, plus the development environment
`make batchalign-develop` builds, selected through `BATCHALIGN_PYTHON`, which
the runner refuses to start without). The `batchalign` library is split
between the two by one substring, `worker_roundtrip_`, used for both halves
so they cannot stop partitioning it. A target no job runs is an exclusion
with its reason: the feature-gated `ml_golden` suite (entry point
`make batchalign-test-ml-golden`) and the desktop shell, which needs GTK and
WebKit. `cargo run -q -p xtask -- test-targets list` prints the table.

### CI never downloads models

The worker job's workers are test-echo, and a CI runner holds no model weights
and has 16 GB. In December 2026, on the first CI run of `cli_integration_suite`,
its real-model tests downloaded multi-GB models and the runner died mid-suite;
the Python coverage job and the dashboard's real-server e2e journey had been
downloading Stanza on every push for longer. The rule since then is that CI
never downloads models, and it is enforced in code rather than by convention:

- **The seal.** `scripts/no-model-downloads.sh` runs a command with every model
  library pointed at an empty directory, the Hugging Face hub offline, outbound
  HTTP sent to a closed port (loopback stays open) and Cargo offline (it runs
  `cargo fetch --locked` first). It sets `BATCHALIGN_NO_MODEL_DOWNLOADS=1`, and
  afterwards fails the run if any file was written into the empty model
  directories, which would mean some client downloaded past the seal.
- **Who refuses an unsealed run.** `xtask test-targets run` requires the marker
  for both CI jobs (`CiJob::required_env`); the Python suite's conftest refuses
  to start in CI without it; `scripts/frontend_workflow.py` puts the e2e run
  under the seal itself (`ModelAccess`). The local gate runs the same make
  targets, so a test that reaches for weights fails on a development machine
  exactly as on a runner, naming the model it wanted.
- **Where tests that need weights run: only the local gate.**

| Tests | Held out of CI by | Run by (from `scripts/gate.sh`) | Kept reached by |
| --- | --- | --- | --- |
| Rust: `live_models` (`tests/cli_live.rs`) | `#[ignore]` with its reason | `make batchalign-test-live-models` (`--ignored`, one at a time) | the registry's `GateOnly` row, `xtask test-targets check` |
| Python: `live_models` marker | `pytest.ini`'s default selection | `make batchalign-test-python-live-models` | `check_push_gate_sync.py`, from the marker's `gate-only:` declaration |
| e2e: `@real-models` tag | the sealed run's `--grep-invert` | `make batchalign-dashboard-e2e-real-models` | `check_push_gate_sync.py`, `GATE_ONLY` |

Each "kept reached by" check fails if the gate line is removed or commented
out. To ask whether a test needs weights, run it the same way CI does:

```bash
scripts/no-model-downloads.sh cargo test -p batchalign --test cli_integration_suite
```

`test-targets check` fails on a test target the table does not name, a row
naming no target, a file under a `tests/` directory that no target's module
tree reaches (`crates/batchalign` sets `autotests = false`, so an undeclared
`tests/foo.rs` is never compiled), and a job its workflow job never reaches
through `make`, or a gate-only target `scripts/gate.sh` never reaches. Adding a
test binary therefore means adding a row, and the
row decides where it runs. The runner runs every assigned target to the end
even after a failure and prints a timed summary, so one red binary cannot
hide another.

This layout was measured on macOS on 2026-09-05. Before consolidation, a warm
`cargo test -p batchalign --tests -- --list` spent 15.87 seconds merely
starting 34 executables, while a no-run build was already warm in 0.42 seconds.
The consolidated layout starts nine ordinary executables, including the two
unit-test targets, and the same listing probe takes 6.61 seconds. The assertions
were retained; the removed cost was repeated linking and process startup.

`make test` runs compiled workspace tests with `--tests`, then workspace doctests
with `--doc`, each once and with `--locked`. Bare `cargo test --workspace`
already runs doctests, so following it with a second doctest command duplicated
their compilation and execution. Scoped commands remain the inner loop.

The workspace continues to use plain `cargo test`. `cargo-nextest` is not
installed because it must still enumerate every executable and its earlier
eager process burst repeatedly wedged macOS `syspolicyd`. Reconsider it only
through an isolated benchmark of this consolidated topology, with constrained
process concurrency and clean plus warm measurements. Runner adoption requires
an improvement beyond the cost already removed at the source.

That benchmark was run with a temporary cargo-nextest 0.9.143 binary and four
test workers. The 52-test `contract_suite` took 3.40 seconds under nextest,
which launches one process per test, versus 2.56 seconds as one plain-Cargo
test executable. The full default suite has 2,433 runnable tests, so nextest
would exchange nine ordinary process starts for thousands. It remains rejected
for the default developer loop on both performance and macOS process-assessment
grounds.

## Waiting in a live test: the deadline owner

Never write a bare `Duration` in a live test. Two types own every wait, and
both live in `crates/batchalign/tests/live_deadline/`.

`ServerTestDeadline` is for anything that polls. It carries two bounds instead
of one: an **idle window**, the longest it may go without observing any change
in what it is watching, and a **ceiling**, the longest it may run no matter how
much progress it sees. Observed progress resets the idle window; nothing
resets the ceiling. So a job that keeps completing files is not killed for
being slow on a loaded machine, and a job that is genuinely hung still fails,
inside the idle window, at roughly the time the old fixed deadline would have.

```rust,ignore
let mut deadline = ServerTestDeadline::new(WaitSubject::job_completion(job_id));
loop {
    let info = get_job(&client, &base_url, job_id).await;
    if info.status.is_terminal() {
        return info;
    }
    deadline.keep_waiting(ProgressSnapshot::job(&info)).await;
}
```

`keep_waiting` is the whole loop body that used to be an `assert!` on a bare
deadline plus a `sleep` on a bare interval. Its refusal names what the wait was
for, which of the two bounds was hit, the last progress it observed and how
long ago, and the probe and change counts.

Two rules make this hold rather than merely read well:

- A `WaitSubject` carries its own budget, and `WaitBudget` is private. You pick
  what you are waiting for, never how many seconds it gets, so a subject and a
  budget cannot disagree and a call site cannot invent a number.
- A `ProgressSnapshot` is built only from a real probe result
  (`ProgressSnapshot::job`, `::http_status`, `::spawn_admission`,
  `::process_alive`). There is no constructor from a literal, so "progress"
  cannot be asserted, only observed. A value that never changes degrades the
  wait to its idle window; a value that always changes is still stopped by the
  ceiling.

`CliRunBudget` and `HarnessBudget` own the one-shot durations that have no
progress to observe: an `assert_cmd` subprocess timeout, a session shutdown, a
fixture's startup stall (`LoadingStall`). They buy no extension, only a single place where
each budget is written down.

**A subprocess that owns its own wait does not get a second number.**
`CliRunBudget::DaemonStart` is not written down at all: it is
`cli::daemon::startup_budget()` plus the margin the command needs to report its
own failure. `serve start` spawns a daemon and waits up to that budget (90 s)
for the handshake, so a harness killer set to anything smaller fires first and
converts every outcome into the same one. It did: the spawn ran on
`ServerRoundTrip`'s 60 s, and on a loaded machine the helper died by SIGKILL at
60 s with an empty `server.log` and wait status 9, which reads exactly like a
daemon that never started. Across four runs on byte-identical code that went
fail, pass, fail, fail, taking two different tests down at the same helper line
whenever three or four live tests overlapped past 60 s.

The fix is not a bigger number. A bigger number written here could fall under
`startup_budget()` again the next time that constant moves; deriving it cannot.
A daemon that genuinely never comes up is still refused, by `serve start`
itself, at 90 s, naming the phase it was stuck in, and the harness kill survives
as the backstop for a CLI that stops answering altogether.

**Why this exists.** A fixed deadline cannot tell a hung subject from a
contended one. `memory_guard` holds ONE process-global spawn permit until a
worker reports ready, so a worker spawn queues behind every other test binary's
cold model load. `cli_morphotag_real_server` spent its fixed budget in that
queue and failed with `1/1 local startup slots in use`, twice in consecutive
change sets, while passing alone in about 12.65 seconds. The bound was not too
small; it was measuring the wrong thing.

The queue is no longer inside the fixture's number. A spawn's host-memory
lease (`memory_guard::acquire_spawn_permit`) queues with no limit, reported,
and a cancelled job stops it by dropping its future
(`HostMemoryCoordinator::queue_for_lease`); only a lease no host could fit is
refused, at once. What the configured `worker_startup_stall_s` governs is the
readiness wait alone: a `LoadingStall` window that each advancing progress
report from the starting worker re-arms (see `read_ready_line`), for a stdio
worker and a TCP daemon alike. A stub worker that reports nothing meets the
window as a fixed limit. `HarnessBudget::FixtureWorkerReady` sizes it for the
worker's own startup.

Durations a test *configures* are not deadlines and do not belong to these
types: `test_delay_ms`, how long a stub interpreter hangs, and the simulated
network durations in `turmoil_net.rs` are stimulus, and the assertions that
measure against them (`CANCEL_UNWIND_BOUND` against `WORKER_NATURAL_COMPLETION`)
are properties that extending would destroy.

## The shared worker pool is bound to its own runtime

A `tokio::process::Child` registers its pipes with the reactor of the runtime
that created it and stays bound to it for life. `#[tokio::test]` builds a
runtime per test and drops it at the end of that test, while the shared
fixtures keep one warmed `WorkerPool` for the whole binary. A pool that spawned
on whatever runtime was current therefore handed later tests workers whose
reactor was gone:

```text
A Tokio 1.x context was found, but it is being shutdown.
```

`WorkerPool` now captures the runtime it is CONSTRUCTED on and creates every
child process there, whoever calls it (`src/worker/pool/spawn_runtime.rs`).
A worker's reactor is a property of the pool, not of whichever test first
needed a worker, so no caller can bind one to a shorter-lived runtime. Once a
worker exists, dispatching to it from another runtime is fine and stays direct;
that is why the fix works.

Production is unaffected and this is a no-op there: it builds one pool inside
one process-lifetime runtime (`prepare_workers`), which is the same runtime the
old ambient spawn would have found.

When you add a pool code path that creates an OS resource, route it through
`PoolSpawnRuntime` (`spawn_worker`, `adopt_shared_gpu_worker`,
`spawn_detached`) rather than calling `tokio::spawn` or `WorkerHandle::spawn`
directly. The type hands out no inner handle, so there is no way to borrow your
way back to the ambient runtime.

## Fast Contributor Loop

For command-workflow edits, the shortest useful loop is usually:

```bash
cargo xtask affected-rust packages
make batchalign-python-prepare
cargo build -p batchalign
cargo test -p batchalign --test contract_suite workflow_helpers::
cargo test -p batchalign --test cli_integration_suite cli::
uv run batchalign3 --help
```

Use the workflow-layer tests when you are changing:

- command semantics
- compare / benchmark behavior
- materializers and typed intermediate bundles
- workflow-family dispatch or composition

Keep the broader ML tests for runtime changes that actually touch workers,
models, or cache behavior.

If you only changed docs or workflow metadata, start with
`cargo xtask affected-rust packages` and the narrow CLI/help checks before
running anything expensive.

### Why this matters

Kernel OOM panics have been caused by ML test binaries spawning
concurrent Whisper workers during `cargo test`. Each golden test
binary was a separate process that started its own server with its own
worker pool. Running them in parallel exhausted machine memory.

A separate kernel OOM panic was caused by running Python
`@pytest.mark.golden` tests repeatedly with the default `-n 3` from
`pytest.ini`. Each xdist worker loaded its own Stanza model instance
(~500 MB). Over multiple invocations combined with cargo builds and a
local batchalign daemon, cumulative memory pressure exceeded the
machine's RAM. This led to the three-layer Python-side OOM guard in
`conftest.py`.

See `docs/postmortems/` for incident details.

### Implemented solution: single binary

All ML tests are consolidated into one binary (`ml_golden`). One binary =
one process = one `LazyLock` = one `PreparedWorkers` = one set of loaded
models. Peak memory is ~8-12 GB (one pool) instead of 7x that.

The `LiveServerSession` fixture within the binary is well-designed:
- **One `PreparedWorkers` backend** shared across all 70 tests
- **Fresh HTTP server per session** (new port, new jobs dir, new SQLite)
- **Semaphore-gated sessions** so tests don't collide on control-plane state
- **Warm model cache** across tests, only the first test pays cold-start

### Defense-in-depth layers

These remain as additional safety nets:

| Layer | What | Catches |
|-------|------|---------|
| **`ml-golden` cargo feature** | `ml_golden` carries `required-features`, so a plain `cargo test` cannot build it | Routine dev runs |
| **`make batchalign-test-ml-golden`** | ML tests serialized via `--test-threads=1` | Explicit opt-in |
| **Global worker cap** | `max_total_workers` (RAM / 6GB, clamped to `[2, 32]`) | Multi-key pool explosion |
| **`WorkerPool::Drop`** | Kills idle workers when pool is dropped | Test cleanup on panic/exit |
| **PID file reaper** | `~/.batchalign3/worker-pids/` scanned on startup | Orphans from crashed servers |
| **pytest OOM guard (configure)** | Forces `-n 0` when `-m golden` on < 128 GB machine | Standard golden invocation |
| **pytest OOM guard (collection)** | Aborts if golden tests collected with `-n > 0` on < 128 GB | Overridden addopts |
| **pytest OOM guard (fixture)** | Per-test `_guard_golden_oom` autouse fixture fails in xdist workers on < 128 GB | Belt-and-suspenders; cannot be bypassed |
| **Claude Code guard hooks** | Block workspace `cargo test` under memory pressure, and any cargo run concurrent with another in the same workspace | AI assistant sessions |

## Quick reference

```bash
# Fast tests only (default, safe, parallel, no models)
cargo test --workspace
make test

# ML tests only (serialized, one at a time)
make batchalign-test-ml-golden

# Specific ML test (filter by submodule name)
cargo test -p batchalign --features ml-golden --test ml_golden golden:: -- --test-threads=1

# Everything (fast + ML)
make batchalign-test-ml-golden

# Python (fast only by default)
uv run pytest

# Python golden (every failure reported; see below) and integration
make batchalign-test-python-golden
uv run pytest -m integration
```

`make batchalign-test-python-golden` runs `pytest batchalign/tests -m golden`
with `--maxfail` raised. The test conftest stops an interactive run at the
first failure unless `--maxfail` is given, which is right while fixing one
test and wrong for adjudicating a Stanza bump, where every failure has to be
seen and attributed (`batchalign/tests/_stanza_confirmation.py`,
`BUMP_PROCEDURE`). The same procedure runs the Rust ML golden morphotag suite,
whose insta snapshots (L2 included) change with the model:

```bash
cargo test -p batchalign --features ml-golden --test ml_golden -- --test-threads=1 ml_golden::morphotag::golden
```

## Qualifying dependency updates

Keep the exact lockfiles, interpreter identity and source revision with the
qualification receipts. A successful install establishes resolution. Run the
compiler and existing boundary suites against the installed graph, then build
the optimized CLI and the producer-admitted Python extension. Transformers
updates require actual generation, attention-timestamp and native Qwen
preparation contracts, followed by managed audio jobs. Rust timestamp-library
updates require timestamp wire, SQLite, local-zone and provenance contracts.

The three alignment goldens acquire `LiveServerSession` and borrow it through
`LiveServerJobClient::from_session`. This constructor accepts only a managed
session. Its factory configures the owned staging directory as the session's
allowed paths root before returning the live capability. Their
real audio, model results and serialized tier policies remain runtime contracts.
Select the qualification interpreter and an owned Stanza resource directory
explicitly, as described below. Release and platform evidence remain separate
from these local results.

## Stanza qualification through managed sessions

A Stanza update compares the same BA3 source and native extension in two
isolated Python environments. Keep each environment's resource catalog and
model files separate. Record their hashes and selected packages alongside the
package version, both before and after execution. Worker bootstrap refreshes a
present resource manifest, so an isolated copy alone does not freeze its catalog.
Stanza 1.15.1 still declares resource version 1.15.0. Normal `REUSE_RESOURCES`
pipeline construction checks the primary hash of each selected model and
downloads mismatches. Alternate hashes are accepted when validating downloaded
bytes. Record the resulting asset hashes explicitly. Primary and retained
populations can converge during loading, as the 1.15.1 qualification did.

Rust golden journeys acquire `ManagedGoldenSession`, whose private payload is a
`LiveServerSession`. Its submission methods use the ordinary managed HTTP job
route. The shared backend retains warmed workers across isolated sessions.
Pass-through controls admit a managed session without requesting model warmup.
English translation and Spanish coreference exercise their real HTTP/source-byte
contracts through that path.
`PythonWorker` admits the selected interpreter's worker import and current
native-extension build evidence once per test binary. `BATCHALIGN_PYTHON`
selects an explicit qualification interpreter. A missing explicit path fails
admission. With no selection, the fixture resolves the checkout's `.venv`.
Run the baseline and candidate as separate test processes so each owns its
selected interpreter and warmed model state.

Python CLI golden journeys use `ManagedMorphotag`. Set `BATCHALIGN_TEST_CLI`
to the built CLI and `BATCHALIGN_SERVER` to the local managed endpoint. The
caller starts and owns that service with the intended `--python` interpreter
and `STANZA_RESOURCES_DIR`. If using a private `BATCHALIGN_STATE_DIR`, give the
client the same value so the existing same-user admission can sign requests.
The fixture stages a private CHAT file and exposes preserve or retokenize
submission. It performs no Cargo build or server startup. The CLI checks live
build compatibility on each request and failures retain subprocess diagnostics.

```mermaid
flowchart TD
    selection["Explicit BATCHALIGN_PYTHON or checkout environment"] --> resolve{"Resolve selected interpreter"}
    resolve -->|"missing"| refused["Admission error"]
    resolve -->|"existing"| imported["Import worker"]
    imported --> evidence["Verify native extension build evidence"]
    evidence --> worker["PythonWorker proof retained once per binary"]
    worker --> backend["Prepare shared managed worker backend"]
    backend --> session["ManagedGoldenSession owns isolated HTTP session"]
    session --> submit["Submit CHAT through ordinary job admission"]
    submit --> result["Completed or diagnosed file results"]
    result --> compare["Compare output plus package, catalog and model identities"]
```

The repeated-analysis golden compares normalized output across two mixed-length
requests on one warmed worker, checks housewife/dive dictionary lemmas, then
compares the contextual target against a single-utterance job. The lemma LRU introduced by Stanza 1.15.1 must preserve
those results. Text NLP jobs have no BA3 result-cache speed guarantee, so the
former `golden_morphotag_cache_is_faster` timing assertion was removed. Its two
extra model submissions duplicated the repeated-analysis journey. The stronger
surviving journey adds one single-utterance submission, for one fewer job overall.

Probe admission separates observation-only measurements from real count checks.
The checked-probe types remove 337 assertion-free parameter instances from
pytest, together with 338 model calls and the free-pipeline fixture cache.
Explicit measurement functions preserve the diagnostic route and carry the
source and completed projection in `ProbeObservation`. Known defects execute
their count predicate under a strict, count-mismatch-only expected-failure policy.
Three obsolete Italian marks were retired after paired XPASS. See the
[probe admission flow](investigation-probe-harnesses.md#mwt-probe-harness).

The test rubric remains part of this change. Session types exclude direct
execution and explicit interpreter fallback. Submission helpers reuse the shared
HTTP client and the production command-language policy. The former copied
command list omitted compare, causing HTTP rejection that direct execution
had bypassed. Reusing the production predicate removes that second policy table
and preserves server rejection diagnostics. Real-model tests retain the
linguistic output and HTTP/file effects that those ownership proofs cannot
establish. Keep reduction counts separate from rubric annotations.

## Mapping identity harness

A change to the UD-to-`%mor` mapping should be proved output-identical, or its
differences listed, on real Stanza analyses, without a server or a deploy.
`crates/batchalign-transform/examples/mor_render_harness.rs` splits morphotag
at the worker boundary: `collect` writes the worker items BA3 would send for a
set of transcripts, `scripts/analyze_mor_harness_items.py` runs the real worker
over them once and saves its analyses, and `render` turns the saved analyses
into CHAT with BA3's own `parse_raw_stanza_output` and `inject_results`. Render
before and after a change and `diff -r` the two trees. The harness covers the
mapping, not
the job layer around it (incremental reuse, `@s` L2 dispatch, `$POS` hints, the
`@Options: CA` pass-through).

```bash
cargo run -p batchalign-transform --example mor_render_harness -- collect ROOT items.jsonl FILE...
uv run --no-sync python scripts/analyze_mor_harness_items.py items.jsonl analyses.jsonl
cargo run -p batchalign-transform --example mor_render_harness -- render ROOT analyses.jsonl OUT FILE...
```

## Nextest configuration

### The ML golden suite is substantially broken (2026-07-28)

First honest run of the whole suite after giving it an entry point:
**104 passed, 86 failed, 191 total, 625 s.**

None of the 86 is the skip panic described below; every test acquired a live
session and then failed on its own merits. Observed causes, from the run log
(archived at `ml-golden-baseline-2026-07-28.log`):

- Worker death mid-job: `worker process exited unexpectedly (exit code: None)`,
  `GPU worker reader loop exited, worker process is dead`.
- Runtime teardown racing the job: `A Tokio 1.x context was found, but it is
  being shutdown`. FIXED 2026-09-16: the pool now binds worker processes to the
  runtime it was constructed on, so a pooled worker no longer outlives the
  reactor of whichever test first spawned it. See "The shared worker pool is
  bound to its own runtime" above.
- Jobs returning `Failed` where `Completed` was asserted (~30).
- HTTP 400 on content-job submission (~10).
- Snapshot drift on the `compare` and `coref` goldens.
- A rejection-message assertion now stale: the test expects an
  unsupported-language message, but morphotag now rejects job-level `--lang`
  outright (the 2026-05-03 incident), so the message no longer matches.

**Do not read this as a regression introduced on 2026-07-28.** The suite had no
Makefile or CI entry point and was reachable only through nextest's
`--profile ml`, retired with nextest itself, so there is no recent green
baseline to regress from. The failures are accumulated rot that nothing was
positioned to notice.

Treat the numbers above as the BASELINE to drive down, not as a gate. Until it
is green, `make batchalign-test-ml-golden` is a diagnostic, and adding it to
`make verify` would only train people to ignore a red gate.

### ML golden tests fail rather than skip

`require_managed_session_warmed` in the ml_golden suite **panics** when a live
session cannot be acquired. It used to return `None`, and every call site did
`else { return; }`, so a test that never executed reported `ok`.

That is not hypothetical. On 2026-07-28 two newly written Italian golden tests
reported `ok` in 7.23 s having produced no output; only replacing an assertion
with a deliberate lie and watching it still pass would have told them apart.
The suite had also had NO entry point in the Makefile or CI, reachable only
through nextest's `--profile ml`, so its silence went unnoticed after nextest
was retired.

Building with `--features ml-golden` is an explicit request to run these tests.
If the environment cannot host them (no Python worker, no model weights, no
credentials), do not run the suite; the feature gate exists so a plain
`cargo test` never reaches it.

nextest was removed on 2026-07-27 (it wedged macOS `syspolicyd` by
exec'ing every test binary up front to enumerate tests). The ML exclusion
that used to live in `.config/nextest.toml` as a `default-filter` now lives
in the code as `required-features = ["ml-golden"]`, so correctness no longer
depends on which runner you use.

**Default profile:** applies a `default-filter` that excludes all ML test
binaries. `cargo test` runs only fast tests, because `ml_golden` requires the
`ml-golden` feature to build at all. This is the safe
default.

**ML profile (`--profile ml`):** the profile's `default-filter` selects
only `binary(ml_golden)`, and the profile sets `test-threads = 1` so the
suite runs serially, preventing concurrent model loading and the OOMs
that follow.

**Override the default filter for one run:**
```bash
cargo test -p batchalign --features ml-golden --test ml_golden -- --test-threads=1
```

All ML tests live in one binary (`ml_golden`) with submodules:

| Submodule | What | Models |
|-----------|------|--------|
| `golden` | Text NLP golden snapshots | Stanza |
| `golden_audio` | Audio transcription/alignment | Whisper, Wave2Vec, pyannote |
| `coref::parity`, `utseg::parity`, `translate::parity` | Batchalign2 output parity (exact) | Stanza |
| `live_server_fixture` | Full server with live workers | Mixed |
| `profile_verification` | Worker pool profile grouping | Wave2Vec, Stanza |
| `option_receipt` | Option propagation differential tests | Stanza, Wave2Vec |
| `error_paths` | Graceful failure under live server | Mixed |

## Test categories

| Category | Tool | Command | Models | Runtime | Default |
|----------|------|---------|--------|---------|---------|
| Rust unit tests | cargo | `cargo test --workspace` | None | ~5s | Yes |
| PyO3 unit tests | cargo | `cargo test --manifest-path crates/batchalign-pyo3/Cargo.toml` | None | ~3s | Yes |
| Python unit tests | pytest | `uv run pytest` | None | ~2s | Yes |
| Worker protocol | cargo | `cargo test -p batchalign --test worker_integration_suite worker_protocol_matrix::` | None (test-echo) | ~5s | Yes |
| Server integration | cargo | `cargo test -p batchalign --test cli_integration_suite integration::` | None (test-echo) | ~5s | Yes |
| Network fault (turmoil) | cargo | `cargo test --test turmoil_net` | None | <1s | Yes |
| Workflow helpers | cargo | `cargo test -p batchalign --test contract_suite workflow_helpers::` | None | ~2s | Yes |
| JSON compat | cargo | `cargo test -p batchalign --test contract_suite json_compat::` | None | ~1s | Yes |
| ML tests (all) | cargo | `make batchalign-test-ml-golden` | Mixed | ~5min | **No** |
| Python golden | pytest | `make batchalign-test-python-golden` | real Stanza | ~2min | **No** |
| Python integration | pytest | `uv run pytest -m integration` | Worker | ~5s | **No** |
| Cantonese ASR engines | pytest | `uv run pytest batchalign/tests/languages/cantonese/` | FunASR+ | ~2min | **No** |

## When to run ML tests

Run ML tests based on what changed, not as a habit:

| What you changed | Run |
|-----------------|-----|
| Rust unit logic (parser, DP, postprocess) | Fast tests only |
| Workflow-family modules or compare/benchmark materializers | `workflow_helpers` + focused CLI tests |
| Python inference module | `--profile ml` |
| Worker protocol or IPC types | `worker_protocol_matrix` (fast) + `--profile ml` |
| Worker pool, dispatch, or lifecycle | `--profile ml` |
| FA pipeline or UTR | `--profile ml` |
| Morphosyntax injection or retokenization | `--profile ml` |
| L2 (`@s`) extract, plan, merge or splice | `l2::` lib tests (fast), then `ml_golden::morphotag::golden_l2` |
| Pre-release or large refactor | Full `--profile ml` |
| Adding a new language | `--profile ml` |

## BA2 morphotag divergence report

Morphotag is compared with Batchalign 2 by a report, not a test. BA2's
January 2026 outputs (`batchalign/tests/golden/ba2_reference/morphotag/` and
`morphotag_retok/`, from BA2 commit `84ad500b`) are a point of comparison:
BA3 departs from them on purpose (UD root convention, no invented `%mor`
features, its own L2 merge), so exact equality is the wrong question, and a
difference is evidence for a reader to classify.

```bash
scripts/ba2-morphotag-divergence.sh OUTPUT_DIR
```

The script morphotags the parity fixtures (`batchalign/tests/support/parity/`)
that have a BA2 reference, once with the default tokenization and once with
`--retokenize`, through the `batchalign3` on `PATH` (or `$BATCHALIGN3`) and its
managed server. For each mode it writes the two run manifests, a comparison
plan, and the [`compare-runs morphotag`](../user-guide/commands/compare-runs.md)
report under `OUTPUT_DIR/MODE/report/runs/COMPARISON_ID/`: per token,
tokenization, lemma, POS, feature-set, clitic, head and relation differences.
The BA3 manifest names the binary's build identity, so a report says which
build it describes. Fixtures BA3 produced no output for (refused as invalid
CHAT, or failed; the morphotag log says which) are listed in
`OUTPUT_DIR/MODE/no-output.txt` and left out; a pair `compare-runs` cannot
parse is recorded in the report as unpairable.

The other commands' BA2 checks (`coref`, `utseg`, `translate`) are still exact
parity tests in the ML suite.

## Python tests

```bash
uv run pytest                                           # Fast only
make batchalign-test-python-golden                      # Golden (every failure)
uv run pytest -m integration -v                         # Integration
uv run pytest -m "golden or integration" -v             # Both
uv run pytest batchalign/tests/test_batch_infer_dispatch.py -v  # Specific file
```

If you changed `crates/batchalign-pyo3/` or shared Rust crates that feed `batchalign_core`,
prepare the intended install mode before running Python tests that import it.
Maturin is the build backend, but bare `uv run` does not reliably notice Rust
edits. Editable iteration explicitly invokes the backend through uv, preserving
Cargo's cache:

```bash
make batchalign-test-python-dev BATCHALIGN_PYTEST_ARGS="PATH -n 0"
# Further selections can reuse that preparation while inputs remain unchanged:
make _batchalign-test-python BATCHALIGN_PYTEST_ARGS="OTHER_PATH -n 0"
```

For wheel qualification:

```bash
make batchalign-python-prepare
make _batchalign-test-python BATCHALIGN_PYTEST_ARGS="PATH -n 0"
```

Both test entry points verify the actual imported extension against content-bound
evidence from a successful producer. The check is read-only: it neither builds
nor certifies arbitrary installed bytes. File timestamps do not establish
freshness. Source/build configuration changes require preparation again; the
local receipt is not runtime/deployment acceptance. See
[building](building.md#rebuilding-the-rust-extension).

Use the same build settings when preparing the extension and running Rust
worker or server tests. `PYO3_PYTHON` is part of the build fingerprint. An
override present only for `cargo test` makes a freshly built editable
extension appear stale to the fixture. Run
`uv run --no-sync python -m scripts.check_extension_freshness` in the test
environment to check the exact import before starting the suite.

`make batchalign-dev-workflow-test` exercises the editable/wheel recipe,
subprocess, producer-failure, input-race and cleanup boundaries without model
execution, then type-checks the workflow modules and their tests.

### Test doubles

Prefer explicit fake seams over `monkeypatch` when touching production code.
If a test needs to replace runtime behavior, the first question should be
whether the production boundary wants a typed injected dependency instead.

The cache-write failure policy cases use Mockall through a test-only
`MockCacheBackend` generated from the real `CacheBackend` trait. Their script
explicitly describes an empty store followed by a failed write. Request identity,
inference authorization, language classification, evidence admission and
storage serialization continue through their production owners. The synthetic
request fixture carries media observations in memory; native probing has its own
adapter contracts.

Prepare an owned failure once and transfer it with `return_once`. The captured
error can be non-Clone. An explicit one-call expectation observes whether the
write occurred. The owning production commit permit continues to restrict
which phase may request that write.

```mermaid
flowchart TD
    Error[Owned non-Clone error] -->|Move| Ready[Configured one-shot write]
    Permit[Consuming commit permit] --> Ready
    Ready -->|Transfer error| Failure[Typed persistence failure]
    Failure --> Resolver[Resolver propagates refusal]
```

Each case owns its mock instance. Use consuming production capabilities for
phase restrictions and configure mocks for the external outcomes that remain.
Add call counts only when the number of actual effects is the policy being
checked. Stateful cache and transport doubles retain their shared admission and
storage behavior. Actual SQLite persistence and transport contracts keep their
native adapters.

### Worker protocol V2 drift suite

```bash
uv run pytest batchalign/tests/test_worker_protocol_v2_types.py -q
uv run pytest batchalign/tests/test_worker_protocol_v2_artifacts.py -q
uv run pytest batchalign/tests/test_worker_fa_v2.py -q
cargo test -p batchalign --test contract_suite worker_protocol_v2_compat::
cargo test -p batchalign --lib worker::fa_result_v2:: --locked
cargo test -p batchalign --test worker_integration_suite worker_v2_fa_roundtrip::
```

These tests read fixture files under `tests/fixtures/worker_protocol_v2/`
so the Rust and Python schema models stay aligned.

### Cross-language contract tests

Several test pairs look redundant but exist **intentionally**: Rust and Python
must independently verify the shared wire format. If only one side is tested, a
serialization change in the other language could silently break IPC.

| Python test | Rust counterpart | What they verify |
|-------------|------------------|-----------------|
| `test_ipc_type_conformance.py` | `scripts/check_ipc_type_drift.sh` (CI gate) | Schema field parity between Rust and Python models |
| `test_worker_ipc.py` | `worker_protocol_v2_compat.rs` | JSON roundtrip through both language's serializers |
| `test_worker_protocol_v2_types.py` | `worker_protocol_matrix.rs` | V2 protocol envelope parsing on both sides |

**Do not consolidate these pairs.** A passing Rust test does not prove the Python
side deserializes correctly, and vice versa.

## Rust tests

```bash
# PyO3 extension
cargo test --manifest-path crates/batchalign-pyo3/Cargo.toml

# Root workspace (fast tests only)
cargo test --workspace

# Workflow layer
cargo test -p batchalign --test contract_suite workflow_helpers::

# Focused modules within the consolidated suites
cargo test -p batchalign --test cli_integration_suite cli::
cargo test -p batchalign --test cli_integration_suite e2e::
cargo test -p batchalign --test cli_integration_suite integration::
cargo test -p batchalign --test contract_suite json_compat::
```

### Profile verification tests

`ml_golden/profile_verification.rs` exercises the worker profile architecture
under real model inference. Unlike golden tests (which verify output
correctness), these tests verify resource usage:

- **GPU profile sharing**: multi-file align uses a single `SharedGpuWorker`
- **Stanza profile grouping**: morphotag and utseg share one Stanza worker
- **Label regression guard**: all worker keys use `profile:*` prefix

Run with `make batchalign-test-ml-golden`.

### Unmet prerequisites fail; private data is ignored, never skipped

A Rust test has no "skipped" outcome: one that returns early reports `ok`.
So no Rust integration test skips. Three rules cover everything a test can
need from its machine:

1. **The suite's own environment fails when missing.** Worker and server
   tests require the checkout's Python development environment with a
   current extension (`tests/prerequisite.rs`; run `make batchalign-develop`).
   Model-gated tests use `require_live_server(InferTask::Xxx, "requirement")`
   and friends, which return the session or fail with
   `PREREQUISITE MISSING: ...`; the ML golden suite is opt-in
   (`--features ml-golden`), so a missing model or credential there is a
   broken environment, not a pass. Committed fixtures that are missing fail
   too: that is a repository defect.
2. **Data outside the repository is `#[ignore]`d with its reason.** Tests
   that need the private regression fixtures
   (`BATCHALIGN3_PRIVATE_FIXTURES_DIR`) or the private drift corpus
   (`BATCHALIGN3_DRIFT_CORPUS_DIR`) carry `#[ignore = "..."]`, so a default
   run reports them as ignored, and an explicit `--ignored` run fails when
   the data is absent.
3. **A machine condition the test cannot control is `#[ignore]`d where it
   applies.** The remote-server contact test is ignored on macOS, where the
   application firewall holds inbound LAN connections to an unsigned test
   binary; two morphotag recovery tests that need a model absent from the
   local cache are ignored everywhere until the failure can be induced
   deterministically.

Python uses `pytest.mark.skipif`, which pytest reports as skipped, a
visible outcome distinct from a pass.

CI runs the worker suite in its own job (`batchalign-worker-integration` in
`.github/workflows/batchalign-rust.yml`), which builds the development
environment first; locally, `make batchalign-test-worker-integration`.

### A test's outcome must not depend on how busy the machine is

Most flaky tests here have had one cause: an outcome that changes with host
load. The rules that remove it:

- **Tests run on a declared host, never the live one.** Every decision
  that reads memory or load (the CPU and memory admission gates, the spawn
  guard, the host-memory ledger, pressure eviction, the job planner,
  `/health`) reads it through `HostReadings`, which the host snapshot
  owns. `HostSnapshot::read` gives `Live`; `HostSnapshot::for_tests`
  declares `laptop_16gb` (`host_facts/test_helpers.rs`): an idle,
  runner-shaped 16 GB machine with 14 GB available and 4 CPUs, the
  smallest BA3 supports, at its Small tier. Every test config
  (`PoolConfig::for_tests()`, `WorkerRuntimeConfig::for_tests()`,
  `WorkerConfig::for_tests()`, test servers) is built from that one
  snapshot, so the gates run in tests and decide the same way on every
  machine. A test worker launch also takes that host's resolution, as a
  server on it would: CPU only, a GPU pool of 1, and the Small tier's
  per-task bootstrap. A test whose subject is another machine (a CUDA
  host's shared GPU workers) declares that machine with
  `HostSnapshot::declared_in` and a `test_helpers` fact set, and builds
  its pool, workers and runner from that one snapshot
  (`gpu_concurrent_dispatch`'s `gpu_host`). A test whose subject is pool
  mechanics under one bootstrap mode states the mode
  (`with_bootstrap_mode`, the route a replay uses for a recorded launch).
  Neither inherits the laptop's resolution by accident, and a boundary can be tested exactly (see
  `a_lease_is_admitted_exactly_up_to_the_reserve_on_a_declared_host`). A
  worker launch carries a `RuntimeHost` (tier, readings, ledger) that only
  `HostSnapshot::runtime_host` makes, so the three always describe one
  machine; a test that needs its own ledger path or reserve swaps the
  ledger alone with `RuntimeHost::with_ledger`. The declared host's
  ledger is a file private to the test process
  (`private_test_ledger_path(PrivateLedger::DeclaredHost)`), so its leases
  never meet the machine's real servers or another test binary. A child
  `batchalign3` reads the live host, so the CLI harness (`cli_cmd`) hands
  it a second private ledger (`PrivateLedger::ChildProcesses`) on the
  child's own command; the two never mix live and declared leases.
  Nothing sets the ledger variable on the test process itself. Only `MachineMlTestLock`,
  `doctor`, memory-tier detection and the test prerequisites read the live
  host on purpose: ML tests load real models on the real machine.
- **Wait on progress, not a wall clock.** A wait that can be slow on a busy
  machine uses a `ServerTestDeadline` (`tests/live_deadline`): it fails
  only when nothing it watches changes for its idle window, or when it
  outlives its ceiling. Dispatch bursts watch dispatches returning and
  workers starting.
- **A harness kill outlasts the command's own wait.** A subprocess budget
  that the command itself bounds is derived from that bound
  (`CliRunBudget::DaemonStart`, `CliRunBudget::ServeStop`), never written as
  a second number.
- **Isolate batchalign3, not the machine.** The CLI harness sets
  `BATCHALIGN_HOME` to a temporary directory and leaves `HOME` alone, so
  model libraries keep their real caches and no test downloads a model.

To check a change against this, run the suites while every CPU is busy and
the 1-minute load average is above the CPU count (confirm it before
starting; a load generator that silently failed proves nothing). A test
that passes idle and fails loaded is flaky, and its cause is one of the
above.

## Why CI can go red after a green gate

`make gate` (`scripts/gate.sh`) answers one question: does every check CI
runs pass on this tree *on this machine*? `scripts/check_push_gate_sync.py`
keeps the first half honest: every make target a workflow runs must be
reached from the gate or listed in its `EXEMPT` table with a reason, so a
check CI runs and the gate forgot is itself a gate failure. Nothing keeps
the second half honest. The gate has **command parity** with CI, not
**environment parity**, and every way a green gate is followed by a red CI
falls into one of three classes:

```mermaid
flowchart TD
    red["CI red after a green gate"] --> cmd{"Did the gate run<br/>the failing command?"}
    cmd -- no --> gap["Command gap:<br/>reach it from scripts/gate.sh,<br/>or make the sync checker see it"]
    cmd -- yes --> env{"Does the outcome depend<br/>on the host?"}
    env -- yes --> host["Environment gap:<br/>make the test host-independent<br/>(rules below)"]
    env -- no --> exempt["Exempt area:<br/>listed in EXEMPT, so only CI checks it"]
```

The release gate and hosted wheel job both call `make batchalign-python-suite`.
Locally it runs after the editable extension is built and verified. Hosted CI
runs it against the packaged wheel. This exercises model-source admission
against the versions in the lockfile on both platforms.

### The runner is not the development machine

The Linux runners (`ubuntu-latest`) have about 16 GB of RAM, no model
caches, and only the toolchains the workflow itself installs. A development
machine typically has far more memory, warm caches and a system Python. A
test that silently uses any of that passes locally and fails in CI. The
rules:

- **A fixture never assumes more host than the smallest supported
  machine.** Test configs run on the declared runner-shaped host (above),
  so what the ledger grants a test is the same everywhere. Before it, a
  fixture that declared a 64 GB tier made each worker spawn reserve
  12 GB: granted on a 256 GB workstation, refused on the runner
  ("host-memory reserve would be exceeded"). A test that builds its own
  coordinator takes its readings from `HostSnapshot::for_tests`;
  reaching for `HostReadings::Live` in a test reintroduces the dependence
  on the machine.
- **Every toolchain a job links against is provisioned by the workflow.**
  The Rust jobs build the PyO3 library, so they install a supported Python
  and bind `PYO3_PYTHON` to the setup action's output. Never rely on what
  the runner image happens to contain; it changes without notice.
- **A worker roundtrip requires the worker environment.** Library controls
  whose names start with `worker_roundtrip_` run in the existing worker
  integration target after the environment/extension is qualified. The bare
  Rust target excludes that group; the mandatory worker target runs it.
  No test is ignored or removed. Use the resolved `PoolConfig::for_tests`
  interpreter instead of a checkout-local `.venv` path.
- **A loaded-host fixture includes the actual interface it claims.** Cache
  identity and resource controls share a complete, synthetic Qwen model and
  processor, with admitted stand-in snapshots instead of Hub downloads.
  Positive convolution controls scope execution and projection to the
  source-qualified slow CPU kernels. This does not disable memory admission
  or qualify automatically selected oneDNN/NNPACK routes; unsupported layouts
  keep their separate explicit-refusal control.
- **A failure-path test provokes its failure with input the program must
  reject, never with something missing from the environment.** "Declare a
  language no model supports" passes only while no installed model supports
  it, and a model or cache update turns the test red with no code change.
  The dashboard's real-server failure test submits CHAT the server must
  reject, which fails the same way everywhere.
- **A wait names its outcome.** Real-server waits use `JobWait`
  (`frontend/e2e/job-wait.ts`), whose closed targets (`running`,
  `completed`, `failed`, `terminal`) report a job that ended the wrong way
  at once, with its failure detail, instead of timing out.

The required split preserves the cross-language controls; it does not turn a
missing worker environment into a passing test:

```mermaid
flowchart TD
    tests["Existing Rust library controls"] --> ordinary["Other library controls"]
    tests --> roundtrip["worker_roundtrip_ controls"]
    ordinary --> rust_gate["Rust target with declared Rust prerequisites"]
    roundtrip --> worker_environment["Qualified Python worker and current extension"]
    worker_environment --> integration["Existing worker integration target"]
    integration --> worker_suite["Worker integration suite"]
    worker_suite --> library_roundtrips["Library worker roundtrips using that interpreter"]
    rust_gate --> required["Both stages required by local gate and hosted CI"]
    library_roundtrips --> required
```

### What a green gate does not cover

- The `EXEMPT` table in `scripts/check_push_gate_sync.py` lists targets
  only CI runs (the wheel-installed Python suite, stubtest against the CI
  wheel). The dashboard bundle is not among them: the gate builds it before
  its first compile, because the default `embed-dashboard` feature and the
  desktop app both compile `frontend/dist` in. It is the honest list of what a green
  gate does not prove; a change in one of those areas is checked only by
  CI.
- The sync checker treats a raw workflow command as a check when it runs a
  known verifier (`pytest`, `mypy`, `cargo test` and so on), any script
  under `scripts/`, or `batchalign3` itself (other than `serve`, which
  starts a fixture). Such a command must be a make target the gate reaches,
  or be declared in `RAW_VERIFIERS` with its reason. A check written inline
  in a workflow as shell (a `curl` loop, a `test` line) is still invisible
  to it: give it a script and a make target instead, as
  `scripts/server_startup_smoke.sh` is.
- The gate runs the server startup smoke and both dashboard suites, mock
  and real server (`make batchalign-dashboard-e2e-real`, about a minute
  with warm model caches). The runner downloads the real-server suite's
  models each time; the gate does not, which is the cache difference
  described above.

### When CI does go red

A red CI after a green gate is a defect in the gate, not bad luck. Classify
it with the chart above, fix the code, and then close the class: a command
gap goes into `scripts/gate.sh` or the sync checker, and an environment gap
becomes a rule in this section (and, where a type can hold it, a type, as
`HostReadings` and `RuntimeHost` do).

## Worker process safety

ML tests spawn Python worker subprocesses that load multi-GB models.
Several safeguards prevent runaway resource consumption:

**Global worker cap:** The `WorkerPool` enforces a hard ceiling on total
workers across all `(profile, lang, engine)` keys. The production
formula `ram_total_mb / 6GB`, clamped to `[2, 32]` (with a fallback
of 4 if `sysinfo` reports 0, e.g. macOS undercounts), lives in
`recommend_max_total_workers()` at
`crates/batchalign/src/host_facts/recommendations.rs:244`. The
runtime value is exposed via `EffectiveConfig::max_total_workers`
and consumed by `PoolConfig` (see comments at
`crates/batchalign/src/worker/pool/mod.rs:157`). Configurable via
`max_total_workers` in `server.yaml`.

**Pool Drop:** `WorkerPool` implements `Drop` to kill all idle workers
synchronously, even when tests exit without calling `pool.shutdown()`.

**PID file reaper:** Each spawned worker writes a PID file to
`~/.batchalign3/worker-pids/{pid}` recording its parent server PID. On
pool startup, stale files (dead workers) are cleaned up and orphans
(live workers whose parent server is dead) are killed via
SIGTERM → 2s wait → SIGKILL.

## Dashboard Playwright tests

```bash
make batchalign-dashboard-e2e        # mock-server suite
make batchalign-dashboard-e2e-real   # mock and real-server suites (the gate runs this)
```

Both install the frontend and e2e packages and Chromium themselves. The
real-server suite starts `target/debug/batchalign3` (or `BATCHALIGN_BIN`)
with the development environment's Python, under a temporary
`BATCHALIGN_HOME`; `HOME` stays real so its real-model job uses the cached
models. To iterate on the mock suite alone:

```bash
cd frontend
npm run e2e:install
npm run test:e2e
```

If Chromium has not been installed:

```bash
cd frontend
npm run test:e2e:setup
```

## Type checking

```bash
make batchalign-typecheck-python-source  # strict mypy, Linux and macOS: what the gate and CI run
make batchalign-stubtest          # the batchalign_core stub against the built extension
make lint-affected                # affected-Rust clippy + affected Python mypy
```

mypy types the PyO3 extension from the hand-written stub, so the stub is
checked against the built extension by `make batchalign-stubtest`, which runs
in `make batchalign-test-python` and in CI; see
[Building](building.md#type-checking).

The gate is inverted, and that is the property to preserve: `mypy.ini` checks
every module under `batchalign` and exempts NAMED modules one at a time, each
carrying the error count that justifies it. A new module is checked because
nobody listed it, rather than exempt because it fell under a wildcard. Removing
an entry is the unit of work: fix the module, confirm it reports zero, delete
its section. Do not silence a module with an inline `type: ignore` instead.

## CI hygiene

Release-facing CI checks cover:

- CLI/package version sync (`make ci-local` + xtask `lint-ci-hygiene`)
- Stale legacy-term detection (xtask `lint-ci-hygiene`)
- Retired package/path checks (xtask `lint-ci-hygiene`)
- Command execution path integration coverage (focused tests under
  `crates/batchalign/tests/`)

```bash
cargo xtask lint-ci-hygiene
make ci-local
```

What the local gate can and cannot predict about CI is in
[Why CI can go red after a green gate](#why-ci-can-go-red-after-a-green-gate).

## Coverage

There is a coverage workflow in `.github/workflows/batchalign-python.yml` (manual
`workflow_dispatch`, not a release gate).

- Python: full inference adapter surface covered
- Remaining low-coverage areas: training, worker bootstrap, test helpers

```bash
# Python coverage (non-integration)
uv run --no-sync pytest -n0 --cov=batchalign --cov-report=term \
  --disable-pytest-warnings -m 'not integration' -q batchalign/tests

# Rust coverage
cargo llvm-cov --manifest-path crates/batchalign-pyo3/Cargo.toml \
  --lcov --output-path lcov-rust.info
cargo llvm-cov --no-fail-fast --workspace \
  --lcov --output-path lcov-rust-workspace.info
```

## Structural lints (xtask)

Two lints run as xtask subcommands rather than test binaries to avoid
unnecessary integration test binary compilation:

```bash
cargo xtask lint-wide-structs     # Enforces reviewed field caps on wide structs
cargo xtask lint-ci-hygiene       # Version sync, legacy terms, retired packages
```

`lint-wide-structs` is also reached by CI through
`make batchalign-ci-rust` → `make lint`. It reviews named field count (at least
10 fields), boolean-field growth and stale allowance entries under `crates/`.
It is not a byte-size measurement, heap-allocation bound or enum-layout census.
`lint-ci-hygiene` has its own named CI target; consult the Makefile/workflows
rather than relying on removed test proxies.

The same Rust lint target runs Clippy with warnings denied, including its
default `large_enum_variant` warning. That catches lopsided variants, not every
large enum or struct. The same invocation explicitly enables `large_futures`,
`large_stack_frames`, `large_stack_arrays` and `large_types_passed_by_value`
for all targets of its six CI-gated Rust crates, with warnings denied. These
checks run through the existing lint target, not a second Cargo pass.
Compact producer-owned execution handles constrain parent future layout;
redundant tests of the standard boxed pointer's size are unnecessary.
These lints still do not establish a workspace-wide byte-size or heap budget. A `Vec`/`Box` handle's inline size also says nothing about the
heap population it owns.

When reviewing size or copy costs, measure the hot boundary and preserve
consuming typestate transitions. Box a large owned payload or future where its
producer issues it when justified; changing ownership to borrowing merely to
silence a lint can reopen repeat-execution or mismatched-input states. Verify
pipeline/future changes in an optimized binary build as well as focused tests:
layout-depth failures can escape ordinary checks. Runtime memory qualification
must additionally cover native model scratch and retained allocations.

## Deterministic simulation testing (turmoil)

Network fault testing uses [turmoil](https://github.com/tokio-rs/turmoil) to
simulate partitions, message delays, server crashes, and concurrent clients
under virtual time. Tests run in <1s with no Python or ML dependencies.

See [Deterministic Simulation (turmoil)](testing-turmoil.md) for architecture,
adapter details, and the full test catalog.

```bash
cargo test -p batchalign --test turmoil_net
```

## Known gaps

1. **No concurrent dispatch stress tests.** The worker pool, job registry, and
   media walker have complex concurrency paths exercised only by `test-echo`
   integration tests. A dedicated stress harness (multiple concurrent jobs with
   real server lifecycle) would catch race conditions earlier.
   Shuttle was evaluated but can't test our Semaphore/broadcast
   primitives (broadcast is a stub that panics, Semaphore forwards
   to real tokio with no schedule exploration); the full
   tool-evaluation note lives outside this public repo.

2. **No negative-path ML tests.** Golden tests verify happy paths. There are no
   tests for graceful degradation when models are unavailable, corrupt, or
   return malformed output under real inference.

3. **No cross-platform CI.** Tests run only on macOS (local) and Linux (CI).
   Windows is a supported platform but has no automated test coverage.

4. **Dashboard Playwright tests are opt-in.** The React frontend E2E suite
   requires manual Chromium setup and is not part of the default CI gate.

## Background test runner (`make test-bg`)

The cost function for test runs is wall-clock time spent *waiting*,
not just time spent running. `scripts/test-bg.sh` wraps any command,
runs it detached, writes structured logs, and posts a macOS desktop
notification on completion. The developer keeps working; failures
ping loudly, successes ping quietly (or silently with `--quiet`).

```bash
scripts/test-bg.sh -- cargo test --workspace
scripts/test-bg.sh -- uv run pytest -m 'golden and mwt_probe' -k fra
```

Log layout per run (under `~/.batchalign3/bg-test/<slug>/`):

| File | Meaning |
|------|---------|
| `<ts>.log` | Full stdout+stderr. Ends with `=== TEST-BG COMPLETED: exit=N duration=Ns ===`. |
| `<ts>.status` | Exit code. File's presence is the unambiguous "done" signal. |
| `<ts>.meta` | cmd, pid, ts_start, ts_end, duration_s, exit. |

The COMPLETED sentinel line lets a watcher (tail, `Monitor` tool,
etc.) detect completion without polling the filesystem. The
`.status` file is the authoritative done signal.

A Makefile glue layer (`make test-bg` / `test-bg-status` /
`test-bg-smoke`) was discussed but is not landed; `scripts/test-bg.sh`
is the current entry point.

## Lexical alignment test-debt review

The numerical core retains five tests for external shape/f32 admission,
independently enumerated optimal cost, open-begin endpoint selection and the
explicit tie policy. Their rubric explains each residual claim. The private
`WarpedPath` retains its producing matrix and is consumed into frame entries.
The oracle reuses that path for its projection instead of running DTW again.
PyO3 transfers the completed vector through `into_row_entries`.

Six tests and their unreachable filter, standardization, closed-begin and
fixed-rate conversion entry points were removed after caller review. This
review covers the leaf core and its PyO3 consumer. Model/acoustic qualification
continues through the managed-server journeys above. See the
[source-bound alignment flow](../architecture/asr-token-pipeline.md#segmentation-admission-travels-with-the-asr-plan).


### Frontend preparation contracts

Strict mypy in the development workflow constrains frontend generation to
installed dependencies and smoke execution to completed bundles. Canonical
commands perform locked installation through that owner, including on populated
developer checkouts. Cold qualification exercises the shell entry point and
external npm, generator and browser behavior. Retain those observations
separately from compiler rejection of illegal phase operations.


### Runner ownership and preparation contracts

The [runner transition graph](../architecture/server-architecture.md#runner-boundary)
connects the registry claim, input snapshot, host, resource leases, supervised
execution outcome and finalization. `PreparedExecution` has a private
constructor and a consuming dispatch method. Reusing preparation, dispatching
before resource admission giving inline execution a queued retry payload and fabricating a store retry
are compiler errors.

The retained missing-job case checks the actor's current registry observation.
The refusal case checks the routing reason written to the job and unfinished
file and the released claim. Both use an in-memory store, a dormant worker pool
and a no-op cache. Their assertions require neither SQLite nor worker processes.
The preflight-attempt contract retains one isolated SQLite database to check
the persisted attempt fields and file status for an injected rejection.

### Typed dispatch-policy fixtures

Option-policy controls construct a dispatch configuration from typed
`CommandOptions`. Command identity derives from those options. A fixture carries
language, speaker and runtime inputs and a representative file count. It creates
no fabricated identity, empty input population, staging filesystem, cancellation
token or pending-file list. The same request admission used by routing selects
its concrete option family.

`from_request` consumes family evidence into the executable plan. A
transcription request cannot enter alignment planning. A consumed request cannot
be planned again. Rust also prevents mutation of the borrowed configuration
while a request still depends on it. Root, engine, speaker, segmentation and cache
policy admission remain real fallible boundaries. One shared raw-JSON contract
keeps rejection of inconsistent command/options tags at the actual request
admission edge, before family evidence exists. Retained controls name their
exact raw values and policy choices after the family proof has been established.

The real CLI/JSON-to-worker-to-CHAT policy cohort owns measured-end defaults,
Whisper text shaping and historical cache bytes. Redundant low-level pause
checks are retired. End-overlap wiring shares the existing word-boundary
contract and its single prepared bundle. Transcribe and transcribe_s share the same
concrete transcription options. Their command-level policy contracts remain
separate while the duplicate extractor-only declaration is removed. Compiler
probes qualify wrong-family calls, repeated consumption, borrowed mutation and
private construction. Keep raw input and native-effect observations separate
from those static guarantees.

### Consuming model-fixture preparation

Fresh lifecycle fixtures begin queued and unclaimed. `ChatFileFixture` consumes
one input declaration into a pending file or a processing declaration. Only a
processing declaration can become written, diagnosed or failed. The same input
owns the resulting output identity. `JobFixture::content` requires a first file,
checks name uniqueness once and derives the queued lifecycle and file map from
that input set.

`start` consumes the queued fixture through the local model lease helper and
actual dispatch/file operations. It consumes each file declaration once. `defer`
and `fail` exercise the current job operations. Restart produces an
`AwaitingRelease` fixture, which exposes no start operation. Releasing the old
claim produces a queued fixture with completed outcomes retained and no file
preparation to replay. Read-only inspection preserves the phase proof.
`into_subject` consumes that proof to expose the raw job for the operation under
test. The raw subject has no conversion back into a claimed fixture.

```mermaid
flowchart TD
    declared["Nonempty unique file declarations"] -->|"consume content"| queued["JobFixture Queued owns work"]
    queued -->|"consume start and work"| running["Running owns claim and file outcomes"]
    running -->|"consume defer"| deferred["Deferred retains claim"]
    running -->|"consume fail"| failed["Failed"]
    deferred -->|"consume fail"| failed
    failed -->|"consume restart"| awaiting["AwaitingRelease retains old claim"]
    awaiting -->|"consume release"| ready["Queued retains results and no preparation"]
    ready -->|"consume start"| running
    running -->|"consume into_subject"| raw["Raw operation subject without phase proof"]
```

The fixture graph replaces arbitrary status setters and post-construction input
replacement. Partial-failure and restart selection share one clean/diagnosed
cohort. Startup decoding and durable rewrites remain in the focused SQLite
contracts. A fixture called legacy provides no compatibility requirement by
itself. Stored-data accommodations need an actual producer or a stated
malformed-input admission contract. Current command completion and output are
the primary acceptance targets.

The memory-requeue contracts obtain real claims through the shared
`store::test_support::claim_registry_runner` admission helper inside the store layer. They observe accepted,
cancelled and superseded runs through the actor. Accepted and cancelled requeue contracts check that only accepted work changes
the deferred-work counter. The store owns the counter effect and retry admission
together, and the runner sink has no separate counter operation. The private
`DeferredRun` constructor prevents the host from fabricating a retry after a
refusal.


### Store-bound run and text adapter contracts

`AdmittedRun` binds the actual store to its registry claim. Completion, failure
and release consume that capability. Context, sink and concurrency admission
derive their owner from it. `StoppedAdmission` exposes only completion.
Compiler qualification checks cross-store arguments, repeated consumption,
completion-only dispatch, private fields and the removed claimless sink API.
Checks of field privacy run separately so earlier type errors cannot hide them.

`store::test_support::claim_runner` returns the same admitted capability used
by production. Real sink contracts submit a queued job, obtain its claim,
perform the observed effect and consume completion. They use SQLite only for
attempt persistence and restart claims. The panic-supervision contract uses
only the registry actor and a real Tokio child. Text-report writeback retains
its actual CHAT output and registry projection.

Coreference, translation, segmentation and compare policy fixtures use
`DispatchHostContext::for_test_effects`, a declared host snapshot and the shared
recording sink. They create no empty registry or fake job to receive ignored
writes. The context retains the trace handle directly. Concrete translation
options and closed segmentation/report cases replace variant extraction and
interchangeable fixture flags.

Coreference batching and xcoref bytes share one completed dispatch. Translation
per-file dispatch and xtra bytes likewise share one execution. These combined
contracts retire three repeated test functions. The retained filesystem and
gateway observations establish payload shape, actual source-language bytes,
reference selection and required artifact persistence after type admission.


### Complete per-file input fixtures

Input fixtures use `JobInputs::Content` with explicit `ContentInput` records or
`paths_inputs` with complete `PathsInput` records. Each paths record carries its
own display name, kind, admitted source, destination and optional prior. The
factory consumes those records through production `PathsFiles::admit`. It
retains the collision checks over actual path identities. The parallel-vector
`inputs_from_parts` API is removed. Shorter output lists cannot silently discard
sources, and missing names or kinds cannot be supplied by fixture fallbacks.

Audio-shell fixtures select transcription or alignment before preparation.
`prepare` consumes that choice into `PreparedFileTaskFixture`, retaining the
selected options, admitted file set and staging owner. `into_snapshot` consumes
that preparation and projects pending files once. UTR controls no longer build
and discard a complete transcription fixture before replacing its inputs.

```mermaid
flowchart LR
    selected["FileTaskFixture selects family"] -->|"consume prepare"| prepared["PreparedFileTaskFixture owns options, inputs and staging"]
    prepared -->|"consume into_snapshot"| snapshot["Derive command and pending files once"]
```

Lifecycle fixtures derive the file-status map from the same retained input set.
Their closed `FixtureCommand` produces the actual typed options, and command
identity is derived from those options. Recipe snapshots likewise take typed
options and complete input records. Fixtures for malformed persisted requests
continue to enter their actual refusal boundary explicitly.

```mermaid
flowchart TD
    content["Complete ContentInput records"] --> inputs["JobInputs"]
    paths["PathsInput owns display, kind, source, output and prior"] --> admit["Consume through PathsFiles::admit"]
    admit --> inputs
    inputs --> construct["Derive command from options and retain the same inputs"]
    options["Typed CommandOptions or closed FixtureCommand"] --> construct
    construct --> status["Derive file-status map and queued lifecycle"]
    status --> run["Actual store mints AdmittedRun"]
    run --> effects["Focused reader and writer contracts"]
    construct --> pending["with_pending projects the same inputs"]
    pending --> snapshot["Consistent runner snapshot"]
    snapshot --> plan["Build work units and output artifacts once"]
    plan --> effects
```

`JobPlan` retains its computed work and artifacts. Its unused copied `IoMode`
field is removed. The actual `JobInputs` variant and per-file locations continue
to carry I/O behavior. Compare pairing and sidecar naming share the planning
contract. Nested staged paths are covered by actual dual-publication contracts.
Submission, cancellation and deletion projections share their corresponding
SQLite contracts. Listing order shares the actual queue-order fixture while
asserting each adapter's promised ordering.

The fixture owners live in `store/job/test_support/`. `mod.rs` owns lifecycle
construction, `inputs.rs` owns per-file admission and projection, and `clock.rs`
owns `ManualClockStore`. Its private fields retain the actual store and the
manual clock installed in that store. Deadline and lease cases advance this
owner explicitly. Renewal checks the exact advanced heartbeat, then releases
the queue claim before checking that renewal stops. No wall-clock sleep
is needed for that observation.

```mermaid
flowchart TD
    owner["ManualClockStore::at"] --> clock["Private manual clock"]
    owner --> store["Actual store configured with that clock"]
    advance["Explicit advance"] --> clock
    clock --> observation["Store time observation"]
    store --> observation
    observation --> claim["Queue claim and lease"]
    claim --> renew["Renew at exact advanced instant"]
    renew --> release["Release claim"]
    release --> stop["Renewal returns Stop"]
```

Writer morphology fixtures admit complete authored CHAT once, consume that
source's valid model into real output gating, and retain the resulting
`PostValidated` and its cached serialization. Their expected written bytes come
from that same output owner. The provenance-only contract also compares the
original on-disk bytes and modification time. These contracts no longer use
fake gateway output proofs or incomplete CHAT fragments.

The backend submission journey stages an actual source under its owned job
root, waits for terminal echo completion, checks exact output bytes and shuts
down its owned runtime. The model-free echo adapter exercises scheduling and
publication. Real-model qualification remains a separate operation.


### Preflight contracts and producer ownership

The [preflight transition graph](../architecture/path-provenance.md#preflight-observations-travel-with-the-job)
starts with source-bound pending inputs and completes with the snapshot and
accepted files and run-bound host held together in `PreflightedJob`. The metadata observer accepts
only `InPlaceMedia`. `NonemptyMedia` alone reaches suffix admission, and
rejection recording consumes the observed partition before dispatch becomes
available. Compiler probes qualify single-use recording, metadata-input
capability, private dispatch admission and the typed dispatch request. Separate
privacy probes reject forged pending ordinals and an independently assembled
snapshot/sink pair. Field privacy is checked in its own compiler run, after
other type mismatches have been excluded.

The filesystem contracts cover missing and empty inputs, unknown and absent
suffixes, and every advertised suffix in source order. Each uses the real
metadata adapter under its own temporary root. The single-format success
case is covered by the advertised-format contract. The staged-input and CHAT
skip cases are excluded from the media observer by its input capability.

The persistence contract supplies a typed PermissionDenied observation through
`MediaObserver` and runs real SQLite recording effects. It admits source and
output paths against the existing temporary root and obtains the real run
claim. The source file and a decoder contribute no effect to that assertion.
Its retained claims are exact attempt fields, file status and the underlying
filesystem diagnostic. The shared paths fixture uses the production
`AllowedRoots` and `PathsFiles` admission boundaries. `PathsFixture` owns its
temporary directory and the authority admitted for that root. The advertised-
format batch reuses this completed root observation for every input.

Rubric discovery uses the canonical position-preserving scanner for raw and
code views. Literal fixture functions contribute no test declarations. Report
scanner corrections, rubric migrations, duplicate-case retirement and type-
excluded cases separately when measuring an audit batch.

### Output-layout admission and publication

Output fixtures consume the same catalog producer as production. The sealed
layout excludes an absent primary, arbitrary artifact counts and swapped
primary/metrics roles. The compare plan contract retains source pairing,
reference-projection selection, exact nested filenames, content types and
primary-first transport projection. It absorbs the former duplicate comparison
catalog and filename cases. The actual analysis catalog contract covers the
stem-rewrite examples previously repeated in a lower-level test.

Compiler qualification checks a generic layout passed to the pair writer,
cross-role arguments, repeated consumption, mutation through read-only
projections and private reconstruction from the actual consumer module.
Source-rebinding qualification first demonstrates acceptance with a relaxed
field, then rejection with the producer's private field restored. Privacy
checks run separately from type mismatches so earlier errors cannot hide them.
Disposable probes remain outside the permanent test population.

Retained filesystem contracts cover exact primary and CSV bytes, both staged
and requested destinations, obstructed required writes and successful metric
consolidation. Their shared recording gateway and event sink isolate inference
and registry effects. Text writeback retains its genuine registry projection.
CSV contracts cover escaping external filenames and sparse metric-cell bytes.
Native export retains encoding, collision and current-destination admission.
These observations qualify the effects and semantics left after the
[output-layout graph](../architecture/server-architecture.md#source-bound-output-layouts)
has established source and role ownership.

Target fixtures retain complete pending-file proofs through `only_file` and
production `SourceOutputs` admission. A fixture supplies its declared nested
source name once. The detached location helper and independently selected
target display strings are removed. The naming wrapper's four assertions are
covered by the catalog, actual compare plan and native audio writer contracts.

One admission contract compares independently supplied declaration facts for
name, kind, source, destination, prior, ordinal and input mode. It also refuses
a differently sourced layout and a primary-only plan selected as a pair. A
disposable control relaxes input membership and demonstrates that the contract
fails, then restores the admission check for the passing population.

Compiler controls reject unchecked target construction, private reconstruction,
repeated write/completion consumption, swapped artifact roles, mutation through
read-only metadata and changes to borrowed input configuration. Writer receipts
also reject consumer reconstruction and a caller-selected completion tracker.
The clean transcript contract retains its distinct exclusion behavior and now
checks source-name completion through the shared recording sink.


### Text preparation ownership and scheduler qualification

Text fixtures consume the same preparation edge as production. Accepted files
come from their own snapshot. The source owner retains the output layout and
run sink through reads and publication. Batch reading belongs to coreference,
and concurrent dispatch belongs to morphology and segmentation. Compiler probes cover duplicate queue consumption, duplicate
completion, mutation of loaded bytes, private reconstruction, sink replacement
and attempts to substitute command states or batch an incremental queue. These probes remain disposable.

One event-controlled segmentation contract retains exact source/route capture
and observes grants of one and six files with persisted outputs. The gateway
holds its initial wave until the controller releases it. Its timeout detects a
deadlock without using sleeps to coordinate tasks. Host allocation policies use
one declared `HostSnapshot` and exact file, CPU, operator, GPU and tier cases.
Overlapping worker-planning functions consolidate into that policy matrix.
Morphology policy contracts move beside the actual prepared-options producer.
They absorb the authored expansion case from the retired generic text plan.

External-byte contracts retain real reads for absent, readable, missing and
invalid-UTF-8 prior inputs. Result-correspondence cases retain reordered
coreference batches and refuse missing, repeated or foreign responses in
singular and batch paths. Private publication ownership prevents repeated
completion, while the actual gateway responses require admission. Whole-batch
admission precedes all filesystem publication effects.
