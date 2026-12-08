# Host Facts Pipeline

**Status:** Current
**Last updated:** 2026-12-08 16:45 EST

The host-facts pipeline is the four-layer architecture that resolves
operator overrides against detected host capabilities and warns when
they contradict each other. It exists so a single `server.yaml` can
deploy across heterogeneous fleet hosts (Apple Silicon dev machines,
Linux + CUDA GPU servers, no-GPU laptops) without per-host tuning;
each host's resolved values come from the recommendation function
when the operator hasn't overridden them.

For the operator surface, see [`doctor`](../user-guide/doctor.md).
This architecture was motivated by a queue-wait incident on a
production-grade host.

## The four layers

```mermaid
graph TD
    A["Layer 1: HostFacts (snapshot)"] --> B
    A --> D
    C["Layer 1.5: ServerConfig (operator overrides, Option-typed)"] --> B
    C --> T["TieredFacts::resolve(cfg, facts): facts plus the resolved memory tier"]
    A --> T
    T --> B["Layer 2: recommend_*(tiered facts or facts) -> RecommendedKnobs (pure)"]
    B --> D
    C --> D["Layer 3: EffectiveConfig::for_config(cfg, facts) -> resolved values"]
    T --> D
    D --> E
    C --> E["Layer 4: validate(cfg, the snapshot's tiered facts) -> ConfigValidation"]
```

### Layer 1: `HostFacts`

A snapshot of "what is this host?". Populated once at server startup
by a `HostFactsSource` and held in `AppState` for the process
lifetime. Downstream layers consume this struct; nothing else in the
runtime polls the OS for facts that live here.

Production source: `RealHostFactsSource` (in `host_facts/mod.rs`)
performs sysinfo polls (RAM, CPU count), platform detection (OS,
arch via `std::env::consts`), and GPU detection (Apple Silicon
short-circuit on macOS+arm64, `nvidia-smi` subprocess on Linux).
Detection is millisecond-scale. The snapshot lives for the process
lifetime; runtime memory pressure is handled by
`worker::memory_guard`'s live polls, not by re-detecting facts.

Test source: `MockHostFactsSource::new(facts)` returns a
pre-constructed `HostFacts` for table-driven testing. Together with
the `host_facts::test_helpers` fixtures
(`apple_silicon_64gb()` and `linux_cuda_24gb()`), every layer can
be tested against synthetic host shapes without touching real
hardware.

### Layer 2: `recommend_*` functions

Pure per-knob functions that derive a recommendation from the host.
Each lives in `host_facts/recommendations.rs` with table-driven unit
tests that pin the formula. A recommender that depends on the memory
tier (job slots, workers per job) takes a `TieredFacts`
(`host_facts/tiered.rs`): the facts together with the tier
`ServerConfig::memory_tier_for_total` resolves, the operator's declared
`memory_tier` or the one the RAM sizes to. `TieredFacts::resolve` is its
only constructor, so no recommender can size a tier from RAM itself and
disagree with the server about a declared one. The others take
`&HostFacts`. The current per-knob recommenders:

| Function | Formula |
|---|---|
| `recommend_gpu_thread_pool_size` | 4 on functional GPU, 1 otherwise |
| `recommend_force_cpu` | `!gpu.is_functional_for_batchalign()` |
| `recommend_max_total_workers` | `clamp(ram_total_mb / 6 GB, 2, 32)`; fallback 4 when ram = 0 |
| `recommend_max_concurrent_jobs` | tier-and-CPU bounded (the facts' CPU count clamped to `[1, 8]` against the resolved tier's `max_suggested_workers`) |
| `recommend_max_workers_per_job` | per-command formula honoring `gpu_thread_pool_size` cap and the resolved tier |
| `recommend_max_workers_per_key` | per-profile RAM-derived (gpu = ram/16GB clamped to `[1,8]`, stanza = ram/12GB clamped to `[1,8]`, io = 1) |

`recommend_memory_gate_mb` was retired on 2026-05-08 alongside the
`EMPIRICAL_MAX_CONCURRENT_JOBS_CAP = 4` clamp on
`recommend_max_concurrent_jobs`. Live admission/eviction primitives
in `worker/pool/{cpu_gate,memory_gate,rss_observer,idle_eviction}.rs`
replaced their roles, see [Memory Safety](memory-safety.md) for the
admission/eviction gate chain.

The `RecommendedKnobs` struct bundles the host-level scalar values;
`max_workers_per_job` and `max_workers_per_key` use richer per-key
shapes that don't fit the bundle.

### Layer 1.5: `ServerConfig` (operator overrides)

Each migrated knob is `Option<T>` in `ServerConfig`:

| Knob | Type | Sentinel migration |
|---|---|---|
| `gpu_thread_pool_size` | `Option<u32>` | `0 -> None` via `zero_as_none` |
| `force_cpu` | `Option<bool>` | no shim, `false` is meaningful |
| `max_total_workers` | `Option<u32>` | `0 -> None` |
| `max_concurrent_jobs` | `Option<u32>` | `0 -> None` |
| `max_workers_per_job` | `Option<u32>` | `0 -> None` |
| `max_workers_per_key` | `Option<u32>` | `0 -> None` (uniform fan-out across profiles) |
| `memory_gate_mb` | `Option<MemoryMb>` | `0 -> None` (`IsZero` impl on the newtype) |

`Some(v)` is an explicit operator override; `None` falls through to
the recommendation. The `zero_as_none` serde shim
(in `host_facts/serde_helpers.rs`) collapses pre-migration
`field: 0` from deployed `server.yaml` files to `None` so the
existing fleet keeps working without a coordinated re-render.
Phase G2 of the migration removes the shim once every host has been
re-rendered.

### Layer 3: `EffectiveConfig`

The resolved per-host runtime view, built by the pure
`EffectiveConfig::for_config(cfg, facts)`, which takes both the operator
overrides and the memory tier from the one configuration (the two-input
merge behind it is private, so overrides from one config cannot be paired
with a tier from another). It keeps the `TieredFacts` it was resolved
against, readable through `host()`. In the server it is one field of the
host snapshot below; `doctor` builds one the same way.

### The host snapshot: one reading per process

`HostSnapshot` (`host_facts/snapshot.rs`) holds everything derived from
the facts for one `ServerConfig`: the `EffectiveConfig`, which carries the
facts as read and the memory tier (`ServerConfig::memory_tier_for_total`,
the operator's declared tier or the one the RAM sizes to), and the
`HostExecutionPolicy` the tier implies. The server's job-slot count is
`EffectiveConfig::max_concurrent_jobs`, the very value `doctor` reports;
the snapshot keeps no copy of the facts, the tier or the slot count of its
own. Total RAM, CPU count and the GPU
are fixed for a process's lifetime, so each composition root reads the
host exactly once:

| Composition root | Reads the host with |
|---|---|
| `serve start --foreground` | `HostSnapshot::read`, then hands it to `serve_with_runtime` |
| direct CLI dispatch | `HostSnapshot::read`, then hands it to `prepare_workers`; `DirectHost::new` takes it from the prepared workers |
| `worker`, `replay`, daemon device flags, transcribe replay | `HostSnapshot::read` |
| tests | `HostSnapshot::for_tests` or `for_tests_in` (the same declared 16 GB host) |

`HostSnapshot::read` is the only place host reading can fail: a host
whose operating system will not report its memory is an error
(`HostUnreadable`) there, and the process does not start. Everything
downstream (`JobStore`, `DispatchHostContext`, per-job worker sizing)
takes the snapshot and cannot fail on the host. CLI device switches
(`--force-cpu`, `--allow-mps`) are applied first, by
`ServerConfig::with_device_flags`, so the snapshot resolves the config
the process will actually run with.

Live readings are deliberately not in the snapshot: available memory
for admission (`host_memory::read_system_memory`, cached for one
second), the process table for lease pruning, and the load average.
Each consumer has its own policy when one is unreadable: admission and
spawn refuse, pressure eviction and the RSS observer skip that pass
with a warning, and the CPU gate admits with a warning.

What the snapshot does fix is where those live figures come from:
`HostSnapshot::readings()` is `HostReadings::Live` for a snapshot
`HostSnapshot::read` took, and `HostReadings::Declared` (the declared
facts' memory and CPU count, idle) for one `HostSnapshot::for_tests`
made. The admission gates, spawn guard, ledger, pressure eviction, job
planner and `/health` take memory and load through those readings rather
than calling `read_system_memory` themselves.

`HostSnapshot::for_tests` shares the test process's declared-host ledger.
A fixture that must reach a particular concurrency boundary instead owns a
temporary ledger through `HostSnapshot::for_tests_in`. Its app and worker pool
consume views from that one snapshot. Other tests cannot spend its capacity;
CPU/memory figures, admission policy and spawn gates remain the same. This
keeps a two-worker warmup control from accidentally testing a one-worker file
load when another test holds a reservation.

**One host for an app and its workers.** `prepare_workers(host, pool_config,
discovery)` takes the snapshot and refuses a pool configuration whose runtime
reads another host. The `PreparedWorkers` it returns carry that snapshot, and
every app or direct host built over them takes its host from them
(`PreparedWorkers::host_for(&config)`), never from a second argument:
`create_app_with_prepared_workers` and `DirectHost::new` have no host
parameter. `host_for` resolves the workers' machine with the app's own
configuration (`HostSnapshot::reconfigured`) and refuses a configuration whose
runtime half (reserve, startup limit, tier) differs, since the pool cannot
follow it. The shared test fixtures used to run sessions keeping no headroom
(`memory_gate_mb: 0`) over a pool keeping the default reserve: one machine
judged two ways, the shape behind the live align hang fixed on 2026-11-10.
They now prepare their pool on their session configuration's own snapshot,
with a fixture-owned ledger and worker registry. They used to leave the
registry unset and adopt from it, which in-process resolves to the machine's
own `~/.batchalign3/workers.json`.

```mermaid
flowchart LR
    read["HostSnapshot::read<br/>(live facts)"] --> snap["HostSnapshot<br/>tier, readings, ledger"]
    tests["HostSnapshot::for_tests<br/>(laptop_16gb)"] --> snap
    isolated["HostSnapshot::for_tests_in<br/>(same host, fixture-owned ledger)"] --> snap
    snap -->|runtime_host| rh["RuntimeHost<br/>tier, readings, ledger"]
    rh -->|memory_coordinator| planner["job planner (per-worker clamp by tier), /health"]
    rh --> gates["CPU and memory gates,<br/>spawn guard, eviction, ledger"]
```

A worker launch carries the snapshot's `RuntimeHost` (tier, readings,
ledger), made only by `HostSnapshot::runtime_host`, so a launch can never
be sized for one machine while deciding on another's figures. The job
planner's ledger coordinator is built only from a `RuntimeHost` too, so it
clamps each worker's budget with the same tier the startup gate reserves
against. Tests therefore never depend on the machine running them (see
[Testing](testing.md#a-tests-outcome-must-not-depend-on-how-busy-the-machine-is)).

The merge rule per knob is uniform: `override.unwrap_or(recommendation)`.
Per-profile and per-command merges follow the same rule, applied per
field/command.

### Layer 4: `validate`

Pure function `validate(cfg, host: &TieredFacts) -> ConfigValidation`.
The server passes its snapshot's resolved host
(`host.effective().host()`) and `doctor` passes its `EffectiveConfig`'s,
so validation judges the memory tier the server actually runs with. Reads
operator overrides directly from `ServerConfig` (NOT from
`EffectiveConfig`, which has already merged the two, the validator
needs to distinguish "operator explicitly set X" from "fell through
to recommendation").

The result is a `ConfigValidation { warnings, verdict }`: the warnings
either outcome may carry, and a `StartupVerdict` that is `Admitted` or
`Refused(ConfigError)`. A caller deciding whether to boot must match the
verdict, so there is no error list to forget to check and no empty
refusal. `doctor --check` folds the validation and its warning policy
(`--warnings-as-errors`) into one `CheckOutcome` (`Refused`,
`WarningsFatal`, `Warned`, `Clean`), from which both its message and its
exit status follow.

Today's findings:

- **Warnings** (non-fatal): override contradicts recommendation in a
  way that's suboptimal but won't crash. Surfaced as `tracing::warn!`
  at startup; `doctor --check` exits non-zero only if
  `--warnings-as-errors` is set.
  - `GpuThreadPoolSizeAboveOneOnCpu`
  - `MaxConcurrentJobsAboveRamBudget`
  - `MaxTotalWorkersAboveRamBudget`
  - `ForceCpuFalseOnNonFunctionalGpu`
- **Errors** (fatal): override would deterministically crash. Server
  refuses to start; `doctor --check` exits non-zero. Today's variant:
  - `MaxConcurrentJobsWouldDeterministicallyOom`: fires when
    `configured * worst_case_per_job_peak_ram_mb(tier) > ram_total_mb`.
    The "worst case" is the heaviest worker profile for the
    detected tier: 6 GB on Small (`< 24 GB`), 6 GB on Medium
    (Stanza > LazyProfile GPU), and 16 GB on Large/Fleet. If even
    that scheduling outcome exceeds physical RAM, no jobset can fit;
    the server refuses to start, and the error message suggests
    `--sequential` so the operator has a one-flag fix.

Conservative-vs-recommendation cases (operator under-eager) are
intentionally silent: the operator knows their host better than
`recommend()` does, and silence is the right ergonomics for
"intentionally cautious".

## Wiring at startup

```mermaid
sequenceDiagram
    participant CLI
    participant serve_with_runtime as serve_with_runtime
    participant DispatchHostContext as DispatchHostContext
    participant Validate as validate()
    participant Workers

    CLI->>CLI: cfg.with_device_flags, HostSnapshot::read (fails on an unreadable host)
    CLI->>serve_with_runtime: cfg, host snapshot, pool_config, layout
    serve_with_runtime->>Validate: cfg + host.effective().host()
    Validate-->>serve_with_runtime: Log warnings, stop startup on errors
    serve_with_runtime->>DispatchHostContext: from_store (the JobStore holds the snapshot)
    DispatchHostContext-->>Workers: WorkerRuntimeConfig from host.effective() and host.tier()
```

Validation and every job's dispatch read the same snapshot, so they
cannot disagree about the host, and dispatch never re-runs detection
(the `nvidia-smi` probe included).

## Adding a new knob

1. **Recommendation**: add `recommend_NEW(facts: &HostFacts) -> T`
   in `recommendations.rs` (take `&TieredFacts` instead if the value
   depends on the memory tier) with table-driven unit tests covering
   the relevant fact shapes (Apple Silicon, CUDA, no-GPU).
2. **Override slot**: add `NEW: Option<T>` to `ConfigOverrides` in
   `effective.rs` and to `EffectiveConfig` (resolved value).
3. **Resolve**: extend the private `EffectiveConfig::resolve` with the merge
   line `NEW: overrides.NEW.unwrap_or(r.NEW)`.
4. **ServerConfig field**: add `NEW: Option<T>` with `zero_as_none`
   if T is integer-shaped (`#[serde(default,
   deserialize_with = "zero_as_none", skip_serializing_if =
   "Option::is_none")]`); for `bool` use plain
   `#[serde(default, skip_serializing_if = "Option::is_none")]`.
5. **Bridge**: extend `From<&ServerConfig> for ConfigOverrides` to
   populate the new field.
6. **Consumers**: production builders (`serve_cmd::start`,
   `dispatch::build_direct_pool_config`) read from
   `effective.NEW` when populating `WorkerRuntimeConfig` /
   `PoolConfig`.
7. **Tests**: 4 RED -> GREEN serde tests in
   `types/config/tests.rs` (legacy zero, explicit, absent,
   round-trip). Plus the `propagates_to_config_overrides` shape if
   relevant.
8. **Validation** (if the knob has a contradiction-with-fact mode):
   add a `ConfigWarning::NEW { ... }` variant with a self-explaining
   `Display`, the rule in `validate()`, and 5 tests (above, equal,
   below, None, Display contract).
9. **Doctor**: add an arm to `explain_knob` in
   `crates/batchalign/src/cli/doctor_cmd.rs` so
   `doctor --explain NEW` works. The
   `explain_handles_every_documented_knob` test catches forgotten
   arms.
10. **Pyinfra render** (if the knob is rendered into `server.yaml`
    by pyinfra): add an `Optional[T]` field to
    `BatchalignServerConfig` in
    `automation/src/talkbank_automation/batchalign_render.py` with
    omit-when-None render policy, and an `_optional_host_TYPE`
    reader in `automation/pyinfra/deploys/deploy_batchalign3.py`.

## Public surface

External consumers (the doctor JSON output, future operator tools)
read through projection types in
`crates/batchalign/src/cli/doctor_cmd.rs`:

- `HostFactsReport { detected, effective, validation }`
- `EffectiveConfigSummary` (flat bag of resolved scalars)
- `ValidationReport { warnings: Vec<String>, errors: Vec<String> }`
- `KnobExplanation { knob, resolved_value, source, recommendation,
  rule, facts_used }`

These are the JSON wire format, adding fields is
backwards-compatible but renames or removals must be conscious.
The runtime types (`HostFacts`, `EffectiveConfig`, `ConfigWarning`)
are NOT part of the operator API; they can evolve freely as long as
the projections still produce the documented JSON shape. This split
exists so internal refactoring doesn't accidentally leak into the
operator contract.
