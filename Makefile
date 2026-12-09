.PHONY: gate gate-receipts-test help hooks-check lint lint-cross-linux fmt-check lint-shell lint-actionlint test test-affected batchalign-check batchalign-test-rust batchalign-test-worker-integration batchalign-test-live-models batchalign-test-ml-golden batchalign-test-python-golden batchalign-build-pyo3 batchalign-build-wheel batchalign-build-ci-wheel batchalign-python-prepare batchalign-test-python batchalign-typecheck-python batchalign-typecheck-python-source batchalign-stubtest batchalign-ci-python batchalign-runtime-check batchalign-dashboard-api-check batchalign-dashboard-schema-check batchalign-dashboard-build batchalign-dashboard-e2e batchalign-dashboard-e2e-real batchalign-dashboard-e2e-real-models batchalign-server-smoke batchalign-ci-rust build clean check check-affected lint-affected verify book-check book book-serve smoke ci-local ci-full install-hooks _batchalign-test-python _batchalign-typecheck-python audit-status audit-streak audit-scan audit-flag-staleness audit-prose-references

help:
	@echo "talkbank-tools task index (batchalign3 workspace)"
	@echo ""
	@echo "Core workflow:"
	@echo "  make check                 Fast compile check for the workspace"
	@echo "  make test                  Rust workspace tests + doctests"
	@echo "  make verify                Canonical pre-merge gate (compile + batchalign + book)"
	@echo "  make ci-local              Fast local CI approximation"
	@echo "  make gate                  Verify source and record a pre-push receipt"
	@echo "  make ci-full               Stricter local CI approximation"
	@echo "  make smoke CRATE=x         Fast compile check + one crate test"
	@echo ""
	@echo "Batchalign workflow:"
	@echo "  make batchalign-check              Imported Batchalign compile checks"
	@echo "  make batchalign-test-rust          Test targets the registry assigns to CI's Rust job"
	@echo "  make batchalign-test-worker-integration  Test targets needing real Python workers (after batchalign-develop)"
	@echo "  make batchalign-test-live-models        Tests that load real model weights (local gate only)"
	@echo "  make batchalign-build-pyo3         Imported standalone PyO3 crate"
	@echo "  make batchalign-develop            Locked editable Python development install"
	@echo "  make batchalign-test-python-dev    Focused tests against the development install"
	@echo "  make batchalign-dev-workflow-test  Build/install/freshness workflow regression tests"
	@echo "  make batchalign-build-wheel        Imported Batchalign wheel"
	@echo "  make batchalign-build-ci-wheel     Development-profile ABI3 wheel for push CI"
	@echo "  make batchalign-test-python        Imported Batchalign Python pytest gate"
	@echo "  make batchalign-lint-python        Imported Batchalign Python ruff gate"
	@echo "  make batchalign-ipc-schema-check   IPC schema vs Rust types drift gate"
	@echo "  make batchalign-typecheck-python   Imported Batchalign Python typecheck gate"
	@echo "  make batchalign-typecheck-python-source  Strict mypy only (no wheel; in the gate)"
	@echo "  make batchalign-stubtest           batchalign_core stub vs the built extension"
	@echo "  make batchalign-ci-python          Imported Batchalign Python wheel/test/type gate"
	@echo "  make batchalign-dashboard-build       Imported dashboard frontend build"
	@echo "  make batchalign-dashboard-api-check  Imported dashboard API drift gate"
	@echo "  make batchalign-dashboard-e2e        Dashboard e2e tests (mock server)"
	@echo "  make batchalign-dashboard-e2e-real   Dashboard e2e tests (real server)"
	@echo "  make batchalign-runtime-check        Imported runtime constants check"
	@echo "  make batchalign-ci-rust              Imported Batchalign Rust/PyO3 CI gate"
	@echo ""
	@echo "  make lint                  Structural lints (core purity, wide structs)"
	@echo ""
	@echo "Docs and developer helpers:"
	@echo "  make install-hooks          Install the git pre-push hook"
	@echo "  make book                   Build the unified TalkBank Toolchain book"
	@echo "  make book-serve             Serve the unified book locally"
	@echo "  cargo run -q -p xtask -- help"
	@echo "                              List xtask audit/helper commands"
	@echo "  make clean                  Clean build artifacts"
	@echo ""

# Warn if the pre-push hook isn't installed. Not a hard failure
# users may intentionally push without hooks in rare cases (e.g.,
# re-pushing an already-verified commit after a remote hiccup).
hooks-check:
	@if [ ! -e .git/hooks/pre-push ]; then \
	  echo "warning: .git/hooks/pre-push is not installed, run 'make install-hooks'" >&2; \
	fi

# Run compiled tests once, then workspace doctests once.
#
# `cargo test`, never `cargo nextest`: nextest is banned and uninstalled in this
# workspace (it execs every test binary up front merely to enumerate tests, which
# saturates macOS's notarization-assessment path). This target and `smoke` below
# still named it long after the removal, so `make test` could only fail with
# "no such command".
test:
	@echo "==> Testing Rust workspace..."
	cargo test --workspace --tests --locked
	@echo "==> Testing doctests..."
	cargo test --workspace --doc --locked

test-affected:
	cargo run -q -p xtask -- affected-rust test

BATCHALIGN_PYTEST_ARGS ?= batchalign --disable-pytest-warnings

# The crate list is explicit rather than `--workspace` so the CI job stays
# scoped, which means a NEW workspace member is invisible here until it is added
# by hand. `batchalign-fa-core` sat outside both this and the test gate below,
# so its 7 library tests ran only when someone typed its name; added along with
# the new `batchalign-core`.
batchalign-check:
	@echo "==> Checking imported Batchalign Rust crates..."
	cargo check -p batchalign-types -p batchalign-core -p batchalign-fa-core -p batchalign -p batchalign-transform -p batchalign-pyo3 --all-targets

batchalign-test-rust:
	@# Every test target the registry in xtask/src/test_targets.rs assigns to
	@# the Rust job: library, binary and integration targets alike. This used
	@# to be a hand-written list of five commands, and every integration binary
	@# it left out ran nowhere in CI (cli_integration_suite was red for four
	@# days in 2026-12 with CI green). `xtask test-targets check`, in `lint`,
	@# refuses a test target the registry does not assign.
	@# CI never downloads models: the run goes through
	@# scripts/no-model-downloads.sh (see its header), and the runner refuses to
	@# start without it.
	@echo "==> Test targets assigned to the Rust job (xtask test-targets list)..."
	scripts/no-model-downloads.sh cargo run -q -p xtask -- test-targets run rust
	@$(MAKE) batchalign-test-doc

# Doctests, which the CI chain did not run. `make test` does (see `test:`), but
# `batchalign-ci-rust` did not, and that is the chain used before a deploy.
#
# A doctest is not a cargo target, so neither `--lib` nor `--all-targets`
# reaches one; a public example can therefore break with every gate green.
#
# `--workspace`, never a hand-written crate list: the list is the drift this
# file already warns about above, and a first attempt at this target spelled out
# four crates and silently omitted three workspace members.
batchalign-test-doc:
	@echo "==> Testing doctests (not cargo targets; --lib and --all-targets miss them)..."
	cargo test --doc --workspace -q

# The ML golden suite: real engines, real model weights, real network.
#
# Deliberately NOT part of `make test` or `make verify`. It needs multi-GB
# model downloads, live credentials for the hosted ASR engines, and minutes of
# wall clock, so it is opt-in and feature-gated: a plain `cargo test` cannot
# reach it (see `required-features = ["ml-golden"]` on the target).
#
# WHY THIS TARGET EXISTS. Until 2026-07-28 the suite had NO entry point at all
# in the Makefile or CI, and was reachable only through nextest's
# `--profile ml`, which was retired with nextest itself. It had therefore
# become unrunnable, and its tests additionally SKIPPED SILENTLY when a live
# session could not be acquired, so they could report `ok` without executing.
# Both are fixed: the skip now panics, and this is the entry point.
batchalign-test-ml-golden:
	@echo "==> ML golden suite (real engines; multi-GB models; needs credentials)"
	cargo test -p batchalign --features ml-golden --test ml_golden -- --test-threads=1

# The Python golden suite: real Stanza (and other NLP) models against
# committed expectations (`pytest -m golden`, ~700 tests, about 90 s on a
# machine with the models cached; downloads them otherwise).
#
# WHY THIS TARGET EXISTS. `pytest.ini` deselects `golden` by default and no
# target or workflow selected it, so the suite ran only when someone
# remembered. On 2026-10-01 it showed 19 failures that had been accumulating
# since 2026-08-01: the worker began rejecting batch items whose words carry
# the utterance terminator, and the golden tests that built items by hand were
# never updated, because nothing ran them. This is the same gap
# `batchalign-test-ml-golden` closed for the Rust ML suite.
#
# `--maxfail=1000000` is explicit because the test conftest makes interactive
# runs stop at the first failure unless a limit is passed; a golden run must
# report every failure, since each one has to be accounted for.
# Python tests that load real model weights (pytest.ini's `live_models`
# marker, which the default selection leaves out). CI never downloads models,
# so only the local pre-push gate runs these, on a machine holding the
# models; scripts/check_push_gate_sync.py refuses the marker if the gate stops
# reaching this recipe. A later `-m` replaces pytest.ini's.
batchalign-test-python-live-models:
	@echo "==> Python tests that load real model weights (local gate only)..."
	uv run --no-sync python -m pytest batchalign -m live_models --disable-pytest-warnings

batchalign-test-python-golden:
	@echo "==> Python golden suite (real NLP models; pytest -m golden)"
	uv run --no-sync pytest batchalign/tests -m golden -rfEX --maxfail=1000000

# The worker integration suite: real Python test-echo workers spawned from the
# checkout's development environment, no model weights.
#
# WHY THIS TARGET EXISTS. Until 2026-10-30 every worker test printed "SKIP"
# and returned when Python was missing, and a Rust test that returns reports
# `ok`. CI ran only `contract_suite`, on a runner without the worker package,
# so these suites had never executed in CI, and a local run without the
# environment "passed" in a tenth of a second. An unmet prerequisite now fails
# the test (crates/batchalign/tests/prerequisite.rs), which also requires the
# compiled extension to be this checkout's build. Run `make batchalign-develop`
# first; CI's `batchalign-worker-integration` job does both.
batchalign-test-worker-integration:
	@# The registry's worker job: every target that spawns real Python workers,
	@# and the library's worker_roundtrip_ half. The runner refuses to start
	@# without BATCHALIGN_PYTHON, so no test can fall back to another
	@# interpreter.
	@echo "==> Test targets assigned to the worker job (real test-echo workers)..."
	@# No model downloads, as in batchalign-test-rust.
	worker_test_python="$$(uv run --no-sync python -c 'import batchalign.worker, sys; print(sys.executable)')" && BATCHALIGN_PYTHON="$$worker_test_python" scripts/no-model-downloads.sh cargo run -q -p xtask -- test-targets run worker

# Tests that load real model weights (Stanza, Whisper ASR, Whisper FA). CI
# never downloads models, so no CI job runs them: the local pre-push gate
# does, on a machine holding the models, one test at a time (Whisper FA peaks
# near 13 GB). Each is #[ignore]d, so only --ignored runs them. The test-target
# registry records this (GateOnly) and its check refuses the target if
# scripts/gate.sh stops reaching it.
batchalign-test-live-models:
	@echo "==> Tests that load real model weights (local gate only)..."
	worker_test_python="$$(uv run --no-sync python -c 'import batchalign.worker, sys; print(sys.executable)')" && BATCHALIGN_PYTHON="$$worker_test_python" cargo test --locked -q -p batchalign --test live_models -- --ignored --test-threads=1

batchalign-build-pyo3:
	@echo "==> Building imported standalone PyO3 crate..."
	cargo build --manifest-path crates/batchalign-pyo3/Cargo.toml -q

.PHONY: batchalign-develop batchalign-test-python-dev batchalign-dev-workflow-test
batchalign-develop:
	@echo "==> Provisioning locked tools and rebuilding the editable development install..."
	uv sync --frozen --group dev --no-install-project
	@# Explicit local-directory installation invokes the backend while retaining
	@# Cargo's cache. Only that producer may record input/artifact build evidence.
	uv run --no-sync python -m scripts.build_python_extension editable

batchalign-test-python-dev: batchalign-develop
	$(MAKE) _batchalign-test-python

batchalign-dev-workflow-test:
	uv run --no-sync python -m pytest tests/test_python_dev_workflow.py tests/test_extension_freshness.py tests/test_extension_build_evidence.py tests/test_build_python_extension.py tests/test_wheel_build_profile.py tests/test_frontend_workflow.py -n 0 --maxfail=0
	uv run --no-sync mypy --strict --explicit-package-bases scripts/check_extension_freshness.py scripts/extension_build_evidence.py scripts/build_python_extension.py scripts/frontend_workflow.py tests/test_extension_freshness.py tests/test_extension_build_evidence.py tests/test_build_python_extension.py tests/test_python_dev_workflow.py tests/test_wheel_build_profile.py tests/test_frontend_workflow.py

BATCHALIGN_BUILD_PROFILE ?= release

batchalign-build-wheel:
	@echo "==> Building imported Batchalign wheel..."
	@case "$(BATCHALIGN_BUILD_PROFILE)" in release|dev) ;; *) echo "ERROR: BATCHALIGN_BUILD_PROFILE must be release or dev" >&2; exit 1 ;; esac
	@# Default: always rebuild the native binary so the wheel never
	@# bundles a stale one. The 2026-04-29 deploy postmortem (cancel-
	@# cascade) was caused by a previous guard that silently reused
	@# whatever was at batchalign/_bin/batchalign3, even when the
	@# sources had changed.
	@#
	@# Two known-safe skip paths:
	@#   1. Windows cross-compile pre-stages batchalign3.exe (existing).
	@#   2. CI's build-wheel job downloads the cli-binary artifact (the
	@#      OUTPUT of build-cli, compiled FROM THIS COMMIT'S SOURCES) and
	@#      sets BATCHALIGN_PRESTAGED_BIN=1 to declare provenance. In
	@#      that one path the prestaged binary is guaranteed fresh and
	@#      rebuilding duplicates the optimized native compile.
	@#
	@# Local invocations (no env var, no .exe) fall through to the safe
	@# always-rebuild path.
	@if [ "$(BATCHALIGN_BUILD_PROFILE)" = "release" ] && [ -f batchalign/_bin/batchalign3.exe ]; then \
	  echo "==> Using pre-staged Windows binary (.exe)"; \
	elif [ "$(BATCHALIGN_BUILD_PROFILE)" = "release" ] && [ "$$BATCHALIGN_PRESTAGED_BIN" = "1" ] && [ -x batchalign/_bin/batchalign3 ]; then \
	  echo "==> Using pre-staged Linux binary from CI build-cli artifact"; \
	else \
	  echo "==> Building native batchalign3 binary..."; \
	  cargo build --profile "$(BATCHALIGN_BUILD_PROFILE)" -p batchalign || exit $$?; \
	  mkdir -p batchalign/_bin; \
	  if [ "$(BATCHALIGN_BUILD_PROFILE)" = "dev" ]; then batchalign_profile_dir=debug; else batchalign_profile_dir=release; fi; \
	  cp target/$$batchalign_profile_dir/batchalign3 batchalign/_bin/batchalign3; \
	fi
	rm -rf dist
	mkdir -p dist
	@# `pyproject.toml` deliberately keeps Maturin's dev profile for the fast
	@# editable loop. Optimized wheels must override it explicitly;
	@# PEP 517's `uv build` used that dev profile and shipped an unoptimized
	@# batchalign_core extension even though the bundled CLI above was release.
	@# `--only-dev` provisions Maturin from the frozen lock even in a fresh CI
	@# checkout; `--no-sync` is invalid there because no tool exists to spawn.
	@if [ "$(BATCHALIGN_BUILD_PROFILE)" = "dev" ]; then \
	  uv run --frozen --only-dev python -m scripts.build_python_extension wheel-dev; \
	else \
	  uv run --frozen --only-dev python -m scripts.build_python_extension wheel-release; \
	fi

# Push CI proves packaging and behavior with a development-profile extension.
# The tag release workflow separately builds and smoke-tests the optimized
# artifacts on all five platforms. Repeating release-mode native compilation
# on every push added about 15 minutes to feedback without checking a distinct
# source or Python compatibility property.
batchalign-build-ci-wheel:
	@echo "==> Building development-profile Batchalign ABI3 wheel for push CI..."
	@if [ "$$BATCHALIGN_PRESTAGED_BIN" != "1" ] || [ ! -x batchalign/_bin/batchalign3 ]; then \
		echo "ERROR: CI wheel requires this commit's pre-staged native binary" >&2; \
		exit 1; \
	fi
	rm -rf dist
	mkdir -p dist
	uv run --frozen --only-dev python -m scripts.build_python_extension wheel-dev

batchalign-python-prepare: batchalign-build-wheel
	@echo "==> Syncing imported Batchalign dev dependencies..."
	uv sync --frozen --group dev --no-install-project
	@echo "==> Installing imported Batchalign wheel into the dev environment..."
	uv pip install --reinstall --no-deps dist/*.whl
	@# Admit the wheel's installed extension before removing older in-tree
	@# copies (.so or .pyd); then verify what Python will actually import.
	uv run --no-sync python -m scripts.check_extension_freshness --prepare-wheel

_batchalign-test-python:
	@# Resolves the extension Python will actually import and requires a
	@# successful build pairing its bytes with the current source/build inputs.
	@# Both install modes consume producer-recorded content
	@# evidence; timestamps, a missing extension or an unrecorded manual build
	@# cannot certify freshness. This check never builds or installs.
	@echo "==> Checking the extension Python will import is current..."
	bash scripts/check_extension_freshness.sh
	@$(MAKE) batchalign-stubtest
	@$(MAKE) batchalign-python-suite

.PHONY: batchalign-python-suite batchalign-test-python-live-models
batchalign-python-suite:
	@echo "==> Running imported Batchalign Python tests..."
	@# No model downloads, as for the Rust suites: a test that needs weights
	@# carries the `integration` or `golden` marker, which pytest.ini deselects.
	scripts/no-model-downloads.sh uv run --no-sync python -m pytest $(BATCHALIGN_PYTEST_ARGS)

batchalign-test-python: batchalign-python-prepare
	@$(MAKE) _batchalign-test-python

batchalign-ipc-schema-check:
	@echo "==> Verifying IPC schema matches the Rust types..."
	bash scripts/check_ipc_type_drift.sh

# ruff reads only SOURCE: no wheel, no editable install, no maturin build. That
# is what lets the pre-push hook run it, so it is split out from the targets
# that depend on `batchalign-python-prepare` (which builds a release wheel and
# costs minutes). CI calls this same target, so there is one owner of the two
# commands rather than a workflow that repeats them.
batchalign-lint-python-source:
	@echo "==> Running imported Batchalign Python lint (ruff)..."
	uv run --no-sync ruff check .
	@echo "==> Checking imported Batchalign Python formatting (ruff)..."
	uv run --no-sync ruff format --check .

_batchalign-lint-python:
	@$(MAKE) batchalign-lint-python-source

batchalign-lint-python: batchalign-python-prepare
	@$(MAKE) _batchalign-lint-python

_batchalign-typecheck-python:
	@$(MAKE) batchalign-ipc-schema-check
	@echo "==> Verifying imported Batchalign retirement gates..."
	test ! -e batchalign/cli/cli.py
	test ! -e batchalign/serve/app.py
	test ! -e batchalign/serve/job_store.py
	@echo "==> Running imported Batchalign CI hygiene..."
	cargo run -q -p xtask -- lint-ci-hygiene
	@$(MAKE) batchalign-runtime-check
	@$(MAKE) batchalign-typecheck-python-source

# Strict mypy, the one owner of how it runs; the gate and CI both call this.
#
# SOURCE-ONLY, like ruff: mypy types the extension from the hand-written
# `stubs/batchalign_core/` (mypy.ini `mypy_path = stubs`), never from the
# installed wheel. It was exempted from the gate as "needs a built wheel",
# which was false, and on 2026-10-21 a stub missing a new PyO3 function reached
# main through that exemption while CI's raw `uv run mypy` step, invisible to
# the gate-coverage check, failed.
#
# mypy checks only the platform it is told to, defaulting to the host's. Code
# branching on sys.platform (the worker supervisor's exit watch) passed a macOS
# gate and failed Linux CI on 2026-09-30, so both run everywhere: the local
# gate sees CI's platform and CI sees the developer's.
batchalign-typecheck-python-source:
	@echo "==> Running Batchalign Python strict typecheck (Linux and macOS)..."
	uv run --no-sync mypy --platform linux
	uv run --no-sync mypy --platform darwin
	@echo "==> Checking admitted probe fixtures and their consuming runner..."
	uv run --no-sync mypy --strict --explicit-package-bases batchalign/tests/investigations/_probe_types.py batchalign/tests/investigations/_cases/__init__.py batchalign/tests/investigations/_cases/english.py batchalign/tests/investigations/test_stanza_mwt_probe_matrix.py

# The hand-written batchalign_core stub against the BUILT extension. mypy
# trusts the stub; this is what makes the stub true: a function the extension
# registers that the stub lacks (or the reverse), a differing parameter, or an
# `__all__` that disagrees fails here. Needs the wheel installed, so it runs in
# `_batchalign-test-python` and CI's wheel-installed type-check job, not the
# gate. Stub-only names, each with its reason, are in the allowlist file.
batchalign-stubtest:
	@echo "==> Checking the batchalign_core stub against the built extension..."
	uv run --no-sync python -m mypy.stubtest batchalign_core \
		--mypy-config-file mypy.ini \
		--allowlist stubs/batchalign_core/stubtest-allowlist.txt

batchalign-typecheck-python: batchalign-python-prepare
	@$(MAKE) _batchalign-typecheck-python

batchalign-ci-python: batchalign-python-prepare
	@$(MAKE) _batchalign-test-python
	@$(MAKE) _batchalign-lint-python
	@$(MAKE) _batchalign-typecheck-python

batchalign-runtime-check:
	@echo "==> Verifying imported runtime constants..."
	uv run --no-sync python scripts/check_runtime_drift.py

batchalign-dashboard-api-check:
	@echo "==> Verifying imported dashboard API artifacts..."
	bash scripts/check_dashboard_api_drift.sh

batchalign-dashboard-schema-check:
	@echo "==> Verifying generated openapi.json (no network)..."
	bash scripts/check_dashboard_schema_drift.sh

batchalign-dashboard-build:
	@echo "==> Building imported dashboard frontend..."
	python3 scripts/frontend_workflow.py check

batchalign-dashboard-e2e:
	@echo "==> Running dashboard e2e tests (mock server)..."
	bash scripts/run_react_dashboard_smoke.sh

# The mock suite plus the real-server suite: the same script, with the real
# server enabled. It installs the frontend and e2e packages and the browser
# itself. Delegating keeps one recipe, and lets the gate-sync checker see that
# running this target also runs the mock target CI's smoke job calls.
batchalign-dashboard-e2e-real:
	@echo "==> Running dashboard e2e tests (real server)..."
	BATCHALIGN_REAL_SERVER_E2E=1 $(MAKE) batchalign-dashboard-e2e

# Only the e2e tests tagged @real-models (the journey that runs morphotag to
# completion, which needs Stanza's weights), with the machine's model caches.
# CI never downloads models, so only the local gate runs this; CI and the gate
# both run batchalign-dashboard-e2e-real, sealed, without those tests.
# scripts/check_push_gate_sync.py (GATE_ONLY) refuses it if the gate stops
# reaching it.
batchalign-dashboard-e2e-real-models:
	BATCHALIGN_REAL_MODEL_E2E=1 $(MAKE) batchalign-dashboard-e2e-real

batchalign-server-smoke:
	@echo "==> Server startup smoke (test-echo runtime)..."
	bash scripts/server_startup_smoke.sh

# The structural lints: the checks that state properties no compiler can.
#
# One target rather than a line per lint per gate. Before 2026-07-30 each lint
# was named in every target that wanted it, and the cost showed up immediately:
# `ci-full` invoked the purity gate twice (once directly, once through
# batchalign-ci-rust), and `lint-wide-structs` reached only `ci-local`, which
# nobody runs, so its table drifted for two months. Adding a sixth lint is now
# one line here.
# The three CI hygiene jobs, each a NAMED TARGET so `ci.yml` can invoke it by
# name. That is the whole point: `scripts/check_push_gate_sync.py` exists to
# fail when the pre-push hook does not run everything CI runs, but it can only
# see CI steps written as `make <target>`. These three jobs used to be raw
# commands, so the intersection it computes was EMPTY and it compared `ci.yml`
# against nothing and printed success -- which is exactly how an unformatted
# commit reached CI on 2026-08-25 in a repo that already owns an anti-drift
# checker. Naming them puts them under that check mechanically, instead of
# under a hand-written mirror somebody has to remember to update.
fmt-check:
	cargo fmt --all -- --check

lint-shell:
	bash scripts/lint/shellcheck-all.sh

lint-actionlint:
	actionlint

# The crates and lint flags CI's Clippy gate uses, defined once so the host
# lint (`lint`) and the Linux cross-lint (`lint-cross-linux`) cannot disagree.
CLIPPY_CRATES := -p batchalign-types -p batchalign-core -p batchalign-fa-core \
	-p batchalign -p batchalign-transform -p batchalign-pyo3
CLIPPY_FLAGS := -D warnings \
	-W clippy::large_futures -W clippy::large_stack_frames \
	-W clippy::large_stack_arrays -W clippy::large_types_passed_by_value

# CI lints on x86_64 Linux; the local gate runs on another platform. Type
# sizes differ by target, so a lint near its threshold (large_futures at
# 16,384 bytes) can pass here and fail CI: two pushes on 2026-12-02 went red
# exactly that way. This runs CI's Clippy for CI's target from any host.
lint-cross-linux:
	bash scripts/cross-lint.sh $(CLIPPY_CRATES) --all-targets -- $(CLIPPY_FLAGS)

lint:
	@echo "==> rustfmt"
	@# Safe to run from here even though CI invokes `lint` via
	@# `batchalign-ci-rust` on a cargo-only runner: rustfmt is a cargo
	@# component. shellcheck and actionlint are NOT, which is why they are
	@# separate targets the hook runs directly rather than prerequisites here.
	@$(MAKE) fmt-check
	@echo "==> clippy (CI-gated crates)"
	@# CI runs `lint` via `batchalign-ci-rust`, and until now nothing in that
	@# chain ran clippy, so every `#![deny(clippy::...)]` in the tree fired
	@# only on a developer's machine.
	@#
	@# Scoped to the same crates `batchalign-check` names, NOT `--workspace`:
	@# the workspace includes `apps/dashboard-desktop`, whose Tauri stack needs
	@# GTK/glib system libraries the CI runner does not have. A `--workspace`
	@# clippy therefore passed locally and failed CI with a `glib-sys` build
	@# error, which is why every other CI-gated target here enumerates crates.
	cargo clippy $(CLIPPY_CRATES) --all-targets -- $(CLIPPY_FLAGS)
	@echo "==> push gate covers CI"
	@# Static check that scripts/gate.sh runs what the workflow runs. The
	@# hook drifted into a weaker subset and reported success for three pushes
	@# CI rejected on 2026-08-14.
	@python3 scripts/check_push_gate_sync.py
	@echo "==> batchalign-core purity gate"
	@cargo run -q -p xtask -- lint-core-purity
	@echo "==> no environment variables in Rust tests"
	@cargo run -q -p xtask -- lint-test-env
	@echo "==> wide struct audit"
	@cargo run -q -p xtask -- lint-wide-structs
	@echo "==> prose references"
	@cargo run -q -p xtask -- audit-prose-references
	@echo "==> CI hygiene"
	@cargo run -q -p xtask -- lint-ci-hygiene
	@echo "==> every test target assigned to a CI job"
	@cargo run -q -p xtask -- test-targets check

# Lints run FIRST: they are the cheapest gates here.
batchalign-ci-rust:
	@# THIS TARGET IS INVOKED BY CI ITSELF (the `Batchalign Rust` workflow), so
	@# it may only use tools that runner installs: cargo and its components.
	@# Shellcheck and actionlint are separate CI JOBS with their own setup, and
	@# calling them here made the Rust workflow die with `Error 127` on a runner
	@# that has neither. The developer-facing target that mirrors ALL of CI is
	@# `make gate`; use that before pushing.
	@# The one exception is ffmpeg, which the workflow installs at the release
	@# scripts/ffmpeg-pin.sh names. The media tests measure ffmpeg's own
	@# behaviour, so this gate refuses any other release, here and in CI alike:
	@# on 2026-09-30 tests green on a local 9.0.2 went red on CI's 6.1.1.
	bash scripts/check-ffmpeg-pin.sh
	@$(MAKE) lint
	@$(MAKE) batchalign-check
	@$(MAKE) batchalign-test-rust
	@$(MAKE) batchalign-build-pyo3

# Build all components
build:
	@echo "==> Building Rust workspace..."
	cargo build --workspace --release

# Fast compile check
check:
	@echo "==> Checking Rust workspace..."
	cargo check --workspace --all-targets

check-affected:
	cargo run -q -p xtask -- affected-rust check

lint-affected:
	cargo run -q -p xtask -- affected-rust clippy

# Canonical pre-merge verification gates
# The CHAT-format gates (parser signature guardrail, spec tools, CHAT manual
# anchors, parser-equivalence / golden / corpus / generated-check / fuzz) moved
# to chatter, which is now the single home for the CHAT core (model, parser,
# transform, spec, grammar). talkbank-tools verifies the batchalign layer it
# still owns; CHAT-format verification lives in the chatter repo.
verify:
	@$(MAKE) hooks-check
	@echo "==> [G1] Rust workspace compile check"
	cargo check --workspace --all-targets
	@echo "==> [G2] Batchalign Rust check (types, transform, batchalign, pyo3)"
	@$(MAKE) batchalign-check
	@echo "==> [G3] Batchalign Rust lib tests"
	@$(MAKE) batchalign-test-rust
	@echo "==> [G4] mdBook build + linkcheck"
	@$(MAKE) book-check

# Build the unified TalkBank mdBook and link-check it with lychee.
#
# mermaid must be a preprocessor (it rewrites ```mermaid blocks). The pair
# (mdBook + mdbook-mermaid) is pinned to one version each, the SAME versions
# chatter's book pins, and both are inventoried in the private workspace's
# book-toolchain pin list so a bump lands in every repo at once. Until
# 2026-09-01 this repo stayed on the 0.4.x line because no mdbook-mermaid
# release spoke mdBook 0.5's wire format; 0.17 does. Link-checking is
# decoupled onto lychee, which runs on the built HTML and is independent of
# mdBook's wire format (the old mdbook-linkcheck2 renderer was tied to it).
# lychee still catches SUMMARY-unreachable targets like the 2026-05-22
# batchalign/introduction.md regression. `--offline` skips web links;
# `--root-dir` resolves the 404 page's leading '/'.
#
# The git-dates preprocessor (book.toml) stamps every page with git-derived
# "last changed" dates; its tests run first, and `verify` then proves the
# rendered front page carries the same dates git reports, so a build in which
# the preprocessor silently did not run cannot pass. Needs full git history
# (a shallow checkout is refused by the script itself, not by this target).
book-check:
	@command -v mdbook >/dev/null || { \
		echo "ERROR: mdbook not found on PATH."; \
		echo "Install: cargo install mdbook@0.5.4 mdbook-mermaid@0.17.1 lychee"; \
		exit 1; \
	}
	@command -v lychee >/dev/null || { \
		echo "ERROR: lychee not found on PATH."; \
		echo "Install: cargo install lychee"; \
		exit 1; \
	}
	python3 -m unittest $(CURDIR)/scripts/test_mdbook_git_dates.py
	cd $(CURDIR)/book && mdbook build
	python3 $(CURDIR)/scripts/mdbook_git_dates.py verify --book-root $(CURDIR)/book --page introduction.md $(CURDIR)/book/build/index.html
	lychee --offline --root-dir "$(CURDIR)/book/build" "$(CURDIR)/book/build"
	@# The fence-shape regression guard. book.yml runs this target, so the
	@# two cannot drift apart again.
	@# rustdoc compiles every UNTAGGED ``` block as a Rust doctest, so a
	@# bare fence around sample output fails the build. This target ran
	@# only build + lychee until 2026-07-31, so it passed locally while
	@# CI was red on three such blocks; a local gate that omits a CI step
	@# is worse than no local gate, because it is believed.
	cd $(CURDIR)/book && mdbook test

# Fast iteration: compile-check workspace + test a single crate
# Usage: make smoke CRATE=talkbank-model
smoke:
	@echo "==> Compile check (workspace)..."
	cargo check --workspace --all-targets
	@echo "==> Testing $(CRATE)..."
	cargo test -p $(CRATE) --no-fail-fast

# Fast local CI: fmt + dependency-aware compile checks + structural lints.
ci-local:
	@# Calls the SAME targets `ci.yml` invokes, rather than restating their
	@# commands. An earlier version of this recipe spelled them out and called
	@# itself "the pre-push target", which was false twice over: the hook runs
	@# `batchalign-ci-rust`, and a hand-written mirror is the drift the named
	@# targets above exist to eliminate.
	@$(MAKE) lint-shell
	@$(MAKE) lint-actionlint
	@echo "==> affected compile check"
	cargo run -q -p xtask -- affected-rust check
	@$(MAKE) lint
	@echo "✓ ci-local passed"

# Full release-source verification, including the one pre-push gate.
ci-full:
	@# The gate runs first: it builds the dashboard assets before its first
	@# compile (the default `embed-dashboard` feature and the desktop app's
	@# Tauri `frontendDist` both compile frontend/dist in), owns Rust/PyO3
	@# verification plus shell, Python-source, schema and book checks, and
	@# records the push receipt, so a release prepared with ci-full needs no
	@# second Rust suite. `check_push_gate_sync.py` refuses a gate that compiles
	@# before building what it compiles.
	@echo "==> complete pre-push gate"
	@$(MAKE) gate
	@# `batchalign-ci-rust` in the gate owns clippy and check for the imported
	@# BA3 crates. Run clippy only for the remaining workspace member here.
	@echo "==> clippy (remaining workspace members)"
	cargo clippy -p batchalign-dashboard-desktop --all-targets -- -D warnings
	@echo "==> runtime_constants.toml drift check"
	@cargo run -p xtask --quiet -- gen-runtime-toml --check
	@echo "✓ ci-full passed"

# Verify the complete local pre-push gate once; the hook only checks its receipt.
gate:
	bash scripts/gate.sh

# Every new or changed test carries the rubric (Guards, Kind, Not a type,
# State, Concurrency): tests are a last resort, after types. Tests that
# existed before the policy are listed in the baseline until their body
# changes; the list only shrinks. The checker is a copy of the workspace
# master; never edit it here.
# Tests never read, set or pass on environment variables (Franklin,
# 2026-12-09: "Permanently ban use of env var in tests"). This is the Python
# half; `lint` runs the Rust half (`xtask lint-test-env`). Both read
# test-env-baseline.tsv, which only shrinks.
test-rubric:
	python3 scripts/test_rubric.py check . --baseline test-rubric-baseline.tsv
	python3 scripts/check_test_env.py .

gate-receipts-test:
	python3 scripts/test_push_gate_sync.py
	bash scripts/test-gate-receipts.sh

# Install git hooks (pre-push).
install-hooks:
	ln -sf ../../scripts/pre-push.sh .git/hooks/pre-push
	@echo "✓ pre-push hook installed"

# Clean build artifacts
clean:
	cargo clean

# Build the documentation book
#
# Run with the book directory as cwd (never `mdbook build book/` from here):
# mdBook 0.4.x sets no cwd of its own for preprocessor subprocesses and just
# inherits whatever directory `mdbook` itself was started from, so the
# book.toml preprocessor commands' `../scripts/...` paths only resolve when
# that directory is the book directory. mdBook 0.5.x always uses the book
# directory regardless, so this is a no-op for it.
book:
	cd book && mdbook build

# Serve the documentation book locally
book-serve:
	cd book && mdbook serve

# ---------------------------------------------------------------------------
# Doc audit (talkbank-tools only)
# ---------------------------------------------------------------------------
#
# The catalog DB is auditing tooling, not user content; it lives in
# the meta-repo's release-doc-audit/ working dir. Default path assumes
# the workspace layout `<workspace>/talkbank-tools` alongside
# `<workspace>/docs/release-doc-audit/audit.db`. Operators with a
# different layout override TB_AUDIT_DB.
#
# Daily-cadence: `make audit-status` is the session-start command
# prints Bucket A progress, streak, and the next 5 unvetted sections.
# See `<workspace>/docs/release-doc-audit/audit-method.md`.
TB_AUDIT_DB ?= ../docs/release-doc-audit/audit.db
TB_AUDIT_TT_ROOT ?= $(CURDIR)

audit-status:
	@TB_AUDIT_DB="$(TB_AUDIT_DB)" cargo run -q -p xtask -- audit-docs status

audit-streak:
	@TB_AUDIT_DB="$(TB_AUDIT_DB)" cargo run -q -p xtask -- audit-docs streak

audit-scan:
	TB_AUDIT_DB="$(TB_AUDIT_DB)" TB_AUDIT_TT_ROOT="$(TB_AUDIT_TT_ROOT)" \
		cargo run -q -p xtask -- audit-docs scan

audit-flag-staleness:
	TB_AUDIT_DB="$(TB_AUDIT_DB)" TB_AUDIT_TT_ROOT="$(TB_AUDIT_TT_ROOT)" \
		cargo run -q -p xtask -- audit-docs flag-staleness

# Layer 1 CI gate. Catalog-independent, walks every .md file under the
# repo root and exits non-zero if any high-severity prose-reference
# pattern (deleted crate, moved book path) is found outside the
# allow-list. Designed for ci.yml use where audit.db is not present.
audit-prose-references:
	cargo run -q -p xtask -- audit-prose-references
