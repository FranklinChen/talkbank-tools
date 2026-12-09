#!/usr/bin/env bash
# Run the former pre-push checks once, on a stable tree, before opening a push.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
# shellcheck source=scripts/gate-receipt.sh
source scripts/gate-receipt.sh
gate_begin
cargo metadata --locked --format-version 1 >/dev/null
make lint-shell
make lint-actionlint
make test-rubric
make gate-receipts-test
# The default embed-dashboard feature compiles frontend/dist into the server,
# so it is built before the first step that compiles. CI's Rust job builds it
# the same way; a stale dist in a long-lived checkout used to hide its absence
# here (check_push_gate_sync.py COMPILE_INPUTS now refuses a gate without it).
make batchalign-dashboard-build
make batchalign-ci-rust
# CI lints on x86_64 Linux; this host is not that platform, so run CI's Clippy
# for CI's target too (type sizes differ by target; see scripts/cross-lint.sh).
make lint-cross-linux
make batchalign-lint-python-source
make batchalign-typecheck-python-source
make batchalign-dev-workflow-test
# The worker suite needs the development environment with a current
# extension (its tests fail rather than skip without one), exactly as the
# batchalign-worker-integration CI job builds it.
make batchalign-develop
make _batchalign-test-python
make batchalign-test-worker-integration
# Real-model tests: CI cannot hold the weights, so this gate is where they run.
make batchalign-test-live-models
make batchalign-test-python-live-models
make batchalign-ipc-schema-check
# Reuse the exact binary whose currency the preceding target established.
BATCHALIGN_BIN="$PWD/target/debug/batchalign3" make batchalign-dashboard-schema-check
# The same binary, with the development environment batchalign-develop made:
# the server smoke and the dashboard suites (mock and real server, about a
# minute), as CI's Rust Integration and Dashboard jobs run them.
BATCHALIGN_BIN="$PWD/target/debug/batchalign3" make batchalign-server-smoke
BATCHALIGN_BIN="$PWD/target/debug/batchalign3" make batchalign-dashboard-e2e-real
BATCHALIGN_BIN="$PWD/target/debug/batchalign3" make batchalign-dashboard-e2e-real-models
make book-check
gate_finish
printf '%s\n' 'Gate passed; matching committed trees may now be pushed.'
