#!/usr/bin/env bash
# Run CI's Clippy gate for CI's own target (x86_64 Linux) from any host.
#
# The local gate runs on the developer's machine (arm64 macOS here) and CI
# lints on x86_64 Linux. Type layout differs by target, so a lint with a size
# threshold can pass locally and fail CI: on 2026-12-02 two pushes went red
# because a test helper's future measured 16,416 bytes on Linux against
# Clippy's 16,384-byte `large_futures` limit, while macOS stayed under it.
#
# cargo-zigbuild uses zig as the C compiler for the target, so the build
# scripts that compile C for Linux run on any host. Clippy type-checks and
# lints every target kind under Linux's cfg; it does not link.
#
# PyO3 must be told the Python it is checking against when cross-compiling;
# the version is read from the CI workflow that runs this gate, so the two
# cannot disagree.
#
# Usage: scripts/cross-lint.sh <cargo clippy arguments, including -- flags>
# Fails, never skips, when a tool, the Rust target or the CI Python version
# is missing.
set -euo pipefail

cd "$(git rev-parse --show-toplevel)"

target=x86_64-unknown-linux-gnu
workflow=.github/workflows/batchalign-rust.yml

missing=0
if ! command -v cargo-zigbuild >/dev/null 2>&1; then
    echo "error: cargo-zigbuild is not installed; install it with:" >&2
    echo "         cargo install --locked cargo-zigbuild" >&2
    missing=1
fi
if ! command -v zig >/dev/null 2>&1; then
    echo "error: zig is not installed (for example: brew install zig)" >&2
    missing=1
fi
sysroot=$(rustc --print sysroot)
if [ ! -d "$sysroot/lib/rustlib/$target" ]; then
    echo "error: the Rust standard library for $target is not installed; run:" >&2
    echo "         rustup target add $target" >&2
    missing=1
fi
if [ "$missing" -ne 0 ]; then
    exit 1
fi

# The `python-version:` the Rust workflow's jobs set up for PyO3; every job
# must name the same one, or which Python CI checks against is ambiguous.
python_version=$(sed -n 's/^[[:space:]]*python-version:[[:space:]]*"\{0,1\}\([0-9][0-9.]*\)"\{0,1\}[[:space:]]*$/\1/p' "$workflow" | sort -u)
if [ -z "$python_version" ] || [ "$(printf '%s\n' "$python_version" | wc -l)" -ne 1 ]; then
    echo "error: expected one python-version across $workflow, found: '${python_version}'" >&2
    exit 1
fi

echo "cross-lint: $target: clippy (PyO3 against Python $python_version)"
PYO3_CROSS_PYTHON_VERSION="$python_version" \
    cargo-zigbuild clippy --locked --target "$target" "$@"
echo "cross-lint: $target Clippy clean"
