#!/usr/bin/env bash
# Run a command with no model weights available and no way to download any.
#
# CI never downloads models (maintainer ruling, 2026-12-09: "GitHub CI
# shouldn't be downloading models"). CI's test runs go through this wrapper,
# and so does the local gate's run of the same make targets, so a test that
# reaches for weights fails on a development machine exactly as on a runner,
# naming the model it wanted. Tests that need weights run only in the local
# gate, never under this wrapper; the book's testing chapter lists where.
#
#   scripts/no-model-downloads.sh cargo test -p batchalign --test cli_integration_suite
#
# What it does:
# - Model libraries (Hugging Face, Transformers, Stanza, Torch, the Whisper
#   model file) point at one empty temporary directory, and the Hugging Face
#   hub is told it is offline.
# - Outbound HTTP(S) goes to a closed local port; loopback stays direct, so
#   tests can talk to their own local servers.
# - Cargo is offline. When the command is `cargo`, crates are fetched first
#   (`cargo fetch --locked`), with the network still open.
# - BATCHALIGN_NO_MODEL_DOWNLOADS=1 marks the run as sealed. `xtask
#   test-targets run` and pytest under CI refuse to run without it, so a CI
#   test command that skips this wrapper fails instead of downloading.
# - Afterwards, if anything was written into the empty model directories, a
#   library found a way past the seal; the run fails and names the files.
set -euo pipefail

if [[ $# -eq 0 ]]; then
    echo "usage: $0 <command> [args...]" >&2
    exit 2
fi

cold="$(mktemp -d "${TMPDIR:-/tmp}/no-model-downloads.XXXXXX")"
trap 'rm -rf "$cold"' EXIT

if [[ "$1" == cargo ]]; then
    cargo fetch --locked
fi

# Port 9 (discard) is closed on a developer machine and a runner alike, so a
# download fails at once instead of hanging.
dead_proxy="http://127.0.0.1:9"
whisper_model="$cold/whisper-rs-model-absent.bin"

status=0
env \
    BATCHALIGN_NO_MODEL_DOWNLOADS=1 \
    HF_HOME="$cold/hf" \
    HF_HUB_CACHE="$cold/hf/hub" \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    STANZA_RESOURCES_DIR="$cold/stanza" \
    TORCH_HOME="$cold/torch" \
    XDG_CACHE_HOME="$cold/xdg" \
    BATCHALIGN_WHISPER_RS_MODEL="$whisper_model" \
    HTTP_PROXY="$dead_proxy" HTTPS_PROXY="$dead_proxy" \
    http_proxy="$dead_proxy" https_proxy="$dead_proxy" \
    NO_PROXY="localhost,127.0.0.1,::1" no_proxy="localhost,127.0.0.1,::1" \
    CARGO_NET_OFFLINE=true \
    "$@" || status=$?

# The model directories started empty and nothing was allowed to fill them.
# XDG_CACHE_HOME is not checked: tools such as uv keep ordinary caches there.
leaked="$(find "$cold/hf" "$cold/stanza" "$cold/torch" "$whisper_model" -type f 2>/dev/null || true)"
if [[ -n "$leaked" ]]; then
    echo "no-model-downloads: files were written where models live, so something downloaded past the seal:" >&2
    echo "$leaked" >&2
    exit 1
fi
exit "$status"
