# CHAT Dependent Tier Handling by Command

**Status:** Current
**Last updated:** 2026-05-20 01:14 EDT

Each command reads and writes different dependent tiers (`%mor`, `%gra`, `%wor`, `%xtra`).
This determines which parse mode is used at pipeline entry.

## Parse modes

Chatter 0.35 removed the lenient parse BA3 used to edit from. A
whole-file parse that recovered from an error yields a read-only model,
which no BA3 command edits or writes. Input is admitted one of two ways:

- **Error-free admission** (`parse_strict`, `ErrorFreeChatFile::admit`):
  refuses the file on any parse error, which is reported to the user.
- **Replacing-tiers admission** (Chatter's `admit_replacing_tiers`): for a
  command that regenerates a tier (`%mor`/`%gra` for `morphotag`, `%wor`
  timing for `align`), a malformed copy of exactly that tier does not
  refuse the file, because the command replaces it. Every other error
  still refuses.

## Where each admission is used

| Location | Admission | Why |
|----------|-----------|-----|
| `morphotag`, `align` input | Replacing tiers | The tier being regenerated may be stale or malformed |
| Other commands' input | Error-free, then validation | Nothing is regenerated; the input must be valid |
| Every command's output | Construction validation | Nothing invalid is written |

## Per-command tier handling

| Command | Reads Dep Tiers | Writes Dep Tiers | Notes |
|---------|----------------|-----------------|-------|
| morphotag | None (clears %mor first) | %mor, %gra | `clear_morphosyntax()` empties `%mor` in place before processing; injection replaces `%gra` |
| align | %wor (for UTR) | %wor | Regenerates timing from scratch |
| translate | None | %xtra | Adds translation tier |
| utseg | None | (restructures utterances) | Splits/merges utterance boundaries |
| transcribe | N/A (generates from audio) | All | Creates fresh CHAT |
| opensmile | N/A (media only) | N/A (CSV output) | Analysis only |

## Why morphotag clears before processing

The Rust `collect_payloads()` function
(`crates/batchalign-transform/src/morphosyntax/payload.rs:135`) skips
utterances that already have a `%mor` tier (optimization for cache
injection). Without clearing first, files with existing `%mor` would
be silently round-tripped unchanged. Calling the Rust function
`clear_morphosyntax`
(`crates/batchalign-transform/src/morphosyntax/payload.rs:333`) at the
top of `process_morphosyntax()`
(`crates/batchalign/src/morphosyntax/mod.rs:64`) ensures all
utterances are reprocessed. Cache hits still work, the cache lookup
happens *after* clearing but *before* Stanza runs.
