# Batchalign Command I/O Parity: Local CLI vs Server

**Status:** Current
**Last updated:** {{git-dates:page}}

This document describes the input/output flow for every batchalign command,
comparing direct local CLI execution with the server-based (`--server`)
dispatch.
For implementation details, treat the command declarations in
`crates/batchalign/src/recipe_runner/catalog.rs` plus the owning orchestrator modules
(`compare.rs`, `benchmark.rs`, `transcribe/`, `fa/`, and `morphosyntax/`) as
the source of truth for command semantics. The CLI and runner layers should
stay thin.

For each command: what goes in, where it comes from, what gets written, and
whether files are mutated in place.

---

## Global Path Semantics

Most processing commands use shared `CommonOpts`:

```bash
batchalign3 <command> PATH [PATH ...] [-o OUTPUT_DIR] [--file-list FILE] [--in-place]
```

- Inputs can be files and/or directories.
- `-o/--output` omitted means direct-write behavior for mutating commands.
- `--file-list` is its own input mode: the file's contents become the input path set.
  Relative entries resolve against the list file's directory, directory entries
  expand like positional directories, duplicates collapse to their first
  occurrence, and it cannot be combined with positional paths.
- `--in-place` is available on commands that use `CommonOpts`.

Exceptions:

- `batchalign3 opensmile INPUT_DIR OUTPUT_DIR`
- `batchalign3 avqi INPUT_DIR OUTPUT_DIR`

For legacy readability, the tables below still use `IN_DIR`/`OUT_DIR` shorthand.
Interpret `IN_DIR` as "input path set" in current CLI usage.

When you are adding a new command or changing an existing one, remember the
current architecture split:

- CLI args live in `crates/batchalign`
- command metadata and recipes are declared in
  `crates/batchalign/src/recipe_runner/catalog.rs`; family execution lives in
  `execution/` and `runner/dispatch/`
- shared command-shape metadata lives in
  `crates/batchalign/src/recipe_runner/command_spec.rs`
- reusable text-batch helper types live in
  `crates/batchalign/src/text_batch.rs`
- job lifecycle / queueing live in `crates/batchalign/src/runner/`
- output materialization belongs with the owning command or orchestrator module

When output resolves to the same path as input, mutating commands overwrite the
original `.cha` file (no automatic backup). The overwrite is atomic: the new
text is written to a uniquely named temporary file beside the original,
synced to disk, and renamed over it (`atomic_file::write_text_artifact`, on
the daemon's write and on the CLI's copy-back alike), so a crash, a kill or a
full disk mid-write leaves the original whole rather than truncated. CSV
sidecars and evidence documents are written the same way. An original that
is a symlink is written through, so the file it names changes and the link
stays a link.

Server writers admit each pending file against its declared input and associate
the catalog's output layout with that same source. They carry the selected
destinations into the write. A mismatched internal source or layout produces a
planning failure before output publication. Successful per-file completion
uses the original input name retained by the writer's receipt. Paths mode
requires both requested and staged copies before success is recorded. See the
[output ownership graph](../architecture/server-architecture.md#source-bound-output-layouts).

For generation commands such as `transcribe` and `benchmark`, omitting `-o` or
passing `--in-place` still creates new output files next to the source media; it
does not rewrite the media input. Because such a result is not the input, an
existing file at its destination (an earlier `<media>.cha`, `.turns.json` or
`.compare.csv`) is never replaced silently: admission decides each
destination once, before anything is submitted, as fresh, a rewrite of the
submitted source (the in-place commands above), or a replacement under an
authority. The two authorities are `--overwrite` on the command line and an
explicit `-o DIR` (results were asked for under that directory). Without
either, the invocation is refused naming the file and both remedies, and no
job, provider call or model run happens for a file that would not be written
(`ResultDestinations::admit` in `crates/batchalign/src/cli/output.rs`).

### Submission retry semantics

Every command eventually reaches the server via `POST /jobs`. The CLI's
`BatchalignClient::submit_job` retries transient connect/timeout failures
with exponential backoff (3 attempts, starting at 2.0 s with jitter) and
**never retries HTTP 4xx/5xx responses**: those are deterministic server
rejections (validation error, conflict, payload too large, panic). This
retry contract is shared by every command in the tables below; it is not
command-specific. See
[Submit-path retries](../architecture/observability.md#submit-path-retries)
for the sequence diagram. The retry is load-bearing because the
local daemon has a brief accept-gap window during job finalization
when a fresh submission can transiently get `Connection refused`.

---

## Command Reference

### 1. align

**Purpose:** Add word-level and utterance-level time alignment to existing
CHAT transcripts by running forced alignment against the corresponding audio.

Word-timing completion describes durable `%wor` intervals, not working
main-tier `Word.inline_bullet` fields. Without `%wor`, those fields do not
certify word coverage: the output is diagnosed with its untimed-word account
even if internal alignment evidence contains timings. Utterance bullets are
not individual word intervals. This does not override `--nowor` or change the
inherited `Options CA` suppression; see [CHAT options](chat-options.md).

Later transforms must preserve the admitted lexical/timing projection. One
that changes it is refused before writing, rather than publishing stale
completion diagnostics. This is a tool-side output refusal, not a declaration
that the submitted CHAT was invalid.

| Aspect | Local CLI | Explicit remote `--server` |
|--------|-----------|---------------------|
| **Input files** | `.cha` files in `IN_DIR` | `.cha` content sent over HTTP |
| **Input media** | The recording named like the transcript (which CHAT requires its `@Media:` name to equal), found adjacent to `.cha` or via `--media-dir` | Server resolves the same name against its own visible filesystem (`media_roots`, `media_mappings`, or `--media-dir`) |
| **Accepted input** | A `@Media:` header is required: `name, audio` or `name, video`, timed or not, or with `, unlinked` and untimed; see [What align accepts](forced-alignment.md#what-align-accepts) | Same |
| **Extensions filter** | `["cha"]` | Same |
| **Output** | `.cha` with `%wor` timing line, word `time` fields populated | Same `.cha` returned to the client, which writes it to the requested output path |
| **Mutation** | If `OUT_DIR = IN_DIR`: overwrites original `.cha` in place. Media files untouched. | Same |
| **Key options** | `--utr-engine`, `--utr-strategy`, `--fa-engine`, `--word-gaps`, `--pauses`, `--wor/--nowor` (default `--wor`), `--override-media-cache` | All passed through typed command options |

**What changes in the `.cha`:** `%wor` tier added/updated with word-level
timestamps. Utterance-level bullet times (`\x15start_end\x15`) updated.
`, unlinked` is removed from `@Media:` once the file carries timing; align
never writes a `@Media:` header that was not there. Existing `%mor`, `%gra` tiers preserved. An
utterance marked `[+ diary]` is not speech in the recording: it gets no word
timing, and no bullet unless `--main-bullets keep` or `exact` keeps its given
one, and it is listed as an exclusion (`not_in_recording`), which is
information and never makes the file diagnosed
(see [Utterances not in the recording](forced-alignment.md#utterances-not-in-the-recording)). Media
file is read but never modified.

**Non-matching files:** For directory inputs, the current Rust CLI copies
non-`.cha` files and dummy CHAT files from `IN_DIR` to `OUT_DIR` before
submitting matching files, in both explicit-server content mode and local
paths-mode preparation. Input-directory provenance records
(`PROVENANCE.json`, `*.provenance.json`) are the one exception and are never
copied through; see [Non-Matching File Handling](#non-matching-file-handling)
below.

---

### 2. transcribe

**Purpose:** Create a new CHAT transcript from audio files via ASR.

| Aspect | Local CLI / direct host | Explicit remote `--server` |
|--------|--------------------------|-----------------------------|
| **Input files** | `.mp3`, `.mp4`, `.wav` files in `IN_DIR` | Media filenames only; the server must resolve the audio on its own filesystem |
| **Extensions filter** | `["mp3", "mp4", "wav"]` | Same |
| **Output** | New `.cha` files (audio extension replaced: `foo.wav` → `foo.cha`) | Same `.cha` files returned to the client, which writes them locally |
| **Mutation** | **Never mutates input.** Creates new `.cha` files in `OUT_DIR`. Original audio untouched. If `OUT_DIR = IN_DIR`, the new `.cha` appears alongside the audio. | Same |
| **Key options** | `--asr-engine`, `--diarization`, `--speaker-engine`, `--wor/--nowor` (default `--nowor`: the written file omits `%wor`, which the run still uses), `--merge-abbrev`, `--lang`, `--num-speakers`, `--speaker-roster`, `--batch-size` | Same |

**Current routing note (Rust CLI):** when `auto_daemon` is enabled (the
default), `transcribe`-family commands try the local daemon first. Explicit
remote `--server` remains the fallback when that daemon path is disabled or
unavailable.

**What gets created:** A new `.cha` file per audio file. Contains `@Comment`
line with Batchalign version and ASR engine name, `@Languages`, `@Participants`,
`@ID`, and utterance lines with timing. No `%mor`/`%gra` tiers unless
`--morphotag` is given; then every utterance carries them, except that in a
transcript written `diagnosed` the utterances its findings are confined to are
left untagged (and unsegmented), and the file lists them as `stage_held_out`.

When both `--diarization enabled` and `--debug-dir PATH` are supplied, BA3
also writes `<audio-stem>.turns.json` under that server-side debug
directory. It contains the exact dedicated turns used for word projection,
uses the same `PAR` coordinate system as CHAT, and records the selected speaker
backend. An enabled write failure fails the file rather than silently losing
the requested evidence.

**Segmentation note:** speaker attribution and utterance segmentation are
separate. With Rev.AI, BA3 uses the provider's speaker labels even without
`--diarize`, but it still re-segments the transcript into utterances. For
English, Mandarin, and Cantonese, BA3 uses dedicated utterance-boundary models
before CHAT assembly; for other languages, BA3 uses the later `utseg` stage.

**Rev.AI `--lang auto` note:** `--lang auto` is not always equivalent to
explicit `--lang eng`, even when the final transcript is treated as English.
There are two internal paths:

1. **Language ID succeeds before transcript submission**: BA3 resolves the
   request to English up front, and the Rev request path matches explicit
   `--lang eng`.
2. **Language ID fails or returns an unmapped code**: BA3 submits a true Rev
   auto request. Later stages may still resolve the resulting transcript to
   English for segmentation and CHAT headers, but provider-side request options
   differ from explicit English.

This distinction matters because provider punctuation, diarization, and turn
boundaries can differ across those two request paths.

**Note on hidden BA2 aliases:** Hidden compatibility flags such as `--diarize`,
`--whisper`, and `--rev` still parse, but they are migration shims. Public docs
should prefer `--diarization` and `--asr-engine`.

### 3. transcribe_s (transcribe --diarize)

Identical to `transcribe` above, except the pipeline may run a dedicated
speaker diarization stage when separate diarization is needed. The default is
pyannoteAI Precision-3; `--speaker-engine pyannote` selects the local
alternative. Output
`.cha` files have multiple `@Participants` and speaker-attributed utterances.
Not a separate CLI command, triggered by `batchalign3 transcribe --diarize`.

**When to use:** This path is primarily for Whisper-based transcription
(`--asr-engine whisper`, `whisper_hub`, `whisper_rs`), where the ASR engine does
not return speaker labels. For Rev.AI (the default engine), speaker labels are
already present in the ASR response and are always applied without
`--diarize`, so the normal Rev.AI path already produces speaker-attributed
output. When `--diarize` is explicitly requested, BA3 ignores Rev's speaker
projection, projects the dedicated segments onto timed ASR words, splits chunks
at speaker changes, and only then runs utterance segmentation and CHAT
assembly. Utterance segmentation remains a distinct model stage, but it now
receives speaker-safe chunks.

**BA2 comparison note:** BA2's CLI/pipeline wiring for `transcribe_s` is
`asr,speaker`, and its speaker processor relabels already built utterances from
Pyannote segments. BA3 deliberately improves this integration by applying
speaker evidence before utterance segmentation, where it can preserve a real
speaker boundary instead of assigning one label to a mixed-speaker utterance.

---

### 4. morphotag

**Purpose:** Add morphosyntactic analysis (`%mor` and `%gra` tiers) to
existing CHAT transcripts.

| Aspect | Local CLI | Server (`--server`) |
|--------|-----------|---------------------|
| **Input files** | `.cha` files in `IN_DIR` | `.cha` content sent as text |
| **Extensions filter** | `["cha"]` | Same |
| **Output** | `.cha` with `%mor` and `%gra` tiers added/replaced | Same `.cha` returned as text |
| **Mutation** | If `OUT_DIR = IN_DIR`: **overwrites original `.cha` in place**. | Same |
| **Key options** | `--retokenize`, `--skipmultilang`, `--lexicon <CSV>`, `--override-media-cache` | All passed. Lexicon CSV is read on the client and injected into typed command options before submission. |

**What changes in the `.cha`:** `%mor` tier added/replaced with POS tags and
lemmas. `%gra` tier added/replaced with dependency relations. Main tier text
may be retokenized if `--retokenize` is set. Special `%mor` notation
(`@Options: dummy`) is auto-detected and preserved.

**No media involved.** This is a text-only operation.

---

### 5. utseg

**Purpose:** Segment a transcript into utterances using the TalkBank
utterance-boundary model pinned for the language.

| Aspect | Local CLI | Server (`--server`) |
|--------|-----------|---------------------|
| **Input files** | `.cha` files in `IN_DIR` | `.cha` content sent as text |
| **Extensions filter** | `["cha"]` | Same |
| **Output** | `.cha` with utterance boundaries recomputed | Same |
| **Mutation** | If `OUT_DIR = IN_DIR`: **overwrites original `.cha` in place**. | Same |
| **Key options** | `--lang`, `--num-speakers`, `--utseg-fallback-stanza` | All passed |

**What changes in the `.cha`:** Utterance boundaries (`*SPK:` lines) are
recomputed. Existing `%mor`/`%gra` tiers may be invalidated (would need
re-running morphotag afterwards).

**The segmenter is decided from the language alone, before any work is
dispatched.** A language the manifest pins a boundary model for takes that
model. Stanza constituency parsing is the legacy fallback and is opt-in:
`--utseg-fallback-stanza` authorizes it (`"utseg_fallback": true` in a job
request's options), and without it a language with no boundary model is
refused at submission, naming the language and both spellings of the opt-in,
rather than being segmented by a substitute nobody asked for.

**No media involved.**

---

### 6. translate

**Purpose:** Add English translations to non-English transcripts.

| Aspect | Local CLI | Server (`--server`) |
|--------|-----------|---------------------|
| **Input files** | `.cha` files in `IN_DIR` | `.cha` content sent as text |
| **Extensions filter** | `["cha"]` | Same |
| **Output** | `.cha` with translation tiers | Same |
| **Mutation** | If `OUT_DIR = IN_DIR`: **overwrites original `.cha` in place**. | Same |
| **Key options** | none | |

**What changes in the `.cha`:** Translation tier added to each utterance.

**No media involved.**

---

### 7. coref

**Purpose:** Add coreference annotations to transcripts.

| Aspect | Local CLI | Server (`--server`) |
|--------|-----------|---------------------|
| **Input files** | `.cha` files in `IN_DIR` | `.cha` content sent as text |
| **Extensions filter** | `["cha"]` | Same |
| **Output** | `.cha` with coreference annotations | Same |
| **Mutation** | If `OUT_DIR = IN_DIR`: **overwrites original `.cha` in place**. | Same |
| **Key options** | none | |

**No media involved.**

---

### 8. compare

**Purpose:** Compare CHAT transcripts against gold-standard references to compute
word error rate (WER and cWER) and inject per-utterance comparison annotations.

| Aspect | Local CLI | Server (`--server`) |
|--------|-----------|---------------------|
| **Input files** | `.cha` files in `IN_DIR` | `.cha` content sent as text |
| **Gold files** | `FILE.gold.cha` in same directory as `FILE.cha` | Gold files sent alongside main files, or read from server filesystem in paths mode |
| **Extensions filter** | `["cha"]` | Same |
| **Output** | `.cha` with `%xsrep` / `%xsmor` tiers + `.compare.csv` metrics | Same, client writes both files to `OUT_DIR` |
| **Mutation** | If `OUT_DIR = IN_DIR`: **overwrites original `.cha` in place**. Gold files are never modified. | Same |
| **Key options** | `--lang`, `--override-media-cache` | All passed through typed command options |

**What changes in the `.cha`:** The released output is the projected
gold/reference transcript written at the main file's output path. BA3
morphotags the main transcript, keeps the gold transcript raw during artifact
construction, projects structurally safe `%mor` / `%gra` / `%wor` information
onto the gold AST, and injects `%xsrep` / `%xsmor` on that projected reference
output. `%xsrep` uses `word`, `+word`, and `-word`; `%xsmor` mirrors the same
alignment with POS tags such as `NOUN`, `+ADJ`, and `-?`. Those tiers are now
materialized from typed compare-tier models and lowered once at the final CHAT
serialization boundary.

**Additional output:** A companion `.compare.csv` file is written alongside each
`.cha` output with aggregate metrics (WER, cWER, accuracy,
match/insertion/deletion counts, total word counts) plus per-POS rows. See
[Benchmarks](benchmarks.md) for how to read WER against cWER, and for the
2026-07-30 accuracy change that makes older WER numbers non-comparable. The CSV is emitted from a typed
metrics table model via the Rust `csv` crate, not by assembling row strings by
hand.

**Gold file convention:** For each `FILE.cha`, the gold companion is
`FILE.gold.cha` in the same directory. Files ending in `.gold.cha` are
automatically skipped as inputs (they are companions). If no gold file is
found, the file is marked as failed with an error message.

**Pipeline:** pair main + gold → morphosyntax on main only → parse raw gold →
BA2-style per-gold-utterance local-window alignment → `ComparisonBundle`
(main view, gold view, structural word matches, metrics) → materialization. The
command-owned compare layer now models compare as a reference-projection
command rather than "just another per-file mutator." The semantic unit is the
comparison bundle, not a flat text rewrite.

**Output shapes:** compare can materialize more than one view of the same
comparison bundle. The released command now emits the projected reference view.
Benchmark-style flows can still materialize a main-annotated view internally.
The projection path works over the CHAT AST: exact structural matches can copy
`%mor` / `%gra` / `%wor`, while partial matches stay conservative instead of
reconstructing tiers from strings. Compare parity is semantic, the workflow
matches BA2 behavior without copying BA2's string/document shell.

**No media involved.** This is a text-only operation.

---

### 9. benchmark

**Purpose:** Run ASR and evaluate word accuracy against ground truth.

| Aspect | Local CLI | Explicit remote `--server` |
|--------|-----------|---------------------|
| **Input files** | `.mp3`, `.mp4`, `.wav` files in `IN_DIR` | Media filenames only; the server must resolve the audio on its own filesystem |
| **Extensions filter** | `["mp3", "mp4", "wav"]` | Same |
| **Output** | New `.cha` files with ASR output + eval metrics | Same files returned to the client, which writes them locally |
| **Mutation** | **Never mutates input.** Creates new `.cha` files. | Same |
| **Key options** | `--asr-engine`, `--lang`, `--num-speakers`, `--wor/--nowor` (default `--wor`) | All passed |

**Same I/O pattern as transcribe**: creates new `.cha` files with audio
extension renamed. Additionally includes evaluation metrics from comparing
ASR output against reference transcripts.

`benchmark` is a composite command: it runs transcribe first and then calls a
main-annotated compare path internally. It deliberately shares compare-side
internals, but it does **not** share compare's released projected-reference
contract. If you are changing benchmark behavior, look at the command-owned
Rust layer first rather than adding logic in CLI dispatch.

---

### 10. opensmile

**Purpose:** Extract acoustic features from audio files.

| Aspect | Local CLI | Explicit remote `--server` |
|--------|-----------|---------------------|
| **Input files** | `.mp3`, `.mp4`, `.wav` files in `INPUT_DIR` | Media filenames only; the server must resolve the audio on its own filesystem |
| **Extensions filter** | `["mp3", "mp4", "wav"]` | Same |
| **Output** | `.opensmile.csv` files (NOT `.cha`) | Same `.opensmile.csv` files returned to the client, which writes them locally |
| **Mutation** | **Never mutates input.** Creates new `.opensmile.csv` files in `OUT_DIR`. | Same |
| **Key options** | `--feature-set` (eGeMAPSv02, etc.), `--lang` | All passed |

**Special output:** This command produces non-CHAT output.

---

### 11. avqi

**Purpose:** Calculate Acoustic Voice Quality Index from paired `.cs`/`.sv`
audio files.

| Aspect | Local CLI | Explicit remote `--server` |
|--------|-----------|---------------------|
| **Input files** | Paired `.cs.*` and `.sv.*` audio files in input paths | Media filenames only; the server must resolve the partner files on its own filesystem |
| **Output** | `.avqi.txt` with metrics per file pair | Same `.avqi.txt` files returned to the client, which writes them locally |
| **Mutation** | **Never mutates input.** Creates new `.avqi.txt` files. | Same |

**Current routing note:** when `auto_daemon` is enabled (the default), `avqi`
prefers the local daemon and ignores explicit `--server`. Explicit remote
`--server` is only used when that daemon path is disabled or unavailable.

**Current syntax note:** `opensmile` and `avqi` do not use the shared `PATHS` /
`-o` command form. Their CLI syntax is positional:

```bash
batchalign3 opensmile INPUT_DIR OUTPUT_DIR
batchalign3 avqi INPUT_DIR OUTPUT_DIR
```

---

### 12. diarize

**Purpose:** Detect anonymous acoustic speaker turns without transcription or
CHAT mutation.

| Aspect | Local CLI | Explicit remote `--server` |
|--------|-----------|---------------------|
| **Input files** | `.mp3`, `.mp4`, `.wav` files in input paths | Media filenames only; the server must resolve the audio on its own filesystem |
| **Extensions filter** | `["mp3", "mp4", "wav"]` | Same |
| **Output** | One `<media-stem>.turns.json` file per input | Same JSON artifacts returned to the client, which writes them locally |
| **Mutation** | **Never mutates input.** Does not read or write CHAT. | Same |
| **Key options** | `--num-speakers`, `--speaker-engine`, `--lang` | Same |

The output identifies anonymous acoustic tracks (`PAR0`, `PAR1`, ...), not
semantic CHAT roles. Standalone `diarize` defaults to local Pyannote and can
explicitly select paid pyannoteAI Precision-3. Integrated
`transcribe --diarization enabled` is a separate product path whose dedicated
speaker backend defaults to paid pyannoteAI Precision-3. Both paths share the
same raw/derived speaker-evidence cache.

---

## Summary: Input Sources and Mutation Patterns

### Commands that mutate `.cha` files in place (when `OUT_DIR = IN_DIR`)

| Command | Input | What changes |
|---------|-------|--------------|
| **align** | Existing `.cha` + audio | Adds `%wor` tier, updates bullet times |
| **morphotag** | Existing `.cha` | Adds/replaces `%mor` + `%gra` tiers |
| **utseg** | Existing `.cha` | Recomputes utterance boundaries |
| **translate** | Existing `.cha` | Adds translation tier |
| **coref** | Existing `.cha` | Adds coreference annotations |
| **compare** | Existing `.cha` + gold `.cha` | Writes projected reference `.cha` with `%xsrep` / `%xsmor`, plus `.compare.csv` |

These commands read `.cha`, process the `Document`, and write the result
back. When `OUT_DIR = IN_DIR`, the original file is **overwritten**. The
audio files referenced by `align` are read but never modified.

### Commands that create new files (never mutate input)

| Command | Input | Output created |
|---------|-------|----------------|
| **transcribe** | Audio files (`.mp3`/`.mp4`/`.wav`) | New `.cha` files |
| **benchmark** | Audio files | New `.cha` files with eval metrics |
| **diarize** | Audio files | New `.turns.json` files |
| **opensmile** | Audio files | New `.opensmile.csv` files |
| **avqi** | Paired `.cs`/`.sv` audio | New `.avqi.txt` files |

These commands never touch the input files. The output always has a
different extension or name than the input.

---

## Server Dispatch: What Crosses the Network

The table below describes **explicit remote `--server`** (content mode). On
the local-daemon path the CLI uses paths mode and no file contents cross
the process boundary for any command listed here; see
[Submission Modes](#submission-modes-paths_modetrue-vs-paths_modefalse).

| Direction | Transcript-input commands (`morphotag`, `compare`, `align`, `speaker-identify`, ...) | Recording-input commands (`transcribe`, `transcribe_s`, `benchmark`, `opensmile`, `avqi`, `diarize`) |
|-----------|----------------------------------------------|----------------------------------------------------|
| **Client → Server** | Full `.cha` text (~2KB each) | Refused before any HTTP: no transport carries a recording to another host |
| **Server → Client** | Processed outputs returned over HTTP and written locally by the client | n/a |
| **Media** | Never transferred. For `align` and `speaker-identify` the execution host resolves the recording from its own `media_mappings` and `media_roots` | n/a |

Audio/video payload bytes **never** cross the network in the explicit server
path. A remote server runs only commands whose sources are transcripts, and
must already have a way to resolve any recording they need.

---

## Submission Modes: `paths_mode=true` vs `paths_mode=false`

Every `POST /jobs` from the CLI carries a `paths_mode` flag. The two modes
differ in what crosses the HTTP boundary and what the server reads from disk.

### Selection rule

```text
transport  = SharedFilesystem   if the server is the local daemon or a loopback --server origin
           = Content            otherwise, when the command's sources are transcripts
           = refused            otherwise, when the command's sources are recordings
paths_mode = (transport == SharedFilesystem)
```

- `ServerTarget::parse_explicit` in
  `crates/batchalign/src/cli/dispatch/single.rs` makes this decision once,
  when the `--server` origin is parsed, and the transport travels with the
  target as a typestate: nothing downstream re-decides it.
- The origin is loopback only for `localhost`, `127.0.0.1`, `::1` and their
  kin. A `--server http://<your-server>:8001` submission is remote even when
  the CLI runs on that server itself; use the loopback address there.
- What a command's inputs are is its `io_profile` (the `CommandIoProfile`
  field of its `CatalogEntry` in
  `crates/batchalign/src/recipe_runner/catalog.rs`): `Text` and
  `ResolvedAudio` are transcript-input, `MediaInput` is recording-input.

Paths mode is therefore strictly a **local, same-filesystem** routing mode.
Remote submissions use content mode, and only transcript-sourced commands
reach a remote server at all.

### Per-command paths_mode support

| Command | `io_profile` | Sources | Remote `--server` |
|---------|--------------|---------|-------------------|
| `align` | `ResolvedAudio` | Transcript; the execution host resolves the recording | Yes, as content; the server resolves the recording from its mappings and roots |
| `speaker-identify` | `ResolvedAudio` | Transcript; recording resolved as for `align` | Yes, as content |
| `transcribe` / `transcribe_s` | `MediaInput` | The recording | Refused |
| `benchmark` | `MediaInput` | The recording; its gold transcript is derived beside it | Refused |
| `diarize` | `MediaInput` | The recording | Refused |
| `avqi` | `MediaInput` | Paired `.cs`/`.sv` recordings | Refused |
| `opensmile` | `MediaInput` | The recording | Refused |
| `morphotag` | `Text` | Transcript | Yes, as content |
| `utseg` | `Text` | Transcript | Yes, as content |
| `translate` | `Text` | Transcript | Yes, as content |
| `coref` | `Text` | Transcript | Yes, as content |
| `compare` | `Text` | Main `.cha` plus its gold `.cha` | Yes, as content |

Every released command uses paths mode against a loopback server or the
local daemon.

Earlier in the project, only the five audio-first commands opted
in. Text-command local submissions were forced onto content mode, which
shipped full CHAT text in the request body. A single 500-file chunk of a
large corpus routinely exceeded `max_body_bytes_mb` (default 100 MB
previously, now 512 MB) and failed the whole chunk with
HTTP 413 Payload Too Large.
Extending paths-mode eligibility to the text commands (the `Text` profile)
is the **structural
fix**: on the local path, the request body no longer contains file
contents, so a 413 from a local submission is now unreachable. A remote
submission is split into jobs that each fit the server's limit (512 MiB by
default, reported on `/health`); see
[HTTP body limits](../developer/http-body-limits.md#the-client-splits-to-fit) and the troubleshooting
entry [`server returned 413: length limit exceeded`](../user-guide/troubleshooting.md#server-returned-413-length-limit-exceeded).

### Mode-by-mode detail

Before submission, the CLI admits one `ServerInputPlan` binding each canonical
source, its server identity and its output anchor. Command-owned output policies
derive the exact primary and sidecar destinations for both transports. Duplicate
server identities or colliding destinations (including media extension swaps
and existing symlink aliases) are usage errors; no job is submitted. Discovery
is read-only, and dummy/pass-through copies follow processing-plan admission.

The plan transfers its `ResultDestinations` capability to copy-back. A successful
result must match an admitted filename and content type; unknown results are
refused rather than placed by a fallback. Explicit `-o` roots every result once;
without `-o`, each source keeps its own parent, including mixed input roots.
Containment is rechecked against the filesystem when writing. This is a CLI
destination contract, not a substitute for command-specific CHAT admission.

| Direction | `paths_mode=true` (local daemon) | `paths_mode=false` (remote `--server`) |
|-----------|----------------------------------|----------------------------------------|
| **Request body** | `JobSubmission { paths_mode: true, source_paths, output_paths, before_paths, display_names, ... }`: path lists only (~KB) | `JobSubmission { paths_mode: false, files: [FilePayload { filename, content }], ... }`: full file bytes inline (can be 100+ MB) |
| **Admission** | Every `source_paths`, `output_paths` and `before_paths` entry, and `source_dir`, must be absolute and inside a folder of the server's `paths_mode_roots`; with none configured the job is refused at submission ([path provenance](../architecture/path-provenance.md#paths-mode-admission-by-configured-folders)) | File names must be plain relative names; no server-side paths are named |
| **Server read** | Runner opens each file's admitted source directly via `tokio::fs::read_to_string` (see `crates/batchalign/src/execution/text_io.rs`) | Runner reads the staged copy from `staging_dir/input/<filename>` that the POST handler wrote before returning 202 |
| **Server write** | Runner writes command-named artifacts under the admitted `output_paths[i]` parent; CLI copy-back uses those same destinations | Runner writes to `staging_dir/output/`; CLI copy-back uses the source-bound destination plan |
| **Body limit (`max_body_bytes_mb`)** | Not a factor, body is a path list | The CLI splits the submission into jobs that each fit; only a single transcript larger than the limit is refused |
| **Where `DirectHost` fits in** | `DirectHost` is a further optimization used when the CLI falls back to inline in-process execution (no HTTP). It uses the same `source_paths` / `output_paths` convention the local daemon uses, just without the HTTP hop, and admits any absolute path as the user's own process (`AllowedRoots::same_user`), with no folder list | n/a |

### Request/response sequence

```mermaid
sequenceDiagram
    autonumber
    participant CLI as "CLI dispatch<br/>(crates/batchalign/src/cli/dispatch/single.rs)"
    participant Gate as "Gate: ServerTarget::parse_explicit<br/>loopback origin? transcript sources?<br/>(single.rs)"
    participant Paths as "CLI paths builder<br/>(crates/batchalign/src/cli/dispatch/paths.rs)"
    participant Content as "CLI content builder<br/>(crates/batchalign/src/cli/dispatch/single.rs:140-201)"
    participant Srv as "POST /jobs handler<br/>(crates/batchalign/src/routes/jobs/mod.rs:161)"
    participant Runner as "Runner file read<br/>(crates/batchalign/src/execution/text_io.rs)"

    CLI->>Gate: choose mode for (command, url)
    alt Local daemon or loopback --server
        Gate-->>CLI: paths_mode = true
        CLI->>Paths: prepare_paths_submission(...)
        Paths-->>CLI: JobSubmission { paths_mode=true,<br/>source_paths=[...], output_paths=[...] }
        CLI->>Srv: POST /jobs (path lists only, ~KB)
        Srv-->>CLI: 202 Accepted { job_id }
        Srv->>Runner: dispatch job
        Runner->>Runner: read_to_string(source_paths[i])
        Runner->>Runner: write outputs to output_paths[i]
        CLI->>Srv: GET /jobs/{id}/results/<filename>
        Srv-->>CLI: result bytes (per file)
        Note over CLI,Runner: Copy-back uses the same admitted destinations;<br/>no second filename-derived layout.
    else Remote --server, transcript-sourced command
        Gate-->>CLI: paths_mode = false
        CLI->>Content: classify_files + FilePayload {filename, content}
        Content-->>CLI: JobSubmission { paths_mode=false,<br/>files=[FilePayload{..}], media_files=[..] }
        CLI->>Srv: POST /jobs (full file bytes inline)
        Srv->>Srv: stage files into staging_dir/input/
        Srv-->>CLI: 202 Accepted { job_id }
        Srv->>Runner: dispatch job
        Runner->>Runner: read staging_dir/input/<filename>
        Runner->>Runner: write staging_dir/output/<filename>
        CLI->>Srv: GET /jobs/{id}/results/<filename>
        Srv-->>CLI: result bytes (per file)
        Note over CLI,Srv: CLI writes each downloaded file<br/>into the caller's -o OUT_DIR.
    end
```

Diagram verified against:
`crates/batchalign/src/cli/dispatch/single.rs`,
`crates/batchalign/src/cli/dispatch/paths.rs`,
`crates/batchalign/src/cli/dispatch/mod.rs`,
`crates/batchalign/src/recipe_runner/command_spec.rs`,
`crates/batchalign/src/command_model/mod.rs`,
`crates/batchalign/src/routes/jobs/mod.rs`,
`crates/batchalign/src/execution/text_io.rs`.

### Inline (no-HTTP) fallback: `DirectHost`

When the CLI cannot reach or start any daemon, it falls back to inline
in-process execution via `DirectHost`. `DirectHost` reuses the same
`source_paths` / `output_paths` convention that `paths_mode=true` uses on
the wire, canonical filesystem paths are prepared once and handed to the
direct host. No HTTP hop, no staging directory, no body limit.

**Media resolution:** Same as local CLI: the direct host searches its own
filesystem (same machine, same paths) for a recording named like the
transcript, which CHAT requires to equal the `@Media` name (see
[File Name Matching](file-name-matching.md)).

---

## Non-Matching File Handling

**Current Rust CLI** (`crates/batchalign/src/cli/discover/`,
`crates/batchalign/src/cli/dispatch/single.rs`,
`crates/batchalign/src/cli/dispatch/paths.rs`):
- Files that don't match the command's extensions are copied from `IN_DIR` to
  `OUT_DIR` for directory inputs, **with one exception below.**
- Dummy CHAT files (`@Options: dummy`) are copied unchanged and are not
  submitted for processing.
- Matching files are sorted by size descending before submission to reduce
  straggler effects on long runs.

This means current single-server content mode and direct local paths mode are
closer than the older Python split: both preserve non-matching files and both
filter dummy CHAT locally.

**Exception: input-directory provenance records are never copied through.** A
non-matching file named `PROVENANCE.json` or `*.provenance.json` is not a
piece of session content, it is a record describing the *input* directory as
a whole (written by an upstream pipeline stage, for example). Copying it
unchanged into `OUT_DIR` would leave a provenance record in the output that
describes a different artifact than what the run actually produced there:
exactly the misattribution a provenance record exists to prevent. Every other
non-matching file (media alongside a `.cha` input, a README, anything else
the command does not consume) still passes through unchanged.

`copy_nonmatching` (`crates/batchalign/src/cli/discover/mod.rs`) makes this a
typed decision per file, `PassthroughDecision::CopiedThrough(_)` or
`PassthroughDecision::NotCopied(SkipReason::InputDirectoryRecord)`, and
returns a `PassthroughReport` naming every file it withheld; the CLI prints
one line per withheld file so the operator sees what did not travel through
and why.

---

## `--merge-abbrev` Is a Transcribe Option

`--merge-abbrev` collapses runs of single letters that spell a known
abbreviation (`F B I` becomes `FBI`). Only `transcribe` (and `transcribe_s`)
has it. The merge runs on the recognizer's words before the transcript is
built: speakers are already assigned, so letters of different speakers never
merge, and each letter still carries its recognized timing, so the merged
word is timed by the union of its letters' intervals. A run with an untimed
letter is kept as letters. When the merge ran, the output's provenance stamp
carries `merge_abbrev=true`. See
[transcribe](../user-guide/commands/transcribe.md#merging-spelled-out-abbreviations---merge-abbrev).

Every other command (`align`, `morphotag`, `utseg`, `translate`, `coref`,
`compare`, `benchmark`) refuses `--merge-abbrev` and `--no-merge-abbrev` at the
command line. Those commands accepted the flag until the merge moved onto the
recognizer's words; there it ran on the finished CHAT, where a merged word
could not be given truthful timing, and `align --merge-abbrev` refused to
write any file the merge changed, because the merge rewrote words the
alignment had admitted.

A job stored by an earlier server with `merge_abbrev` in its options still
loads. For transcribe the key keeps its meaning. For any other command it is
dropped when the server loads its job table: `false` (what every such job
stored by default) changes nothing, and any other value is logged as a
warning naming the job, its status and its command; the job does not merge.
A submission from a client built before the change is read the same way, with
the key ignored.

### `compare` and `benchmark` reached the output gate on 2026-09-07

Both write their primary CHAT output through the text writer rather than the
CHAT writer seam, and both ran a text transform over the finished text and
wrote its result, so nothing had judged what they put on disk. Their two
materializers build a `ChatFile` and now hand back the same typed proof every
other command uses.

Neither command admits its input at any validity level: the gold companion and
the ASR transcript are both parsed leniently and neither is checked against a
level. So neither is judged against a level on the way out either. What is
checked is PRESERVATION: the artifact is compared against a census of the
document it descends from, and it is refused only for what the command
destroyed, an utterance dropped or a terminator lost that the input had.

A file that fails reports

```text
compare post-validation failed (output must not lose what the input had): After compare: utterance by *PAR lost its terminator
```

as that file's error, with the other files in the job unaffected.

Operator-visible consequence: a document that arrives already missing a
terminator is still written, exactly as it always was. Between the gate landing
and 2026-09-07 it was not: the gate ran `validate_output`, whose terminator
check asks whether the document HAS terminators rather than whether this command
kept them, so a gold companion with one terminator-less non-CA utterance became
a hard failure with no output at all for a fault compare could not have caused.
A reference transcript carrying `@Options: CA` waives the terminator
requirement in either direction and was never affected.

---

## Parity Status

| Command | I/O parity | Options parity | Direct local path | Notes |
|---------|------------|----------------|-------------------|-------|
| align | Full | Full | Full | Media resolution differs (local path vs server lookup) but equivalent |
| transcribe | Full | Full | Full | The recording is the input: a loopback `--server` or the local daemon reads it by path; a `--server` on another host is refused before HTTP |
| transcribe_s | Full | Full | Full | Triggered by `--diarize`; follows the same local-daemon-vs-explicit-server rules as `transcribe` |
| morphotag | Full | Full | Full | Lexicon CSV read on client, sent as parsed dict |
| utseg | Full | Full | Full | |
| translate | Full | Full | Full | |
| coref | Full | Full | Full | |
| benchmark | Full | Full | Full | Prefers the local daemon when `auto_daemon` is enabled; explicit `--server` stays the fallback if the daemon path is unavailable |
| diarize | Full | Full | Full | Produces anonymous turns JSON; shares validated raw/derived speaker evidence with integrated transcription |
| opensmile | Full | Full | Full | Special CSV output handling on both sides |
| compare | Full | Full | Full | Gold file resolved locally or server-side |
| avqi | Full (local) | Full (local) | Full | Prefers the local daemon when `auto_daemon` is enabled; explicit `--server` stays the fallback if the daemon path is unavailable |
