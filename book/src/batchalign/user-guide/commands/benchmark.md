# benchmark

**Status:** Current
**Last updated:** 2026-11-05 14:17 EST

Transcribe audio via ASR and evaluate word error rate (WER) against gold
`.cha` transcripts in the same directory. A composite command that runs
`transcribe` followed by `compare` internally.

Outputs per audio file:

1. A hypothesis `.cha` transcript
2. A `.compare.csv` with WER metrics

---

With a hosted recognizer (Rev.AI, Tencent or Aliyun), the server counts the
recordings and their hours of audio before the first file starts and prints
one note, as [`transcribe`](transcribe.md#what-a-paid-engine-will-cost)
does. See [Paid-Work Notice](../../developer/paid-work-notice.md).

## Quick start

```bash
# Benchmark a directory of audio files against gold .cha companions
batchalign3 benchmark input/ -o output/ --lang eng

# Use a specific ASR engine
batchalign3 benchmark input/ -o output/ --lang eng --asr-engine whisper

# Use the remote server
batchalign3 --server http://your-server:8001 benchmark input/ -o output/ --lang eng
```

---

## Pipeline

```mermaid
flowchart TD
    start([benchmark invoked]) --> resolve[Resolve audio file + companion gold .cha]
    resolve --> transcribe[Rust transcribe workflow\nProduce hypothesis CHAT]
    transcribe --> compare[Rust compare workflow\nDP alignment + WER metrics]
    compare --> output[Write hypothesis .cha + .compare.csv]
    output --> done([Output results])
```

---

## Options

### Path options

| Option | Meaning |
| --- | --- |
| `PATHS...` | Input audio files (`.mp3`, `.mp4`, `.wav`) or directories |
| `-o`, `--output DIR` | Output directory |
| `--overwrite` | Replace existing benchmark results (`.cha` and CSV) beside the recording. Without it, and without `-o DIR`, an existing result is refused before anything is submitted, naming the file. |

### benchmark options

| Option | Default | Meaning |
| --- | --- | --- |
| `--lang CODE` | `eng` | 3-letter ISO language code |
| `--num-speakers N` | `2` | Number of speakers. No short flag; `-n` was removed 2026-08-19. |
| `--asr-engine NAME` | `rev` | ASR engine. `--help` prints the list, which is generated from the engine set. |
| `--asr-engine-custom NAME` |: | **Deprecated alias for `--asr-engine`**, still honoured, hidden from `--help`. |
| `--wor` / `--nowor` | `--nowor` | Include or suppress the `%wor` tier in the hypothesis output |
| `--bank NAME` |: | Server media bank name from `server.yaml` `media_mappings` (server-backed runs only) |
| `--subdir PATH` |: | Subdirectory under the selected `--bank` to scope the run |

---

## Gold file convention

For each audio file `FILE.mp3`, the gold companion must be `FILE.cha` in the
**same directory**. If the gold file is missing, the audio file is reported as
failed.

**Pass only the audio.** The gold transcript is found for you, by taking each
recording's own path and replacing the extension, so it is not an input you
submit. Handing a `.cha` file to `benchmark` as a source is refused when the
job is submitted, with a message naming the file:

```text
command 'benchmark' takes media recordings as its sources, but "session.cha" is a CHAT transcript. Submit only the recording; benchmark finds each recording's gold transcript beside it by replacing the extension, so the gold must not be passed as an input.
```

This refusal is specific to `benchmark`, because benchmark is the command that
derives a gold companion from each source. It does not apply to `transcribe`,
`opensmile`, `avqi` or `diarize`.

This used to be accepted. Every submitted source became a recording to
transcribe, so the transcript became a work unit whose "audio" was the
transcript and whose gold was itself, and it was passed to ffmpeg to be decoded
as a recording. Pointing `benchmark` at a directory is unaffected: directory
expansion selects media by extension and never picks up the golds.

---

## What gets created

- `FILE.cha`: hypothesis transcript produced by ASR
- `FILE.compare.csv`: WER metrics: aggregate row, per-POS breakdown, and
  substitution-paired WER with scores by language
  ([reference](../../reference/benchmarks.md#scoring-by-language))

The hypothesis `.cha` contains a main-annotated view (unlike `compare`, which
outputs the projected reference). The `%xsrep` and `%xsmor` tiers are
injected on the hypothesis utterances showing how the hypothesis deviates from
the gold.

The file is reported complete only after both the CHAT transcript and metrics
sidecar have been written successfully, including their staged copies for
download. A write failure reports that file as failed; it does not rerun ASR.
Some partial files may remain after failure, so their presence alone does not
establish successful completion.

---

## Gotchas

**`benchmark` prefers the local daemon** when `auto_daemon` is enabled. Use
explicit `--server` to override.

**Gold files are not passed through the network** with `--server`. The server
must be able to find the gold `.cha` files on its own visible filesystem
alongside the audio.

---

## Related documentation

- [Benchmarks](../../reference/benchmarks.md), WER metrics and evaluation methodology
- [compare](compare.md), standalone transcript comparison
- [transcribe](transcribe.md), ASR transcription pipeline
- [Command I/O: benchmark](../../reference/command-io.md#9-benchmark), I/O patterns
- [Command Flowcharts: benchmark](../../architecture/command-flowcharts.md#benchmark), full architecture flowchart
