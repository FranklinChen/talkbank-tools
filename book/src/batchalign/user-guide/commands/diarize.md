# diarize

**Status:** Current
**Last updated:** 2026-11-05 19:37 EST

Detect speaker turns in audio (speaker diarization) without transcribing.
Each input media file produces a speaker-turns JSON artifact naming which
anonymous voice track speaks during which media span. The output schema is
exactly what `chatter rediarize --turns` consumes, so the two commands
compose into a speaker-attribution repair pipeline: batchalign3 supplies
anonymous acoustic tracks, and chatter projects those tracks onto the
transcript. Neither command can infer that an anonymous track is the child,
mother, investigator, or another semantic CHAT role without additional role
evidence.

The standalone command defaults to the local TalkBank-pinned Pyannote
pipeline. Pass `--speaker-engine pyannote-ai` to use the paid pyannoteAI
Precision-3 service instead. This is not merely an alternate spelling of
`transcribe --diarization enabled`: the integrated transcription path defaults
to the paid pyannoteAI Precision-3 cloud service and applies its speaker
evidence before utterance segmentation and CHAT construction. Use standalone
`diarize` when you need reusable acoustic turns for an existing transcript;
use integrated transcription when creating a new transcript from audio.

These paths do not have the same segmentation contract. Integrated
transcription projects speaker evidence onto timed ASR words and splits
prepared speech chunks when the assigned track changes. By contrast,
`chatter rediarize` reattributes whole existing main-tier utterances; it does
not split an existing mixed-speaker utterance at its `%wor` boundaries.
`--contested-at SHARE` makes such mixed whole-turn evidence visible for review.
Utterances lacking a main-tier bullet or any overlapping diarizer turn are
retained and explicitly flagged. Neither a successful rewrite nor a contested
assignment certifies every word's speaker. Standalone `diarize` also has a
separate, explicit timed-CHAT splitting mode described below; it does not
change `chatter rediarize`'s whole-turn contract.

## Explicit timed-CHAT splitting

Pass `--speaker-map PAR0=CHI,PAR1=MOT` to select CHAT input and CHAT output.
Each target must already occur in the source's valid `@Participants`/`@ID`
declarations. Names, ages, roles and all other header facts remain unchanged.
The map is supplied by the caller, not inferred from voice or copied from the
first participant. Anonymous tracks use the same sorted model-label coordinates
as `.turns.json`; they are not numbered by first appearance. Inspect retained
turn evidence to establish the mapping. A corpus-wide mapping is appropriate
only when the caller has established that correspondence for each recording.

Every eligible lexical word must have a positive, lexically corroborated `%wor`
interval before inference starts. Each word is assigned to the mapped participant
with the largest positive union-held duration within that interval. Repeated
acoustic turns do not count twice. Exact ties, uncovered words, missing mappings
and boundaries inside indivisible annotated groups refuse output; no nearest
speaker or previous-speaker fallback fills the gap. Nonlexical utterances retain
their original speaker and are reported explicitly.

Speaker changes split the utterance into contiguous runs, including returns to
an earlier speaker. Child main-tier bullets come from their actual retained
word intervals, not subdivision of the parent's hull. Contributor free-text
annotations remain attached to the first child. Boundary-dependent analysis
tiers invalidated by partitioning are named in an output `@Comment` and must be
regenerated when needed. The final document undergoes complete typed construction
admission before writing; acoustic eligibility alone is not write permission.

---

## What pyannoteAI will cost

With `--speaker-engine pyannote-ai`, the server counts the recordings and
their hours of audio before the first file starts, and the progress display
prints one note, then continues without asking. pyannoteAI results are
saved and reused, but this count does not look them up, so the note says
"up to" and that saved results were not checked. The default local
`pyannote` prints nothing. See [Paid-Work Notice](../../developer/paid-work-notice.md).

## Quick start

```bash
# Turns JSON for every audio file in a directory (auto-detect speaker count).
# `--lang` is required: a code, or `auto`.
batchalign3 diarize recordings/ -o turns/ --lang eng

# One file, with a known speaker count
batchalign3 diarize session.mp3 -o turns/ --lang eng --num-speakers 2

# Explicitly use paid pyannoteAI Precision-3 (requires its API key)
batchalign3 diarize session.mp3 -o turns/ --lang eng --speaker-engine pyannote-ai

# Then repair a transcript's speaker attribution with chatter
chatter rediarize session.cha --turns turns/session.turns.json

# Split an existing completely word-timed transcript with declared identities
batchalign3 diarize session.cha -o corrected/ --lang eng --speaker-map PAR0=CHI,PAR1=MOT
```

---

## Pipeline

```mermaid
flowchart TD
    start([diarize invoked]) --> resolve[Resolve input media]
    resolve --> source[Admit exact inference-source bytes\nand versioned PCM-preparation recipe]
    source --> key[Hash source bytes + backend +\nspeaker-count semantics + model revision]
    key --> derived{Validated derived-turn cache}
    derived -->|hit| map
    derived -->|miss| raw{Validated raw-evidence cache}
    raw -->|hit| normalize[Versioned local normalization]
    raw -->|miss / forced refresh| pcm[Rust prepares canonical\nmono 16 kHz float32 PCM]
    pcm --> backend{--speaker-engine}
    backend -->|pyannote default| local["execute_v2(task='speaker')\nlocal TalkBank-pinned Pyannote"]
    backend -->|pyannote-ai| cloud["execute_v2(task='speaker')\npaid pyannoteAI Precision-3"]
    local --> commit[Validate + durably commit raw evidence]
    cloud --> commit
    commit --> normalize
    normalize --> map[Map diarizer labels to anonymous tracks\nsorted labels → PAR0..PARn]
    map --> output([Write .turns.json per input])
```

---

## Options

| Option | Default | Meaning |
| --- | --- | --- |
| `PATHS...` | | Media files/directories without a mapping; CHAT files/directories with `--speaker-map` |
| `-o, --output DIR` | | Output directory for `.turns.json` artifacts or mapped CHAT |
| `--overwrite` | off | Replace an existing `.turns.json` beside the recording. Without it, and without `-o DIR`, an existing artifact is refused before anything is submitted, naming the file. `--speaker-map` rewrites the transcript it was given and needs no authority. |
| `--speaker-map MAP` | absent | Select timed-CHAT splitting with explicit `PAR0=CHI,PAR1=MOT` mappings to existing participants |
| `--num-speakers N` | auto-detect | Expected speaker count, 2 or more. Omit unless known: auto-detection is the point of the engine. A count of 1 is refused when the arguments are parsed |
| `--speaker-engine {pyannote,pyannote-ai,pyannote-ai-precision-2}` | `pyannote` | Local TalkBank Pyannote, or paid pyannoteAI Precision-3 (`pyannote-ai`) or Precision-2 |
| `--lang CODE\|auto` | required | 3-letter ISO 639-3 code, or `auto`, for worker-pool selection only; diarization itself is language-independent. There is no default: the language is recorded in the job and must be the one the operator chose, so an invocation without `--lang` is refused before anything is submitted. A code-switched pair is refused here; it belongs to `transcribe`. |

---

## Output format

For input `session.mp3`, the artifact is `session.turns.json`:

```json
{
  "source": "batchalign3:pyannote",
  "turns": [
    { "start_ms": 1887, "end_ms": 2039, "track": "PAR0" },
    { "start_ms": 2039, "end_ms": 4672, "track": "PAR1" }
  ]
}
```

Track codes (`PAR0`..`PARn`) are **anonymous acoustic identities**, not
CHAT roles. `PAR0` is not "the target participant", and it is not
necessarily the first voice heard either: diarizer-native labels are mapped
to track codes deterministically by sorting the distinct labels lexically
into `PAR0..PARn`, so re-running the same audio yields the same assignment
whatever order the provider returned its turns in. Each recording is
diarized on its own, with no speaker identity carried between recordings,
so `PAR0` in one file and `PAR0` in another need not be the same person even
when a corpus has fixed participants. Track-to-tier projection happens
downstream in `chatter rediarize`; semantic role assignment remains a
separate step, for example `chatter speaker-id` using additional evidence or
adjudication, or `batchalign3 speaker-identify` scoring each track against
voices enrolled from the same recording.

The command does not run ASR and does not modify a CHAT file. The later
`chatter rediarize` step uses interval overlap to assign existing transcript
material to acoustic tracks; it does not turn anonymous tracks into known
participant roles by itself.

---

## Local model download: today's truth, including a gated dependency

Standalone `diarize` runs the open-source `pyannote.audio` pipeline locally,
and pins three artifacts by exact Hugging Face commit in its release
manifest: the pipeline config (`talkbank/dia-fork`), the segmentation model
(`talkbank/seg-fork-3.0`), and the speaker-embedding model
(`hbredin/wespeaker-voxceleb-resnet34-LM`). All three repositories are public
and ungated, and "pinned" is literal: a later update to a repository's
default branch does not silently change a released BA3 runtime or reuse
evidence produced by another model graph.

**A fourth, UNPINNED dependency is fetched anonymously behind those three,
and it is currently gated.** `pyannote.audio`'s `SpeakerDiarization` pipeline
class unconditionally loads a PLDA calibration artifact during construction,
regardless of which clustering algorithm the pinned config selects; when the
config does not name a PLDA artifact of its own (ours does not), the class's
own default applies, and that default is the gated
`pyannote/speaker-diarization-community-1` repository. On a machine with no
accepted terms and no Hugging Face token, standalone `diarize` and
integrated `transcribe --speaker-engine pyannote` therefore fail on first
use with a "model access" error naming that repository.

**The fix is a Hugging Face token, in either of two places, checked in this
order:**

- `~/.batchalign.ini`, section `[auth]`, key `hf_token`:

  ```ini
  [auth]
  hf_token = <your Hugging Face token, after accepting the model's terms>
  ```

- Hugging Face's own resolution: the `HF_TOKEN` environment variable, or the
  token saved by running `hf auth login`.

Accepting the gated repository's terms at
<https://huggingface.co/pyannote/speaker-diarization-community-1> is required
regardless of which of the two the token comes from. An operator who instead
wants to avoid a Hugging Face account entirely should use
`--speaker-engine pyannote-ai` (below), which does not touch this
dependency.

This local model download must not be confused with the pyannoteAI API key.
That separate credential authorizes the paid pyannoteAI cloud service selected
by standalone `--speaker-engine pyannote-ai` and used by default in integrated
diarized transcription. It is not a Hugging Face token. BA3 reads it from
either place, in this order:

- the environment: `BATCHALIGN_PYANNOTE_API_KEY` (also accepted:
  `BATCHALIGN_PYANNOTE_KEY`, `PYANNOTE_API_KEY`);
- the configuration file `~/.batchalign.ini`, section `[diarize]`, key
  `engine.pyannote.key`:

```ini
[diarize]
engine.pyannote.key = <your pyannoteAI API key>
```

With the key in place, `batchalign3 diarize ... --speaker-engine pyannote-ai`
needs nothing further. That route neither touches the gated PLDA dependency
above nor sends audio anywhere but pyannoteAI's own service. See
[transcribe](transcribe.md) for the integrated cloud path.

An operator who changes the local engine to a different, gated custom
Hugging Face model must independently accept that model's terms and
authenticate as required by its publisher. That is not the released
default.

---

## Gotchas

**`diarize` prefers the local daemon** when `auto_daemon` is enabled, like
the other audio commands. Use `--no-server` for one-off in-process runs or
explicit `--server` to target a remote daemon.

**Auto-detect beats a wrong hint.** Passing `--num-speakers 2` when four voices are
present forces the model to collapse speakers, which is the classic failure
mode this command exists to repair. Omit `--num-speakers` unless the count is
certain. (`-n` was removed on 2026-08-19; it read as a worker count.)

**A count of 1 is refused.** The count is 2 or more, or it is omitted so the
diarizer detects the number itself. One is neither: it asks the engine to
separate the speakers of a recording asserted to hold one, so it is refused
when the arguments are parsed rather than silently treated as detection:

```text
a diarization speaker count must be at least 2, and 1 was given. Omit the count to have the diarizer detect it, which is the recommended mode.
```

**Turns JSON is strict on the chatter side.** `chatter rediarize` rejects
files with unknown or missing fields rather than guessing; do not
post-process the artifact with ad-hoc scripts.

**Standalone and integrated diarization share the speaker-evidence cache.** A
warm standalone run replays validated derived turns or re-normalizes retained
raw evidence; it does not call the selected backend again. This matters most
for `pyannote-ai`, where a repeat miss could otherwise incur another paid job.
Use global `--require-media-cache` for a fail-closed replay experiment, or
`--override-media-cache` only when deliberately requesting fresh inference.

---

## Related documentation

- [transcribe](transcribe.md), the composed ASR + diarization path
- [Command I/O](../../reference/command-io.md), I/O patterns
