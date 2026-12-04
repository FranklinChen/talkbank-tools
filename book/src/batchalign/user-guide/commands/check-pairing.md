# check-pairing

**Status:** Current
**Last updated:** 2026-12-04 11:45 EST

Check that each transcript in a folder belongs to the recording it is paired
with, before you align it.

A transcript can end up beside the wrong recording: a file copied over
another, a recording replaced by one of another session, a truncated upload.
Forced alignment does not notice; it times the words against whatever audio it
is given. `check-pairing` recognizes each recording and asks whether the
transcript's distinctive phrases occur in it, in order, far beyond chance.

**It does not modify the transcript.** It writes one JSON file beside each
transcript, `<stem>_pairing.json`.

```bash
batchalign3 check-pairing corpus/ -o checked/
```

**Checking is free by default.** Without `--utr-engine`, each recording is
recognized by Whisper on this machine, which costs nothing but time (roughly
40 minutes per hour of audio on a CPU). A paid engine (`tencent`, `rev`) runs
only when you name it.

---

## Run it over a whole folder

A verdict is relative to the run. "Unsupported" means a transcript's phrases
are missing although the run's own well-matched files show what a correct
pairing looks like, and a phrase counts as distinctive only when few of the
run's recordings contain it. A run of one file can therefore never say
"unsupported"; at least two files must be supported before any file can be.
Check a folder, not a file.

## The verdicts

| `verdict` | Meaning | What to do |
| --- | --- | --- |
| `supported` | The transcript's distinctive phrases occur in the recording, in order. `spread: partial` means they cover only a few tenths of the transcript: an excerpt, or recognition that heard only part. | Align it. For `partial`, check the recording's length. |
| `unsupported` | They do not, although a correct pairing would have shown ample evidence (`expected_raw`, `expected_discounted`). | Listen to the recording before aligning. The transcript may not match it. |
| `too_little` | Neither can be said. `reason.kind` is `uncalibrated` (the run has too few supported files) or `below_expectation` (little recognized speech or little distinctive content). | Not a warning. Check by ear if it matters. |

Each file also records the counts the verdict was decided from
(`measurement`) and what a correct pairing showed across the run (`batch`).

## Engines and the cache

`--utr-engine` takes the engines `align --utr-engine` takes, but not its
default (Rev.AI, which bills): a check exists to decide which recordings are
worth aligning, so paying to recognize the ones it rejects is waste. On 31
Cantonese recordings checked with both, Whisper found the same two
mismatches as Tencent and decided ten recordings on which Tencent had too
little to go on.

Each recording is recognized with exactly the request `align` makes for
utterance timing recovery, under the same cache key: aligning a checked
folder afterwards with the same engine replays the recognition instead of
recognizing it again. So naming a paid engine for the check
(`--utr-engine tencent`) costs nothing extra only for the recordings you then
align with that engine.

To see first what is already recognized, run once with
`--require-media-cache-tasks utr_asr`: nothing new is recognized, and files
whose recognition is stored get verdicts. With a worker-hosted engine
(`--utr-engine tencent` or `whisper`, the default), each file without one
fails with "no cached recognition of this recording for the selected engine"
and its cache key; with Rev.AI, with "required Rev.AI evidence is
unavailable". Those files are what a full run would pay to recognize. Files
can still fail for their own reasons (an invalid transcript, a missing
recording). A cache-only run assesses only the files it has, so run the full
check before trusting verdicts.

With a paid engine, the server counts first and prints one note before the
first file starts, then continues without asking: how many recordings will
be sent and their hours of audio, and how many are already recognized and
cost nothing. For Tencent the count is exact (each recording's saved
recognition is looked up, read only); for Rev.AI it says "up to", because
stored Rev.AI transcripts are not looked up. The default `whisper` engine
prints nothing. See [Paid-Work Notice](../../developer/paid-work-notice.md).

Each file is recognized in the language its `@Languages:` header declares
first; there is no `--lang`. Cantonese is compared in Han characters, so the
transcript's word breaks do not matter. Space-delimited languages are compared
in words, ignoring case and punctuation at word edges.

## Options

| Option | Meaning |
| --- | --- |
| `--utr-engine` | Engine that recognizes each recording. Default `whisper`, local and free; `tencent` and `rev` bill. |
| `--media-dir PATH` | Directory to search for recordings, as `align --media-dir`. |

The input, output and server options are those every command takes.

## Limits

- The rule was qualified on Cantonese and English recordings. Its exposure
  gate, which decides whether "unsupported" may be said at all, was
  qualified on Cantonese only.
- A recognizer that invents varied text where nobody speaks looks like real
  speech to these statistics.
- Details: the developer page
  [Transcript and recording pairing check](../../developer/transcript-recording-pairing.md).
