# Paid-Work Notice

Before a job sends work to a hosted service that bills for it, the server
counts what the job will send and the CLI prints one short note per paid
stage. The run then continues without asking. A job whose engines all run on
this machine prints nothing.

```text
Paid: Tencent recognition (pack: 16k_zh_en_2.0 (Large Model 2.0)) for 330 of 461 recordings, 150.7 hours of audio. 131 are already saved and cost nothing.
```

This page explains how the count is made, what it can and cannot know, and
which types keep it honest. User-facing wording is on each command's page
(`align`, `check-pairing`, `transcribe`, `diarize`, `translate`).

## The type graph

What is paid is read from the job's dispatch plan, never from its raw
options, so the service a note names is the one the run calls.

```mermaid
flowchart TD
    plan["dispatch plan"] -->|"align / check-pairing:\nadmitted UTR engine"| place{"HostedUtr::placement"}
    place -->|Local| free["FileStarts::Free\n(each task prepares its own file)"]
    place -->|"Hosted(service)"| prepass["count_timing_recovery\n(UtrFilePrepass: AlignPrepass | PairingPrepass)"]
    prepass -->|"prepare: the task's own function"| prepared["one preparation per file"]
    prepared -->|examine| exam["UtrExamination\nNotReached | Unavailable | Reaches(UtrRequests)"]
    exam -->|"add (UtrSpendRule, per-language terms)"| tally["UtrStageCount / UtrTally"]
    tally -->|into_note| note["RecordingsNote\n(RecordingBilling)"]
    prepared --> starts["FileStarts::Prepared\n(zipped onto pending files)"]
    starts -->|"FileStart::Prepared"| task["file task continues;\nprepares nothing again"]
    plan -->|"other commands"| jl{"JobLevelPaidWork"}
    jl -->|Nothing| none["no notice"]
    jl -->|"Recordings(RecordingStages)"| rec["count_recordings:\nrecordings and header lengths"]
    jl -->|"Translation(TranslationService)"| txt["count_translation:\nbilled characters"]
    rec --> note
    txt --> tnote["TextNote"]
    note --> stage["PaidStageNote"]
    tnote --> stage
    stage --> notes["PaidStageNotes (never empty)"]
    notes --> notice["PaidWorkNotice::Counted"]
    notice --> job["JobInfo.paid_work"]
    job -->|"PaidWorkShown::observe"| cli["CLI prints once,\nbefore the first file"]
```

### Placement tables (`crates/batchalign/src/spend.rs`)

One table per engine kind says where its model runs:
`Placement<S>::{Local, Hosted(S)}`, with `HostedAsr`, `HostedUtr` and
`HostedSpeaker` naming the recognition and diarization providers and
`translation_placement` naming the wire `TranslationService` directly (one
translation enum, not two). `HostedUtr` converts into `HostedAsr`, so a
timing-recovery stage is named by the recognizer it is. Every other question
about locality is derived from these tables: `ModelLocality` (which picks a
worker failure's diagnostic category) reads them.

### From the plan (`runner/routing.rs`, `runner/dispatch/paid_work.rs`)

- `align` and `check-pairing` match `HostedUtr::placement` on the engine
  their plan admitted. `align` asks only when `--main-bullets` admitted an
  engine (`admit_utr`); `--main-bullets exact` runs no timing recovery and
  so prints no note.
- Every other command builds `JobLevelPaidWork` in the router from its
  `JobLevelFamily`, matched with no catch-all: `of_transcription` reads the
  transcribe or benchmark plan's admitted recognizer
  (`plan.asr().backend()`) and its dedicated diarizer;
  `of_diarization` reads the diarize plan's backend and evidence policy;
  `of_translation` reads the engine through the same admission the run
  makes (`TranslationText::admit`). `RecordingStages` holds one or both
  stages, so "a recording job with no paid stage" cannot be written.

### The wire types (`crates/batchalign/src/types/paid_work.rs`)

- `PaidWorkNotice::{Counting(CountingProgress), Counted { stages }}`: the
  first is progress while the pre-pass runs (its `Display` is the one
  progress wording), the second the result.
- `PaidStageNotes` is a non-empty list. Its deserializer refuses an empty
  array, so "a notice with no stage" cannot be represented; a free job has
  no notice at all (`JobInfo.paid_work` is absent).
- `RecordingBilling` has one variant per thing the count can honestly say:
  `Checked` (exact), `TimingRowsChecked` (exact for timing rows, Rev.AI
  transcripts not looked up), `SavedNotChecked`, `Uncached`,
  `CacheBypassed` and `ReplayOnly`. A count that was not made is never
  rendered as zero: the variant says it was not checked.
- `Checked` holds `whole` and `in_part` (recordings sent whole, and sent
  only in their untimed stretches); the number sent is their sum, so "more
  sent in part than sent" cannot be written.
- `AudioLength` keeps measured milliseconds (`DurationMs`) and a count of
  recordings whose length could not be measured, so an unmeasured recording
  is named rather than silently counted as zero.

The `Display` impls on these types are the CLI's words. The dashboard reads
the same types through the generated OpenAPI schema.

## Timing recovery: the exact count

`align` and `check-pairing` count inside their dispatch, before the first
file's task starts (`count_timing_recovery` in `runner/dispatch/paid_work.rs`):

1. **Prepare each file with the task's own function.** A `UtrFilePrepass`
   names the preparation: `AlignPrepass` calls `prepare_align_file`
   (admission, `AlignRoute::decide`, recording resolution, identity check
   and `align_timing`), `PairingPrepass` calls `prepare_pairing_file`
   (read, admission, `DeclaredLanguages`, `validate_utr_language_support`,
   recording resolution). These are the functions the task calls on a free
   job, so the count and the run cannot decide differently. Eight files are
   prepared at once (`EXAMINED_AT_ONCE`, an I/O bound of its own, not the
   job's worker count).
2. **Hand the preparation to the task.** The preparations come back as
   `FileStarts::Prepared`, zipped onto the pending files by
   `FileStarts::with_files`; each task starts from `FileStart::Prepared`
   and parses, resolves, converts and hashes nothing again, so it cannot
   send work the count did not see. A cancelled pre-pass gives
   `FileStarts::Cancelled`, and every task ends as cancelled.
3. **Plan the requests the pass would make.** `UtrFilePrepass::examine`
   reads the preparation: a refused file, a fully timed file or a route
   that reads no recording is `NotReached`; a recording that cannot be had
   is `Unavailable`. `plan_utr_requests` then uses the pass's own rules:
   `UtrRecognizer::reach` decides whole recording or untimed stretches,
   `plan_untimed_windows` cuts the windows (an `UntimedWindowPlan`: at
   least one window, or the whole recording with the reason, a refused
   plan or none to cut; the pass and the count match the same value, so
   neither can read "no window" differently), and the keys come from
   `RecordingIdentity::utr_whole_key` and `utr_window_key`, the builders the
   pass itself uses.
4. **Peek, read only, as each file completes.** `UtrSpendRule::of` (owned
   by `runner/dispatch/utr.rs`, beside the cache access the run uses)
   decides what is looked up. When it says to look up, `SavedRows` opens the
   cache database read only (`open_read_only_cache`, which never creates a
   missing file) before the first file is examined, and asks
   `peek_utr_response` for each key: the function `cache inspect-utr` uses,
   so the count and the inspection tool agree on what "saved" means. It never
   calls `lookup_utr_asr_cache`, which belongs to the run and may write. Cache
   eligibility, and whether the account's Tencent engine recognizes the
   language (`TencentEngineSetting::engine_for`), are decided once per
   language.

### Partial windows

A windowed recording costs nothing only if every one of its windows is
saved. Otherwise it is counted once as sent, its sent audio is the sum of
its missing windows only, and it is counted in `in_part`, so the note says
how many recordings send only their untimed stretches.

### What is counted as unavailable

A recording that cannot be found, cannot be converted, or whose duration
cannot be measured fails its file before any request, so it is counted in
`unavailable` and never as sent. When forced alignment must replay saved
results (`--require-media-cache`, or `--require-media-cache-tasks
forced_alignment`), a recording with no stable identity also fails before
timing recovery and is counted the same way.

A recording with no stable identity under any other policy is read and
stored under no key, so every request is sent: it is counted as billed
(`UtrRequests::Unkeyed`).

### When the count cannot be exact

- If the cache database exists but cannot be opened or read, `SavedRows`
  ends `Unreadable` and the stage becomes `SavedNotChecked`: the recordings
  reached and all their planned audio are given, and the note says saved
  results were not checked.
- For Rev.AI the run can rebuild a missing timing row from a stored Rev.AI
  transcript. The pre-pass does not look those up, so the note says "up to"
  (`TimingRowsChecked`); with timing rows refreshed but transcripts used,
  nothing is looked up and the note says "not checked".
- `--override-media-cache` gives `CacheBypassed` (every recording billed
  again), and `--require-media-cache-tasks utr_asr` gives `ReplayOnly`
  (nothing billed).
- A language the account's Tencent engine does not recognize is refused
  before any request, so its files are not counted as sent.

### Known over-counts

These are all in the safe direction: the note may name more work than is
sent, never less.

- A file the FA worker refuses after the pre-pass is counted as sent.
- The fallback whole-recording pass that runs after a failed windowed pass
  is not counted separately.

## Job-level counts

`count_job_level_paid_work` runs in the router after the worker probe and
before workers are pre-scaled:

- **Recordings** (`transcribe`, `benchmark`, `diarize`): each pending file
  is examined with one `metadata` call and, for a media input
  (`PendingJobFile::kind`), its length is read by `probe_audio_duration`.
  A `.cha` input is not measured and is named as such; a missing file is
  counted as unavailable. Rev.AI and pyannoteAI results are saved, but the
  pre-pass does not look them up, so these stages say `SavedNotChecked`.
  Tencent and Aliyun recognition results are not saved, so every recording
  is billed (`Uncached`).
- **Translation** (`translate`): each transcript is admitted and routed by
  `admit_translation`, the function `TranslateSubmission::admit` uses, and
  `translate::billed_characters` sums the characters of `route.source()`
  rendered exactly as `infer_batch` sends them (the two share
  `render_sources`), lazily, without collecting the batch. Translations are
  not cached, so every character is billed.

Every pre-pass reports progress through one `CountingReporter`, which
writes `PaidWorkNotice::Counting(CountingProgress)` at most every 250 ms
and writes nothing for a job with no pending file.

## Where the notice lives

The notice is held in memory on the job's execution state
(`JobExecutionState.paid_work`) and published through
`RunnerEventSink::record_paid_work`. It is not persisted: a run restarted by
the server recomputes it. `JobInfo.paid_work` carries it to clients.

The CLI tracks it with `PaidWorkShown::{NotYet, Printed}`, observed before
each poll's file updates in both poll mode and direct mode, so the notes
print exactly once and before the first file's progress line. The TUI holds
the notice itself (`PaidWorkPanel`, sent as one `TuiUpdate::PaidWork`) and
renders its lines each frame from it, in a short panel above the file list.

## Tricky parts for a newcomer

- **Send bounds.** Every pre-pass loop runs through one helper, `Bounded`,
  which feeds a `FuturesUnordered` from a slice. The slice's lifetime `'f`
  is a parameter of `Bounded` itself, so the closure that starts each
  future takes `&'f T` for that one `'f`. Written as `.iter().map(closure)`
  instead, the closure is inferred over every lifetime, and the runner's
  spawned future fails with "implementation of `Send` is not general
  enough", naming unrelated references across the whole call chain.
- **One rule, two callers.** Every decision the pre-pass makes (admission,
  route, timing need, reach, windows, keys, spend rule, namespace) calls the
  same function the run calls. When changing one of those rules, change it
  there and both stay in step; never copy a rule into `paid_work.rs`.
- **Memory.** A paid `align` or `check-pairing` job holds every file's
  preparation (its parsed transcript and resolved recording) from the end
  of the pre-pass until that file's task takes it. A free job holds none.
- **Tests.** `the_align_prepass_counts_what_timing_recovery_would_send`
  covers the decision on authored CHAT through `align_timing`, and
  `the_peek_counts_saved_recordings_without_writing` covers the read-only
  peek against a real SQLite file. Both write WAV fixtures and need the
  pinned ffmpeg on `PATH` (`scripts/ffmpeg-pin.sh`).
  `paid_work_notice_prints_once_before_the_first_file` covers the CLI.
