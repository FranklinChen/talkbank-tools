# Changelog

Fixes and behaviour changes, newest first. The book describes the current
design; this file records how it changed.

## Unreleased

- pyannoteAI diarization now defaults to Precision-3, the model pyannoteAI
  released on 2026-09-17 at the same price; `--speaker-engine
  pyannote-ai-precision-2` keeps Precision-2. BA3 had sent `precision-2` since
  the hosted engine was added. Neither model has been measured on TalkBank
  recordings. A Precision-3 request also asks for turn-level confidence, kept
  in the raw speaker evidence. Precision-2 cache keys and speaker traces are
  unchanged, so Precision-2 evidence already in the cache is still reused;
  Precision-3 evidence is a new cache entry and is paid for again. Precision-3
  traces record the backend as `pyannote_ai_precision_3`, and its turn files
  carry `source` `batchalign3:pyannote_ai:precision-3`.
- Precision-3 jobs also ask pyannoteAI for its frame-level speech, cross-talk
  and per-speaker probabilities (20 ms). pyannoteAI's pricing page lists no
  surcharge for them, but billing is unconfirmed until the invoice line of a
  paid job that asked for them has been seen. They add about 2 MB of cache
  per recording-hour at two speakers.
- With `--debug-dir`, a pyannoteAI run (transcribe or diarize) also writes
  `<stem>_speaker_provider_turns.json`: the provider's own `diarization`
  turns, unjoined, with their per-speaker confidence on Precision-3, and on
  Precision-3 the three frame-score curves as returned, plus the model, the
  request state of each option and the raw evidence key. What a
  job asks pyannoteAI for is now built in Rust and handed to the Python client
  as request keys it merges unchanged; the cache namespace is derived from
  the same options. A dump refuses a raw row from a provider job other than
  the one the run's segments came from.
- `transcribe --speaker-roster FILE` takes a speaker count for each recording
  from a tab-separated file (`path`, `speakers`), each row saying `exactly N`
  or `at least N`. Every input must have a row and every row must match an
  input, or the job is refused before it starts: no recording falls back to a
  count of two. A lower bound reaches pyannoteAI as `minSpeakers` and local
  pyannote as `min_speakers`; Rev.AI and Tencent take only exact counts, so a
  lower bound with no dedicated diarizer is refused rather than dropped.

- CI now runs every Rust test target in the workspace, not a hand-written
  list. Before this, only four crates' library tests, `contract_suite` and the
  worker suite ran in CI; `cli_integration_suite`, `stress`, `turmoil_net`,
  `gpu_concurrent_dispatch`, `relative_output_dir`, the `batchalign-types` and
  `batchalign-transform` integration tests and the `batchalign-pyo3` library
  tests ran only when someone typed their names. A table in
  `xtask/src/test_targets.rs` assigns each target to the CI job whose
  environment it needs, `make batchalign-test-rust` and
  `make batchalign-test-worker-integration` run from it, and
  `xtask test-targets check` (in `make lint`) refuses a target the table does
  not assign. `make batchalign-test-integration` is gone: `contract_suite`
  runs in the Rust job from the table, and its CI hygiene check moved into
  `make lint`.
- CI never downloads models. CI's test runs (both Rust jobs, the Python suite,
  both coverage runs, the dashboard e2e runs) go through
  `scripts/no-model-downloads.sh`: empty model caches, Hugging Face offline,
  network closed except loopback, and a failed run if anything was written
  where models live. The xtask test runner, the Python suite's conftest under
  CI and the e2e driver each refuse an unsealed run, and the local gate runs
  the same targets sealed, so it fails where CI would.
- Tests that need real model weights run only in the local pre-push gate, and
  a check fails if the gate stops running them: four Rust CLI journeys
  (Stanza, Whisper ASR, Whisper forced alignment; now the `live_models`
  target, `#[ignore]`d and run with `--ignored` one at a time), twenty Python
  tests (the new `live_models` marker) and the dashboard's real-model e2e
  journey (the `@real-models` tag). The first CI run of the CLI suite died on
  a 16 GB runner, and the e2e journey and Python coverage had been
  downloading Stanza on every push.
- `batchalign3 convert --in-place` is refused before the configuration file is
  looked for, so a machine without `~/.batchalign.ini` gets the same answer as
  one with it.

- `align` with the default `wav2vec` engine now reads each non-Latin word
  into the aligner's letters before aligning it, instead of sending every
  character it cannot spell as a wildcard. Before this, a Mandarin,
  Japanese, Korean, Greek or Georgian word was placed by wildcards alone, so
  its `%wor` timing was not a measurement of the word. Now Mandarin (`zho`,
  `cmn`) Han is read as pinyin, Cantonese (`yue`) Han as jyutping, and kana,
  Hangul and other scripts are romanized with uroman, as the MMS model's
  training text was. A word the aligner cannot hear (Japanese kanji, whose
  readings uroman cannot give; Han under any other language; a word of
  digits only) now keeps its text in `%wor` with **no bullet**, where before
  it got a wildcard placement. So `%wor` tiers for those languages will have
  some untimed words they did not have before; each such word was never
  really timed. Latin-script words are aligned exactly as before, except
  that a word with no letter at all (only digits, say) is now untimed. The
  `cantonese` engine now loads the same aligner and reader as `wav2vec`
  (which reads `yue` Han as jyutping itself), so on a `yue` file the two
  give the same timings; before, `cantonese` sent kana, Hangul and other
  non-Han words raw, and in a non-`yue` file sent Han raw too. Both
  selections report the new identity `wave2vec-fa-mms-v3-script-read` with
  the uroman version, and their cache keys now include the worker's
  language, so the alignment cache is recomputed for them on first use.
  How close the romanized timings are to human timing has not been
  measured yet. New dependencies: `uroman` and `regex`. For library users,
  `LanguageSupport` gains `ReadsLanguage` (admits every language; output
  depends on it), and `is_language_general` is renamed
  `admits_every_language`.

- The recommended number of Stanza workers per key (morphotag, utseg,
  translate, coref) now counts cores as well as memory: at most one worker
  per seven logical cores, where it was memory alone. Hosts with no
  `max_workers_per_key` in `server.yaml` run fewer such workers: a 28-core,
  256 GB host now runs 4 where it ran 8, and a 12-core laptop runs 1. On
  the 28-core host, 4 workers morphotagged about 50 files a minute and 8
  about 34, because each worker already uses several cores and extra
  workers only contend for them. Hosts that set `max_workers_per_key`
  keep their value. GPU-profile workers (ASR, alignment, speaker) and IO
  workers are unchanged. `batchalign3 doctor --explain max_workers_per_key`
  shows the core count it used. For library users,
  `HostFacts::cpu_logical_count` is now a `LogicalCpus` (never zero; `get()`
  gives the number), and a stored host-facts record with a zero core count
  is refused when read.

- A submission to a server on another host (`--server` with a
  non-loopback URL) that is larger than the server's request limit is now
  split into several jobs, sent one after another, instead of being refused
  whole. The server reports its limit (`max_body_bytes_mb`, default 512 MiB)
  on `/health`, and the CLI measures every request before sending it, so
  no request goes over. A single transcript too large to send even alone is
  refused before anything is submitted, naming the file and the limit.
  Each job runs to its end as one job would: files that fail or are written
  with diagnostics in one job do not stop the later jobs, and the jobs with
  failed files (exit 5) or diagnosed files (exit 7) are listed once at the
  end. Cancelling a job, or the server interrupting it, stops the run and
  says how many files were not sent. The dashboard opens for the first job
  only. `--dry-run` shows how many jobs the run would submit. A
  `max_body_bytes_mb` of `0` in `server.yaml` is now refused when the
  configuration is read. Submissions to this machine's own server send
  paths, not content, and are unchanged. For library users,
  `BatchalignClient::submit_job` is replaced by `submit_paths` (a
  `PathsSubmission`) and `submit_content_part` (a part of
  `ContentSubmission::split`), so content reaches a server only split to its
  limit.

- `batchalign3 replay` and `batchalign3 worker` start workers the way a
  server on the same host would. `replay` launched every worker on the GPU
  with a pool of 4 even on a host the server runs on the CPU (Apple
  Silicon, or no working GPU), and `worker` ignored `allow_mps` in
  `server.yaml`. Both now take the device, the GPU pool size and the
  bootstrap mode from the host's resolved configuration.

- `batchalign3 doctor` reports the memory gate's recommendation as the
  2048 MB floor the server enforces. Its override audit and `--explain`
  showed a per-tier figure (8000 MB on a large host) that nothing enforced,
  so an 8000 MB `memory_gate_mb` override was called redundant when
  deleting it would lower the gate to 2048. `--explain memory_gate_mb`
  prints the value without the `MB` suffix (the knob's name carries the
  unit), and an unknown `--explain` knob is now rejected by the argument
  parser, which lists the valid names. `serve start --foreground` no longer
  prints a per-tier headroom figure. Nothing changes in what the server
  admits.

- `batchalign3 doctor` and startup validation now report the job-slot count
  the server actually runs with. When `server.yaml` declares a
  `memory_tier`, both used the tier the host's RAM sizes to, while the
  server used the declared one (a 64 GB host declared `fleet` was reported
  as 4 job slots and ran 8). The recommended workers per job also follow a
  declared tier now. Hosts without a declared tier are unchanged. A declared
  test host's job slots no longer depend on the CPU count of the machine
  running the tests.

- A job's memory reservation now follows a declared `memory_tier` (and the
  `*_startup_mb` overrides). The job planner clamped each worker's budget
  with the tier the host's RAM sizes to, while worker startup used the
  declared one, so a 64 GB host declared `small` reserved 12 GB per
  morphotag worker instead of 3 GB. Hosts without a declared tier or
  startup overrides are unchanged.

- `batchalign3 serve start --foreground` prints the host's real RAM in its
  memory-tier line. With a declared `memory_tier` it printed a figure
  invented for the tier (16 GB for `small`, 256 GB for `fleet`) instead.

- Mandarin (`zho`, `cmn`) utterance segmentation no longer cuts inside a
  dictionary word in a transcript written one character per word
  (`竖 起 耳 朵`, not `竖 起 耳 .` then `朵 ...`; likewise `知 道`, `休 息`).
  Words come from `jieba-rs`'s dictionary, without its HMM, which on
  conversational Mandarin invented words across real utterance boundaries.
  Names the dictionary lacks are not protected, and Cantonese is not
  guarded. Utseg evidence is schema 6 and records each removed cut; schema 5
  artifacts are refused by name. Addresses BUG-031, reported in May.

- Post-CHAT utterance segmentation writes a split child whose every uttered
  word is marked for one other declared language as an utterance in that
  language (`[- eng] good job .` instead of `good@s:eng job@s:eng .`).
  Before, such a child was refused by validation as E255 and the file's
  whole segmented output was refused with it.

- BA3 uses Chatter 0.39.0. Newly generated `%wor` tiers leave an
  utterance's language precode on its main tier. Alignment refresh carries
  the admitted order of timed, untimed and omitted stretch markers directly
  to the writer.

- `align --utr-engine whisper` can recognize shorter windows when the
  existing utterance timing bounds every missing run. Eligible cached
  whole-recording recognition takes precedence. A forced-alignment fallback
  can replay one wider cached response for an unresolved region and recomputes
  correspondence with that response in its original request slot.

- Fresh Whisper transcription receipts can locate a reconciled window seam
  in the written CHAT, including the corresponding `%wor` slots when
  available. The receipt preserves competing word occurrences and reports
  observations with no surviving word.

- Transcribe preserves a standalone ASR hyphen as a review observation
  with its original interval. Neighboring words retain their timings.
  Multiple generated review messages for one utterance share a single
  `%com` tier.

- Japanese morphotag preserves the model's distinction between lexical
  verbs, auxiliaries, and the copula. Whole-token `くれる` and copular `だ`
  keep their lemmas and categories.

- Transcribe preserves the observed sentence ending when an ASR element
  ends in a closing apostrophe. The apostrophe takes none of the lexical
  timing.

- Post-CHAT utterance segmentation keeps a source utterance whole when a
  predicted cut would strand a separator. It records the cut in CHAT and
  continues applying eligible neighboring splits.

- English transcribe preserves unresolved numeric marks, component times,
  and adjoining number evidence in CHAT review comments and donor receipts.
  It retains ambiguous fragments for review.

- `eval transcribe-replay reproject-whisper --correction-authority FILE`
  can write a separate comparison with the ellipsis and leading-hyphen
  repairs. It verifies the exact approved capture and records the history
  and new timing of each affected word.

- Transcribe keeps recognizer fragments on their side of a sentence boundary.
  A leading hyphen can join the preceding lexical piece at a shared timing
  boundary. Replay retains the preparation recorded by its source receipt.
- Transcribe treats ASCII and Unicode ellipses alike, preserving lexical
  timings and explicit CHAT trailing-off marks.

- `eval transcribe-replay reproject-whisper` can reuse verified prepared
  English Whisper words with cached Precision-2 turns. It writes a new CHAT
  and donor receipt that records the qualification and observed producers.
  It verifies original encoded media and supports an explicit comparison-only
  mode for historically unrecorded speaker producers. For converted media,
  `--retained-wav` verifies the original intermediate file before reuse.
  A comparison can explicitly clip a named final speaker turn to the
  verified clock, with its original interval and both digests in the receipt.
- `morphotag` credits the models and repairs behind the analyses it installs
  in CHAT. Declined responses still appear in the file's diagnostics.
- Japanese `morphotag --retokenize` adds boundaries beside admitted particles
  and reanalyzes the resulting words pretokenized. `ボールを` becomes
  `ボール を`. `お母さん`, `食べたい`, and `経済的` keep their internal
  structure. Stanza's finer POS evidence keeps observed affixes attached.
  Ambiguous `PART` pieces or cuts that would lose authored content keep
  the word whole and report why. Morphology still runs. An authored
  `%pho`, `%mod`, or `%sin` can withhold the utterance's rewrite. When
  a rewrite removes stale `%wor`, run `align` to regenerate word timing.
  Use `--retokenize` without `--before` for Japanese division.
- Before a job sends work to a paid hosted service, the progress display now
  prints one note per paid service: what it is, how many recordings and
  hours of audio (characters for `translate`) will be sent, and how many are
  already saved and cost nothing. The run then continues without asking. For
  `align` and `check-pairing` with Tencent the count is exact; with Rev.AI it
  says "up to", since stored Rev.AI transcripts are not looked up. For
  `transcribe`, `benchmark` and `diarize` with Rev.AI or pyannoteAI it says
  saved results were not checked; Tencent and Aliyun recognition and all
  translation are billed in full, since their results are not saved. A job
  that runs only local engines prints nothing. Nothing else about output,
  options or exit codes changes. A paid `align` or `check-pairing` job now
  reads each transcript and converts and hashes each recording once, in the
  count, instead of again in the file's task.
- `check-pairing` now recognizes recordings with local Whisper unless
  `--utr-engine` names another engine. It used to default to Rev.AI, as
  `align` does, so a check could bill for recordings it then told you not
  to align. Checking with the default is now free but slower (roughly 40
  minutes per hour of audio on a CPU). Naming `--utr-engine tencent` or
  `rev` behaves as before, and its recognition is reused by an `align` with
  the same engine. `align`'s default is unchanged.
- A worker startup waiting for a host startup slot (another startup on the
  host not yet ready) no longer retires the pool's idle workers. It used to
  retire one after each refusal, though no idle worker holds a startup slot,
  so a busy slot could discard ready workers and their loaded models for
  nothing. It now waits for the slot. A startup or model load waiting for
  memory still retires idle workers as before. Within one process, a
  finished startup now gives back its slot before the next spawn asks for
  one, so consecutive spawns no longer wait a poll for each other.
- Input validation now refuses a main-tier internal bullet that ends at or
  before its start (E362), as it already refused such a terminal bullet and
  as CLAN CHECK does. A transcript holding one, which every command used to
  accept, is now refused before any work is done; fix the bullet's offsets.
  This comes from the Chatter pin. Nothing else about accepted input
  changes.
- `align --main-bullets keep` and `exact` hold each kept bullet as an
  admitted interval. An empty or backward input bullet could never reach
  them (validation refuses it), so the states that described one are gone:
  the debug evidence's kept-fit bound no longer has an `empty` kind, and a
  bullet the binding cannot admit is reported as an internal fault rather
  than as a problem with the input. Output is unchanged.
- `align` no longer drops the time a `%wor` gives an untranscribed stretch
  when it refreshes a transcript that already has `%wor`. A timed `xxx`,
  `yyy` or `www` (`one 0_100 xxx 100_200 two 250_300 .`) used to vanish from
  the regenerated `%wor`, leaving `one 0_100 two 250_300 .`; it is now kept
  at its own marker, with its interval unchanged. Words keep their intervals
  as before, and a stretch the `%wor` did not time is still not written.
  On a refreshed utterance the stretch time counts toward the utterance's
  timing extent, so overlap resolution can cut it like a word time. An
  utterance that is aligned from the recording instead of refreshed still
  gets no stretch time, as before.

- English numbers that ASR post-processing writes out now spell a tens
  and units compound (21 to 99) as two words, cardinal and ordinal alike:
  `24` becomes `twenty four` and `21st` becomes `twenty first`, where they
  were `twenty-four` and `twenty-first`. The same holds inside larger
  numbers: `2024` is `two thousand twenty four`, four main-tier words.
  Other languages, and English numbers with no such compound (`seventeen`,
  `one hundred`), are unchanged. This comes from the Chatter pin, which now
  writes English compounds this way.
- The English utterance-initial capital is no longer written where CHAT
  reserves the capital letter for a transcription mark: an utterance (or a
  split child) that begins with Greek `ϋ`, `ἡ` or `ᾑ` keeps that spelling.
  It used to be capitalized to `Ϋ`, `Ἡ` or `ἩΙ`, characters CHAT reads as
  marks rather than letters.
- `morphotag --ca-policy analyze` no longer writes `%mor` and `%gra` for an
  utterance whose main tier has no terminator (which a CA transcript allows).
  Such an utterance used to get a `%mor` ending in an invented `.`, a
  terminator the transcript does not have; it is now left exactly as it
  was, not sent to the model,
  and reported as declined ("the main tier has no terminator, and %mor and
  %gra need one"; `no_main_tier_terminator` in the job record), with a
  `%xbatchalign` note on the utterance. Terminated utterances in the same
  file are analysed as before, each `%mor` ending with the utterance's own
  terminator. The default `--ca-policy honor` is unchanged.
- `morphotag` writes CLAN's `%mor` items for the two tag-marker
  separators: the vocative marker `‡` is now `beg|beg` and the tag marker `„`
  is now `end|end`, in every language. They were written `punct|‡` and
  `punct|„` (`cm|‡` and `cm|„` in Japanese). Their `%gra` relation is
  unchanged.
- `morphotag --retokenize` no longer leaves a `%wor` that times the old
  words. When the rewrite splits or merges the words of an utterance with a
  `%wor` (Mandarin `我想吃苹果` becoming `我 想 吃 苹果`), the `%wor` is
  removed, the utterance bullet is kept, and the job reports "word timing
  removed ... run align to regenerate it" with the utterances named
  (`word_timing_removed` in the job record). An utterance with `%pho`,
  `%mod` or `%sin` whose words would change is not rewritten: it is left as
  it was, without new `%mor`, and reported as declined
  (`authored_tier_blocks_rewrite`). An utterance whose words the model
  leaves unchanged keeps every tier. Run `--retokenize` before `align`.
- BA3 now uses Chatter 0.35. What users see change:
  - Chatter 0.35 refuses some transcripts that 0.34 accepted, and BA3
    refuses them too, before any work: an old-style `@Media: name, missing`
    (write `@Media: name, audio, missing`), an empty or unreadable
    `@Languages:` line, an empty `@Participants:` line, an utterance that is
    only a terminator, timed utterances without an `@Media` header, and an
    `@s:` marker that repeats the language already in force. Each is
    reported with Chatter's own error code.
  - When a command's output fails its final check, the findings are
    Chatter's coded ones. A lost terminator, for example, is reported as
    E305 instead of "lost its terminator". The check itself is unchanged in
    strength: every rule BA3's own output check applied is one of Chatter's.
  - `morphotag`: when Chatter refuses the lemma a model gave for a word (it
    holds characters a `%mor` stem cannot), that utterance is left without
    `%mor` and `%gra`, with the reason recorded, instead of being written
    with a rewritten lemma. A sentence-final mark the model analysed as a
    word is refused the same way, and so is a lemma that cleans to nothing
    (reported as Chatter's "a %mor stem cannot be empty").
  - `transcribe`: a record BA3 would write as a `%com` line (a dropped token,
    a window seam) whose text cannot be written as `%com` text fails the
    file with a named error instead of writing a malformed tier.
  - `batchalign3 models prep` skips a CHAT file that does not parse without
    errors and logs a warning naming it.
  - `batchalign3 eval l2-morphotag` refuses a CHAT file that does not parse
    without errors, naming the file and the number of errors.
  - `batchalign3 eval utseg-replay` admits its input through the same
    complete validation `utseg` applies to its own input, so it refuses
    exactly what `utseg` would refuse; the retained output must parse
    without errors. A refusal names the file and the line of each finding,
    and a parser that kept a recovery without reporting it is reported as a
    tool fault (exit 6), not as invalid input (exit 2).
  - A transcript whose validation Chatter could not complete (incomplete
    parse provenance with no error to show for it) is now reported as an
    internal fault (HTTP 500, failure category `System`, CLI exit 6), as
    Chatter itself reports it, instead of "the input transcript is not valid
    CHAT". `eval utr-alignment` names the refused file in its message.
  - `batchalign3 merge-verify` refuses a session whose review note cannot be
    written as `%com` text, naming the session.

- `align --debug-dir` writes forced-alignment evidence schema 14. A record
  omits `engine_version` when no worker ran (a transcript-only `%wor`
  refresh or a passed-through file), and records two new facts: the word
  intervals the kept main-bullet fit removed, with the kept bound, and the
  end of the decoded audio as a clamp bound. A reader of schema 13 must be
  updated to read these files.

- `align --word-gaps heal` stops at an untimed spoken word. An earlier
  word keeps its end even when a later onset or the utterance end is known.

- `align` can refresh a fully timed `%wor` tier or pass through a `NoAlign`
  transcript even when model workers cannot start. The refresh stamp names
  the transcript as its timing source and omits worker identity.

- `align` reports when timing is still missing after the kept main-bullet
  fit dropped a matching `%wor` interval. The diagnostic names the supplied
  bound and the interval BA3 discarded.

- `align --debug-dir` records the word intervals shortened or dropped when
  fitting timing to kept main bullets, including the exact prior and kept
  endpoints for each trim.

- `align --before` checks a prior `%wor` tier before replacing submitted
  timing. If the prior is missing or rejected, usable submitted timing can
  still be reused. Debug evidence lists the prior tiers actually adopted.

- `align` carries refreshed `%wor` timing through preparation and dispatch
  in one snapshot. Groups covered by that snapshot skip candidate-cache reads.

- `align` retains every admitted `%wor` interval when refreshing a compound
  filler. If a split recovers usable intervals but the host cannot fit the
  remaining requests, the file keeps that timing and reports the unaligned
  ranges. Cached intervals outside their request count as misses.

- With gap healing, a compound filler retains the producing audio limit for
  each edge, even when its parts came from separate alignment requests.
  Adjusting a shared boundary requires both producing requests to allow the
  move, so a rejected adjustment cannot shorten the neighbouring word.

- Bullet repair reports speaker streams in a stable order. When BA3
  withdraws an utterance's timing, it removes nested word intervals as well
  so subsequent passes cannot use them as timing evidence.

- `align` resolves utterance locations once during injection and writes the
  affected `%wor` tiers in a single forward pass after timing repair. Each
  resolved group carries its own answer through projection.

- `align --debug-dir` records the final written `%wor` intervals, the input
  and stamped output CHAT digests, and the writer build. Incremental runs
  include the digest of any prior CHAT they actually compared. BA3 publishes
  the sidecar after writing its companion CHAT and reports a persistence error
  if either write fails.

- Generated CHAT comments follow the media declaration. Reprocessing repairs
  adjacent BA3 stamps and ASR warnings left before `@Media` by earlier builds.

- Audio preparation now inspects the actual container before selecting native
  decoding or PCM conversion. QuickTime audio containing MP3 now converts
  correctly even when its filename ends in `.mp3`. Byte-identical recordings
  share the existing conversion cache across filenames. Private consuming
  preparation states replace filename-based passthrough permission.

- Whisper lexical alignment now carries its completed traceback into row-entry
  projection and transfers the resulting frame vector directly to Python.
  Traceback uses a closed move type and stores only interior cells. Removed
  unused Rust normalization, filtering, closed-begin and fixed-rate helpers
  with six obsolete tests. The independent optimality and tie-policy controls
  remain.

- Updated Stanza to 1.15.1, including its contextual lemma fixes and lemma
  result cache. Qualification covers managed morphotag/L2, comparison,
  coreference, translation and segmentation, with primary and retained model
  caches. Catalog and weight identities accompany the package version because
  this patch still uses resource version 1.15.0.

- Model qualification now admits an explicit worker interpreter and managed
  HTTP session. Probe checks require a source-bound count predicate. Strict
  expected failures exposed three obsolete Italian marks, whose checks now run
  normally. Assertion-free observations use explicit diagnostic functions,
  removing 337 automatic probe instances and 338 model calls.

- `align` utterance timing recovery no longer lets one timed utterance whose
  bullet is out of place (it starts after later ones, or ends far beyond
  them) block or crop the recovery of every untimed utterance around it. Only
  the timed utterances whose starts agree with each other bound the search,
  the same ones that already divide the file into regions. **What does not
  change:** the out-of-place utterance keeps its own timing, and files whose
  bullets are in order are recovered as before.

- `align` utterance timing recovery no longer times an overlapping turn
  (`+<`) from a word the recognizer heard in another speaker's turn. When the
  only recognized `yeah` belonged to the participant, the investigator's
  overlapping `yeah` used to be given its time; it now stays untimed unless
  a word of its own is found. **What does not change:** overlapping turns
  whose own words were recognized are recovered as before.

- `align --fa-engine qwen3`: cached word timings are now keyed by the
  language they were measured in, so a file aligned in one language never
  reuses timings Qwen3 produced for the same audio and words in another.
  Earlier Qwen3 cache entries are not reused and are measured again once.
  **What does not change:** the cache of every other alignment engine
  (Wave2Vec, Whisper, Cantonese Wave2Vec), whose entries stay valid.

- English `morphotag`: a contraction such as `hafta`, `gonna` or `wanna`
  that heads a clause of its own (for example a relative clause, `the one you
  hafta read`) is no longer "raised" over the word it is attached to. That
  rewrote the noun as the contraction's complement and attached `to` to it,
  a wrong `%gra`. **What does not change:** a contraction that depends on its
  verb or predicate (`you hafta go`, `you hafta be good`) is expanded and
  raised as before.

- `align` with an engine that returns its own word labels (Wav2Vec and
  others) no longer reports a word as exactly matched when it won a label it
  shares with the next word (`in to` against one label `into`). The label's
  characters the next word matched are now counted against it, so its timing
  is marked approximate instead of exact. **What does not change:** words
  whose labels match them one for one.

- `align` no longer stretches an utterance's alignment window up to 1.5
  seconds into the next utterance's speech when that next utterance has no
  bullet and no recognizer evidence. Where its speech is, is not known, so the
  window now stops at the utterance's own end. **What does not change:**
  padding into a real gap before the next located utterance, and toward the
  end of the recording, is as before.

- `align` no longer replaces a timed `%wor` tier with an untimed one. When a
  rerun sends an utterance to the aligner (for example because its `%wor` no
  longer matches the main tier) and the aligner returns no timing for it, the
  utterance now keeps no `%wor`, and its words are reported untimed; before,
  an untimed `%wor` was written over the old one. **What does not change:**
  every utterance the aligner times gets its `%wor` as before.

- `align`: an utterance with a bullet but no alignable word (`xxx`, `0`)
  now ends the alignment window before it, so the words around it are no
  longer aligned against audio that contains its untranscribed speech. A
  window `align` itself refuses (an end before its start, or past the end
  of the recording) no longer lets the previous window be padded toward
  it. **What changes:** windows are formed in file order, so one such turn
  can move every later window's boundaries: word timings after the first
  such turn can differ from earlier runs, mostly by a few milliseconds and
  occasionally by seconds in long bullets with overlapping speech, and those
  windows are aligned afresh rather than read from the cache. The change
  starts in the window just before the first such turn, which now ends at
  it. **What does not change:** files without such turns, and every window
  before that one.
- `align`: a word whose letters were partly recognized inside a
  neighbouring word's label now reports those letters as edits, so its
  timing is no longer marked as an exact match.
- `morphotag` on English: `hafta`, `sposta` and the other expanded
  contractions are raised into the verb's place in `%gra` only when Stanza
  attached them to the following verb as an auxiliary, adverb, interjection,
  copula or unlabelled dependent. A contraction Stanza read as a verb's
  subject or object, or as modifying an earlier word, keeps its own
  attachment instead of being made that word's governor, and when the
  contraction heads its own clause, `to` now marks the verb it governs.
  **What does not change:** ordinary `you hafta put that in` parses.
- `align` with two-pass UTR: two `+<` utterances near the same turn no
  longer take their timing from one recognized word. The first to match it
  keeps it; the other stays untimed (and is reported) unless it has a word
  of its own. **What does not change:** a `+<` utterance whose words were
  recognized separately.
- `morphotag` on Cantonese: characters outside the basic CJK block (most
  Cantonese-specific characters, such as 𡃁 and 𠮶) are segmented together
  with the characters around them again, so words like 𡃁仔 can be formed.
  An earlier fix today had made each such character a word of its own.
- `morphotag` on Cantonese: when PyCantonese's tagger answers one utterance
  with different words than the analysis, only that utterance is declined
  (with a `%xbatchalign` note and a warning). It used to fail every utterance
  of the language group, including ones already analysed. **What does not
  change:** utterances PyCantonese tags normally.
- `align` no longer strips the timing of every later utterance when one
  utterance's start is out of place (for example a hand-typed `600000` where
  `6000` was meant). The starts kept are a run that goes forward through
  the file, so only the outlier loses its timing, recorded as
  `ahead_of_following_start`. The run is chosen to keep the most timings:
  backchannels (`+<`) below a turn never outvote it, and one mistyped turn
  does not cost the backchannels above it their timings. A `+<` utterance
  that starts before the run is now always moved to the latest start
  before it, never written out of order. The forced-alignment reference documents one known
  limit of the choice, with an example. Under
  `--main-bullets keep`, a kept bullet that is itself out of order no longer
  strips the derived bullets before it. **What does not change:** a file whose starts
  are in order, and the choice between two starts that are simply swapped
  (the first is kept, as before).

- An utterance Batchalign could not finish is now marked in the CHAT itself:
  a `%xbatchalign` tier on that utterance says which command, what happened
  and why (for example `%xbatchalign:	morphotag: not analysed; ...`), beside
  the warning in the job record. Each run of a command replaces its own
  earlier notes and keeps other commands'. So far `morphotag` writes them;
  `align` follows. **What does not change:** utterances that were processed
  get no tier, and nothing else in the file moves.

- `morphotag` no longer fails a whole file when the worker cannot analyse
  one utterance (its analysis raised, or its output could not be read). That
  utterance is left exactly as written, with no `%mor` or `%gra`, the file is
  written with every other utterance analysed, and the job record names the
  utterance with "the worker could not analyse this utterance". The same
  holds for a code-switched (`@s`) span: only that span goes without its
  analysis. **What does not change:** utterances that analyse are written as
  before.

- Cantonese `morphotag`: a Latin word inside a run of Chinese characters is
  never joined to them for word segmentation (`I like 鍾 意 食` used to reach
  the segmenter as `Ilike鍾意食`), and PyCantonese's part-of-speech tags are
  matched to words by position, so a word that occurs twice in an utterance
  keeps the tag of its own context. **What does not change:** per-character
  segmentation of Chinese text, and files with no Latin words.

- A server now reads and writes files in place (paths mode, which the CLI
  and the desktop app use for a server on the same machine) only for its own
  account, or inside folders listed under `paths_mode_roots` in
  `server.yaml`. Each time a server starts it puts a private key in its
  handshake record (readable only by its account). The key is never sent:
  the CLI and the desktop app of that account prove each job with it (a
  one-time proof over that exact request, against a fresh code from the
  server), and then the job may use any absolute path the account can, as
  before. A request without a proof may use only the listed folders (none by
  default); a proof that does not hold is refused, which catches a CLI that
  reached another account's server on the same machine, and a proof is good
  once, from this machine only. Before, any client that could reach a server
  could have it read or overwrite any file its account could.
  **What you will see:** nothing, when you run commands as the account that
  runs the server, which is how BA3 is used. A job from another account, or
  from a tool that does not prove itself, is refused with "paths mode is not
  enabled on this server" until its folders are listed; one that reached
  another account's server is refused with a message saying so. The desktop
  app and the CLI must be updated together (the app asks the CLI to sign). A listed folder that is not absolute or does not exist stops the
  server at startup. After the server restarts, finished jobs are listed as
  before with no check, and an interrupted job whose files are all done is
  completed as before; a job that will run again is checked again, and one
  that is now refused is shown as failed with the reason, its unfinished
  files closed with it, keeping the results it already wrote. A cancelled
  job whose files were still open when the server stopped now has them
  closed as cancelled at the next start, where they used to stay open. Restarting a job checks its paths again, under
  the authority of whoever restarts it. **What does not change:** commands
  that send transcripts to a server on another machine, and direct runs.

- A job the server stopped while it ran, found at the next start with every
  file finished and one of them failed, is now shown as failed with that
  file's reason. It used to be shown as completed. **What does not change:**
  such a job with no failed file is completed, as before, and a job with
  files left to run is resumed, as before.

- A submitted job whose recordings repeat a name, or reuse a transcript's
  name, is refused at submission: each file is tracked by its name, so the
  two used to share one status and one's result was lost. Two submitted
  transcripts whose names this server's disk treats as one file (names that
  differ only in letter case on a Mac) are refused instead of one silently
  replacing the other.

- A paths-mode job submitted with `--before` keeps each file's earlier
  version when it is restarted or resumed after the server restarts. Before,
  the earlier versions lived only in memory, so a restarted or recovered job
  silently processed every remaining file from scratch. Jobs stored by an
  earlier version have no earlier versions recorded and run without them,
  as before.

- A job's `media_subdir` must be a relative path of plain folder names: an
  absolute path or one with `..` is refused at submission, since joined to a
  media root it named a folder outside that root. A media mapping is no
  longer inferred from a submitted folder whose path climbs with `..`.
  Ordinary subfolders are unchanged.

- Two files in one paths-mode job that would write one output, or where one
  file's output is another file's input, are refused when the job is
  submitted, judged by the file each path names: a symbolic link, a hard
  link, a letter case or Unicode difference the disk ignores, `.` or a
  doubled `/` no longer let two outputs that are one file through, which
  used to overwrite one file's result with another's. On a case-sensitive
  disk, names that differ only in case remain two files. A file may still be written over its own
  source. A dangling symbolic link (one whose target does not exist yet)
  inside an allowed folder is refused. A submitted folder outside the allowed
  folders no longer refuses the job; it is just not searched for media.

- In job listings, a paths-mode file is named by its path relative to the
  folder given to the command (`A/01.cha` and `B/01.cha`), where it used to
  be shown by its file name alone, so two files of the same name in
  different subfolders merged into one entry and one's progress or error was
  lost. Two inputs that would still show the same name are refused at
  submission. Files in one folder show as before.

- `transcribe` now writes the right `@Media` name for a recording whose
  name has a dot before its extension: `session.2.mp3` is recorded as
  `session.2`, where it was cut to `session`. Other names are unchanged.

- A stored job whose language the server cannot read is no longer brought
  back after a restart as an English job. It is left out of recovery with a
  warning naming its stored value, as a job with an unknown command already
  was, and its database row is kept unchanged.

- `morphotag` no longer fails a whole file when the model's analysis of one
  utterance cannot be used (no analysis came back, it does not map to
  `%mor`, it does not match the utterance's words, or its tokens cannot be
  placed on them). That utterance is left as it was, with no `%mor` or
  `%gra`; every other utterance is analysed, and the file is written and
  reported as needing review, naming each such utterance and why. An
  utterance with words is also no longer reported as analysed when the
  model returned no items for it, and an earlier run's `%gra` is no longer
  left beside a new `%mor` that has none. Files that already worked are
  unchanged.

- A server now listens only on its own machine unless `server.yaml` (or
  `serve start --host`) names another address. Before, it listened on every
  network interface by default, and since it has no authentication and
  accepts paths on its own filesystem, any machine that could reach it could
  have it read or write files. Running jobs from the same machine is reached
  as before (paths mode there now also needs `paths_mode_roots`; see the
  entry above). A server that other machines should reach must now set
  `host: "0.0.0.0"` (or an address) explicitly.

- A submitted file whose name is absolute, contains `..` or `.`, repeats
  another file's name, or needs another file's name to be a folder is now
  refused when the job is submitted, before anything is written. Before, such
  a name could place the file outside the job's folder or overwrite another
  submitted file. Ordinary names, including ones with subfolders, are
  unchanged.

- More mistakes in a job request are now refused when it is submitted
  instead of producing a wrong job: two files writing the same output path,
  a `display_names` list of the wrong length, and paths-mode fields sent with
  file content. `utseg` in a language with no segmentation route is refused
  at submission even on a server that has not yet started its workers, and
  when submitting directly without a server; before, such a job was
  accepted and failed later.

- `align` no longer fails a whole file when the aligner's answer for one
  stretch does not fit that stretch (a time outside it, or timings for a
  different number of words). Only that stretch's words are left without
  timing; the file is written and its review counts them as `refused`. A
  cached answer timed outside its stretch is now ignored and that stretch is
  aligned again. Files that already aligned are unchanged.

- `morphotag` no longer refuses a file whose utterance holds an annotated or
  replaced item that is not a `%mor` word, such as `wait &+w [=! laughs] .`
  or `them xxx [*] .`. Such files used to stop with "the run walk counted N
  words where extraction found N-1". BA3 now takes each utterance's words and
  the stretches a tokenizer may merge from Chatter 0.34.3 in one piece, so the
  two can no longer disagree. Output for files that already worked is
  unchanged.

- A model request that this machine can never hold no longer waits for
  memory indefinitely while the job looks busy. When the machine can align
  no part of a file with the chosen engine, the file fails, naming the least
  it needs and what the machine can offer. On a 16 GB machine this is what
  `align` with the Whisper aligner does: it needs about 13 GB at peak for any
  stretch. When only some stretches of a file are too large for the machine,
  just those are left without timing and the file is written, reported as
  written with diagnostics, with each stretch and the sizes in its review.
  Nothing switches to another engine on its own. Requests that only have to
  wait for other work to finish still wait.

- A cancelled or restarted run can no longer write onto a job's files after
  it has been superseded, and a finished file can no longer be finished a
  second time. Previously a file task stopped mid-step could, rarely, mark a
  cancelled file done or count it twice. The completed-file count is now
  computed from the files' states rather than kept separately. The same holds
  for the job itself: a superseded run can no longer mark the job running,
  change its worker count or requeue it. A file attempt that started just as
  its run was superseded is now closed in the attempt history instead of
  being left open.

- A job refused before or during dispatch (for example a command that needs
  CHAT input given a file without it) now records its reason on every file it
  left unfinished, not only on the job; those files used to say only that
  they "did not reach terminal status". The refusal now travels back to the
  run that owns the job instead of being written on the side.

- Qwen output no longer fails a file for any timing or punctuation defect,
  in `align` or `transcribe`. Two units timed backwards against each other
  untime their window; a unit decoded without a usable time is untimed in its
  position; a span too short to survive placement at a large recording offset
  is untimed; and when the aligner's units do not spell the recognized text,
  the window keeps the recognized text untimed rather than the aligner's
  spelling. Each case
  logs a warning naming the recording window and the defect, and every other
  window keeps its timing. The Qwen FA cache revision is now
  `timing-defects-untimed-v3`, so earlier Qwen FA cache entries are recomputed
  once.

- Cancellation now owns job-slot and host-memory waits before worker preparation.
  Completion, failure and deferral consume the run's claim; delayed terminal-job
  tasks cannot start another run. Shutdown supersedes old cleanup so unfinished
  files remain resumable instead of becoming user-cancellation errors.

- Complete primary alignment no longer speculatively prepares or infers an
  exact-window retry under gap healing. Only actual missing slots after
  projection and kept-bullet imposition can issue a consuming retry attempt.
  Actual retry observations remain in diagnostic evidence; accepted primary
  timings are preserved.

- Raw FA evidence no longer overwrites its derived-timing fallback in SQLite.
  Storage derives distinct layer addresses from the admitted response's own
  request identity and engine namespace. Existing raw evidence and older
  timing-only rows remain readable under the same admission policy.

- FA cache lookup and prepared inference carry a unique reply ticket for each
  awaited request. Completing a result consumes its ticket; duplicate writes
  and choosing another ledger are unavailable. Shared-input projections retain
  distinct tickets and one raw-evidence owner. Missing or malformed responses
  still fail at their admission boundary.

- UTR evidence from a different source now stops alignment as a typed internal
  recovery failure. It cannot be downgraded to provider unavailability or
  continue into output/retry. Ordinary provider shortfalls remain recoverable.

- Cancelling during worker preparation now stops the whole dispatch, including
  extra-worker startup before any file starts. The run-owned cancellation scope
  closes queued files and prevents the cancelled warmup from continuing into
  transcription. Runner completion consumes its generation-bound claim; a restart
  cannot interleave with the old run’s queued-file cleanup. Completed outputs
  are preserved.

- Qwen transcription and alignment no longer fail a whole file when the
  aligner gives one character an unusable time (past the end of its audio,
  reversed, negative or not a number). That character is left untimed, the
  rest keep their timings, and the aligner's report is logged as a warning for
  investigation. Cached Qwen alignments from earlier versions are not reused,
  since they were admitted under the old rule.
Alignment behavior in this candidate:

- Valid supplied utterance windows can proceed beyond the former fixed duration
  policy, using loaded-model constraints and source-bound request admission.
- `--main-bullets keep` permits one exact supplied-window retry for missing word
  timings, preserving already accepted timings.
- Packed and monotonic UTR paths avoid former universal execution-work cutoffs;
  remaining storage/candidate policies still apply.
- Live progress advances as individual results are retained, and cancellation
  remains distinct from an unexpected system failure.
- Mixed Cantonese/Latin source content is retained during model preparation.

Implementation details follow.

- UTR graph construction consumes input-owned episode preparation rather than
  accepting turns and a detached capacity. Graph and corridor construction reuse
  the same observed episodes; prefix offsets replace repeated following-run
  sums and an end-offset fallback. Materialization checks cancellation and
  reserves actual node/word populations. Existing graph/storage/candidate
  quotas remain pending shared host-memory admission.

- Alignment publishes each retained request result before advancing to the next
  model request, instead of retaining the entire batch before updating progress.
  Ledger-owned counters include reused, cached and shared output units. A
  completed counter can still include untimed words; final diagnostics remain
  authoritative. Optional supplied-window recovery uses a single-request owner
  and returns one result directly.

- Monotonic fuzzy correspondence no longer rejects inputs at a universal
  64-million word-pair cutoff. Input-owned preparation compares distinct original
  spellings once and reuses only complete candidate rows. Sparse scoring uses
  separate forward and backward states, releases each phase's scratch, and never
  fills uncomputed ranks with zero. Candidate refusals report the actual caller
  allowance; remaining resource policies still await adaptive host admission.

- Monotonic literal correspondence no longer rejects a storage-admitted proof
  because its prospective work exceeds 64 million operations. The consuming
  proof owns its exact input, checkpoint stride and candidate allowance; caller
  interruption remains supported. This repairs a reproduced near-matching
  5,000-word case with only 4,999 optimal edges. Remaining legacy storage and
  candidate policies still await adaptive host admission.

- Packed UTR proof collects all-optimal candidates in per-word bit blocks,
  admitting only newly observed positions before mutation. Repeated candidate
  observations no longer allocate or search a global tree of word/position
  pairs. Only a complete proof materializes addressed word evidence. Declared
  test checkpoint strides now enter before survey/admission; admitted geometry
  cannot be changed afterward. Existing resource caps and matching policies
  remain unchanged while shared-memory admission is completed.

- FA virtual preparation forbids numerical fallback for unsupported metadata
  operations. One admitted owner couples the copied model, virtual epoch,
  storage census and allocation ledger; attention calls retain that ledger.
  Copy validation precedes mode changes, and the parameter/buffer census is no
  longer repeated. Missing metadata is an explicit preparation failure, not
  permission to run a real kernel on zero inputs to discover its shape.

- Virtual FA attention projection now observes internal score, softmax and mask
  allocations through the installed composite kernels. Bound virtual calls keep
  their original inputs and epoch; missing capabilities refuse explicitly.
  Selecting math attention alone had left these allocations hidden behind an
  output-only FakeTensor result. Normal request admission and source-bound
  partitioning consume the revised demand; no acoustic model is run twice.

- UTR canonical witness preparation retains matching prefixes/suffixes once
  and scores only the unmatched interior. Complete witnesses allocate no row.
  Input-bound consuming admission chooses an affordable scalar or packed
  representation before execution instead of using a one-million-cell switch;
  a refused projection cannot hide an affordable equivalent representation.
  Matching/correspondence semantics and cancellation remain unchanged; the
  remaining fixed resource policies still await adaptive shared-memory admission.

- Whisper and Qwen retain admitted fixed preparation facts once per loaded
  model, including geometry and model-storage accounting. Qwen carries its
  model and convolution geometry together; Whisper pins its alignment heads
  and tokenizer prefix. Invalid fixed metadata stays refused for that epoch.
  Request bindings, text/shape checks and isolated virtual projection remain
  per request; no cache identity changes.

- Alignment and UTR preparation producers retain large asynchronous state
  machines behind owned pinned futures, including the legacy direct CLI path.
  Parents embed compact handles while admitted inputs and request/cache
  authority remain single-use. This removes a caller-specific retry workaround
  without changing command forms, alignment policies or cache identities.
  The existing CI lint invocation now checks large futures, stack frames,
  stack arrays and value arguments for its Rust targets.

- CPU forced-alignment preparation includes internal convolution scratch that
  virtual operator outputs did not expose. Slow MM and NNPACK use distinct,
  source-qualified allocation paths, including copies and grouped-output
  lifetimes. NNPACK uses its own sizing-only query; the model is not run again.
  Unqualified CPU layouts or sizing outcomes report preparation unavailable.
  Process-memory and retained-workspace qualification remain separate.

- MMS alignment retains one validated immutable alphabet for preparation and
  execution, plus fixed loaded-model metadata for its request preparer.
  Requests no longer rebuild the vocabulary or requalify fixed native-layout,
  device and model-storage facts. Input-shaped projection, constraints and
  memory leases remain per request; this does not change alignment cache keys.

- UTR's admitted packed correspondence search no longer stops when its
  diagnostic work counter reaches 64 million operations. Work totals retain
  exact counts or an explicit lower bound on numeric overflow; they cannot
  reject a proof. Preparation/representation work, storage and candidate limits
  remain while shared-memory admission is being completed. Full/viable row
  admission now shares one owned graph survey instead of repeating preparation.
  CPU search clears the preceding ASR-window progress counts so a completed
  provider stage does not misleadingly remain displayed as completed recovery.

- `align --main-bullets keep` and `exact` may recover missing word timing with
  one exact supplied-window attempt. It uses the complete utterance without
  trailing padding, leaves accepted primary timings unchanged, and retains
  explicit unresolved results. Preparation, cache and model/memory admission
  remain shared; cache-required runs never infer. This replaces the earlier
  promise that these policies affect output only.

- Forced alignment checks complete utterances against the loaded model's input
  constraints and projected memory, replacing fixed per-utterance duration
  refusals. Resource-driven splits preserve source anchors, disjoint answer
  ranges and explicitly unavailable words. Temporary memory pressure waits for
  a shared coordinator lease instead of changing transcript geometry.
- Alignment preparation has one owner per immutable input. Initial and child
  cache hits skip decoding and model preparation; repeated context proposals
  reuse preparation, shared contexts execute once, and fallback reuses prepared
  PCM and text. The CLI and dashboard show `Preparing alignment` during this
  work. FA evidence schema 11 records actual resource or decoder constraints.
  This changes the internal worker and shared-memory ledger contracts: server,
  workers and clients sharing the ledger must be upgraded together.

- MMS forced alignment runs its encoder in inference mode, avoiding an
  unnecessary autograd graph. One typed label sequence now owns source-word
  partitions through native CTC result admission; incomplete or surplus label
  spans are rejected before they can produce word timings. A new MMS FA cache
  identity prevents earlier unchecked results from hiding this repair.

- Cantonese forced-alignment romanization preserves unmapped source spans
  inside mixed words instead of dropping them beside recognized characters.
  The romanizer must account for the complete source word; malformed or
  incomplete results are reported as invalid model output. The changed input
  shaping has a new FA cache identity, so prior results cannot mask the repair.

- Stopping a job now records its unprocessed files as cancelled, instead of
  reporting a system failure for each file that was still queued. Completed
  output and diagnosed files keep their existing results. A runner that ends
  unexpectedly still reports a system failure for unaccounted work.

- File status now shows worker preparation and measured model-download growth,
  including during a cold worker's startup and on-demand loads over stdio,
  shared-GPU and TCP request paths. Host-memory waits during worker startup
  reach the file as well. Preparation ends on success, failure or cancellation
  and restores the pipeline's current stage and counts. Cancelling startup
  also cancels its owned child task and reaps a not-yet-ready worker instead
  of detaching it with an open wait. These display changes
  do not change model residency or memory admission.

- A worker start or model load waiting for host memory now makes room
  itself: it retires the pool's largest idle worker and tries again, one
  worker at a time, instead of waiting for idle workers to leave on their
  own. Workers that are serving requests are never retired for it.
- Model memory reservations are sized from what a model holds while it runs
  a request, not from what loading it adds. Loading leaves most weights
  unread until the first request, so the old figures were far too small:
  local pyannote now reserves about 2.8 GB while loading (was 0.5 GB), the
  speaker-embedding model 0.6 GB (was 0.5 GB), and coreference 3.2 GB per
  batch (was 0.8 GB). A loaded model's reservation also keeps the part its
  first request has yet to read, rather than dropping to a quarter of it.
- Known issue: coreference memory grows faster than the document it
  resolves, and a coref job sends each transcript as one document. A long
  transcript can need far more memory than its reservation (tens of GB in
  the worst case measured), enough to exhaust a laptop. How coreference is
  bounded is not yet decided.
- Two settings are renamed, because neither ever was a timeout:
  `worker_ready_timeout_s` is now `worker_startup_stall_s` (default 300) and
  `ensure_task_timeout_s` is now `ensure_task_stall_s` (default 120). Each is
  how long a starting worker, or a model load, may go without reporting
  progress. A configuration file still using an old name fails at startup,
  naming the key; rename it. The new keys refuse `0`.
- A worker waits for host memory instead of failing after a fixed time. When
  the machine's memory is reserved by other work, a worker that cannot start
  and a model that cannot load wait in turn until it is free: the file shows
  "Waiting for host memory" and the server log says what it waits for once a
  minute. A worker's start used to give up after `worker_ready_timeout_s` of
  waiting and fail the file. Cancelling the job ends the wait. Only a model
  the machine can never hold, with what its worker keeps resident and
  `memory_gate_mb` kept free, is refused, at once, naming the sizes, and it
  is not retried.
- Every model a worker holds is now reserved with the host's memory
  coordinator, each by its own load, for as long as the worker holds it: the
  local pyannote pipeline, the speaker-embedding model and coreference
  included, which nothing reserved before (a worker holding Whisper and local
  pyannote could be under-reserved). A worker's own start reserves only its
  baseline (Python and its libraries, about 350 MB), not a whole profile's
  worth of models, so on a full host a worker starts and its model waits,
  rather than the start being refused. The sizes are in the memory-safety
  chapter, each marked measured or estimated. All batchalign3 processes on a
  host must run this build or later: an older one cannot read the new
  reservations in the shared memory ledger. `BATCHALIGN_SPAWN_MIN_MEMORY_MB`
  is gone; the coordinator's reserve (`memory_gate_mb`) is the one floor.
- A TCP worker daemon reports its startup progress and its ready line on its
  standard output, as a stdio worker does, under the startup stall window. It
  printed only a ready line, on standard error, which the server waited for
  under a fixed limit and stopped looking for after 100 other lines.

- Cantonese forced alignment (`--fa-engine wav2vec_canto`) now romanizes words
  only for Cantonese (`yue`), as documented. It romanized every language: the
  aligner's language was never recorded, so it stayed `yue` whatever the
  worker served. A non-Cantonese file aligned with this engine now has its
  words aligned as written.
- A Rev.AI (or whisper.cpp) job's worker no longer loads a local recognizer.
  When the plan names no worker-hosted ASR engine, the worker's ASR load now
  loads nothing; it used to guess one (FunASR for Cantonese, Whisper
  otherwise) whenever no Rev.AI key had reached the worker. The transcript's
  engine was never affected: Rev.AI is the default for every language,
  Cantonese included, and the Cantonese reference no longer says FunASR is
  the default for `yue`. Pass `--asr-engine funaudio` to use it.
- No worker loads a model when it starts, on any host. Each model loads
  before the first file that needs it, with progress, and the wait lasts as
  long as the download keeps growing. On a large host (more than 48 GB) a
  first file therefore waits for its model to load instead of finding it
  preloaded; in exchange a worker holds only the models its own jobs asked
  for (an align job's worker no longer holds a recognizer it never runs, and
  a morphotag worker no longer holds utterance-segmentation or coreference
  models). Diarization by local pyannote, `speaker-identify` and `coref` no
  longer download their models inside the first file, where a slow download
  could time that file out and the retry started it over. A coref worker
  holds its model only while a batch runs. Jobs using different speaker
  models share one GPU worker, which loads each model the first time a
  request asks for it. A coref job's readiness check now prepares the
  English worker its files actually reach. A model this machine is refused
  (a gated repository with no accepted terms) is reported as an access
  denial naming the repository and the remedy, and is not retried, as it was
  when it failed inside a file.
- The NeMo speaker engine is removed. It was never installable: no NeMo
  package was ever a dependency, so `--speaker-engine nemo` could not run in a
  standard install. `--speaker-engine nemo` is now refused at the command line
  as an unknown value; the choices are `pyannote` and `pyannote-ai`. A stored
  job or engine override that still names `nemo` is refused as an unknown
  speaker engine rather than run on a different one.
- A model a worker has to download is now fetched before the worker accepts
  work, and the wait has no fixed time limit: BA3 waits as long as the
  download keeps growing, and stops only when nothing new has arrived for
  `worker_ready_timeout_s` (default 300 s) or, on medium-memory hosts,
  `ensure_task_timeout_s` (default 120 s). Both settings now mean "time
  without progress" rather than "total time". Previously a first-time
  Paraformer download happened inside the first transcription and could time
  that file out, and the retry started the download over; a first-time Qwen
  download could likewise exceed the 300 s startup limit.
- The Paraformer models (checkpoint, voice activity, punctuation) are
  downloaded from ModelScope at their pinned versions and loaded from disk,
  like the SenseVoice ones from Hugging Face; FunASR no longer resolves any
  model name against a hub itself. A model is loaded only when its files are
  complete: one an interrupted download left partial is completed first.
- Every model a worker downloads while starting now reports its progress:
  Whisper alignment, the MMS alignment models, Qwen alignment, Seamless and
  NLLB translation, the machine-ear models, Stanza language packs and lemma
  resources. Before, these said only "downloading" and "done", so a long
  download could be judged stalled. The pyannote pipeline, speaker embedding
  and Stanza coreference report progress too. A download is announced only
  when data actually arrives, never guessed in advance: a guess called a
  partially downloaded model "cached" and let it download without a word.
- Loading Qwen ASR no longer says "first-run download may take several
  minutes", since its models are downloaded (with progress) before it loads;
  it now reads "Loading Qwen3-ASR model <name>". The model name it logs is
  the one that loads, which a `qwen_model` override could previously
  misstate.
- Whisper alignment, Seamless and NLLB translation, Qwen alignment and the
  machine-ear models now download before they load, like the ASR models, and
  record the exact revision that loaded. Whisper alignment no longer makes a
  separate request just to learn its revision.
- A Qwen ASR checkpoint named in the old spelling (a `qwen_model` override
  without `-hf`) is now refused with the corrected name before anything
  downloads. It used to be refused only after its download.
- A benchmark file that is retried now says when the retry happens
  ("retrying in N ms"), as the other commands' files do.
- On a fresh install, the Stanza resource catalog download is announced as
  it starts and when it finishes. It is smaller than the size progress is
  reported in, so it would otherwise have downloaded without a word.
- On a shared GPU worker, a model load that reported download progress was
  failed by its own progress report. Progress now reaches the load and keeps
  it waiting.
- A download that slows to a trickle (under 1 MiB per stall window, about
  3.4 KB/s at the default) counts as stalled, so the worker is replaced and
  the load retried rather than waiting days on a stuck connection.
- Starting a job's worker is retried after a transient failure (a crash, a
  stalled download), with the same three attempts and backoff a request gets.
  It used to fail the whole job at the first such failure.
- A worker reports the runtime identity it started with. It used to observe
  it after loading its models, and loading FunASR's dependencies changes the
  installed-package inventory Python sees, so a FunASR worker could be refused
  as "a different runtime" by its own server. A refusal for a different
  runtime now names the component that differs, with both values.
- FunASR is now 1.4.22 (was held at 1.4.12). Releases 1.4.13 and 1.4.14
  required NumPy below 2 and stay excluded; 1.4.22 installs with NumPy 2.
- A transcript refused before processing because it is not valid CHAT now
  says so, and names the line of each problem: "the input transcript is not
  valid CHAT: line 7: E316 ... Correct the transcript and submit it again;
  nothing was written". It used to read "CHAT replacement admission failed"
  or "CHAT pre-validation failed", which named an internal stage, read as
  Batchalign having broken the file, and gave no line. The refusal still
  happens before any media or recognition, so it costs nothing. `merge-verify`
  and the UTR replay evaluation report refused drafts the same way.
- Whose fault a refused admission is (the transcript's or the tool's) is now
  decided once, from the failure's own kind, and the message, HTTP status and
  failure category all follow it. Previously each re-derived it from a flag,
  which counted a parser that could not retain its source as invalid input
  (HTTP 400, `Validation`); it is now an internal fault (HTTP 500, `System`),
  as Chatter documents it.
- `--merge-abbrev` is now a `transcribe` option only, and it merges with true
  timing. Single letters the recognizer emitted for an abbreviation (`F B I`)
  are merged into one word (`FBI`) on the recognizer's own words, before the
  transcript is built, so the merged word is timed from its first letter's
  start to its last letter's end. Letters of different speakers are never
  merged, and a run with an untimed letter is kept as letters rather than
  given a span nobody observed. The output's stamp carries `merge_abbrev=true`
  when the merge ran. The merge used to rewrite the finished CHAT, which could
  give a merged word no truthful timing.
- `align`, `morphotag`, `utseg`, `translate`, `coref`, `compare` and
  `benchmark` no longer accept `--merge-abbrev` or `--no-merge-abbrev`; both
  are refused at the command line. On `align` the flag never produced a
  merged file: the merge changed words the alignment had admitted, so every
  file it touched was refused. A job stored by an earlier server with
  `merge_abbrev` in its options still loads; for these commands the key is
  dropped, and a stored `true` is logged as a warning naming the job, which
  does not merge.
- When `transcribe` joins two recognized words into a known English compound
  (`air` `plane` becomes `airplane`), the merged word is now timed from the
  first word's start to the second word's end. It used to keep only the first
  word's timing, so its bullet ended where the second word began. A pair with
  an untimed word is now kept as two words rather than merged.

## 0.8.8 (November 5, 2026)

- The provider accounts (the Rev.AI key, Tencent's keys and engine, Aliyun's
  keys) are read once, when the server starts, into one snapshot that every
  worker spawn hands keys from. The keys used to be re-read from `~/.batchalign.ini` at
  every spawn while the engine was fixed at start, so a running server could
  hold one account's keys beside another's engine. A change to the file takes
  effect on a server restart.
- An aligned file's stamp names the models its timing recovery used:
  `utr_model=` beside `utr=`, written as transcribe's `asr_model=` is (for a
  Tencent account, the engine it chose, such as `tencent-asr@16k_zh_en_2.0`).
  The names come from what the recognition responses reported, fresh or
  replayed from the cache, never from the request; a pass whose responses did
  not all name the same models (a replayed older cache row names none) writes
  `utr=` alone. A recovery pass now reports `NothingUntimed` or `Recovered`
  with its models, so "recovery ran" is no longer inferred from its evidence.
- Whether a Tencent recognizer separates speakers is decided by the account's
  engine when the job is planned: an engine that cannot (`16k_yue`,
  `16k_zh-PY`, `16k_zh-TW`, `16k_en_large`, `8k_en`) is asked for no
  separation and needs no count, as Whisper is. It used to be sent
  `SpeakerDiarization = 1`, which its documentation does not accept.
- Tencent recognition uses the engine the account names in
  `engine.tencent.model` (the `[asr]` section of `~/.batchalign.ini`, beside
  the Tencent keys), read when the server starts and checked against a closed
  list of Tencent's engines with each one's billing tier and languages.
  BA3 no longer builds the engine name from the language: it sent `16k_yue`
  for Cantonese, `16k_zh_large` (no longer in Tencent's documentation) for
  other Chinese, and `16k_` plus the two-letter code otherwise, naming
  engines such as `16k_ja` that Tencent serves only without word timings.
  Tencent bills each tier from its own resource pack, so BA3 picks no default:
  a Tencent job on an account without the setting is refused before upload,
  naming the line to add, as is a language the chosen engine does not
  recognize. Submission's two Chinese-only lists are gone: it asks the same
  list whether any Tencent engine recognizes the language, so English is
  admitted for an account whose engine (such as `16k_zh_en_2.0`) recognizes
  it. A billing refusal (`FailedOperation.UserHasNoAmount`, and now
  also `ResourceNotFound.UserHasNotOpenedService`) names the engine and the
  tier the account holder has to buy or restore. The engine is part of the
  recognition-cache identity, so changing it never replays another engine's
  words.
  **Action needed:** an account that uses Tencent must add
  `engine.tencent.model` and restart its BA3 server.

- `--no-server` beside `--server` (or a `BATCHALIGN_SERVER` environment
  variable) is refused, naming both. The named server used to win and
  `--no-server` was silently ignored, so a user who set the variable once and
  later asked to run locally sent the job to that server. The three routing
  flags are now read once into one route that both the run and `--dry-run`
  follow, so the plan cannot route differently from the run.
- Rev.AI evidence cached before 2026-11-03 under a non-MP3 recording's old key
  is found, not re-bought. That day the declaration of every non-MPEG upload
  changed to its true container (`audio/wav`, `audio/flac`, `audio/ogg`,
  `audio/aac`, `audio/mp4`), which changed such a recording's evidence key, so
  its next `transcribe` would have paid Rev.AI again for a transcript the cache
  already held. Each request now derives, beside its key, the key it had
  before (`LegacyEvidenceKey`: `SameAsCurrent` when the two presentations are
  equal, which is MPEG audio at a `.mp3` path; `Distinct` otherwise, so an
  MPEG file under another name consults its old key too). A miss under the
  current key consults the legacy key once, under `UseCache` and
  `RequireCache` alike (a forced refresh consults neither), admits the stored
  envelope against that key, stores the evidence under the current key through
  the same writer a commit uses, drops any pending-job record the current key
  held, and uses it; the run's evidence trace says `replayed_from_legacy_key`
  and every later run says `replayed`. The legacy entry is left in place.
- `--auto-speakers` with `--asr-engine tencent` is admitted when a dedicated
  diarizer runs. The speaker plan refused the pair by name whenever the
  recognizer was Tencent, because Tencent's integrated diarization must be
  given a count; with `--diarization enabled` that diarization is not what
  labels the speakers (the dedicated engine's labels replace the recognizer's,
  and that engine infers the count), so the refusal was about a stage the run
  does not use. `SpeakerPlan::admit` now decides on the pair (separation,
  count): with a dedicated diarizer the recognizer is asked for no separation
  of its own, whatever the count; Tencent alone with `--auto-speakers` is
  still refused by name, and the message now also names `--diarization
  enabled` as the way to have the count inferred.
- `align` on a file whose `%wor` is complete runs without the recording. Media
  resolution, conversion and probing ran for every file before the cheap
  `%wor`-refresh path was reached, so an already-aligned transcript whose
  recording was not where the search looked failed although nothing on that
  path reads audio. The route is now decided once at admission
  (`fa::AlignRoute::decide`): a declared no-op and a complete-`%wor` file take
  `WithoutRecording`, whose file task holds no recording by type; everything
  else takes `NeedsAudio`, the only route that resolves one (`ResolvedMedia`,
  built in that arm alone). The refresh's output stamp says
  `timing=refreshed_from_wor`. `--override-media-cache` (or
  `--override-media-cache-tasks forced_alignment`) now asks for a complete
  file to be aligned again from its recording, which is then required and
  refused by name when missing; before, the flag never reached such a file.
  When the refresh strips a backward utterance's retained timing (the anchor
  drift shape), the completion report names those words as needing a run with
  the recording (`needs_recording` cause) rather than as a measured removal
  (`removed`), and the file finishes diagnosed. Two consequences of deciding
  the route first: a `--before` prior beside a complete-`%wor` file is no
  longer read, so that file is refreshed from its own `%wor` instead of being
  aligned against the prior; and the stamp's `incremental` field is now a
  fact about the run (a prior was aligned against) rather than about the
  request, so a refresh never says it. Inside the pipeline the refresh is its
  own entry (`refresh_from_complete_wor`) and the aligning entries take an
  active attempt by type, so a preserved or complete file cannot reach them.
- A repetition at a Whisper window seam that cannot be attributed is kept once
  and marked, not refused. A long recording is decoded in windows that share
  audio at each seam, and the two decodes of the shared stretch are
  reconciled: a word both heard at the same time is one word. When the match
  could not be attributed (two earlier observations fit the incoming one, the
  one that fits is already claimed, or the matches cross), the whole recording
  was refused ("Whisper overlap has ambiguous repeated observations"), so a
  localized uncertainty about one word cost every other word. The reconciler
  now keeps the earlier window's copies, drops the later window's, and records
  the decision as a typed `SeamAmbiguity` (the seam's time, the text, the
  window whose copy was dropped, the kept copy's interval) where the stitch is
  decided. The record travels on the ASR response, is placed on the utterance
  that keeps the copy once the utterances exist (by the copy's timing, which
  retokenization keeps while it rewrites words), and is written there as a
  `%com` tier by the same renderer as a dropped recognizer token
  (`batchalign window seam at 30120 ms: repeated "go" kept once, review
  here`). The job reports it as a new `window_seam_ambiguous` shortfall that
  counts the seams and locates the first twenty utterances as written, so the
  file finishes written with diagnostics (exit code 7) rather than clean. The
  `eval utseg-replay` rebuild places the same records, so a retained seam
  comment is reproduced rather than counted as a segmentation difference. An unambiguous overlap leaves no record and no comment.
  The refusal path is deleted.
- A job submission without a language is refused, and `align` is a per-file
  command. The `POST /jobs` body's `lang` defaulted to `eng`, so a client that
  omitted it had its job run as English with nothing said; the field is now
  required, and a body without it is refused at deserialization naming the
  field (the CLI and the dashboard always send one). The same default on the
  job records the server returns is gone too, and so is the dashboard's own
  `eng` fill for a record without a language. `align` has no `--lang` and has
  always aligned each file under the language its `@Languages:` header
  declares, yet its job record carried a hardcoded `eng` nobody declared; it
  now carries `per-file` like `morphotag`'s, in the CLI, the dashboard and
  submission validation (a job-level language on `align` is refused by name).
  Two consequences inside the pipeline: a file with no `@Languages:`, or whose
  first entry is not an ISO 639-3 code, is failed by name with no job language
  to stand in for it (the old `--lang` fallback, and the two messages that
  told the user to pass a flag align does not have, are deleted); and the FA
  worker is probed per language inside the align dispatch
  (`FaWorkerAdmission`), once per language per job, on the worker keyed by
  the language the files actually declare, so the FA engine that namespaces a
  file's cache rows is the one that aligns it. A job of several languages
  probes each once; a language whose model cannot load fails its own files by
  name while the others proceed.
- `--dry-run` plans a job and stops. A new global flag resolves everything a
  run resolves up to submission: the inputs discovered (a missing one is
  listed as the refusal the run would raise, and the rest is still planned),
  where the job would run (an explicit server, a local server already
  answering, the daemon the run would start, or this process), where that
  host would search for recordings, the engines and models as submitted, and
  every result path with what writing it does to the file already there. It
  prints the plan and exits 0 without submitting, starting a daemon, opening
  a pool or calling a provider, and writes nothing, not even the output
  directory or the pass-through copies. The plan is the same typed
  `PreparedSubmission` the run hands the daemon, built by the same two
  preparations (shared filesystem and content), so it cannot drift from the
  run; the content preparation that lived inline in the server submission
  path is now that second function. On a command with no job to plan
  (`serve`, `jobs`, `doctor`, ...) the flag is refused by name rather than
  accepted as a no-op. The CLI has no JSON output mode, so the plan is text.
- A recognizer token CHAT cannot hold is named in the transcript, not only in
  the log. Transcribe's last cleanup pass drops an ASR token of which no prefix
  is a legal CHAT word (Whisper's bare `:`, symbol runs); the drop was a
  `warn` line and nothing else, so a reader of the file could not tell a
  dropped token from silence. The drop is now a typed record
  (`DroppedAsrToken`) kept on the utterance that lost it, so it cannot drift
  from the words it stood among, and written into the file by the record's
  one renderer: a `%com` tier on the utterance (`batchalign dropped
  recognizer token ':' at 300-400 ms: not representable in CHAT`), or, when
  the utterance kept no word to write a line from, an `@Comment` in its
  place prefixed with its speaker; before, such an utterance vanished
  entirely. A control character, whitespace or the bullet delimiter in the
  token is written as its code point so the comment line stays valid CHAT,
  which the build's tests check with Chatter's full validation. The same
  records are written to the run's `<stem>_dropped_tokens.json` debug
  artifact beside the language-invalid word report, and the log line stays.
- `transcribe` refuses to replace an existing `<media>.cha` beside the
  recording unless `--overwrite` or an output directory authorizes it. Without
  `-o`, transcribe writes its result next to the recording, and an earlier
  transcript there (possibly hand-corrected) was replaced with nothing said,
  after the ASR had been paid for. Each destination is now decided once at
  admission, before any submission: fresh, a rewrite of the submitted source
  (`align`, `morphotag` and the other in-place commands, unchanged), or a
  replacement under an authority (`WriteDecision` in `cli/output.rs`). The
  authority is a type only two places can mint: the new `--overwrite` flag,
  and an explicit `-o DIR` (results were asked for under that directory). A
  generated destination that exists with neither is refused naming the file
  and both remedies, and no job, provider call or model run happens. The same
  rule covers every generated file that is not its input: `benchmark`'s
  `.cha` and CSV and `diarize`'s `.turns.json` beside the recording, and
  `compare`'s `.compare.csv` beside the transcript, so those three commands
  carry `--overwrite` too; the in-place commands do not offer it, since on
  them it would change nothing.
- `transcribe` and `diarize` require `--lang`; `auto` is the explicit opt-in
  to detection. Both used to default to `eng`, so a recording in another
  language that was run without the flag was transcribed, or its workers
  selected, as English with nothing said. An invocation without `--lang` is
  now refused by clap before anything is submitted, naming the flag
  (`--lang <CODE|auto>`), and `--lang auto` asks the recognizer to detect one
  language for the whole file as before. The flag is typed where it is
  parsed: `transcribe` takes a code, `auto` or a code-switched pair
  (`AsrLanguageRequest`), `diarize` a code or `auto` (`LanguageSelection`),
  and the `per-file` wire value, or a pair on `diarize`, is refused at the
  command line with the reason instead of surviving to submission. The CLI's
  submission builders no longer re-parse a language string: the typed
  `LanguageSpec` flows from the argument to the job. `utseg`, `benchmark`,
  `opensmile`, `avqi` and `speaker-identify` take the same typed values and
  keep their `eng` default, pinned by a test so a later removal is deliberate.
  Scripts that relied on the default must add `--lang eng`. The desktop app
  always sends a language and is unaffected.
- An untimed utterance beside measured neighbours gets a bounded search
  corridor, and is requested where it was refused before. Forced alignment
  searches for the words of an utterance it has no timing for inside an order
  corridor; in a region with more than one speaker that corridor's floor was
  0 unless the same speaker had an earlier retained bullet or the joint
  correspondence search named an obligatory preceding word, because a
  one-word turn was allowed to interleave with the turn before it. A short
  acknowledgement 16 s into a long recording therefore searched from 0, its
  window exceeded the engine's 15 s budget, and it was refused before any
  request; a listener found the word inside the corridor its measured
  neighbours would have given. The corridor's edges are now typed with their
  provenance: the nearest measured utterance before and after it in document
  order, whatever the speaker (a turn with no overlap marker begins after the
  turn before it ends and ends before the turn after it begins), the
  recording's edge only when no measured utterance lies on that side, or an
  overlap marker that withholds the bound. The same speaker's retained chain
  and the obligatory words still narrow it. Heard words are unaffected: a
  candidate hull keeps its same-speaker containment check, since where the
  words were heard is the evidence. Grouping records each corridor as a
  `search_corridor` decision (`search window 1600ms-15250ms from the order
  corridor; floor: 1600ms from utterance 0's measurement; ceiling: 15250ms
  from utterance 2's measurement`), carried into the FA evidence file as a
  `search_corridor` field (schema 10), so a refused window is explained
  beside its refusal. Files with unheard short turns between heard ones gain
  requests, and timings, where they had none.
- An utterance marked `+<` keeps its timing when its measured start precedes
  the previous line's start. Forced alignment's timing-order pass used to
  strip every word timing of such an utterance, because CHAT's start-order
  rule forbids writing the earlier start on the later line; for a
  seven-word turn measured to begin half a second early, that threw away
  seven writable words to avoid one unwritable start, on a turn the
  transcriber had already marked as overlapping the line before it. The
  `+<` marker is now the evidence: the utterance's start is
  raised to the previous accepted start, words wholly before that start
  lose their timing, the word straddling it is cut to begin there, and the
  rest keep their measured times, so the written file is valid CHAT with
  the overlap the transcriber asserted now timed. An utterance without the
  marker is stripped as before (the transcriber did not say the lines
  overlap, so the early start is more likely a model error), as is a marked
  one with no timed extent after the previous start. The decision is
  recorded as `start_raised_to_preceding_start`; the completion account
  reports a dropped word as `measured 26774-27174 dropped before the CHI
  start 27333 (line index 7), to which the utterance's start was raised
  from 26774 (+< overlap); first kept word trimmed 133 ms`. FA evidence
  schema 9 becomes 10: the new `start_regression_raised` timing decision
  carries `words_dropped` and a `words_trimmed` list with each cut word's
  measured and kept extent, and the `words_trimmed` counts on the end
  clamp and the kept-end yield become the same lists.
- `ud_repairs=` counts every repair the morphotag worker makes, and each
  repair is made once. The morphotag provenance comment counted the
  dependency relations the worker rewrote and the padding feature values it
  removed; two other rewrites were applied and counted nowhere: a
  punctuation-only lemma on a lettered word replaced by the surface form
  (`bonjour` lemmatized as `...`), and a misspelled feature name respelled
  (Stanza's Italian `Verbform` written as `VerbForm`). Both are now reported
  by the worker like the others and counted into `ud_repairs=`, so a file
  that carries either says so, and the operator log line tallies them as
  `punctuation_lemma` and `feature_name_alias`. Counts rise accordingly for
  files the model does this to; Italian files with many finite verbs rise
  the most. The lemma repair also ran twice: the worker replaced the lemma
  and the server replaced it again on the way in, under a predicate of its
  own that disagreed with the worker's at the edges (the same was true of a
  padding relation, rewritten to `dep` on both sides). The server no longer
  repairs anything: one predicate, Rust's, decides what a punctuation lemma
  is on both sides (`batchalign_core.is_punctuation_lemma`, as
  `repair_feats` already did for padding), the worker is the one repair
  site, and the server refuses an analysis that still carries a value the
  worker should have repaired, naming the word, instead of fixing it
  silently. On the worker wire, the analyzed item carries one `repairs` list
  of every kind, each entry tagged by the `field` it rewrote (`relation`,
  `feature_value`, `feature_name`, `lemma`) with that field's own `kind`
  inside; the separate `feature_repairs` list is gone.
- `compare` loses two flags nothing read, and a gold typed with a typographic
  apostrophe conforms. `compare --lang` reached the worker gateway and was
  discarded there: the main transcript's morphotag has always read the
  language from that file's own `@Languages:` header, as `morphotag` does, so
  the flag only labelled the job record (and refused a corpus at submission by
  a language that was not the one used). `compare` is now a per-file command
  like `morphotag`: it submits `per-file`, takes no `--lang`, and is admitted
  per file against the Stanza registry; a compare job persisted under an
  earlier build with a job-level language is refused on restart with the
  per-file message. `compare --num-speakers` went only into the job record and
  is gone. In WER conforming, the contraction rules matched only the ASCII
  apostrophe (U+0027), so a gold typed with the right single quotation mark
  (U+2019, the curly apostrophe) in `he's` stayed one token while the
  hypothesis typed with U+0027 became `he is`, and the pair was charged as an
  error; both spellings are now one at the conformer's input, so U+2019
  expands exactly as U+0027 does and an unexpanded `don't` in either spelling
  equals the other. Scores of transcripts carrying U+2019 move accordingly.
- `--tui` and `--open-dashboard` act, and the dashboard opens once. Each pair
  of flags was two booleans with the positive one defaulting to true, so only
  `--no-tui` and `--no-open-dashboard` ever changed anything, and on macOS
  every interactive submission opened a browser tab: a shell loop over ten
  directories opened ten. Each pair is now one value with two spellings
  (passing both is refused at parse). Progress is the TUI or plain bars as
  before. The dashboard page now opens, in an interactive terminal (stdout a
  TTY; it was stderr), only on the submission that starts the local daemon;
  later submissions reuse the daemon and leave the open page alone, and a
  server the invocation did not start (`serve start`, launchd, `--server URL`)
  never opens one. `--open-dashboard` opens this submission's page whether or
  not the daemon was already running; `--no-open-dashboard` and the
  `BATCHALIGN_NO_BROWSER` backstop never open one.
- `--workers` and `--timeout` are refused, not ignored, when they would not be
  honoured. A daemon fixes both when it starts, and the server has no request
  that changes them. An invocation that passes either flag to a running
  daemon started with another value used to print a note and proceed under
  the daemon's values; it is now refused before anything is submitted (exit
  code 2), naming the daemon's values and the requested ones and the two ways
  out: `batchalign3 serve stop` and run the command again, or drop the flag.
  Passing no flag, or the values the daemon was started with, proceeds as
  before, and a daemon this invocation starts (or a `--no-server` run) honours
  the flags as before. A server the CLI did not start (`serve start`, a
  launchd service, `--server URL`) records neither setting, so either flag
  beside it is refused the same way; it used to be dropped silently. `bench`
  no longer declares its own `--workers`: it was never read, and clap preferred
  it over the global flag for `bench ... --workers N`, so that spelling ran
  under the daemon's cap; the global flag now applies. `--workers 0` (on a
  processing command and on `serve start`) is refused with the instruction to
  leave the flag out for auto-tune; it used to be forwarded as a cap of zero.
- `--auto-speakers` is accepted whenever the speaker engine takes it. The
  count was a property of the ASR plan, so every non-Rev `--asr-engine`
  refused it, even with `--diarization enabled` and a dedicated engine
  (pyannoteAI, pyannote, nemo) that infers the count. It is now the speaker
  plan's: a dedicated diarizer takes it whatever the recognizer, Rev.AI's own
  diarization takes it, and a recognizer that labels no speakers has nothing
  to refuse. The one refusal left, named at submission, is `--asr-engine
  tencent`, whose integrated diarization must be given the count. The other
  speaker-count rules are unchanged (a count of 0 is refused; diarization
  with a count of 1 is refused; counts above 255 are refused).
- A Rev.AI upload declares the media type and file name of the container the
  file is actually in, read from its bytes by ffprobe: `audio/wav` and
  `provider-media.wav` for a WAV, `audio/flac`, `audio/ogg`, `audio/aac`,
  `audio/mp4`, and `audio/mpeg` with `provider-media.mp3` for MPEG audio.
  Every upload used to be declared `audio/mpeg` and named after the source
  file's extension, which worked only because Rev.AI sniffs content. A file in
  a container the probe has not measured, or one BA3 does not send as is
  (Matroska, ASF), is refused by name before anything is uploaded. MP3 request
  keys are unchanged, so cached MP3 evidence replays as before; a WAV, FLAC or
  Ogg recording cached under the old declaration is a different evidence
  identity and is fetched again on its next run. Renaming a file no longer
  changes its identity, since the name was never what the provider received.
- Waiting for a Rev.AI job is bounded, and one failed status poll no longer
  ends it. A transcription is polled for at most two hours (language
  identification for twenty minutes), and a dropped connection, 5xx or 429 on
  a status poll is absorbed, up to five per wait. When either bound ends the
  wait, the paid job is not abandoned: the file fails as `provider_transient`
  with a message naming the Rev.AI job id and the cause, the job is recorded
  in the evidence cache against its request, and the next run of that request
  (the control plane's retry included) resumes the wait for the recorded job
  instead of uploading again; a committed transcript, or Rev.AI's terminal
  verdict on the job, removes the record. Before, a job Rev.AI reported in
  progress forever held the file forever, and a single transient poll failure
  was reported as the job's failure, so the retry re-submitted the media and
  paid twice.
- `align`'s completion report accounted for a word whose measured interval
  the run itself removed while enforcing timing order (a start-regression
  strip, a same-speaker end clamp, or a yield to a kept bullet) as
  "no positive interval in the final output (1 answered, ...)", which was
  false: the aligner had answered, and the finalizer removed the answer. In
  one job 424 of 516 untimed words sat in that bucket and could not be split
  by cause. Such a word now has the cause `removed`, recorded where the
  removal happens, naming the rule, the boundary it enforced, the line that
  supplied it and every interval taken away: for example `measured
  3500-4200 dropped at the same-speaker bound 3000 (line index 7)` or
  `measured 2 intervals 2000-3300 removed, utterance stripped: its start
  2000 precedes the INV start 5000 (line index 7)`. In the stored and served
  diagnostics it is `{"kind": "removed", "removals": [{"effect", "measured"}]}`.
  FA evidence is now schema 9: every stripping timing decision carries the
  `words_dropped` list the end clamp already had, and `dropped_word_timings`
  includes those intervals; schema-8 artifacts lack the lists.
- `transcribe`'s pre-CHAT boundary model could put the two copies of an exact
  repetition in different utterances, so `yeah I I went` with a model boundary
  after the first `I` was written as `Yeah I .` and `I went .` with no `[/]`.
  The cut now runs after the same exact-repetition analysis retrace detection
  uses and is not made inside a repetition: `Yeah I [/] I went .`. The
  offline replay policy `suppress-earlier-adjacent-boundaries-preserve-exact-retraces-v1`
  (`eval transcribe-replay --utseg-policy`), which was the only route to that
  guard, is gone, and retained utseg evidence is now schema 5; schema-4
  artifacts are refused by name and must be regenerated.
- The boundary model's question and exclamation predictions reach the
  written CHAT. Both of `transcribe`'s passes and standalone `utseg` wrote `.`
  at every model boundary; an utterance the model closed as a question now
  ends `?`, and as an exclamation `!`. The last child of a post-CHAT split
  still keeps the parent's own terminator, and a Stanza constituency boundary
  still writes a period. With the pinned Chatter the terminator is set on the
  child after the split; the next Chatter release's split plan takes it per
  child and replaces that step.
- A post-CHAT utterance split (standalone `utseg` and `transcribe`'s second
  pass) in an English file (`@Languages` names `eng` first) now capitalizes
  the first word of every new child under the same rule the pre-CHAT pass
  applies to every utterance, on the main tier and its `%wor` word; children
  used to begin lowercase (`and he likes cake .`). Other languages are
  unchanged.
- In-place CHAT outputs, CSV sidecars, evidence documents, the consolidated
  `compare.csv` and merge-verify's deliverables were written with a
  truncating write, on the daemon's side and on the CLI's copy-back, so a
  crash, a kill or a full disk mid-write left the user's only `.cha`
  truncated. All now go through the crate's atomic writer (write beside,
  fsync, rename): the previous file stays whole until the new one lands. A
  stamp-only rerun still touches nothing, and an output path that is a
  symlink is still written through.
- Job details stay mounted while background server discovery refines an already
  resolved record. Output-location failures retain their explicit Retry action
  instead of disappearing into an implicit lookup on remount.
- Leaving BA3 Runner's Process screen during file checking or preference reading
  now retires the unsent launch. Delayed replies cannot submit abandoned work
  or affect a later configuration. Leaving after submission preserves the
  service's job and never cancels or resends it implicitly.
- BA3 Runner's job detail page can open the output folders recorded by its
  local managed service after reopening the app. Distinct destinations are
  listed separately. Missing location records and moved folders have explicit
  explanations; uploaded-content and remote jobs do not expose a local opener.

## 0.8.7 (October 31, 2026)

### A diagnosed job says what to check, and where

- A file written with diagnostics only for untimed words was summarised as
  "written with 0 diagnostics; 1 of 500 words untimed", which reads as a
  contradiction. The summary now leads with what needs review ("needs
  review: 1 of 500 words in 1 utterance(s) have no word timing") and names
  validation findings only when there are any.
- Each untimed utterance the record holds is listed under its file, as
  written without its bullet (`*INV:	Mhm .   (1 of 1 words untimed: ...)`),
  instead of only the first utterance by number. A number cannot be
  searched for in CLAN, and it names the wrong utterance once the file is
  edited. The record's `first_untimed` entries carry the excerpt as
  `main_tier`; records stored by 0.8.6 and earlier still read, by number.
- Every diagnostic that names an utterance now names it this way: a stage
  held out of utterances (`first_held_out`, which was a bare list of
  positions), secondary morphology not dispatched or left with placeholders,
  and utterances left out of alignment as not in the recording. Each carries
  `{utterance, main_tier}`; old records, including bare held-out positions,
  still read. A shortfall that carries utterances gives counts on its own
  line and lists them under it. A held-out utterance's `utterance` number
  still counts the utterances before the stage, which segmentation changes;
  its `main_tier` matches the written file, since held-out utterances keep
  their generated form.
- Morphotag's diagnostics are located after `--merge-abbrev` rewrites the
  main tiers, so an excerpt quotes the file as written.
- The dashboard shows what the CLI shows. The server sends each file's
  review (`review` on every file status: summary, detail lines, and what was
  left out on purpose), rendered by the same Rust code the CLI uses; the
  dashboard's own copy of that wording is gone. The processing page now lists
  which utterances to check, not only the summary, and an exclusion lists
  every utterance it records, not only the first.
- The end-of-job message says the list is above and, for a job run on a
  server, gives the command that prints it again
  (`batchalign3 jobs --server URL JOB_ID`). That command now prints the same
  list under "Needs review:"; it used to print only the word `diagnosed`.

## 0.8.6 (October 30, 2026)

### Retokenize no longer rewrites what was said

- `morphotag --retokenize` could change the main tier's speech. Where the
  model's tokens did not spell the transcript's words (a Cantonese
  terminator the segmenter emitted as a word), a positional, length-based
  fallback mapping wrote a neighbouring token's text into a word, so one
  word appeared twice and another vanished. Where a merged token spanned a
  retraced group, the merged word moved ahead of the retrace (in the shape
  `a <b c> [/] b c d`, a token over `abcd` gave `abcd <b c> [/]`): valid CHAT
  that was admitted silently unless the retrace landed last (E370). Both are
  now refused: a mapping exists only when the tokens spell the words, a
  merge never crosses other main-tier content, and a refused utterance keeps
  its transcript and is reported. The length fallback is deleted.
- The Cantonese segmenter no longer merges across retraces. PyCantonese was
  given each utterance as one string, so it joined characters on either side
  of a retrace, untranscribed material or a pause, and the rebuild then had
  to refuse the utterance: on child speech, most files failed. Each batch
  item now carries the main tier's word runs (stretches with nothing between
  their words), and each run is segmented on its own.
- A refused retokenization is reported with its real cause
  (`merge_crosses_content`, `tokens_diverge_from_words`) or as `unknown`.
  Every retokenize refusal used to be labelled `mwt_reassembly_bug`, a
  guess; the guess and the four classes nothing ever set are gone.
- Python names who owns tokenization (`TokenizationOwner`: CHAT,
  PyCantonese or Stanza), so Cantonese segmentation and Stanza realignment
  are chosen by one match instead of flags.

### The host is read once, and an unreadable host is an error

- Adopted sysinfo 0.40, whose memory and process readings can fail. A host
  whose operating system will not report its memory used to read as zero RAM
  (a "Small" host with no headroom, every lease owner dead); it is now
  `HostUnreadable`. A server or direct run refuses to start on it; admission
  and spawn refuse; pressure eviction and RSS sampling skip that pass with a
  warning; the CPU gate admits with a warning. `/health` reports system
  memory as unavailable rather than zero, and `doctor` fails its memory
  check.
- Each process reads the host's fixed facts once (`HostSnapshot`) and hands
  them down. Dispatch no longer re-detects the host (including the
  `nvidia-smi` probe) for every job, and validation and dispatch cannot
  disagree about it.
- A worker spawn blocked by the memory guard is retried as memory pressure
  only when memory blocked it. An unreadable host, a host-memory ledger the
  guard cannot read or write, or a server shutting down is now a system
  failure and is not retried as pressure.
- `--server http://[::ffff:127.0.0.1]:PORT` (an IPv4-mapped loopback) was
  classified as a remote server, which refused `transcribe` and sent
  transcripts as uploads; it is now local like every other loopback
  spelling.

### Tests fail rather than skip, and do not depend on how busy the machine is

- Worker, server and live-model tests printed `SKIP` and returned when
  Python, a model, a credential or a fixture was missing, and a Rust test
  that returns reports `ok`: a machine without the worker environment
  reported those suites green without running them, and CI had never run
  them. An unmet prerequisite now fails the test, naming the remedy
  (`make batchalign-develop`). The worker environment must also import a
  compiled extension built from the checkout's sources. Tests that need
  private data (regression fixtures, the drift corpus) are `#[ignore]`d
  with their reason and fail when run without it.
- CI runs the worker integration suite in a new job,
  `batchalign-worker-integration`, after building the development
  environment (`make batchalign-test-worker-integration` locally).
- Extension freshness no longer hashes `RUSTUP_TOOLCHAIN`, which rustup
  sets for every child of cargo; the toolchain's identity is `rustc -vV`,
  already recorded. A build from `make` and a check under `cargo test` now
  agree.
- Tests that had been passing without running are repaired: the align
  fixture's `@Options: multi` (rejected by CLAN CHECK and Chatter alike) is
  removed; a Spanish transcribe test authorizes the utterance-segmentation
  fallback the server requires; a cancel-provenance test parses the RFC 3339
  time the API has returned since `MachineTime`; and the ML golden suite
  compiles again against Chatter's `BulletState`.
- Tests no longer flake under host load, each cause removed at the root
  and verified with every suite run while the load average sat above the
  CPU count:
  - A test's spawn decisions read the machine running it: the CPU-load
    and free-memory admission gates (the CPU one switched off by a
    hand-written `f64::INFINITY` that one test forgot, the memory one not
    at all), the spawn guard, the host-memory ledger and pressure
    eviction; and in a test server the job planner and `/health` read it
    too. Every one of them now reads through `HostReadings`, which the host
    snapshot owns: `HostSnapshot::read` gives `Live`, and
    `HostSnapshot::for_tests` declares the 16 GB runner-shaped host
    (`laptop_16gb`, Small tier). That is now the only test host: test
    servers ran on a declared 64 GB host while their pools read the live
    machine. The gates and the ledger therefore run in tests and decide
    identically on a workstation and on the runner, which refused worker
    spawns a 256 GB machine granted. A worker launch carries a
    `RuntimeHost` (tier, readings and ledger) that only a snapshot makes,
    so the three cannot describe different machines; the ledger config's
    `Default`, which read the live host for whoever called it, is gone,
    and replay and `worker` launches now use the operator's ledger reserve
    rather than the default one. Test launches read no Rev.AI key.
  - Which ledger file a test used was process state: a `Once`-guarded
    `set_var` of `BATCHALIGN_HOST_MEMORY_LEDGER` that about twenty test
    entry points had to remember to call first. The declared test host now
    names its own process-private ledger, and the CLI harness hands each
    child `batchalign3` a separate private ledger on its own command, so
    live and declared leases never share a file. The hook, its two
    re-exports and every call are gone.
  - The runtime's Rev.AI key is a `RevAiApiKey` (trimmed and non-empty,
    made only by `RevAiApiKey::parse`) instead of a string trimmed again
    at each construction.
  - The oversubscription test gave each dispatch a fixed 60 s; a busy
    machine's slow queue timed out. Dispatch bursts now wait on a progress
    deadline (dispatches returning, workers starting) and every dispatch
    must complete.
  - The harness killed `serve stop` at 10 s while the command itself waits
    up to 60 s per server for a graceful shutdown; the budget is now
    derived from the command's own (`serve_cmd::stop_budget`).
  - CLI tests isolated batchalign3 by faking `HOME`, which also moved every
    model library's cache, so live tests re-downloaded models (23 GB for
    whisper-large-v3) into a temporary directory: one run filled the disk,
    the next timed out. New `BATCHALIGN_HOME` roots everything batchalign3
    owns (`.batchalign.ini`, state, its caches) and nothing else; the
    harness sets it and leaves `HOME`, and so the model caches, alone.
- Hugging Face models download only the files their loader reads. Every
  repository was fetched whole, so whisper-large-v3 cost 24.7 GB of Flax,
  PyTorch, fp32 and safetensors copies for a loader reading 3.1 GB. Each
  loader now declares its family (`HubFiles::TRANSFORMERS`: configs plus
  safetensors, else PyTorch weights; `WHOLE_REPOSITORY` for FunASR). Checked
  against every model BA3 loads, and loaded from an empty cache.
- `BATCHALIGN_HOME`: a new variable naming the one root of batchalign3's
  config, state and caches (default: your home). The "server logs at" hint
  now names the log in the actual state directory; it ignored
  `BATCHALIGN_STATE_DIR`.
- Bumped `actions/setup-node` and `actions/setup-python` to v7 and
  `astral-sh/setup-uv` to v10.3.3.

### The gate runs the dashboard suites and the server smoke CI runs

- `make gate` now runs the server startup smoke and the dashboard Playwright
  suites, mock and real server (`make batchalign-dashboard-e2e-real`, about
  a minute). CI ran both, but as a raw script and an inline shell block that
  the gate-sync checker could not see, so neither was in the gate nor
  declared exempt, and a real-server dashboard failure reached main behind a
  green gate.
- The checker now counts any script under `scripts/`, and `batchalign3`
  itself other than `serve`, as a check a workflow must reach through a make
  target or declare in `RAW_VERIFIERS` with a reason. The server smoke moved
  out of the workflow into `scripts/server_startup_smoke.sh`
  (`make batchalign-server-smoke`), which runs under a throwaway
  `BATCHALIGN_HOME` on a kernel-chosen port.
- The real-server dashboard suite isolates the server with `BATCHALIGN_HOME`
  instead of replacing `HOME`, so its real-model job uses the cached models
  rather than downloading them on every run.
- The testing chapter explains why CI can still go red after a green gate
  (the gate shares CI's commands, not its environment) and the rules that
  keep tests independent of the host.

### Chatter 0.33 integration

- Pin every CHAT library crate to Chatter v0.33.0. Retokenization inspects
  the exclusive word-suffix owner, and L2 evaluation reads language markers
  through its typed accessor.
- Partial output checks use an exhaustive command-to-policy match. Replay
  inputs and retained outputs require completed parser diagnostics before
  comparison; internal failures, including warning-severity ones, retain their
  evidence and exit as local runtime failures rather than invalid arguments.

### Checked CHAT recovery and secondary morphology

- Consume Chatter v0.32.1 through current header declarations and checked
  lexical, feature, dependency and speaker-token constructors. Recovered
  bullets retain rejected source evidence and cannot become numeric timing.
- Unsupported inline secondary morphology preserves `L2|xxx` locally and
  successful surrounding analysis. Saved availability comments name languages
  and counts; job diagnostics retain exclusion versus failure causes. Ambiguous
  or unresolved language markers cannot select an arbitrary model.
- Secondary dependency graphs must be rooted, bounded and acyclic before
  splicing. Invalid graph evidence is refused instead of inventing roots or
  clamping unknown heads. The public kept-bullet refusal is now the
  `GivenBulletError` enum, distinguishing backward timing from unparsed syntax.

### Changed

- **Breaking:** BA3 now requires standard CPython 3.14 for development and
  installation. Build, CI, installer and worker discovery defaults use 3.14;
  Python 3.13 and free-threaded interpreters are not supported targets.
- Dashboard failure/restart tests use rejected CHAT independently of model
  language coverage; waits reject every unexpected terminal job state.

### Small corrections

- Unclassified local model runtime failures now retry within the existing
  bounded policy (three total attempts by default), under a distinct
  `local_runtime` category. Forced alignment no longer treats an unknown
  runtime cause as permission to leave a group unaligned. Recognized engine
  constraints retain their declared fallback behavior; typed access, quota,
  bootstrap and protocol refusals remain terminal. Older binaries cannot read
  the new stored category, so rollback requires compatible readers.

- openSMILE and AVQI flattened typed worker failures into terminal errors,
  preventing download and device-memory failures from reaching the retry
  policy. Their response admission now preserves the execution error until
  the file's retry decision; access and quota refusals keep their own
  categories, and a response for another task is a protocol fault. The
  openSMILE writer accepts only an admitted successful response.
- On a free-threaded runtime, the process-isolated commands (morphotag,
  coref, utseg, opensmile, compare, avqi) were budgeted at a thread
  worker's memory by the execution plan and the worker, though they run in
  processes and the host planner already budgeted them as processes. Every
  budget table is now generated from the one figure the host planner reads,
  so they are budgeted as the processes they are.
- `batchalign3 replay` started its worker with the request's own task
  spelling and nothing else, so a forced-alignment or speaker-embedding dump
  started no worker, and a dump from a worker with engine overrides (Qwen3
  ASR, Cantonese FA), a profile or device flags replayed on a default-engine
  worker. Failure dumps now record the worker's launch (`worker_launch`), and
  the replay spawns that worker through the pool's own handle, loading the
  request's task first when the worker loads on demand. A dump written
  before the record existed is refused, since it cannot say which worker
  ran it.
- The `batchalign_core` extension's module docstring had moved onto a
  function; it is the module's again.
- The worker's morphotag FEATS repair is Rust's (`batchalign_core.repair_feats`):
  the worker no longer classifies a feature value as padding itself. An
  angle-bracketed value containing a line break is no longer padding, as
  the IPC schema's `^<.*>$` already said.

### A search that contradicts itself refuses in every build

- The scalar banded UTR traceback checked that each step was explained by
  its forward rows only with a debug assertion, so in a release build a step
  no edge explained looped forever on the same cell. It is refused as a
  search inconsistency (`traceback_stalled`), as the packed search already
  refuses its own. The packed profile arithmetic's four debug assertions (a
  row more than one match short of its node, two rows of different bases
  merged, an edge cut not adjoining its domain, a score read outside its
  row) are refusals in every build too, each its own inconsistency kind in
  the UTR evidence.
- A UTR region's `inconsistent` evidence is serialized by the inconsistency
  type's own derive, as before in shape (`{"kind": ..., <its fields>}`).

### A token's punctuation no longer counts as a unit of it

- In Cantonese UTR, a recognizer token with punctuation beside its
  characters (`嘢?`, `嘢…`, `?嘢`) counted the punctuation as a unit, so it
  never equalled the one-character word it held: the word was matched but
  never anchored at the token's time. Punctuation-only pieces are now no
  unit on either side, in every language, so such a token anchors its word.

### A model host's exception keeps its class at the worker boundary

- A worker with no Stanza pipeline for a file's language raised a typed
  `UnsupportedLanguageError`, which the text executor read as a malformed
  payload (it subclasses `ValueError`) and the server then reported as a
  protocol fault with the message hidden. It is now its own protocol code,
  `unsupported_language`, and the job fails as the deterministic bootstrap
  failure it is, with the worker's message.
- The text tasks (morphotag, utseg, translate, coref, word segmentation)
  flattened every worker failure into a message their callers labelled for
  themselves: invalid output for morphotag, invalid input for utseg and
  translate. Each failure now keeps its protocol code, so a gated model, an
  exhausted provider quota and a local model's crash are categorized as they
  are on the audio tasks. A remote translation provider's runtime failure is
  retried; a local translation model's is not.
- Forced alignment, openSMILE, AVQI and local Whisper ASR reported every
  exception their model raised as a runtime failure, so a gated Hugging Face
  model or a missing model was reported as a crash. Every executor now
  classifies by one rule, by exception class: a plain `ValueError` is a
  runtime failure, and only a pydantic validation failure is a malformed
  payload.

### Retries and UTR fallbacks follow what a failure belongs to

- A Rev.AI account refusal (HTTP 401, 402 or 403 on a submission: the key,
  the account's permission, its credit) was a terminal failure of the
  request and kept the same-engine UTR fallback, which the same account is
  refused. It is its own category, `provider_account_refused`: not retried,
  fallback withheld, and the dashboard says what to fix. The same status on
  a job's status or transcript request stays a terminal failure of that
  request, since it may refuse only that job. Rollback note: a build older
  than this one cannot read a stored `provider_account_refused` category.
- A Rev.AI 429 (rate limited) was terminal, so the request was not retried
  and the UTR fallback was sent into the same limit. It is transient on
  every request now, and retried.
- A model or catalog download that failed in transit was a deterministic
  bootstrap failure: never retried, and it withheld the UTR fallback. A
  Hugging Face download that could not connect was worse: the Hub raises
  "no cached copy" from the connection failure, which was reported as
  `model_access_denied`, telling the operator to fix credentials. Download
  failures are now recognised by exception class in one place (`httpx2`,
  which the Hub downloads through, `requests`, Stanza's catalog fetch, a Hub
  outage status, and the Hub's "no cached copy" raised from one of those),
  which the worker's request loop and its model hosts both consult: a
  download that fails while a worker loads a model, inside a request (an
  `auto` utseg worker loading a language's Stanza pipeline), or at worker
  startup is reported as a download (`download` error kind,
  `model_download_failed` protocol code), retried, and leaves the fallback
  in place. A 401 or 403 from the Hub, and offline mode with no cached
  copy, stay `model_access_denied`.
- A worker that stops serving after a download or bootstrap failure (it
  exits, or a TCP daemon closes the connection) was returned to its pool as
  reusable, so the retry a download is granted landed on the dead handle as
  a worker crash and spent the retry budget. It is retired now, and the
  retry runs on a fresh worker.
- A worker that cannot load its models at startup now says why on its
  protocol stream in place of its ready line, so a startup download failure
  is retried rather than reported as a system failure.
- A GPU running out of memory (`torch.OutOfMemoryError`) was a local
  model's runtime failure and so not retried. It is its own protocol code,
  `device_out_of_memory`, classified `memory_pressure` and retried after a
  backoff. A refused worker spawn (`memory_pressure` too) is now retried
  after a backoff as well. An Apple MPS shortfall is still a runtime
  failure: torch raises a plain `RuntimeError` for it, which no class
  distinguishes.
- A local model's runtime failure (Whisper, Qwen, FunASR, pyannote, NeMo, a
  forced-alignment engine failing on this file's input) was retried up to
  three times although the same input fails the same way. It is not retried
  now; a remote provider's runtime failure still is, as are a download that
  failed in transit and a device out of memory, which have codes of their
  own.

### A Stanza admission is a proof each stage carries

- A file's utterance languages and its `@s` languages are now admitted by the
  registry that admitted the file's primary language, under the same
  requirement, instead of each re-reading the pool's registry. The
  `registry_unavailable` cause of a secondary-morphology failure, which could
  not occur once the primary was admitted, is no longer written. Stored
  records that carry it are still read, as a retired cause, so crash
  recovery keeps their file's diagnostics.
- A language refused for a Stanza stage names the processors its catalog
  entry lacks (for example `missing lemma`), not only the requirement.
- A worker's "Stanza not installed" report carries its import error, and the
  server's refusal names it. A report's reason cannot be blank. A failed
  catalog report is no longer replaced, as the stated reason there is no
  registry, by a later "not installed" report from a worker that serves no
  Stanza task. A later catalog that differs from the admitted one is logged.
- `coref` had a Stanza requirement that no admission consulted. It is
  removed: coref is English-only by construction, and its worker builds the
  English pipeline from the same processor list.

### Utseg's admitted route reaches the worker, and a skipped stage is recorded

- The utseg worker request carried only `allow_stanza_fallback`, and the
  worker chose its segmenter itself: the boundary model whenever it had one
  loaded, else Stanza when the flag was set. That was a second route decision
  beside the control plane's. The request now names the admitted segmenter
  (`segmenter`: `boundary_model` or `stanza_constituency`) and the worker runs
  that one; a boundary-model request reaching a worker with no model loaded
  is refused (`UtsegModelNotFoundError`, reported as `model_unavailable`,
  not as a local model failing on the input). The legacy `batch_infer` operation,
  which cannot name a segmenter, refuses utseg.
- A utseg worker started for `auto` or `per-file` had no Stanza loader
  installed, so every Stanza request it received failed with "No utseg
  Stanza loader installed". The Stanza route now loads the request
  language's pipeline on first use in every worker language mode.
- `transcribe` with a known language whose installed Stanza catalog cannot
  serve post-CHAT segmentation or morphosyntax skipped the stage with only a
  log line, so the job record said nothing. Segmentation is now decided once,
  after recognition, for a known and an auto-detected language alike, and
  each such skip is a `stage_not_applied` shortfall naming why.

### Utseg's Stanza route is admitted only where it can segment, and loaded once

- The Stanza constituency route was admitted for a language whose installed
  catalog entry had tokenize and pos but no constituency parser, and then
  every multi-word item failed at the worker with "produced no tree". The
  route now requires the constituency parser, and a language without one is
  refused before any work: at submission, at dispatch after the capability
  probe, and in transcribe's post-CHAT stage, which records the skipped
  stage as a `stage_not_applied` shortfall naming why.
- A `utseg` language with a TalkBank boundary model is no longer held to any
  Stanza requirement (it reads no Stanza output), and a `utseg` language with
  no segmenter at all is refused at submission, naming the remedy, instead of
  at dispatch.
- The Stanza route built a new constituency pipeline for every batch, a
  model load of hundreds of megabytes each time. It is now built once per
  worker and language, through the pipeline cache morphotag uses, and called
  through that pipeline's own guard. A request with no language is refused
  rather than segmented with an English pipeline.

### A terminator the pipeline adds is recorded in the file

- When the recognizer left an utterance without ending punctuation, ASR
  post-processing closed it with a `.` indistinguishable from observed
  punctuation, and CHAT assembly invented one more for any word-level
  utterance that still had none. An utterance's end is now its own field,
  observed (the recognizer's terminator) or synthesized, never a word, and a
  synthesized end names its cause (no mark, or a mark CHAT cannot write):
  transcribe's provenance stamp counts the utterances CHAT assembly closed
  itself (`asr_synthesized_terminators=N`; a later utseg split's cuts are
  not counted there), and assembly invents nothing.
- An utterance ending in `...` or `(.)`, which end an utterance but are not
  CHAT terminators, is closed with a synthesized end naming the mark instead
  of failing the file. Preparation used to split a provider's `so...` into
  separate periods before this decision, so the first period closed the
  utterance as an observed `.` the provider never wrote; a run of periods
  and `(.)` are now kept whole. A mark with nothing before it no longer
  closes an empty utterance.
- A transcript of nothing but punctuation is refused as an empty
  transcription even when it names no speaker.
- A serialized utterance end states its kind (`{"observed": "?"}`, or a
  synthesized end with its cause, `{"synthesized": "no_mark"}`); a
  terminator is not a word.
- `build_chat_from_json`, the JSON entry point of `batchalign-transform`'s
  CHAT assembly, is removed: nothing called it. `TranscriptDescription` is
  built in Rust only, with its languages parsed once
  (`TranscriptLanguages`, primary first, never empty) and each word token
  parsed once (`ChatWordText` keeps the parsed word). Assembly no longer
  substitutes `eng` for an empty language list, re-parses a language code,
  or parses each word a second time.

### An untimed utterance's cause is what the run recorded, never a guess

- An align `timing_incomplete` record gave an utterance the cause
  `no_usable_timing` ("the aligner returned none, or the words could not be
  sent to it") whenever no grouping decision named it, including when no
  request ever covered it. The cause is now `requested`, with counts of what
  the requests covering the utterance yielded (`answered`, `unaligned`,
  `unrequested`) from the run's own group evidence, or `unrecorded` when
  nothing the run recorded explains it. Stored records with
  `no_usable_timing` are still read and shown.

### A UTR fallback that cannot succeed is no longer attempted

- A first UTR pass that failed because this machine is refused the engine's
  model (`model_access_denied`) or because the engine's worker cannot start
  (`worker_bootstrap`) still granted the same-engine fallback pass, which
  asks the same worker for the same model and fails the same way. Those
  failures now withhold it, as an exhausted provider quota already did; the
  failed pass is still recorded in the file's shortfalls.

### An unusable ASR response is not reported as invalid input

- An ASR response the server could not lower, and one naming models other
  than the ones the plan pinned, failed the file as `validation` ("Input
  Refused"). The first is now `worker_protocol` (the worker broke the
  protocol); the second is its own error, `AsrModelIdentity`, classified
  `worker_bootstrap` like the runtime identity mismatch it resembles, so it
  is not retried.

### A failed alignment request is classified by its type, not its message

- What a failed forced-alignment request does next (retry on the engine's
  fallback, leave its words unaligned, or fail the file) was decided by
  searching a rendered error message for `RuntimeFailure:`, a fallback
  constraint phrase, or `ModelUnavailable: no whisper FA host loaded`. The
  worker's failure is now classified once, by its protocol code, where the
  response is read, and each leg decides with one exhaustive match. The
  outcomes are unchanged, with one exception: a fallback that lands on a
  worker with no fallback model is left unaligned whatever that model's
  message says, not only when it names Whisper.
- A failed request that does fail its file is no longer reported as
  `validation` ("Input Refused"). It keeps the category its protocol code
  names (a missing primary model is `worker_bootstrap`, a refused request
  `worker_protocol`, a denied model `model_access_denied`), and a response
  that does not fit its request is `worker_protocol`.

### No language is invented as English

- `LanguageCode3` no longer has a `Default` (it was `eng`); nothing in the
  workspace used it, so no caller can reach an invented English again.
- `batchalign3 replay` booted its worker for English when the dump's worker
  label named no language, and for morphosyntax when the captured request
  named no task. It now replays on the worker the dump records (see
  above), and a `--lang` that is not a worker language (misspelled) is
  refused.
- A text-mode utterance in a transcript description is parsed under the
  description's admitted primary language, not under a fallback `eng`.

### An inconsistent interleaved UTR search is refused, not read as matches

- If the packed interleaved correspondence search ever reached no complete
  composition, it took an optimum of zero and would have reported every word
  of the region unmatched. A release build also accepted an optimum below
  the feasible witness admission had proved (checked only by a debug
  assertion), and a reconstruction of a different size than its optimum.
  Each is now checked in every build and refuses the region as its own
  outcome, not as a budget: `inconsistent` in the alignment evidence, with
  the review decision `correspondence_search_inconsistent`, and an error
  log line, since it means the search is wrong rather than bounded.

### One Stanza pipeline is never called by two threads at once

- On free-threaded Python, morphotag skipped its Stanza lock, assuming one
  pipeline could be called from several threads at once. Stanza does not
  promise that, and its next release turns on a lemma results cache that is
  not thread-safe. Every call on a loaded pipeline now goes through that
  pipeline's own guard, in every interpreter mode. GIL builds (what is
  deployed) were already serialized and behave as before.
- A Stanza worker now serves one request per process on free-threaded Python
  too, scaling to more processes per key, rather than multiplexing requests
  that would only queue on the guarded pipeline of their language. Its memory
  budget is accordingly a process budget in every runtime.

### Morphotag analyzes every language the installed Stanza catalog serves

- `morphotag` refused a primary `@Languages` code unless a hand-maintained
  list of 53 codes named it, although Stanza's catalog serves many more in
  full (Kazakh failed with "not supported by Stanza"). The list is gone. The
  worker's capability table, built from the installed catalog and the ISO
  639-1 table, is reported to the server, and that one registry now decides
  the primary language, each utterance's effective language, secondary
  (`@s`) dispatch, and the submission check and its list of available
  languages. A server with no admitted registry refuses morphotag
  (`RegistryUnavailable`) instead of guessing, and the refusal says why:
  no worker has reported yet, Stanza is not installed, or the worker could
  not build its report (with its error, such as a stale `batchalign_core`
  extension), which is never read as an empty catalog.
- Newly available with Stanza 1.15.0 (57 codes): `abk`, `ang`, `asm`, `bel`,
  `bor`, `bxr`, `chu`, `ckb`, `cop`, `egy`, `frm`, `fro`, `glv`, `got`,
  `grc`, `hat`, `hbo`, `hsb`, `hyw`, `kaz`, `kir`, `kmr`, `kpv`, `lij`,
  `lzh`, `mar`, `myv`, `naq`, `nds`, `nno`, `nob`, `oci`, `ori`, `orv`,
  `ory`, `ota`, `pan`, `pcm`, `qaf`, `qpm`, `qtd`, `san`, `say`, `sdh`,
  `sme`, `snd`, `sqi`, `srp`, `uig`, `uzb`, `uzn`, `wol`, `xcl`, `ydd`,
  `yid`, `yrl`, `zza`.
- No longer admitted for morphotag: `mlt`, `tel`, `tha` and `vie`. Stanza
  1.15 ships no trained lemmatizer for them; its catalog names `lemma:
  identity` (each word copied as its own lemma) as their default. BA3
  requires a trained lemmatizer for morphotag, so the refusal names that
  cause (`ProcessorsUnavailable`). Whether an identity lemma would be
  acceptable for these languages is undecided. A file whose primary language
  is one of them but whose utterances are all in other languages used to
  pass and now fails at the file level.
- Each Stanza-backed command is admitted by its own processor requirement
  instead of morphotag's: `utseg` needs tokenize, pos and constituency (it reads
  constituency trees and never lemmas, so it no longer loads a lemmatizer),
  `coref` needs tokenize and coref, `compare` morphotags and needs
  morphotag's. Vietnamese, which ships constituency but no lemmatizer, is
  available for `utseg`, and `transcribe` no longer skips utterance
  segmentation for it; Maltese, Telugu and Thai ship no constituency parser
  and are refused for that route. The worker reads each requirement from Rust
  (`batchalign_core.STANZA_REQUIREMENTS`) rather than keeping its own copy.
- A refusal names its typed reason: no model in the catalog
  (`NotInCatalog`), missing processors (`ProcessorsUnavailable`), or no
  admitted registry.
- The worker maps ISO 639-3 codes to Stanza codes in one place, its
  capability table, using Rust's ISO 639-1 table instead of `pycountry`.
  A code with no catalog entry is refused instead of being passed to
  Stanza unchanged. `nor` still analyzes with Norwegian Bokmål; `cmn` and
  `yue` with Simplified Chinese.
- `utseg` and `compare` submissions are no longer pre-filtered by the old
  list before a worker has reported; the job meets the registry after its
  capability probe, and a worker asked for a language its catalog lacks
  refuses it.

### Padding feature values no longer reach `%mor`

- A Stanza-trained model can emit padding as a feature value (`Case=<PAD>`),
  and morphotag wrote it into `%mor` (`noun|кітап-<PAD>`). The worker now
  removes every padding value (`<PAD>`, `<UNK>`, any angle-bracketed
  placeholder), keeps the rest of the word's features (`Case=Nom,<PAD>`
  keeps `Case=Nom`), and reports each removal as a `pad_feature_value`
  repair. `ud_repairs=` in the provenance comment counts these together with
  relation repairs.
- An analysis that still carries a padding value is refused where its
  features are admitted, and its file fails, instead of the value being
  written.
- Worker protocol: an analyzed morphosyntax item carries a required
  `feature_repairs` list (`UdFeatureRepairV2`) beside `repairs`. A repair
  whose removed value is not padding is refused as a malformed response.

### Stock Whisper transcribes Cantonese as Cantonese

- A stock Whisper worker for a resolved Cantonese (`yue`) language was left
  to detect both its language and its task, although the pinned checkpoint
  has a Cantonese token. It is now told that token and the transcription
  task, like every other resolved language; only a `--lang auto` worker
  detects. This changes `transcribe --lang yue --asr-engine whisper` and
  Whisper timing recovery (UTR) for Cantonese transcripts.
- A Whisper UTR cache namespace now names the decode decision its worker is
  given for the language, so a change to that decision moves the language's
  rows without a list of languages to maintain. Cached Whisper UTR responses
  from earlier builds (any language) are therefore not reused: the first UTR
  run after upgrading asks Whisper again, once. Rev.AI and Tencent keep their
  cached responses.

### A provider's exhausted quota is a provider failure, not bad input

- When Tencent refused recognition with `FailedOperation.UserHasNoAmount`
  (its ASR resource pack is exhausted), the worker reported a generic runtime
  failure and the server classed it as an input validation error. It now has
  its own failure category, `provider_quota_exhausted`, shown by the CLI and
  the dashboard with the remedy, and any timing the transcript already had is
  kept.
- That refusal alone withholds the single same-engine UTR fallback retry a
  failed first UTR pass otherwise earns, since no request succeeds until the
  quota is restored. Other provider failures of the first pass (a Rev.AI
  4xx, a failed job) keep the fallback, which is a different request.
- A worker's ASR or speaker failure now keeps the category its protocol code
  names instead of becoming "Input Refused": a runtime failure (such as a
  provider SDK's internal error) is retried like other worker runtime
  failures, a model that cannot load is a worker setup failure, and a
  refused request is a protocol failure.

### Cantonese timing recovery matches in characters on both sides

- Recognizers return Cantonese as phrases (Whisper) or as words, and
  Cantonese transcripts are written both one character per word and in
  multi-character words, so UTR compared units that could not be equal and
  found almost no matches. Timing recovery for a Cantonese transcript now
  projects both the recognizer's tokens and the transcript's words into
  characters (other runs, such as English words, stay whole), so any
  segmentation meets any other. A token keeps its own measured interval;
  its characters are never given invented times.
- A transcript word anchors a cut point for splitting a long utterance only
  when one recognizer token is exactly that word: a word matched in part,
  across tokens, or inside a phrase is not anchored.
- The UTR token debug dump shows the recognizer's own text rather than the
  character projection.
- `batchalign3 eval utr-alignment` reports schema 12: `lexical_units`
  names the projection, and each transcript match address names its
  `unit_index` and the word it belongs to (`word_index`, `part`, `parts`).

### Taiwanese transcripts are written in words

- `transcribe --lang nan` wrote one main-tier word per Han character, because
  the recognizer's aligner returns one timed unit per character. Each run of
  one-character Han words is now grouped into words by taibun's dictionary
  tokeniser (`我欲去學校` becomes `我 欲 去 學校`), and each word takes the
  span its timed characters cover. It runs before a long turn is split, so
  a split never cuts a word in two.
- A segmenter answer that does not spell its run exactly refuses the file
  instead of moving timings onto other characters.
- The stamp records the segmenter and its version as `word_seg=taibun@<version>`.
- New dependency: `taibun` (MIT code; its bundled lexicon, from the
  Taiwanese-Chinese Online Dictionary and iTaigi via ChhoeTaigi, is CC BY-SA
  4.0 and is used unmodified from the published package).
- Other languages are unchanged.

### Long turns are cut at utterance ends, never before punctuation

- `transcribe` cut a turn of more than 300 items into fixed 300-item chunks
  wherever the count landed. Each cut became an utterance boundary nobody
  spoke, and a cut that fell between a word and its comma made an utterance
  beginning with that comma, which Chatter rejects (E259). Each cut now goes
  right after the last utterance end within the limit, where the transcript
  divides anyway, or, with none, before the last word within it, so no cut
  begins a chunk with punctuation. All languages.

### One GPU worker per job

- An `align` job with a worker-hosted UTR engine (`--utr-engine whisper`,
  Tencent) used two GPU workers: one for its UTR requests, keyed by ASR and
  FA, and one for its FA requests, keyed by FA alone, with the FA model loaded
  in both. Measured on a 13.5 s English file: about 10 GB and 2.8 GB. A
  `transcribe` job with dedicated diarization likewise sent its speaker
  requests to a second worker, and multi-file jobs pre-scaled a worker their
  requests never reached. GPU workers are now keyed by the job's model plan,
  built once from the job's dispatch plan: the capability probe, pre-scaling
  and the job's ASR, FA and speaker requests all reach one worker.
- The one deliberate exception: an FA group retried on its engine's fallback
  goes to a worker keyed by the fallback engine, which the job's main worker
  does not host, as before.
- A job whose dispatch plan is refused now fails before any worker is probed.
- A GPU request whose engines differ from its job's plan, or one sent through
  the request-keyed dispatch, is refused as an internal error instead of
  spawning another worker.
- Engine choice, models and CHAT output are unchanged.

### Whisper word timestamps work again under transformers 5

- Stock Whisper with word timestamps (`--asr-engine whisper`, and Whisper
  timing recovery) failed on every file with "The expanded size of the tensor
  ... must match the existing size" since the move to transformers 5. Our
  token-timestamp extractor assumed beam-search indices left room for the
  decoder prompt; transformers 5 (every version from 5.13) records one index
  per generated step and attends to the whole prompt in the first step. The
  extractor now repeats the first step's beam index across the prompt rows,
  as upstream does. A test checks it gathers exactly the attention rows
  transformers' own extractor gathers.

### Chatter 0.31.0

- The CHAT crates now come from Chatter 0.31.0 (`f7e32e22`). Every value BA3
  builds programmatically (generated headers, utterances, terminators,
  `%mor`, `%gra`, `%wor`, bullets, comments) is `Location::Unlocated` instead
  of a fabricated zero span. A word retokenization rebuilds keeps the
  original word's location. The `@Media` declaration a timing obligation
  points at is a `Location`, located when it came from source.
- No CHAT output changes: locations are not written to CHAT, and Chatter's
  AST JSON no longer carries them.

### Whisper is told its language by its own token; reuse rediscovered workers

- Stock Whisper (`whisper`) now admits exactly the languages its decoder has a
  token for, from a table generated from transformers' Whisper `LANGUAGES`,
  and the control plane sends each worker that token at spawn
  (`whisper_decode_language`). Previously the worker handed Whisper a
  pycountry language name, so Greek, Malay, Nepali, Norwegian Nynorsk,
  Occitan and Swahili failed on every file although Whisper supports them,
  while languages with no token (Taiwanese, Zulu) were accepted and then
  failed on every file. Javanese is decoded with Whisper's `jw`.
- ASR admission asks each engine's own language table: Whisper's tokens,
  whisper.cpp's table for `whisper_rs`, Rev.AI's list for `rev`. A refusal
  lists the engines whose tables cover the language. Whisper timing recovery
  asks the same token table.
- A worker that preloads ASR with no engine named (an align job's GPU
  worker) also receives the decode language when Whisper has a token.
- A worker rediscovered from the registry is keyed exactly as the request
  that spawned it. The control plane's injected spawn keys (pinned models,
  language policies) were read back as user extras, so such workers were
  filed under a key no request computed and never reused. One `SpawnKey` set
  now names those keys for both writing and stripping.
- GPU worker configuration is built only when a worker is spawned, not on
  every dispatch to a live worker.

### One owner for the Taiwanese recognition policy

- Rust now decides each language's Qwen decoding window and whether recognized
  punctuation is restored, from the same table that routes Taiwanese
  transcription to ASR boundaries, and sends the decision to every Qwen worker
  at spawn (`QwenRecognitionV2`, spawn key `qwen_recognition`). The Python
  profile no longer decides either from the language code, and a Qwen worker
  spawned without the policy refuses to load. Output is unchanged: Taiwanese
  keeps 30-second windows and restored punctuation; other languages keep the
  chunker default and discard it.

### Taiwanese transcripts in Taiwan traditional script

- Write `nan` transcription output in Taiwan-standard traditional characters,
  the script of TalkBank's Taiwanese corpora. Qwen recognition labelled as
  Chinese emitted simplified characters. Conversion uses OpenCC `s2tw`
  character for character (not `s2twp`, which substitutes vocabulary), keeps
  each word's timing, and applies to every engine admitted for `nan`.
- UTR now converts provider tokens to Taiwan traditional before matching them
  against a Taiwanese transcript, as it already did for Cantonese.
- One owner for Han-script normalization: `HanScriptNormalization`
  (`yue`, `nan`) replaces the two `lang == "yue"` gates, and its length proof
  stays the only route to normalized text. The length audit example is now
  `han_script_length_audit` and measures both tables; none of 376,834 inputs
  changed length. The debug-trace field `after_cantonese_norm` is renamed
  `after_han_script_norm`.
- The Qwen language profile now owns punctuation restoration and the decoding
  window for every language; the recognizer no longer compares language codes.

### Preserve observed endpoints in partial alignment searches

- Bound each side of a partial-order FA search by its admitted endpoint when
  available. A missing first or last word retains its search obligation;
  interior matches do not substitute for missing endpoints. Candidate sets,
  supplied bullets, output-timing authority and engine budgets are unchanged.

### Task-scoped cache requirements and read-only admission

- Add `--require-media-cache-tasks` for disjoint required/refresh policies,
  including ASR-cache-only recovery with independently permitted fresh FA.
  CLI, HTTP and persisted dispatch share validating policy construction.
- Keep raw Rev evidence requirements separate from derived UTR refreshes;
  a local projection miss cannot erase the no-new-ASR constraint.
- Add `cache inspect-rev` and independent `cache inspect-utr`: current
  request/presentation, namespace and payload admission through read-only
  SQLite, without migrations, recording hashing or inference. Inspection
  does not certify media provenance or authorize later processing.

### Dependency refresh

- Pin Chatter 0.30.0's updated generated traversal and source-bound consumers
  to an immutable source revision.
  Kind visibility, normalized ID fields and explicit recovery are handled by
  Chatter; this dependency update does not select different ASR/FA engines or
  certify acoustic output.

- Update proptest to 1.12 and refresh the locked Rust/Python dependency
  graphs, including NumPy 2.5.4 and Pydantic 2.14.1. Worker wire contracts,
  engine selection and application versions are unchanged. Dependency
  compatibility tests do not establish acoustic-model accuracy.
- Lock Rustls 0.23.46, addressing RUSTSEC-2026-0346 through
  RUSTSEC-2026-0349 without changing TLS policy or ignoring advisories.

### Bounded packed UTR proof and independent inspection

- Long exact/case-insensitive canonical score witnesses use packed LCS rows
  and sparse word masks instead of quadratic scalar comparisons. The witness
  is bound to its match relation and only admits pruning; it cannot authorize
  a correspondence or timing. Fuzzy policy and all-optimal proof are unchanged.
- Interleaving-work refusals additionally report `phase` and
  `required_at_least`, distinguishing graph-shape overflow, feasible-witness
  work and banded-search work. The existing budget kind and limit remain;
  long weak-evidence regions can still be refused rather than guessed.
- Work-refused exact/ASCII-case-insensitive joint searches can use lossless
  packed score profiles and checkpoints, retaining all optimal paths within
  the existing limits. Full and score-viable profiles share one input-bound
  proof lifecycle. Live proof blocks serve inspection traceback, and owned
  row maxima avoid redundant suffix reductions; no heuristic window or
  timing authority is introduced.
- Global monotonic selected-path inspection has separate work and live-score
  storage caps. Completed common proof and its timing proposals survive an
  inspection refusal. Evidence reports `inspection_refusal` without `matches`;
  `uninspected` means unavailable inspection with no admitted common match,
  not absent recognition. Offline UTR evaluation reports use schema 11.
- Two-pass overlap recovery computes common proof without the unused
  selected-path inspection. Matching, endpoint admission, ambiguity and
  retained-timing policies remain unchanged.

### Dutch ordinal expansion at the ASR boundary

- Adopt Chatter's bounded Dutch suffix-ordinal generation for ranks 1–1000.
  ASR tokenization may separate trailing punctuation before expansion;
  unsupported forms remain unchanged. Other-language and Dutch cardinal
  policies are retained. Number expansion does not certify CHAT validity
  or a speaker's intended pronunciation.

### Owned secondary morphology boundaries

- Secondary-language batches own their CHAT spans through inference and return
  analyses paired with those spans. They cannot request free retokenization:
  word boundaries stay fixed while model multi-word-token analyses remain
  available inside each word. Missing or surplus responses refuse the batch
  without mutating its placeholders or claiming analysis provenance.

### Owned morphosyntax cue projection

- Admit the model's dependency graph before deleting the appended parsing cue.
  Contract an attached cue into its parent, or promote its sole lexical child
  when it is root. Ambiguous roots receive one model parse without the cue,
  retaining lexical boundaries and validating the new graph. Failed retries
  and malformed graph/boundary evidence fail only the affected item.
- Graph-owned emission replaces raw positional slicing and a separate drop
  boolean. POS overrides cannot alter admitted heads or word identities.
- Repair metadata remains bound to source rows; deleted cue repairs are not
  attributed to retained words. Root relation changes are reported as
  `cue_root_promotion`. This adds a closed worker repair kind: worker and server
  must be upgraded together. The analyzed-result fields and CHAT syntax are unchanged.

### Validated provider identifier values

- The Rust `RevAiJobId` value now rejects empty strings at construction as
  well as deserialization. Its inner field is private and unchecked string
  conversions are removed; valid wire values are unchanged.
- JSON Schema and OpenAPI describe the same nonempty-string constraint.

### Partial anchored alignment recovery

- A fully observed final word can be separated from an unavailable range
  when its complete anchor fits and the preceding range stays unrequested.
  This does not crop unknown words into new requests or reuse ASR as final timing.
- An oversized gap no longer discards bounded alignment pieces before or after
  it. One owned partition retains every original word and its request status.
- Unavailable ranges have no worker request, cache key or invented timing;
  assembly preserves their untimed slots and output remains visibly diagnosed.
- Alignment evidence records unrequested word ranges and their window causes;
  retained word timing can still be reused without new inference.

### Visible unavailable timing recovery

- Failed UTR attempts retain CHAT and available timing while reporting their
  typed causes in file status, CLI, dashboard and saved alignment provenance.
- A consumed fallback permission replaces independent retry flags. Later
  success does not erase an earlier failed attempt; cancellation still stops.

### Visible provenance recovery

- Missing or damaged incremental morphology attribution no longer turns
  successfully installed morphology into a file-level validation failure.
- Original records survive, incomplete attribution is marked in CHAT and
  reported through file status, CLI and dashboard, and later reuse cannot
  silently certify it as complete. Clean combined stamps are unchanged.

### Reused morphology retains its provenance

- Incremental morphology copies the prior's morphology stamps with admitted
  reused tiers, retaining their original build and date without claiming new
  inference. Unrelated current comments and other commands' stamps survive.
- Missing prior stamps do not inherit unrelated current-model attribution;
  damaged optional stamp metadata is retained without blocking reuse.

### Per-file optional incremental priors

- A partially populated `--before` directory no longer produces a malformed
  batch request. Files without companions use fresh processing while other
  files keep their own prior; current CHAT admission remains required.
- Paths requests accept null prior entries without relaxing list cardinality;
  complete string lists remain compatible. Rust prior lists now contain
  `Option<ClientPath>`. Alignment provenance follows each file's prior.

### Exact bounded search for longer UTR dialogues

- Joint speaker-order search now stores only states that can attain a proven
  feasible score. It preserves all optimal correspondences and ambiguity,
  rather than imposing a heuristic window or increasing the existing limits.
- Preliminary witness work, checkpoint storage and candidate populations
  remain budgeted; weak-evidence regions can still be refused independently.

### UTR search yields the async executor and cooperates with cancellation

- Both recovery paths run owned candidate computation on the blocking pool,
  preserving tracing context. Only completed work can replace the source;
  cancelled or panicked work leaves it unchanged.
- Search checkpoints preserve global/two-pass matching policy and existing
  budgets. Cancellation remains distinct from missing or ambiguous evidence.
- Rust strategy implementations now supply `UtrStrategy::inject_controlled`;
  synchronous `inject` and transform alignment entry points remain available.

### Secondary morphology preserves output and reports incomplete spans

- Full and incremental morphotag carry secondary extraction, dispatch, merge and splice
  shortfalls through checked output to file status, CLI and dashboard. Valid
  primary/successful secondary analysis is written; affected spans retain
  `L2|xxx`. Explicit unsupported-language results are exclusions, not failures;
  missing runtime capability information is an analysis shortfall.
- Per-span producer receipts replace independent splice counters. Provenance
  names only installed secondary analyses. Report counts include every affected
  span, with bounded, transcript-ordered inline examples and typed causes.
- Transcription and comparison keep their existing placeholder-only policy.

### A file timed only on a diary note is refused with its remedy

- A linked transcript (`@Media: name, audio`) whose only timing was the bullet
  on a `[+ diary]` note, with its speech untimed, failed when no speech could
  be aligned with a generic E544 from the output gate, reported as an internal
  fault. Align never uses a note's timing and `--main-bullets derive` does not
  write its bullet, so input admission now records that the output owes
  timing (origin `OffRecordTimingOnly`), exactly as for a never-aligned
  linked transcript: the file is refused as unavailable evidence
  (`evidence_unavailable`), before inference when every window is refused,
  with a message naming the note and the remedies (`--main-bullets keep` to
  write the note's bullet as given, a compatible UTR backend, or `, unlinked`
  on `@Media`). Under `keep` or `exact` the note's bullet is written, so
  nothing more is owed; under `exact` with only word timing on the notes the
  file is refused before any work, as a linked untimed transcript is.

### Dashboard labels a failure by its own category

- A file refused for its input (failure category `validation`, such as an
  `@Media` header align cannot use) was labelled "Pipeline Bug", with a
  banner saying it was not the user's input. Each failed file is now grouped
  and labelled by its error's own category, from one map over the server's
  `FailureCategory` list: Input Refused (with a banner saying the message
  names what to change), CHAT Parse Error, Input Not Found, Evidence
  Unavailable, Analysis Unavailable, Model Access Required, Engine Error,
  Worker Setup Error, System Error, Cancelled. `evidence_unavailable`,
  `analysis_unavailable` and `worker_bootstrap`, which had no entry, have
  their own groups; a failure with no recorded category is Unclassified,
  never folded into another group.

### Segmentation of a diagnosed transcript refuses a fault of its own

- Utterance segmentation of a generated transcript diagnosed for findings
  confined to some utterances now refuses output that adds a finding of its
  own outside them, as morphosyntax already did: the transcript from before
  the stage is written (`stage_not_applied` for utterance segmentation)
  instead of a segmented one whose new fault was reported as though it were
  the transcript's. The held-out utterances are located in the segmented
  output by the layout the split records, since segmentation renumbers
  utterances.

### A `[+ diary]` note no longer diagnoses a file

- An intentional exclusion must not count against a file (ruling of
  2026-10-07). An utterance align leaves untimed because the transcript marks
  it as not in the recording (`[+ diary]`) is now listed as an exclusion, a
  separate channel from shortfalls, instead of as an untimed utterance in the
  `timing_incomplete` shortfall. Its words are no longer required words. A
  file whose only untimed utterances are notes is clean: status `done`, CLI
  exit code 0 (it was `diagnosed`, exit 7, even with every spoken word timed).
  Untimed speech still diagnoses a file, and a note beside it is listed as an
  exclusion, not counted in the shortfall.
- Wire (additive): `FileStatusEntry.exclusions`, a list of
  `OutputExclusionRecord` (`{"kind": "not_in_recording", "excluded_utterances",
  "excluded_words", "first_excluded": [{utterance, words, postcode}]}`, at most
  20 first entries), present on `done` and `diagnosed` files and omitted when
  empty. `UntimedCauseRecord::NotInRecording` is no longer written; it is
  still read, so diagnostics recorded by the previous build load unchanged.
  `openapi.json` and the dashboard types regenerated.
- Storage: the job database gains a nullable `file_statuses.exclusions` column
  (migration `20261007000000_file_output_exclusions`); a restored file keeps
  its exclusions.
- The CLI prints each exclusion under its file's line and in the closing
  summary (the TUI shows them only there); the dashboard shows a neutral summary beside the file's status and
  each exclusion record's line (totals and the first utterance) when the row
  is expanded.

### Align leaves `[+ diary]` utterances untimed

- An utterance marked `[+ diary]` is a written diary note, not speech in the
  recording (ruling of 2026-10-07). Align no longer looks for one in the
  audio: UTR offers none of its words for matching (it used to match a note's
  words to the nearest similar speech and give the note a bullet, a
  placement of something the recording does not contain), interpolation gives
  it no share of a gap, grouping makes no request for it, a bullet on it is
  never an anchor for its neighbours, and a file whose only untimed utterances
  are notes runs no UTR. It is reported untimed with the new cause
  `not_in_recording` (`postcode: diary`), so the file is `diagnosed`.
- A bullet the input gave a note follows `--main-bullets`: `derive` (the
  default) writes the note without one, since it has no aligned word to derive
  one from; `keep` and `exact` keep it exactly as given, restored only after
  bullet repair and monotonicity have run, so no neighbour is cut or ordered
  against it; if timing aligned around it then conflicts with it, the file is
  refused as `KeptOffRecordBulletConflict` (validation), naming the notes.
  Any other timing on a note in the output is an internal fault
  (`OffRecordUtteranceTimed`), and nothing is written. UTR does not count a
  note as unmatched (which used to trigger a fallback recovery pass), and a
  fully word-timed file with notes still takes the `%wor` reuse fast path.
- The postcode is read from Chatter's typed postcodes. The CHAT manual defines
  no fixed postcode set, so no other postcode excludes an utterance.
- Wire: `UntimedCauseRecord::NotInRecording { postcode }` and
  `OffRecordPostcode`; `openapi.json` and the dashboard types regenerated.

### Chatter 0.29.0

- The CHAT crates are pinned to the published Chatter 0.29.0 commit
  (`5e895791`). Behaviour changes BA3 now inherits: only the `%wor` tiers
  Chatter cannot read are removed at align admission (a readable tier beside
  them is reused, not regenerated); a reversed `%wor` word interval is invalid
  (E362) and its tier is regenerated, while a zero-length one stays legal;
  utterance splitting reports an unchanged utterance as such (its line, with
  every dependent tier, is left in place) and diarization relabels a turn
  whose words all belong to one speaker instead of rebuilding it. A CA,
  `NoAlign` or dummy transcript with a reversed `%wor` interval, which align
  writes back unchanged, is now refused rather than passed through.
- A tier-replacement admission that selects a replacement other than the one
  BA3 planned is the internal fault `ReplacementPlanContradicted` (HTTP 500);
  morphotag now checks the selection against its plan in both directions.

### Transcribe tags a diagnosed transcript everywhere but its faulty utterances

- `transcribe --morphotag` on a generated transcript diagnosed for findings
  confined to some utterances now analyzes every other utterance, as
  utterance segmentation already did; the faulty ones are never sent to a
  worker, keep their generated form without `%mor`/`%gra`, and are listed as
  `stage_held_out` for morphosyntax. Before, the whole file went untagged
  (`stage_skipped`). Findings about the document as a whole still skip the
  stage.
- The result is judged afresh. If the analysis adds a finding of its own
  outside the held-out utterances, its output is refused as an admitted
  document's would be, and the transcript from before the stage is written
  (`stage_not_applied`).

### Align admits a never-aligned transcript; `@Media` is decided before any work

- A transcript with `@Media: name, audio` (or `video`) and no timing at all
  is now aligned. It used to be refused at input with E544 ("linkage
  declared, no timing"), which is the condition align exists to remove, so
  only `, unlinked` could get a never-aligned file through. It is admitted
  through Chatter's timing-regeneration validation, which applies every other
  rule; the output must then carry timing, and if alignment produces none the
  file is refused with a message naming the fix (add `, unlinked` to write it
  untimed). `, unlinked` input is unchanged: aligned, and `unlinked` is
  removed once the output carries timing.
- A transcript with no `@Media` header is refused at input admission, before
  media resolution or any inference, with the line to add
  (`@Media: name, audio, unlinked`, or `video`). It used to run UTR and FA in
  full and then fail "timed CHAT has no @Media declaration", reported as an
  internal error with the advice to restart the job, which could never help.
  A `missing` or `notrans` declaration is refused the same way, before any
  work, and so is a linked never-aligned transcript under
  `--main-bullets exact`, which keeps untimed utterances untimed and so could
  never write the timing the header requires. Decision: align does not write the missing
  header itself; its media type is a declaration about the recording that the
  media search does not establish, and writing it would change the transcript
  beyond the timing requested.
- These refusals are classified as input (`validation`), with the change to
  make in the message. The post-alignment media/timing transition now runs in
  one place, against the declaration admission accepted, so a failure there
  is an internal fault and is reported as one.

### Forced-alignment engine choice, documented; how the default got here

- The book's forced-alignment page now states who chooses the FA engine
  (the default `wav2vec`; `--fa-engine`; an `fa` engine override; no
  per-language routing, and a language-restricted engine is refused, never
  swapped), what each engine reports, what an onset-only engine's derived
  ends mean for `%wor`, and what happens to a word with no positive timing.
  It also corrects a contradiction: onset-to-end chaining for Whisper FA always
  runs; it is not a step that can be off.
- History, for reading older output. The FA default was Wave2Vec until
  2026-07-01 (`56131d2c`), when it became Whisper FA because Wave2Vec's CTC
  decoder refused long groups. Whisper FA reports token onsets only, and
  `align` output written with the default in that period carries zero-length
  `%wor` word bullets for words the aligner did not locate, almost all at the
  next located word's start. The default returned to Wave2Vec on 2026-08-13
  (`eef72552`), and from 2026-08-14 (`dd96e330`) a word timing must have
  positive extent: a word without one is left untimed. Output written that way
  between 2026-07-01 and 2026-08-14 should be re-aligned.

### A UTR token claimed across an anchor by two regions is withdrawn

- Neighbouring UTR regions share the anchor between them, so a token inside
  the anchor's span is in both regions' windows. When owned words of both
  regions claim it (an untimed turn on each side, in an interleaved file),
  neither claim is admitted: the regional search cannot tell which one the
  whole file would admit. The regions involved are planned again with the
  claim withdrawn; their utterances keep all other evidence. Rule chosen over
  the alternatives: giving the token to one region by position would invent a
  decision no evidence makes, and merging the two regions' searches would
  undo the bounded work that regions exist for.
- Offline UTR reports (schema 10) list each region's `withdrawn_claims`.

### UTR endpoints bounded by every candidate; region plans paired with their census

- A UTR hint needs both endpoint words bounded. An endpoint matched in every
  optimum, though not always to the same token (two overlapping turns that end
  and begin with the same word), is now bounded by the extent of every token it
  may match, and the hint covers that extent. An endpoint some optimum leaves
  unmatched still gives no hint.
- Offline UTR reports use schema 10: a `matched` endpoint may be bounded rather
  than proved, and its `proposal` covers the bound.
- Each region's plan pairs every searched utterance's evidence with its
  search envelope and carries its region, so a plan cannot be shorter than its
  region or published under another's. A region's leading anchor span stays
  inside its window even when the trailing anchor's bullet is zero-length.

### ASR tokens written in the CHAT form the manual gives

- A spelling of a reserved marker (`www`, `xxx`, `yyy`, any case) from ASR is
  a spoken string of letters, written `www@k`, never CHAT's untranscribed
  marker. Before, `Www` was refused (E241) and `www` silently became the
  marker.
- A letter-led token whose digits stand alone is linked with each digit
  spelled, as the CHAT manual writes R_two_D_two: `b2` to `b_two` (Latin
  script only). A run of several digits inside a word (`abc123`) has no
  reading its surface gives and stays as recognized, reported for review.
- **Rust API change:** `asr_postprocess::write_word_forms` replaces
  `expand_numbers_in_words`; `split_words_with_whitespace` is removed.

### A diagnosed transcript is segmented outside its faulty utterances

- When a generated transcript's findings belong to identified utterances,
  utterance segmentation runs on every other utterance; the faulty ones keep
  their generated form and are recorded as a `stage_held_out` shortfall. A
  finding about the document as a whole still skips segmentation. Before, one
  invalid word left the whole transcript unsegmented.

### Align writes partial timing, diagnosed

- A file whose words cannot all be timed is written with every measured
  timing; untimed words stay in the transcript without bullets, and the file is
  reported `diagnosed` with a `timing_incomplete` shortfall (required and
  untimed counts, and the first utterances with their cause: the refused audio
  window, a run grouping could not place, or no usable timing). A file with no timed word is written the same
  way. Before, one untimed word refused the whole file and wrote nothing.
- **Rust API change:** `AlignmentCompletionFailure::MissingTimings` is removed.

### Diagnosed files: typed, bounded records with the judgement bar

- A generated transcript that fails admission is written with its diagnostics
  and reported `diagnosed` (terminal, never retried, not a failure), instead
  of being discarded. An optional stage whose own output is refused keeps the
  admitted document from before it (`stage_not_applied`).
- The record is typed and bounded: findings carry their code and level
  (`construction` for complete construction admission), with a per-code tally
  and the first 20; a longer list is written once to a sidecar beside the
  job's staged outputs, and a sidecar that cannot be written is recorded, never
  turned into a write failure. The bar the output was judged against is
  recorded with the findings (`findings.bar`), and only with them. Records
  stored in the earlier flat shape are still read; a record with neither
  findings nor shortfalls, or with a field neither shape has, is refused.
- A job with diagnosed files exits `7`, never `0`; `JobListItem` gains
  `diagnosed_files`. The TUI restores the terminal before a job exits with an
  error code.

### Saturated worker pools are waited on, visibly

- A checkout that finds every worker busy waits instead of failing the file
  after 300 s, and the file shows `waiting_for_worker` while it waits. A wait
  on a worker count nothing holds (broken pool accounting, seen twice for the
  same group and count) ends as a typed `PoolAccountingBroken` error. Workers
  removed for memory pressure or taken out of service are accounted through
  their guard. Every command's files report their waits.

### Generated bullets only from positive intervals; stamps name their build

- Transcription's CHAT builder takes timing as `DescribedTiming` (a
  `PositiveInterval` proof or an untimed cause), never two optional numbers.
  Word and utterance bullets are built only by `PositiveInterval::bullet`; a
  zero-width, inverted or out-of-range pair keeps its word, untimed. The
  utterance bullet is the hull of its positive words (it was the first timed
  word's start and the last timed word's end). The JSON bridge keeps its flat
  `start_ms`/`end_ms` fields and admits them the same way.
- Forced-alignment word bullets are built only by `WordTiming::bullet`; a
  compound filler's merged span is admitted before its bullet is written.
- Every provenance stamp carries `build=<build identity>`, in the stamp's
  alphabetical field order. Older stamps without it still read back; the no-op
  write gate sets it aside like the timestamp.
- **Rust API change:** `WordDesc` and `UtteranceDesc` replace `start_ms` and
  `end_ms` with `timing: DescribedTiming`; `asr_postprocess` adds
  `PositiveInterval` and `WordTiming::positive`; `build_hash` is a `const fn`.

### Anchored UTR regions: a budget refusal covers one region, never the file

- UTR partitions the transcript at its own retained bullets: a region owns the
  utterances between two anchors (timed, unmarked, longest non-decreasing chain)
  and the ASR tokens whose onsets lie between them, and each region is solved
  within its own proof budget. A whole-file search over budget used to refuse
  every utterance, timed ones included; now only the region over budget is
  refused, its untimed utterances naming the region and the budget, and its
  timed utterances are `retained_unsearched` with their bullets kept.
- Interior-only evidence in a monotonic region yields an `order_corridor` FA
  search envelope bounded by the neighbouring proved timings, never a hint.
- Offline UTR reports use schema 9: `strategy` is the pass's order model,
  `regions` records each region, and budget refusals carry
  `{"budget_exhausted": {"region", "budget"}}`. `ambiguous` is unchanged.
- **Rust API change:** `UtrCorrespondenceRefusal::BudgetExhausted` carries a
  `UtrBudgetRefusal`; `UtrAlignmentPlan.strategy` is a `UtrOrderModel`; the
  evidence enum gains `RetainedUnsearched`.
  `batchalign_transform::dp_align::CorrespondenceAdmission::BudgetExhausted`
  carries the `CorrespondenceBudget` reached, and `LocalInterleavingRefusal`
  reports its `limit()`.

### Checked standalone audio export

- `convert --format wav|mp3` selects native managed audio export. Format is
  required on the CLI and wire; naming, encoding and binary result type derive
  from the same submitted options. Output is `<stem>.converted.<format>`,
  always new-only; `--in-place`, existing outputs and source-stem collisions refuse.
- Native media shares scheduling, memory admission, progress and cancellation,
  without worker probing, a Python inference task or a model profile.
- **Rust API change:** resource `CommandSpec.profile` is `Option<WorkerProfile>`;
  native commands return `None`. `JobDetail` retains typed command options so
  result lookup and restored jobs do not guess the selected encoding.
  Public `plan_server_inputs` now takes `&CommandOptions`, not a command alone.

- **Rust API change:** `FileResult.content` is `ResultContent`, distinguishing
  inline text from a binary artifact descriptor. Text JSON remains a string;
  binary results use bounded-memory streaming and checked no-clobber writeback,
  never UTF-8 conversion or base64. Shared-filesystem reuse requires byte identity.
- The command catalog distinguishes native media from inference. Worker keys
  require catalog-owned inference admission, shared with targeting and model
  selection; native requirements cannot acquire a fabricated fallback task.
- A source-bound Rust WAV/MP3 export API preserves sample rate and channels,
  independently inspects encoded output, and permits only new-only publication
  to its admitted destination. Corrupt input and existing destinations refuse;
  MP3-incompatible layouts require WAV instead of an implicit lossy layout change.
- Completion requires both the user output and staged download artifact to
  publish. The staged artifact publishes first; failure cannot report success.
  This is not a cross-directory transaction: a later user-destination conflict
  may leave an internal staged artifact, but never overwrite existing data.
- Async media tool subprocesses are killed when their owning operation is dropped.

### Explicit timed-CHAT diarization

- `diarize --speaker-map PAR0=CHI,PAR1=MOT` selects timed CHAT input and
  word-level speaker splitting. Every target must already be declared in the
  admitted transcript. Participant names, ages and roles are retained unchanged;
  anonymous acoustic tracks never create or copy participant facts.
- Complete, lexically corroborated `%wor` timing is admitted before model work.
  Missing timing, acoustic gaps/ties and boundaries inside indivisible annotated
  groups refuse output. Chatter owns partitioning and measured child hulls;
  boundary-dependent analysis losses are explicitly reported. The finished typed
  document must pass complete construction admission before the writer runs.
- Without a mapping, standalone media-to-turns JSON retains its existing behavior.
  Planning, submission, dispatch and output naming share the selected mode.

### Source-bound CHAT partitions

- Chatter owns the shared utterance partition policy. Utseg now admits every
  proposed split against its producing source before changing any document lines.
  A count mismatch, disjoint child run or boundary inside an indivisible
  annotated group/replacement refuses processing rather than silently changing
  the proposed boundary. No shortened assignment vector can create a phantom
  child or claim the parent's measured timing.
- **Rust API change:** `apply_utseg_results` returns a typed refusal or explicit
  dependent-tier invalidations. The old generic `split_utterance` implementation
  is replaced by Chatter's source-bound `UtteranceSplitPlan`. Analysis losses are
  recorded in the output as a typed-constructed `@Comment`; contributor comments
  are retained. A refused transform is not reported as invalid input CHAT.

### Stock Whisper word timestamp production

- Stock Whisper ASR and UTR request acoustic word timestamps rather than
  segments. UTR can admit exact, unambiguous single-word anchors without
  inventing per-word times from a sentence interval. Missing spans remain
  missing; requesting word timestamps does not certify correspondence or
  complete alignment.
- Fine-tuned Whisper Hub models explicitly retain segment mode. The timing
  policy is typed at loading; stock Whisper UTR has a new cache namespace so
  older segment evidence cannot be reused as the changed producer's output.
- The instance-local ASR token-timestamp callback excludes the generation
  conditioning rows before normalization, places lexical timestamps at their
  admitted decoder offset, and repeats the last observed boundary for the
  terminal prediction, matching the upstream generation contract.
- UTR lexical projection removes terminal ASR sentence punctuation for matching,
  retains raw provider text and coordinates, and reports punctuation equivalence
  distinctly. Internal apostrophes/hyphens remain unchanged; normalization never
  resolves repeated-word ambiguity or creates a word timing from a segment.

### Lexical Whisper alignment grid

- Whisper FA excludes tokenizer-conditioning rows before normalization and DTW.
  One source-bound window owns acoustic extent, decoder-label correspondence and
  timed-token projection; the terminal label remains an end sentinel. Prefix
  labels keep zero times, rather than forcing lexical words to the recording end.
- The changed algorithm has a distinct cache identity. Complete-timing output
  admission remains required; conditioning exclusion does not certify accuracy.
- Evidence refusals say the command could not complete, without incorrectly
  claiming that inference never ran.

### Complete alignment output admission

- Normal `align` output requires positive final timing for every required source
  word. A valid CHAT file with only some words timed no longer reports successful
  alignment. Completion retains its exact result and source-bound obligations;
  dropping words or utterances cannot reduce the requirement.
- Missing timing produces an actionable, nonretryable evidence refusal; changed
  lexical correspondence is a producer fault, not invalid submitted CHAT. Valid
  retained timing and explicit unchanged-output paths remain supported. Complete
  coverage does not certify acoustic accuracy or erase timing review evidence.
- Rust API: `ServerError` gains `AlignmentCompletion`, carrying the typed
  `AlignmentCompletionFailure` distinction. Successful output formats are unchanged.

### Local recovery hint provenance

- Global and local overlap recovery publish timing through one admitted-interval
  operation, always marked provisional UTR evidence. Local hints no longer look
  like original transcript timing that can replace an onset-only final word end.
- Retained UTR regression fixtures explicitly declare unlinked media and match
  their transcript stems. Complete named source admission now precedes the
  real-data regression; lexical content and provider tokens are unchanged.

### Endpoint-bound UTR hints

- Global and local UTR hints require proved correspondence for the first and
  last alignable utterance words. Interior-only evidence retains eligible FA
  anchors, but cannot create a crop window that excludes unresolved speech.
  Missing interior words alone do not prevent endpoint-proved recovery.
- Offline UTR reports use schema 5, distinguishing `interior_only` and its
  missing endpoints from absent correspondence. Existing reports are not
  upgraded in place. Lexical certainty does not certify acoustic identity.
- Rust API change: `UtrUtteranceAlignmentEvidence::Matched.admitted_matches`
  now carries private-construction `EndpointBoundUtrWordMatches`; the evidence
  and decision enums gain explicit incomplete-boundary variants.

### Source-bound UTR timing projection

- A private prepared pass owns the source borrow and its census, lexical plan,
  anchors and retained timing bounds; projection consumes that pass rather than
  accepting independently paired observations.
- Non-overlap hints now intersect provider timing with both preceding timing
  and following retained non-overlap starts. Exhausted proposals remain untimed
  with a review decision; no interval is extended or manufactured. Original
  bullets and marked-overlap exemptions are unchanged. Selected lexical plans
  remain available and do not claim uniqueness or acoustic accuracy.

### Bounded lint repairs

- Scoped retokenization carries its large annotated-word variant boxed, moving
  that allocation earlier rather than adding a second one; output shapes and
  typed word/group distinction are unchanged.
- Two test-only pipeline/catalog helpers are compiled only for tests. Production
  text workflows continue through checked typed admission without reparsing.

### Offline UTR source admission

- `eval utr-alignment` now requires complete named CHAT admission, not merely
  a clean parse. All retained tiers and filename/media agreement are checked
  before reading token evidence; refused input produces no report.
- Typed CLI failures distinguish invalid CHAT (exit 2) from parser setup or
  internal admission faults (exit 6). Matching policy is unchanged; a selected
  lexical path is not a uniqueness proof.
- `--source-name` declares the original filename for renamed debug snapshots,
  with no suffix guessing or filename-check exemption. Report schema 3 records
  the checked stem and whether it came from the input path or caller declaration;
  this does not certify historical provenance. The Rust args and CLI error
  enums gain the corresponding fields and typed admission failures.

### Typed speaker failures

- Speaker embedding retains original worker and response-contract errors.
  Dispatch failures enter the existing worker retry/memory-pressure path;
  invalid enrollment, protocol, setup and producer failures remain distinct.
  Model/setup failure no longer claims that input CHAT is invalid.
- The Rust embedding/run error enums now carry typed owned failures and no
  longer implement `Clone` or `PartialEq`. Successful artifact formats and
  acoustic policy are unchanged.

### Typed merge verification

- `merge-verify` now requires complete named CHAT admission and pairs each
  draft with unique, in-range verdicts. Case/Unicode-equivalent session aliases
  and duplicate verdicts refuse instead of overwriting earlier decisions.
  Session filename stems containing path separators are refused.
- The pass edits typed comment text segments, preserving structured bullets,
  pictures and other contributor content. Chatter's writer normalizes CHAT
  formatting; byte-identical untouched lines are no longer promised. Checked
  typed-construction admission is required before writing, without reparsing.
  All sessions are checked before creating output. Verdict/queue wire formats
  and tier policy are unchanged; typed tool failures are not invalid input.
- The Rust `MergeVerifyError` variants now carry source and output admission
  failures rather than parser prose or raw-line splice failures.

### Speaker transcript admission

- Speaker identification requires complete named CHAT admission before media
  resolution or conversion. Its task owns Chatter's immutable validity proof,
  replacing raw text and attempt-time strict parsing. Retained dependent tiers
  have no regeneration exemption. Source refusal preserves Chatter's internal
  versus validation distinction and writes no evidence; artifact schema and
  acoustic unscored policies are unchanged.

### Acoustic-window admission

- Whisper forced alignment restricts its attention grid to the actual waveform
  before normalization and DTW. Fixed encoder padding is no longer treated as
  recorded speech. Unsupported audio extents and out-of-window DTW positions
  refuse instead of producing fabricated endpoints.
  Its algorithm-versioned cache namespace excludes earlier padded-grid evidence.
- Onset-only postprocessing without a transcript bullet retains the producer's
  admitted end and origin. It no longer repeats a fallback duration that can
  undo an earlier recording-end clamp.
- When source-bound word-timing regeneration produces no retained timing,
  align reports unavailable evidence before complete output admission. It does
  not misclassify that expected refusal as an internal CHAT-construction error,
  alter linked-media declarations or weaken the final write boundary.

### Checked utterance-timing recovery

- UTR no longer extends an exhausted ASR interval by 1 ms after non-overlap
  projection. It leaves the interval unresolved, records a review decision,
  and counts only hints actually applied. Existing bullets and marked-overlap
  exemptions are unchanged. Experimental local overlap recovery also refuses
  zero/reversed spans at its producer.
- `UtrTimingProposal::Positive` now contains a producer-admitted
  `PositiveUtrInterval` with read-only accessors, replacing unchecked Rust
  scalar fields. Its serialized status/start/end shape is unchanged. A hint
  remains distinct from final alignment evidence and checked output permission.

### Scoped retokenization

- Retokenization preserves every token of an annotated contraction. An
  explanation on `can't [= cannot]` becomes `<ca n't> [= cannot]`, retaining
  its complete scope rather than keeping only the first model token.
  Replacement targets expand completely while the displayed source word
  remains unchanged. Main-tier and bracketed callers use the same operation.
- A source-bound expansion admits all words before committing model positions.
  Ambiguous mappings, cross-scope merges and unsafe decorated-word rewrites
  refuse; a failed rewrite or tier injection restores the original main tier
  and cannot certify morphology completion. Default token preservation,
  alignment exclusions and CHAT/worker formats are unchanged.

### CLI result destinations

- Shared-filesystem submission and result copy-back now use one source-bound
  destination plan instead of recreating a second directory layout. Duplicate
  server identities and colliding command-named outputs are refused before
  submission. Primary outputs and sidecars share the command's naming policy;
  mixed-root in-place inputs retain their own parents. Unknown result names or
  mismatched content types cannot acquire write permission through a fallback.
- Rust CLI helpers replace `build_server_names` and the raw map/root writer
  arguments with `plan_server_inputs`, immutable `ServerInputPlan` accessors
  and an owned `ResultDestinations` write capability. CHAT and HTTP formats
  are unchanged. Discovery defers dummy-file copies until plan admission.

### Morphology capability admission

- Unsupported primary headers and unavailable effective utterance languages
  now report typed `analysis_unavailable` refusals (HTTP 412), not invalid
  CHAT or generic empty-response failures. A payload/runtime-bound dispatch
  plan admits every required language before inference; it cannot fabricate
  unsupported-language responses. Truthful language declarations remain intact.
  CA pass-through, complete compatible incremental reuse, and explicit
  secondary-word `L2|xxx` policies remain distinct. The dashboard failure
  category schema gains `analysis_unavailable`; CHAT/worker payloads are unchanged.

### Morphology hints

- Transcriber `$POS` hints now follow Chatter's canonical morphology positions.
  Fillers, fragments and `xxx` no longer shift a hint onto another word;
  selected replacement targets supply their own hints. Comma slots,
  retokenization mapping and `--no-pos-hints` remain explicit policies.
  Incremental reuse also detects edits to selected replacement hints.
  Public APIs and CHAT/worker formats are unchanged.

### Morphology completion API

- Completed injection is constructed only after the full requested traversal,
  separately from mutable progress. `InjectionResult::l2()` exposes read-only
  secondary-language evidence; `into_parts()` consumes it with its traces.
  Direct `l2` field access is replaced by these methods while completion remains
  producer-only. CHAT and worker formats are unchanged.

### Incremental morphology

- `morphotag --before` now reuses only complete, source-admitted `%mor`/`%gra`
  pairs. Unchanged utterances with absent or partial prior analysis are sent
  for fresh analysis instead of reporting success with incomplete annotation.
  Complete prior pairs keep their no-inference fast path, and contributor
  dependent tiers remain untouched.
- Incremental reuse also requires compatible canonical morphology inputs:
  language, sentence terminator, word roles and transcriber evidence. Edits
  that preserve cleaned words but change these inputs are regenerated rather
  than silently retaining stale analysis or failing only at output admission.

### Development builds

- Wheel builds accept an explicit `dev` profile for both native artifacts;
  optimized `release` remains the default. Development builds cannot reuse
  a pre-staged release CLI, and failed native compilation cannot package an
  older binary.

### Alignment admission

- Pending timing regeneration with no acoustic request and no restored timing
  reports the producer's typed window refusal as unavailable evidence. Chatter's
  shared observation preserves timing restored by UTR or checked prior reuse;
  complete output validation remains mandatory in full and incremental FA.
- Synthetic UTR drift scenarios now require complete source admission and carry
  source, acoustic tokens and expected windows together. Failure messages retain
  bounded counts rather than dumping complete DP plans.
- Source-bound regeneration can carry an outstanding linked-media timing
  obligation when the discarded `%wor` supplied the only timing. This checked
  working state cannot authorize unchanged or untimed output. Its obligation
  survives retries until complete output admission succeeds; NoAlign stays
  strict, and no header changes or diagnostic filters are used.
- Align admits its source-bound disposition before media preparation or timing
  recovery, retaining valid partial `%wor` timing or selecting actual word-tier
  removal with checked regeneration obligations. Invalid retained tiers still refuse; CA and
  NoAlign have no replacement exemption. Admission uses the actual transcript
  filename for media-name checks.
- Source-produced working states bind main-bullet authority and own the model
  and recovery anchors across retries. Preserved-source payloads cannot receive
  UTR mutation, and original-byte output proof cannot be built from unrelated
  text and model values. Media-error reporting reuses the admitted headers.

### Server construction

- The prepared-worker app constructors take one named `AppStorageOverrides`
  value instead of three positional directory overrides. Path resolution,
  storage admission, prepared-worker ownership and injected-clock behavior are
  unchanged; Rust callers name the overrides at the boundary.
- Blocking registry, file-lock and handshake operations use the shared
  tracing-preserving blocking helper, retaining the caller's job/file context.

### Dashboard API

- The never-written per-file fields `error_codes` and `error_line` are gone
  from `FileStatusEntry` (and from the TUI and the dashboard, which grouped
  failures by code and showed a line nothing supplied). Every producer wrote
  `None`; the dashboard groups failures by category, labelled by the first
  file's error.
- The `/bug-reports` routes are removed. They listed a directory nothing
  writes, while the book said validation failures write reports there and
  purge the cache entries behind them; neither happens. A validation failure
  fails the file with the validation errors as its error, and the cache is
  left as it is. The dashboard's validation banner no longer says a report
  was filed. The PyO3 `CHATValidationException.bug_report_id`, which
  nothing set, is gone, and Python's `classify_error` drops the `validation`
  category it could only reach through it.

### Job store

- A job's status row is written whole from the job itself
  (`Job::status_columns`, `JobDB::write_job_status`), replacing
  `update_job_status`, which kept `error`, `completed_at` and `num_workers`
  through `COALESCE` and wrote whatever status the caller passed. A job
  requeued by startup recovery kept the error of its earlier run, in
  memory and in the row; it is now cleared. A cancel that arrived after
  the job had already finished overwrote its row with `cancelled` and a new
  completion time; the row now keeps the status the job has. The image
  (`JobStatusColumns`) is built only by the job, by the stop transition and
  by the database read of a stored row (`read_stored`); a new job's row
  takes its status as a `JobStatus` (`NewJobRecord.status` was a string).
- Stopping a job is one transition, `JobStatusColumns::stopped(Stop)`:
  shutdown and cancellation apply it to a live job (`Job::stop`, which
  adopts the whole image) and startup recovery to each queued or running
  row. Recovery wrote `status` and `completed_at` by hand and kept a
  pending retry time (`next_eligible_at`) the shutdown path clears, so one
  transition left two different rows.
- A file's `file_statuses` row is written from its whole phase on every
  write, NULLs included (`FilePhase::columns`): insertion as
  `FilePhase::Queued`, every transition, startup interruption and the
  recovery requeue. The writer used `COALESCE` on `error`,
  `error_category`, `started_at` and `finished_at`, so a file that failed
  and then succeeded was stored `done` with its old error, and every
  startup logged and dropped it; interruption was one bulk `UPDATE` and the
  requeue a hand-written reset. Startup interruption now writes each job
  and the files the interruption moves in one transaction; a failed file
  write used to leave the job `interrupted` with its file still in flight.
  `FilePhase::from_row` reads the `FilePhaseColumns` row image.
- A file failure has a private shape and a failed phase always has one.
  This build makes only `FileFailure::recorded(message, category)`; a
  stored row is read at the database boundary as a message alone, a
  category alone, or, for an `error` or retry row that named neither, an
  unrecorded failure (`of_failed_row`), so `FilePhase::Error` and
  `RetryPending` carry a `FileFailure`, not an `Option`. An interrupted
  row's columns that held neither are no failure (`from_columns`); an
  interrupted file with an empty failure used to write no column and read
  back as having none.
- Loading a row reports every column its phase does not own, by one rule for
  every phase. A `processing` row with a finish time, an `error` row with a
  retry deadline, and an `interrupted` row with either were dropped without a
  report.
- A job or file row that startup recovery had to reinterpret for this
  build's own rules is rewritten once from what was loaded: a file column
  its phase does not own, or a submitter name without an address
  (`Submitter::from_columns` returns `StoredSubmitter`, whose
  `NameWithoutAddress` is recorded as no submitter and logged; it was
  dropped silently). Each was reported at every startup and never
  repaired. A value this build cannot read (a file status or category, a
  job status, a language or a command, as a newer build writes before a
  rollback) is read with a fallback, reported, and never rewritten
  (`RecoveredFilePhase::Foreign`), so the other build's row survives;
  rewriting it as `error` was destructive. A repair write that fails is
  logged and startup continues; it used to abort startup.
- `bug_report_id` is gone: a migration drops the `file_statuses` column, and
  the field is removed from `FileStatus`, the `FileStatusEntry` API (OpenAPI
  schema and dashboard types regenerated), the CLI failure summary, the
  debug-artifact summary and `jobs` inspection. Nothing ever wrote it, so
  every reader saw `None`.

### Worker protocol

- A batch-inference item (`InferResponse`) carries its outcome as a union,
  `{"outcome": {"kind": "produced", "result": ...} | {"kind": "failed",
  "error": "..."}, "elapsed_s": ...}`, in Rust (`ItemOutcome`) and Python
  (`ItemProduced` / `ItemFailed`). It held `result` and `error` as two
  optional fields, so a response could hold both (the PyO3 normalizer kept
  the error and dropped the result) or neither (a runtime failure invented
  for the reader). "Neither" is refused too: a produced item's `result` is
  any JSON value but `null` (`ItemPayload`), and the outcome and the
  response refuse fields they do not name (`deny_unknown_fields`; Python
  `extra="forbid"` and a `null` check). The wire shape changes; the Rust
  server and the Python worker ship together.
- Batch inference items report each item's own time or `null`. `elapsed_s`
  is `null` for an item no work ran for (invalid payload, provider not
  loaded, nothing to analyze, language group failed first); Rust reads it
  as `ItemElapsed::NotExecuted`, and the key stays required. Python's
  `InferResponse.elapsed_s` lost its `0.0` default; items are built with
  `InferResponse.timed(work)` or `InferResponse.unexecuted`. The Cantonese
  ASR and FA providers, translate and coref no longer stamp the batch total
  on the first item and `0.0` on the rest: each item now reports its own
  call's time and the batch total goes to the log.
- Python batch handlers share one loop (`batchalign.worker._batch.answer_batch`):
  item validation, per-item timing, unexecuted answers (`Unexecuted`) and
  the batch-total log, for the HK ASR providers (through
  `answer_asr_batch`), coreference and Cantonese FA. A not-loaded HK ASR
  provider answers every item as a failure (`ProviderNotLoaded`); Aliyun
  raised a `RuntimeError` for the whole batch. Utseg builds its items with
  the shared `ItemProduced` / `ItemFailed` and `InferResponse.timed`; the
  `FiniteNonNegativeFloat` alias is defined once (in `_types.py`); the
  test-echo delay has one helper; test doubles no longer construct items
  with an invented `elapsed_s=0.0`. Item timing reads a module clock
  (`_types._item_clock`), so tests no longer replace `time.monotonic` for
  the whole process, and their clocks move only during the fake work.
- A utseg item (`UtsegItemResultV2`) is a union of its real states,
  `{"kind": "boundary_model", "assignments", "boundary_model_evidence"}`,
  `{"kind": "unattributed", "assignments"}`, `{"kind": "constituency",
  "trees"}` or `{"kind": "failed", "error"}`, in Rust and Python. It held
  four optional fields, and the server checked eight combinations of them at
  run time. The worker bridge parses each item through the union like the
  other text tasks, so a malformed item is that item's failure
  (`invalid utseg host item`), not the whole batch's. In the constituency
  fallback, a parse that raises, a request no Stanza pipeline could be built
  for, a parse with no tree and a tree that does not read are each the
  item's failure (`ConstituencyParse::read`; the item type requires at
  least one tree); all of them used to segment the item into one utterance
  (an empty tree list, or an unreadable tree skipped with a warning). The
  unused `compute_assignments_single` is removed. The wire shape changes;
  the Rust server and the Python worker ship together.
- An ASR element's timing is admitted once, where the provider's numbers
  are read, and travels as one value: `AsrElementV2.timing` is
  `{"kind": "timed", "start_ms", "end_ms"}` (an `AdmittedInterval`) or
  `{"kind": "untimed", "cause"}` (it was `start_s` and `end_s`, two
  optional positions the transcript side admitted again). One policy for a
  pair that is not an interval (inverted, or past the admissible range, as
  an epoch timestamp is, which an order check alone let through), on every
  route: it refuses the response, naming the element. Rev.AI transcripts
  now do too (`AdmittedRevTranscript`); their inverted or epoch-valued pairs
  reached the transcript and were dropped untimed there. UTR still discards
  such a token and counts it, now as `inadmissible` for the range; its
  millisecond conversion, and the Rev.AI timed-word projection's, saturated
  a position past `u64` instead of refusing it
  (`AudioPositionSeconds::nearest_millis`, removed). The interval bound's
  range is in the schema and the Python bound has the same maximum
  (`AdmittedMillisV2`), so an out-of-range speaker segment is refused in
  Python as it is in Rust. `UntimedCause` moves to
  `batchalign_types::interval`.
- An `{"op":"error"}` line's `kind` is required on every reader and in
  Python; a line without it is a protocol violation, not a retryable runtime
  failure. A third kind, `invalid_request`, reports a request the worker
  refused as sent (unparseable line, missing op or `request` mapping, a
  payload that failed the request model) and is a terminal
  `WorkerError::RequestRefused`. The Rust-owned request dispatcher emitted
  those refusals without `kind`, which the readers turned into a retryable
  `WorkerResponse`, so a deterministic refusal was retried. Every envelope
  is built by one PyO3 function (`error_payload`, reached from Python as
  `batchalign_core.error_envelope`); the kinds have one Python spelling,
  the extension stub's `WorkerErrorKind`, checked against Rust's list
  (`batchalign_core.WORKER_ERROR_KINDS`). The sequential TCP handle uses
  the stdio handle's request and response envelopes instead of its own
  copies.
- Shared GPU dispatch fails with the same `WorkerError` as sequential
  dispatch when a worker's reply cannot answer a request: a reply the
  protocol refuses is `WorkerError::Protocol` (not retried), and an
  `op=error` line maps by its required `kind` (`runtime` retried,
  `bootstrap` and `invalid_request` terminal). The GPU reader answered all
  of these with a failed `ExecuteResponseV2` it composed itself (code
  `invalid_payload`), which the retry loop never saw, and it ignored
  `kind`. Worker restart differs on purpose: a sequential handle is
  discarded after an undecodable reply, a shared GPU worker is kept.
- The stdio and TCP shared GPU workers share one transport,
  `SharedGpuChannel`. Changes in behaviour:
  - A failure line reaches only its owner. A refused `execute_v2` line or an
    untagged `op=error` that names no request used to fail every dispatch in
    flight with a non-retryable `Protocol` error (one bad line failed every
    file on the worker) and then drop their real replies as orphans; it now
    fails no dispatch. A request-tagged error whose dispatch had already
    given up was handed to the sequential control op, so a late dispatch
    error could fail an `ensure_task` or capabilities probe; it now goes
    nowhere else.
  - Control replies are correlated with the op that asked. `capabilities`
    and `ensure_task` requests carry a control request id
    (`ControlRequestId`, `control-N`), which the worker puts on a failure
    line; the control slot holds a waiter typed by its op (and, for
    `ensure_task`, its `InferTask`), and a line answers it only when it
    names it. An `ensure_task(A)` that timed out could have its late
    success taken as the answer to the next `ensure_task(B)`, which then
    cached B as loaded for the worker's life, and its late failure could
    fail B. Task names are `InferTask` from the dispatcher to the wire
    (`ensure_task`, `EnsureTaskResponse.task`, the loaded-task sets,
    `WorkerWait::EnsureTask`); a sequential worker's reply about another
    task is a protocol error.
  - At EOF or a read error every waiting dispatch, and the waiting
    sequential op, is answered with `ProcessExited` through its own reply.
    The reader used to drop their senders, which stdio mapped to
    `ProcessExited` and TCP to a non-retryable `Protocol` error. A
    sequential TCP worker closing its connection is `ProcessExited` too; it
    was a terminal `Protocol` error.
  - Retiring one shared worker while the pool keeps running (its capability
    report was refused, or it is being replaced) answers the requests in
    flight on it with the retryable `WorkerError::WorkerRetired`
    (`WorkerCrash`). Every stop used to answer them `PoolShuttingDown`,
    which is terminal, so a refused capability report on a worker shared
    with other jobs failed their files. `PoolShuttingDown` is now only the
    pool's own shutdown: the stop reason (`Retirement`) is given by the
    caller.
  - A spawned shared worker is retired when one of its requests times out:
    the Python thread serving it may still hold one of the worker's slots,
    and enough such hangs made every later request time out. A daemon
    connection is kept (the daemon is not this server's to restart). The
    `WorkerError::Timeout` documentation said every timed-out worker was
    retired.
  - A TCP GPU daemon connection has the stdio worker's liveness check.
    Dispatch used to pick a registry daemon unconditionally, so after its
    stream closed every request waited out its full timeout (1800 s for audio
    tasks) and was retried on the same dead connection, and rediscovery never
    replaced the entry. A closed connection is now dropped at dispatch and
    replaced at discovery.
  - The sequential ops read a reported failure's kind: an `ensure_task`
    failure is `Bootstrap` (a refusal `RequestRefused`) on both transports,
    and a capabilities failure keeps its kind. The control channel carried
    text only, so stdio reported both as `Protocol` and TCP `ensure_task` as
    `Bootstrap`.
  - An op the protocol does not name, and a sequential reply that does not
    decode, answer the waiting op with a refusal; both used to be dropped,
    leaving the op on its timeout.
  - Replies are decoded from the parsed line without a deep copy, pending
    dispatches are keyed by the typed request id, and a second dispatch
    under an id already waiting is refused instead of orphaning the first.
    The unused shared GPU health probe is removed.
- A stdio worker keeps its protocol stream to itself: at startup it moves
  the pipe the server reads onto a private descriptor and points descriptor
  1 and `sys.stdout` at stderr (`claim_protocol_stdout`), so a library's
  print is logged instead of reaching the server. Every reader (sequential
  stdio, sequential TCP, shared GPU) applies one line rule (`WireLine`: a
  JSON object is a message, anything else is noise) and one limit of 8
  consecutive noise lines, and logs at most 200 characters of a refused
  line; the shared GPU reader took a JSON scalar as a message and skipped
  noise without limit, and the sequential readers took non-JSON text
  starting with `{` as a framing error. A run of noise reaching the limit
  is the retryable `WorkerError::OutputNoise` (the worker is retired). The
  unused pre-ready flag (`_handshake_complete`) is removed.
- A worker wait that runs past its limit is `WorkerError::Timeout`, naming
  what was awaited (`WorkerWait`) and the limit, and is classified
  `WorkerTimeout` by its type. Retry used to depend on the word "timeout"
  appearing in a `WorkerError::Protocol` message, checked in ten places;
  the GPU reader quotes worker and serde text into `Protocol` messages, so a
  protocol failure mentioning a field named like `timeout_s` was retried
  as a timeout. Health-probe timeouts are `Timeout` rather than
  `HealthCheckFailed`, and TCP connect timeouts `Timeout` rather than
  `Protocol` (both classified as before).
- Transport timeouts are `PositiveSeconds` end to end:
  `ExecuteRequestV2::transport_timeout` replaces
  `timeout_seconds_with_config` (a `u64` that lowered the operator's typed
  overrides) and the unused `timeout_seconds`; the four execute timers, the
  capability, health, infer, connect and checkout limits, the `ensure_task`
  default and the `batch_infer` limit (`batched_items_timeout`, shared with
  the V2 text tasks and speaker embedding) are typed. A wait whose limit
  lies past what the clock can represent waits without end (`Deadline`)
  instead of panicking on `Instant + Duration`. `server.yaml`'s
  `memory_gate_timeout_s` refuses `0` when read; it used to accept it and
  reject a job at once.
- `ExecuteResponseV2::server_composed_failure` and `WorkerElapsedV2` are
  removed. `ExecuteResponseV2::elapsed()` returns `NonNegativeSeconds`, and
  serializing a response can no longer fail. Earlier, a composed failure
  carried first an invented `0.0` seconds and then a `NotMeasured` value with
  no wire form.
- Worker elapsed times are always readings the worker took. Python-composed
  `execute_v2` refusals (payload kind not matching its task, task not wired)
  report receipt-to-reply time instead of `0.0`, and the test echo reports
  its real time instead of a fixed `0.001`. An `ensure_task`
  `already_loaded` answer reports the time of its check instead of `0.0`;
  the Rust `EnsureTaskResponse.elapsed_s` is now `NonNegativeSeconds` (was
  `f64`), so a negative or non-finite reading is refused. A Rust-side
  `ensure_task` cache hit no longer builds an `already_loaded_cached`
  response with an unmeasured `elapsed_s` of `0.0`; it returns without a
  response.

### Time types

- pyannoteAI diarization bounds are admitted through
  `AdmittedInterval::admit_positions`. Since 12aa8553 they were converted
  with `AudioPositionSeconds::nearest_millis`, which saturates, so an
  epoch-like bound (about 1.7e9 seconds) became a valid millisecond count
  instead of being refused as the conversion it replaced refused it; the
  admission's range limit applies again, and its inversion check replaces a
  hand-written one.
- `AdmittedInterval` deserializes only through `admit_millis` (`try_from` a
  raw pair). It derived `Deserialize`, so a stored or received interval
  could be negative, inverted or out of range, and `as_positions` turned a
  negative bound into a positive position.
- `AdmittedInterval`, `IntervalRefusal` and `IntervalBound` moved to
  `batchalign_types::interval` (re-exported where they were), so the
  speaker wire type can use them: `SpeakerSegmentV2` holds one
  `AdmittedInterval` (wire shape unchanged, `{"start_ms", "end_ms",
  "speaker"}`) instead of two `DurationMs` lengths, and a segment is refused
  when it is parsed. The four inversion checks that re-validated segments
  are gone (PyO3 speaker output, turn building, legacy replay, the speaker
  evidence cache), with `TurnsBuildError::InvertedSegment`; replay reports
  `InvalidTurnInterval`. IPC schemas regenerated.
- An HK provider projection element holds one `Option<AdmittedInterval>`
  instead of two independent `Option<AudioPositionSeconds>` fields; the wire
  `ts` / `end_ts` are written from it, both present or both null.
- (Moved from the book.) The ASR element endpoints were `AsrTimestampSecs`,
  an enum `{ Observed(f64), Absent }` local to `batchalign-transform`: a
  hand-written copy of `Option` with an unproven `f64` payload, because the
  crate did not yet depend on `batchalign-types`. They became
  `Option<AudioPositionSeconds>` on 2026-10-01, and the enum, its
  `From<Option<f64>>`, `PartialEq<f64>` and `Display` were removed.
- Seconds reach `AdmittedInterval` only as positions:
  `WordTiming::from_seconds(Option<f64>, Option<f64>)` is replaced by
  `WordTiming::from_positions(Option<AudioPositionSeconds>, ..)`,
  `AdmittedInterval::admit_seconds` is private behind the new
  `admit_positions`, and `as_seconds() -> (f64, f64)` is replaced by
  `as_positions()`. The one production caller no longer lowers proven
  positions to `f64` and back.
- pyannoteAI segment bounds are read as `AudioPositionSeconds`, so a
  non-finite or negative bound is refused when the segment is parsed; the
  hand-written check after the fact is gone.
- HK provider projection elements carry `ts` / `end_ts` as
  `Option<AudioPositionSeconds>` instead of `Option<f64>` (the wire shape is
  unchanged).

### File locks

- One cross-process lock primitive, `file_lock::HeldFileLock`, replaces the
  three hand-rolled ones (the handshake slot lock, the daemon start lock and
  the media cache slot lock). It creates a missing directory, so retiring a
  handshake in a state directory that does not exist finds nothing instead
  of failing to create the lock file.
- A lock is released by an explicit unlock when it is dropped. Released by
  closing alone, it stayed held while a child forked by any thread still
  shared the descriptor (until that child execs), so a waiter checking at
  once saw it held. This made `server_handshake::tests::
  a_publish_cannot_land_inside_a_removal` fail intermittently when another
  test spawned a process at that moment; reproduced deterministically by
  `file_lock::tests::dropping_releases_the_lock_while_a_forked_child_shares_
  the_descriptor`.
- The worker registry (`workers.json`) is read-modify-written under
  `workers.json.lock` by every writer. The Rust server wrote it without a
  lock, and discovery rewrote it from a snapshot taken before its health
  checks, so an entry a daemon registered meanwhile was lost; it now removes
  stale entries by identity under the lock. The Python writers locked the
  registry file they then replaced by rename, which excludes nobody; they
  now take the same lock file. Python writes the registry `0600` through a
  private temporary file, as the Rust writer does; it wrote `0644`, so the
  file's mode depended on which writer wrote last.

### L2 (`@s`) morphotag

- Merged `@s` spans splice in transcript order. The dispatcher merges spans
  language by language from a hash map, and each splice reads the `%gra`
  the previous ones left, so the order could vary between runs on a line
  with spans in two languages. A secondary worker that answers fewer spans
  than were sent is now reported.
- A phrasal particle is a `compound:prt` word whose head the secondary
  tagged VERB. With the phrasal context now always present, the particle
  rule would otherwise have rewritten `out` in the compound noun `time@s
  out@s` (Stanza: `out` `compound:prt` under the NOUN `time`) to PART; it
  keeps the secondary's ADP.
- Inside a multi-word `@s` span the secondary model's relations stand, and
  the span's one external relation comes from its attachment source (the
  span word whose primary head lies outside the span), checked against the
  category of the secondary root that carries it. A per-word correction used
  to rewrite the secondary root's relation from another word's primary
  view: `we talked about los@s:spa niños@s:spa .` gave `niños` `NMOD` where
  `los`'s `obl` belongs. The merge now produces one merged span
  (`MergedL2Span`) from one planned span, and the splice consumes merged
  spans; it no longer regroups per-word results. An utterance-root
  attachment has no relation field, so `head=0` with a non-`ROOT` relation
  cannot be planned. The unused span grouping `group_l2_spans` (and
  `L2Span`) and `apply_l2_fallback` are removed.
- An `@s` word's category is always one a model assigned (decided
  2026-10-01). The secondary model owns category, lemma and features; the
  primary owns the attachment, and where its relation contradicts the
  secondary's category the relation is corrected, never the category. The
  merge used to pick a category from the primary's relation (its most likely
  POS), turn a copula predicate's VERB into ADJ, fall back to the primary's
  own guess, and default to NOUN, while keeping the secondary's lemma and
  features: `je dis ja@s:nld` gave `noun|ja` though both models said INTJ,
  and `it's@s working@s` gave `noun|work-Part-Pres`. Those rules are gone;
  a phrasal particle (`compound:prt`) is still written PART.
- Phrasal verbs inside an `@s` span are recognised (`wake@s up@s` gives
  `part|up` with `COMPOUND-PRT`). The secondary sentence context reached the
  merge only when the secondary's UD word count equalled its mapped `%mor`
  count; the secondary is dispatched with Stanza owning tokenization, so the
  terminator row made them differ and the context was withheld for every
  span, without a report. The context is now each span word's place in the
  span's alignment, always present; a secondary analysis that does not
  align or map is an `L2MergeError` for the span, reported, and its words
  stay `L2|xxx`.
- An `@s` word's primary structure is read from its own UD word. Extraction
  indexed the UD word list (which holds multi-word-token range rows) by CHAT
  word index, so after a contraction it read another word: in `avui anem al
  cole@s per jugar .` `cole` got the `CASE` of the `a` in `al` instead of
  Stanza's `obl:arg`. The planner compared a CHAT index plus one with a UD
  head id when deciding whether a span word attaches inside its span, the
  same confusion. Both now read one typed alignment (`UdAlignment`), built
  once per utterance. An utterance whose analysis does not align is reported
  (`L2Extraction::unaligned`) and its `@s` words stay `L2|xxx`; a missing UD
  word used to get an invented `dep` relation at the utterance root.

### Morphosyntax mapping

- Chatter dependencies are pinned to the published `v0.28.0` tag. The prepared
  L2 migration uses the same public release rather than a local path override.
- Italian multiword-token collapses consume a producer-created `WalkedUdToken`
  view, retaining the representative selected by `UdTokens::walk`. A non-first
  external representative keeps its attachment and dependents. Independent
  attachment selection, the first-component assumption and the guessed-root
  fallback are removed; malformed ranges remain rejected by the original walk.

- The L2 splice consumes Chatter's checked `SplicedBlock`, `SpanRoot` and
  `HostRedirects`. A growing secondary span preserves a later governor's
  identity, and host dependents of the primary attachment source follow
  the secondary block's admitted root (`root_chunk`). Pre-splice host indices
  are translated by Chatter, not interpreted as post-splice indices.
  Manual root rewrites, duplicate-root demotion, anchor-cycle traversal and
  the independent repair-root return are removed. The caller explicitly
  requests `DEP` attachment when a primary root survives outside the span;
  refused admission retains the placeholders without changing either tier.
  `gra_upgraded` distinguishes planned external corrections from fallback
  attachments. The growing-span regression is enabled, with additional
  farther-governor and primary-source-dependent cases.

- `--retokenize` with a special form keeps the form on its own word. The form
  was sent to the model as `xbxxx`, the text mapping between the CHAT words
  and the model's tokens failed, and the length-spread fallback placed items:
  in `I don't like gumma@c .` the main tier lost `@c` and the form's
  analysis could land on a neighbour. The form's token is now written back
  as the CHAT word, so the mapping holds; an utterance whose special-form or
  `@s` words would be placed by a length-spread mapping is reported instead.
  The rebuild reuses the mapping injection placed items by
  (`retokenize_utterance` takes it), instead of building it a second and
  third time.
- A UD sentence is walked once (`UdTokens::walk`), and both the `%mor`
  mapper and the CHAT-word alignment consume that walk. They used to walk it
  separately by rules that differed: the mapper wrote a multi-word token's
  range row as a word of its own when the components after it were missing,
  and let a repeated UD id overwrite the first in its head table, where the
  alignment refused both. A malformed sentence is now one error for both
  (`MappingError::Sentence`), reported as a mapping failure for the
  utterance. The L2 merge maps the alignment's own walk, so its check that
  the mapper and the alignment agree on the word count is gone.
  `map_ud_sentence_with_overrides`, `TerminatorPolicy` and the public
  `build_gra_and_validate` are removed: the mapper always appends the
  terminator relation, which was the only policy used.
- A morphotag batch item holds one record per word (`BatchWord`: the text
  the model receives and the word's `WordRole`: analysed, a special form, or
  code-switched) instead of a word list and a parallel list of
  `(form type, language)` pairs. The two lists could disagree in length,
  which L2 extraction checked at run time (`L2ExtractError::FormsWordsMismatch`,
  removed); a special form's placeholder text now follows from its role in
  the record's constructor rather than from a second walk over both lists.
  The worker receives the same JSON, and the published schema is unchanged.

- A special form or code-switched word after a contraction is relabelled at
  its own `%gra` chunk. The relabel paired `%mor` items with `%gra` relations
  by position, but a contraction is one item of two chunks: in `it's
  gumma@c .` it rewrote the clitic `'s` from `COP` to `DEP`. Words are now
  placed through the walk's alignment to the CHAT words (preserve mode) or
  the text mapping that rebuilds the main tier (retokenize mode), and each
  item's relation is found at its own first chunk.
- `@s` positions are read from the analysis the `%mor` mapping reads. L2
  extraction ran on the raw primary analysis while injection mapped it after
  the grammatical invariants rewrote it, so a word the contraction rule
  moved was deferred with its old structure (`you hafta put@s:spa .`: `put`
  deferred as the utterance root, its `%gra` an `XCOMP` under `have`).
  Extraction is now a step of injection (`InjectionResult::l2`), over the
  same rewritten walk; `extract_l2_deferred_positions` is removed. An
  utterance that is not injected defers nothing (its decision record reports
  it). `L2DeferredPosition` and `PrimaryStructuralInfo` have private fields
  and are built only from an aligned word.
- With `--retokenize`, an `@s` word after a contraction is placed by the
  `%mor` item it was written as. The main tier is rebuilt with one item per
  model word, but special forms and `@s` positions were placed by CHAT word
  index: in `gonna see camino@s:spa .` (`gonna` = `gon` + `na`) `see` was
  written `L2|xxx`, `camino` kept the primary's analysis, and the L2 splice
  targeted `see`. A position now names its own item and its head word's
  item; an `@s` word that became several items, or whose placement by text
  and by analysis disagree, is reported and stays `L2|xxx`.
- `--retokenize` rebuilds the main tier from the model's own tokens (the
  analysis as returned, before the grammatical invariants), and an analysis
  whose item count differs from them is a reported retokenization failure
  that leaves the utterance as it was (`SurfaceItems::pair`). The rebuild
  had moved to the rewritten analysis's words, so the English contraction
  table's expansions reached the transcript: `I hafta go .` was rewritten
  `I have to go .` (also `gimme`, `lemme`, `dunno` and the rest of the
  table).
- `--retokenize` with an MWT lexicon (`--lexicon`) writes a valid `%gra`.
  Expanding a token repeated its relation under the same index and dropped
  the terminator's relation (a truncating zip of tokens, items and
  relations), so with any non-empty lexicon every utterance failed
  injection. Each later piece of an expansion is now its own item attached
  to the first as `FIXED`, every index and head is renumbered, and the
  terminator's relation is kept (`SurfaceItems::expand`).

- L2 splice: `gra_upgraded` counts corrected external relations actually
  written under the planned host governor, not spans carrying a correction.
  Utterance-root replacements and generic primary-root `DEP` fallbacks are
  not counted. A correction that was not written was still counted before.
- L2 splice: a host anchor that cannot be read (the attachment source has no
  `%gra` relation) falls the span back to `L2|xxx` with a
  `host_anchor_unreadable` warning; it used to be read as "no anchor", and
  the span root took the replaced block's old head. A host governor that is
  the utterance root is now that: the span root becomes the root (it used to
  be "no anchor" too). Host indices are `SemanticWordIndex1`; admitted
  block-relative roots and redirect targets are `BlockChunk`.

- L2: a span's external relation is held once. A merged span carried the
  attachment's relation and, beside it, the correction as
  `corrected_deprel`, and a plan's `host_deprel` copied the source's primary
  relation. The attachment is now typed by stage: a plan's
  (`L2Attachment<AsPlanned>`) has the source's primary relation and no
  field for another; a merged span's (`L2Attachment<ExternalRelation>`)
  says `Primary` or `Corrected(relation)`.

- L2: repairing a span's relations tracks one root through every pass;
  final tree admission and the root accessor belong to `SplicedBlock`, not
  an independent repair-root return. Two separate cycles in a
  secondary analysis with no root got a root each: the existing root was
  read once, before the cycle pass, so its first promotion did not count for
  the next. A `head=0` row with a label other than `ROOT` is now counted as
  a root too (the first is labelled `ROOT`, the rest attach to it).

- A mapped `%mor` item and its chunks' provenance are one value with
  private fields. `MappedItem` is built a chunk at a time (`word`, then
  `with_post_clitic`), each chunk with its `ChunkProvenance`, so the
  GRA builder's chunk-count check and `MappingError::ChunkCountMismatch`
  (with the splice's `secondary_chunk_count_mismatch` category, which
  nothing could produce) are gone. `ChunkProvenance` carries typed UD ids
  (`UdWordId`) and is built by one constructor per kind of chunk; the
  Italian overrides build their clitic chunks through the same item
  builder instead of a second provenance loop beside the `%mor` one.

- A UD word's head is typed: `UdHead::Root` or `UdHead::Word(UdWordId)`,
  converted from the analysis's `HEAD = 0` once, where the analysis is
  admitted. The English contraction expansion and the copula-progressive
  rescue move heads as typed ids, and `UdWord::synthetic` takes the word's
  real id instead of giving every synthesized word id 0; the Italian
  overrides' readings (`UdWord::curated_reading`) take the id, head and
  relation of the word they read, where their clitics had head 0.

- A collected utterance is a record, `CollectedUtterance`, with private
  fields (its line as a `LineIdx`, its ordinal, the item sent, its words),
  built only by `collect_payloads`, instead of a four-slot tuple. The
  inference functions take any slice of items (`AsRef<MorphosyntaxBatchItem>`),
  so the secondary `@s` dispatch sends bare items: it no longer fills a
  line index and an ordinal with placeholder zeros and an empty word list.

### Tests

- `scripts/ba2-morphotag-divergence.sh` reports a `chatter validate` that
  failed without a validation error (a crash, an unreadable file) as not
  validated, with its exit status; it discarded the status and labelled such
  a fixture valid CHAT.
- `scripts/ba2-morphotag-divergence.sh` writes, for each fixture BA3
  produced no output for, its first `chatter validate` error. Three parity
  fixtures are invalid CHAT and are kept so, since BA2's references were
  generated from them as they are (`eng_bilingual`, `eng_complex_tiers`,
  `spa_clinical`); the script header and the fixture provenance say so.
- The ML golden morphotag tests use the shared golden helpers
  (`parse_output`, `has_mor_tier`, `find_mor_line_for`) instead of a second
  copy in `morphotag/helpers.rs`. The Python golden directory's unread
  `golden_dir` fixture (`conftest.py`), `fixtures/` (eight `.cha` files)
  and `manifest.json` are removed; `ba2_reference/` stays.
- A Stanza bump now re-runs the Rust ML golden morphotag suite
  (`BUMP_PROCEDURE` step 2, exact command), whose snapshots drifted for five
  months because nothing ran them when the model or the code changed.
- The sixteen Python `batchalign/tests/golden/expected/*.expected` files,
  which no test read, and the unused `update_golden` fixture with its
  `--update-golden` option are removed (decided 2026-10-01). Three book
  pages that named `batchalign/tests/golden/` as the golden baselines now
  name the ML golden snapshots.
- Morphotag is compared with Batchalign 2 by a report, not a test (decided
  2026-10-01): `scripts/ba2-morphotag-divergence.sh OUTPUT_DIR` writes a
  `compare-runs morphotag` divergence report against BA2's January
  references. The nine `ml_golden::morphotag::parity` tests, which asserted
  exact line equality with BA2 output that BA3 departs from on purpose, are
  removed; the reference data stays. Other commands' parity tests are
  unchanged.

### Documentation

- The Italian language page named the deleted `map_ud_word_to_mor`; it is
  `map_ud_word`. The stanza-limitations `hafta` example showed fills the
  renderer no longer writes (`pron|you-Prs-Nom-S2`, `verb|put-Inf-S`); it now
  shows what the mitigation test expects (`pron|you-Prs-Nom-2`,
  `verb|put-Inf`, `det|that-Dem-Sing`, `noun|one`).

### File modes

- Atomic writes state their audience. Daemon state, server handshakes,
  `workers.json` and debug artifacts are `0600` on purpose (per-user state;
  `fs::write` gave them `0644` before they moved to the atomic writer, which
  made them `0600` as a side effect). `compare-runs` reports and `eval
  utr-alignment` evidence now get `std::fs::write`'s mode (`0666` less the
  umask); their temporary-file writers, before and after the move to the
  shared atomic writer, created them `0600`.

### `%mor` rendering

- A pronoun's number is written as its initial, as on every other category:
  `Dual` is `D`. It was written `S` for any non-plural value, a singular
  nobody assigned.
- Every feature value on a UD word says where it came from, as a typed field
  of the value: the analysis that returned the word, or one of our curated
  tables. Every table that writes features is covered: the English contraction
  expansions, the Italian reconcilers (mis-split overrides, compound
  imperatives and their clitics, component rewrites), the copula-progressive
  rescue and the lexicon category constraint. The table values used to be
  indistinguishable from the analysis's for all but the contractions, whose
  record lived in UD's MISC column, where a value the worker sent could claim
  it and a later rewrite of the word's features left it behind. FEATS is
  private to the word and replaced whole by each writer; MISC carries no
  provenance; a table's FEATS string is checked at compile time; the three
  FEATS splitters are one. Rendering is unchanged.
- The renderer no longer writes invented `%mor` values (removed with
  authorization). It wrote eleven values the analysis did not contain, by the
  convention BA3 inherited from Batchalign 2. They were fabrications (an
  adjective has no person, an English noun no case, `king` is not a gerund), and
  each was a named `LegacyFill` variant, counted per language in
  `InjectionResult::legacy_fills`; the type, the count and their plumbing are
  gone with them.

  | Word | No longer written | Example, before and after |
  |------|-------------------|---------------------------|
  | verb, aux without `VerbForm` | `Inf` | `verb\|说-Inf-S` to `verb\|说` |
  | verb, aux without `Number` | number `S` | `verb\|walk-Inf-Past-S` to `verb\|walk-Past` |
  | pronoun without `PronType` | `Int` | `pron\|there-Int-S1` to `pron\|there` |
  | pronoun without `Number` / `Person` | `S` / `1` | `pron\|you-Prs-Nom-S2` to `pron\|you-Prs-Nom-2` |
  | determiner without `Definite` | `Def` | `det\|this-Def` to `det\|this` |
  | French determiner without `Gender`, unless plural | `Masc` | `det\|ce-Masc-Def` to `det\|ce` |
  | adjective without `Number` / `Person` | `S` / `1` | `adj\|forte-S1` to `adj\|forte` |
  | noun without `Case` whose relation is `obj` | `Acc` | `noun\|dish-Acc` to `noun\|dish` |
  | English noun spelled `-ing` | `Ger` | `noun\|king-Ger` to `noun\|king` |

  On Stanza 1.15.0 analyses of an 80-file, ten-language sample, rendered before
  and after by the deploy-free harness (see the testing page), the only `%mor`
  changes were these removals: 3,240 `%mor` lines, every changed item equal to
  its old form with fills removed, and the removals per kind exactly the counts
  the old tally recorded (12,032 in all: a verb's number 3,463, `Inf` 2,072,
  a pronoun's number 1,300 and person 1,073, an adjective's person 1,117 and
  number 594, an object's `Acc` 1,083, `Def` 762, `Int` 546, `Ger` 16, `Masc`
  6). No main tier or `%gra` changed.

### Worker configuration

- Retiring this server's TCP daemons kills and removes them in one pass
  under the registry's lock; the kill read an unlocked snapshot, so a
  daemon registered between the read and the removal was dropped from the
  registry without being killed. The registry and handshake locks are taken
  off the async runtime (`spawn_blocking`) at shutdown, at publish and
  retire, and in `worker stop`. Removing a handshake from a state directory
  that does not exist creates nothing (it created the directory and a lock
  file). The Python registry writer fsyncs the directory after its replace,
  as the Rust writer does, and its Windows unlock releases the lock
  (`LK_UNLCK` at byte 0; it was `LK_NBLCK`, a second lock).
- Operator timeouts stay `PositiveSeconds` from `server.yaml` to the timer:
  `PoolConfig.health_check_interval_s` and `ready_timeout_s`,
  `WorkerConfig.ready_timeout_s`, `WorkerError::ReadyTimeout::timeout_s` and
  every `ensure_task` timeout were `u64`, lowered at the first hop, and the
  memory guard re-checked the ready timeout with `.max(1)`.
  `PoolConfig::effective_ensure_task_timeout_s` is now
  `effective_ensure_task_timeout` and returns `PositiveSeconds`.

### Server handshake

- A stopping server can no longer delete the handshake a replacement server
  has just published. Retiring read the record and then deleted it with no
  lock, so a publish landing between the two was lost. Publishing and the
  read-then-delete now run under a per-slot lock file (`server.pid.lock`,
  `sidecar-server.pid.lock`) held for one file operation.

## Earlier changes (moved from the book)

### Book history moved on 2026-10-01

- `LeaseRecord`'s fields were public, so a lease whose expiry was not after
  its heartbeat was constructible anywhere, until it got private fields and
  the `new` / `taken` / `renew` constructors.
- `Submitter` replaced two `String` fields that used `""` for absence until
  the API projection.
- `TaskTimeoutOverrides` replaced a pair of `u64` parameters, `0` meaning
  default, carried separately through `PoolConfig`, `WorkerConfig`,
  `TcpWorkerInfo`, the registry walker and the shared GPU worker.
- Once the ASR and FA wire types carried `AudioPositionSeconds`, the checks
  their consumers repeated (`replay`, the Rev evidence admission, the PyO3 FA
  parser, the protocol matrix) were deleted.
- `MachineTime` replaced `UnixTimestamp(f64)`, which admitted `NaN` and any
  number and made every consumer convert.
- `NonNegativeSeconds` restated its OpenAPI schema by hand beside the macro's
  JSON Schema until the `validated_numeric!` schema clause generated both.
- The atomic writes each renamed a fixed `<target>.tmp` of their own, which
  two racing writers could truncate under each other, until they moved to
  `atomic_file::write_atomically`.
- A stop printed "No server process found" for a dead, absent and unreadable
  record alike before `StopOutcome`, and the daemon path loaded
  `server.yaml` up to four times per invocation before it was handed one
  `ServerConfig`.
- The `WorkerError::Bootstrap` variant was added on 2026-05-06; every other
  variant kept its retryability then. Before it, a deterministic bootstrap
  failure was `WorkerCrash`, retryable, and the retry loop ran it three
  times.

### L2 (`@s`) morphotag history

- L2 morphotag shipped behind `--experimental-l2-morphotag` with the
  POS priority chain and contiguous span dispatch, and was made the default
  (`--no-l2-morphotag` to opt out) after an evaluation across 19 language
  pairs (17 at 100% dispatch, `cym,eng` at 99.8%, `eng,yue,zho` at 99.9%,
  99.96% aggregate).
- Contraction expansion for `@s` words: English added to `MWT_LANGS`,
  range parents filtered from the retokenize token vector,
  `map_ud_sentence_expanded` for the retokenize path, and the secondary
  dispatch switched to `retokenize=true`, so `it's@s` became
  `pron|it~aux|be`. A later Python regression in `_tokenizer_realign.py`
  stripped Stanza's MWT hint tuples before realignment; `_realign_sentence`
  and `_conform` now overlay them.
- Phrasal verbs: the secondary UD sentence was threaded into the merge
  (Priority 0), so `give@s up@s` went from `adv|give adp|up` to
  `verb|give part|up` with `COMPOUND-PRT`. (Until 2026-10-01 a length
  guard withheld that context whenever the secondary sentence kept its
  terminator row; see Unreleased.)
- Primary `--retokenize` for non-CJK languages: `gonna eat cookies .`
  became `gon na eat cookies .` with one `%mor` item per component.

- `JobSourceContext::submitter` replaced two `String` fields in which `""`
  meant "no submitter" above the database, which conflict detection, the
  store and recovery all carried as a value.
- ASR word timing: a negative bound with a later end used to reach a word as
  a negative millisecond time, and a value beyond `i64` saturated into a
  plausible one, before `AdmittedInterval` owned the conversion.
- `PositiveSeconds` replaced `u64` config fields in which `0` meant "the
  built-in default" (`audio_task_timeout_s`, `analysis_task_timeout_s`,
  `ensure_task_timeout_s`, `worker_health_interval_s`,
  `worker_ready_timeout_s`, and `PoolConfig`'s checkout wait).
- `FilePhase` replaced a file status beside five settable `Option` fields
  that five mutators reset by hand, which let a file awaiting a retry report
  `Processing` with a `finished_at`, and so a duration, while still running.
- `NonNegativeSeconds` replaced `DurationSeconds`, an unvalidated `f64`
  newtype with a public field and a `Default` of zero that carried lengths
  and ASR token positions alike; `InferResponse.elapsed_s` read a missing
  field as zero through that `Default`.
