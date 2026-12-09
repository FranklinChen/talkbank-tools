# CLIARE readiness and CLI compatibility

**Status:** Required development-review record; CLI measurement recorded below.
Final candidate checks, model quality and deployment remain separate.
**Last modified:** {{git-dates:page}}

Maintain this record whenever a change affects command discovery, arguments,
output, errors, progress, side effects, job control or CLI compatibility.
[CLIARE](https://github.com/modiqo/cliare) measurement complements source review
and real command journeys. A score does not certify model quality, valid CHAT,
successful output delivery or a deployed build. Do not claim a BA3 score from
measurements of another tool or an earlier candidate.

## Required development process

BA3's compatibility boundary is the CLI. Preserve its command and option
paths, exit statuses, output contracts, and operational behavior. Internal
library interfaces may change to strengthen ownership and validation.

Registry-adoption review (2026-11-17) carries one lifetime claim and the actual
probed connection through discovery and pool integration. A repeat scan skips
an already adopted daemon before another health exchange. The native discovery journey exercises concurrent and repeated scans and uses
the retained connection for a request. A loopback control observes cancellation,
readmission and retirement on a foreign reply. Discovery counts actual
integrations. Candidate CLIARE
measurement and combined release qualification remain pending. See the
[adoption graph](../../architecture/runtime/batchalign-workers.md#lifetime-owned-registry-adoption).

Response-budget ownership review (2026-11-17) carries fixed budgets and renewable
loading windows in distinct private owners. Actual timed effects issue their own
operation-bound expiration errors. Startup, sequential and shared control paths
propagate that outcome. Existing wait durations, progress policy, Timeout/Stalled
categories and legacy infer/batch-infer routes retain their supported behavior.
The focused review uses compiler exclusions and native transport/timer contracts.
Candidate CLIARE measurement and combined release qualification remain pending.
See the [deadline graph](worker-protocol-v2.md#deadline-ownership).

Queue and observation review (2026-11-17) removes independent idle-availability
permits and repeated accounting reconciliation. Actual owner publication wakes
registered waiters. Consuming exchange completion binds its real result to
same-queue return. Unfinished cancellation retires the actual handle and original
capacity. Invalid native PID targets are rejected before process/group effects.
Pressure relief now follows twice the current host tier's admission floor.
Registry metadata preparation retains its classified source and computed fields.
Focused native and compiler qualification covers these boundaries. The existing
legacy command and infer/batch-infer routes retain their supported contracts.
Candidate CLIARE measurement and combined release qualification remain pending.
See the [queue and observation graphs](../../architecture/runtime/batchalign-workers.md#safeguard-1--idle-eviction-and-an-observable-wait).

Control and text graph review (2026-11-17) binds sequential completion to the
actual operation and derives wait policy from that operation. A foreign reply
retains incomplete-flight ownership. Text entry paths now refuse missing and
extra result populations as worker-protocol failures before application.
Source refusals and no-work bytes retain their original outcomes. Worker plans
carry source-derived load and key facts through checkout. The existing CLI
commands, legacy infer/batch-infer wire pathways and managed-server dispatch
remain supported. This source review adds no new executable CLIARE measurement.
See the [control and preparation graphs](../../architecture/runtime/batchalign-workers.md#operation-bound-control-exchanges)
and [text admission graph](../architecture/type-driven-design.md#collected-text-and-admitted-response-populations).

Owned-invocation review (2026-11-17) moves request/model facts through the
actual transport's consuming load and submission path. Shared pending work
retains memory, executor capacity and its cancellation registration after the
caller leaves. An identical retry rejoins detached work before another grant.
Sequential terminal admission binds the actual request ID and result task.
Startup and native fixtures share affirmative transport admission. Focused
qualification covers external bytes, leases, cancellation, timeout, rejoin and
uncertain writes. Current-candidate CLIARE, combined release qualification and
deployment remain pending. See the
[invocation graph](../../architecture/runtime/batchalign-workers.md#admitted-startup-and-submitted-work).

Lifetime worker-capacity review (2026-11-17) carries the original admitted slot
through startup, publication, stdio/TCP checkout, health checking and retirement.
The captured startup task owns its reservation until task cleanup or a
capacity-owning StartedWorker result. Cancelled startup releases both counts. Health checks consume real idle
availability, and own-group waiters observe released capacity immediately.
Global reservations also carry their own refund notification. SpawnOutcome
retains a closed admission-deferral cause, and each waiter observes its relevant
event. Focused contracts qualify cancellation, failure, speculative refund,
wakeup and raw transport outcomes. The retained legacy CLI pathways keep their compatibility contracts.
Current-candidate CLIARE measurement and release qualification remain pending.
See the [capacity graph](../../architecture/runtime/batchalign-workers.md#capacity-retained-through-the-worker-lifetime).

Invocation-owned cancellation review (2026-11-17) retains each shared-worker
request independently. A finishing request releases its own registration, and
cancellation projects each still-active process once. Stdio and TCP checkout
producers carry that registration, including fresh retry checkouts. Shared
worker operations retain it through preparation and execution. The focused
registration contract and real signal adapter qualify overlap, detach, later
reuse and process exit. The book records hundred-test graph review as part of
the development process. Current-candidate CLIARE and release qualification
remain part of the final candidate review. See the
[cancellation flow](../architecture/job-state-machine.md#invocation-owned-cancellation-targets).

Producer-owned text preparation review (2026-11-16) covers progress,
resource admission, output and file-error behavior. Morphotag and Utseg admit
file reads under the existing adaptive worker grant. Translation publishes each
source before reading the next, while coreference retains its cross-file batch.
Command-specific preparation states retain actual options and constrain
concurrent or batch dispatch. The producer carries the source, completed output
layout and run sink through consuming read and publication transitions. A failed declared prior read now
refuses that morphology file with its actual IO error. Gateway correspondence
admission refuses missing, repeated and foreign responses before publication.
Focused source-read, scheduler, output and restart contracts qualify these
boundaries. CLI spellings, wire schemas and retained direct CLI pathways keep
their existing compatibility contracts. Current-candidate CLIARE measurement
remains part of final release qualification. See the
[file preparation graph](../../architecture/runtime/dispatch.md#producer-owned-file-preparation).

Text-worker capability review (2026-11-16) gives each command its own worker
interface. Segmentation accepts a singular source with its admitted route.
Focused contracts observe exact source scheduling, carried routes, coreference
batch membership and output bytes through the normal dispatchers. Constructor
contracts retain language/model policy and the CLI/request-field refusal
diagnostic. The removed payload-independence check is enforced by the route
constructor's language/policy signature. Candidate CLIARE measurement remains
pending release qualification. See the
[capability graph](../../architecture/runtime/dispatch.md#worker-capabilities).

Compare's consuming-phase review (2026-11-16) removes optional stage payloads
and dynamic stage ordering. Reference admission precedes morphology by
construction. The output owner retains its original execution context through
required writes and completion, and only that completion releases a consolidated
metrics row. Focused contracts exercise external reference bytes, filesystem
selection, both output modes and write failures through `dispatch_compare_job`.
The compatibility review covers the CLI argument and output schemas.
Current-candidate CLIARE measurement remains pending release qualification.

Output-layout and target review (2026-11-16) carries each catalog-derived primary or named
CHAT/CSV pair through its writers. Compare selects its pair before inference.
Benchmark persistence consumes the output plan, and successful completion
requires every staged and requested artifact write. The transport projection
keeps primary-first ordering and derives roles from distinct artifact types.
Source admission binds pending input observations and the selected layout to
the filesystem. A mismatch is a planning failure before output publication.
Audio plans retain naming through attempts, and consuming written receipts
complete the carried input name. Leaf writers consume their prepared targets.
Focused filename, CSV, write-failure, native-export and restart contracts
qualify these boundaries. Existing command spellings and retained direct CLI
pathways keep their compatibility contracts. Current-candidate CLIARE
measurement remains part of release qualification. See the
[output ownership graph](../architecture/server-architecture.md#source-bound-output-layouts).

Preflight ownership review (2026-11-16) includes the file-error surface.
Metadata failures retain their actual filesystem reason, so denied access is
reported as `Cannot inspect media file` with that reason. Source-bound
rejection recording writes setup-attempt and file-status fields
through the run's admitted sink. Focused filesystem, SQLite and restart
contracts qualify those effects. Current-candidate release and CLIARE
measurement belong to the final release qualification recorded below.


Job-control review includes admission before the first file: the consuming run
scope now owns job-slot and host-memory waits as well as worker preparation.
Cancellation during those waits closes unfinished files without waiting for
capacity. Cancellation accepted before claim creation grants completion-only
authority; a delayed task for another terminal job cannot acquire resources.
Shutdown supersedes the old run so its cleanup preserves resumable work.
These changes preserve CLI spellings, wire schemas and legacy pathways. The
HTTP capacity-wait control and persistent shutdown/recovery control qualify
those boundaries separately from current-candidate CLIARE measurement. See
the [run ownership flow](../architecture/job-state-machine.md#what-a-cancel-stops).

Network exposure and submission admission (2026-11-12) are deliberate behavior
changes with unchanged spellings. `serve start --host` and `server.yaml`'s
`host` keep their forms, and an explicit `0.0.0.0` still serves every
interface; only the default moved from `0.0.0.0` to `127.0.0.1`, because the
server has no authentication and accepts server-side paths. Every local
client already reaches its server at `127.0.0.1`. `POST /jobs` (and the direct
CLI path) now refuses a content-mode file name that is absolute, contains `.`
or `..`, repeats another, or needs another file's name to be a folder, with a
validation error before any staging; ordinary and nested relative names are
admitted as before. Validation also refuses duplicate output paths, a
`display_names` list of another length than `source_paths`, and paths-mode
fields in a content-mode request, and resolves `utseg`'s route itself, so a
language with no route is refused on every path, not only once a worker
catalog exists.

Paths-mode admission (2026-11-12) is a deliberate behavior change with
unchanged spellings. No public flag or argument changed; the submit and
restart requests gain an optional `x-batchalign-same-user` proof header, the
server a `POST /same-user/nonce` route, and the CLI a hidden `serve
sign-request` subcommand for the desktop app. A server admits any path for its
own account (the CLI and desktop app prove each request with the key in its
handshake; the key is never sent), and for anyone else only inside
`server.yaml`'s new `paths_mode_roots` folders; without a proof and with none
listed, a command is refused at submission with a validation error naming the
setting, and a proof that does not hold is refused with a 403 naming the
cause. A real binary run (no folders configured) showed the CLI's `morphotag`
through a loopback `--server` completing, an unproved request refused, a
forged proof refused, a proof signed by `serve sign-request` accepted, and its
replay refused. `--no-server` and `--sequential`
(direct execution, the user's own process) are unaffected and remain the
supported legacy pathways. Paths-mode job listings name files relative to the
submitted folder, and two inputs with one display name are refused. Evidence
is source review and the library and integration suites on the candidate;
no CLIARE measurement of this candidate exists yet.

1. Identify the affected CLI contract and its owning types before implementation.
   Decode retained spellings at the boundary into the same typed command intent;
   do not duplicate runtime policy behind an alias.
2. Update the inventory below with the implemented behavior, focused evidence,
   remaining gaps and any intentional compatibility exception. Distinguish
   source inspection, deterministic command journeys, external measurement and
   real-model qualification.
3. Preserve retained legacy pathways. Review their producers and callers before
   removing an internal state or its tests. Remove tests of internal states the
   new types make unreachable; keep external admission and compatibility tests.
4. Review human and machine-visible completion, diagnostics and recovery for the
   affected command. A terminal job may contain unavailable or diagnosed files;
   the CLI must not imply every requested result was produced.
   Update the owning user/developer explanations in the same coherent batch.
   When ownership, admission or recovery changes, update its Mermaid flow and
   check actual rendered labels and edges; a book build alone does not qualify
   the diagram. Distinguish implemented transitions from approved future work.
5. At release review, record the exact candidate and CLIARE tool identity, scope,
   findings and dispositions. An unavailable or omitted measurement remains
   explicitly pending. Use controlled, disposable inputs and isolated probing;
   untrusted command enumeration must not access real credentials or submit
   provider work. This review requirement adds no automatic probing or CI gate.

```mermaid
flowchart TD
    change["CLI-affecting change"] --> contract["Identify typed intent and retained compatibility paths"]
    contract --> implement["Implement; exercise affected command journeys"]
    implement --> record["Update compliance inventory and evidence"]
    record --> review["Review findings and compatibility exceptions"]
    review --> candidate["Record exact release candidate and measurement scope"]
    candidate --> disposition{"Outstanding finding"}
    disposition -->|"correctness or misleading completion"| repair["Repair and requalify affected behavior"]
    repair --> record
    disposition -->|"intentional retained CLI contract"| retain["Document exception; preserve compatibility coverage"]
    disposition -->|"resolved"| ready["Continue release qualification"]
    retain --> ready
```

## Model-fixture ownership review, November 16, 2026

The consuming fixture graph uses current lease, dispatch, file-outcome and
failure operations. It removes arbitrary lifecycle setters, derives file state
from retained inputs and prevents consumed preparation from running again.
Restart fixture admission withholds start until the old claim is released.
Current startup contracts retain their real SQLite boundary. This is an
internal fixture change with no CLI grammar change. The documented retained
CLI pathways continue to apply. Candidate-wide CLIARE measurement remains part
of release qualification.

## Typed planning-request review, November 16, 2026

Dispatch planning consumes a selected option-family request. The request retains
its workload and borrowed configuration, and executable plans carry completed
engine, cache, speaker and host-policy decisions forward. Policy fixtures use
that admission path without manufacturing a job or filesystem. Concrete
extractor arguments prevent cross-command calls and remove repeated family
checks. The CLI grammar and retained compatibility pathways use their existing
contracts. Candidate-wide CLIARE measurement remains part of release
qualification. Focused compiler, wire-policy and native-flow observations are
recorded separately from release qualification.

## Actual-container admission review

Media preparation now inspects ffprobe's container result before selecting
passthrough or conversion. A QuickTime recording named `.mp3` enters the
content-addressed PCM cache before native decoding. The private consuming
preparation states replace extension-based permission. Unreadable or unknown
media fails during preparation with the probe diagnostic. CLI spellings and
the retained direct pathways use the same helper.

A synthetic QuickTime/MP3 contract failed under the previous implementation
and passes under container admission, covering misleading suffixes, native
MPEG passthrough, shared cache identity and source preservation. Real managed
command qualification and decoder results are recorded separately with the
candidate evidence. CLIARE measurement remains separate release evidence.

## Stanza 1.15.1 review

The dependency update affects model-derived morphotag content and provenance.
Qualification exercises the ordinary managed HTTP route and the CLI's existing
same-user path admission. The shared golden-session type owns an admitted HTTP
session, while the Python CLI fixture admits an explicitly selected local
endpoint and executable. Individual jobs keep private staging paths and the
server owns model preparation and scheduling. Source words and selected model
identities remain associated with the recorded output comparisons.

The command spellings and retained legacy direct CLI pathways keep their
compatibility contracts. Local qualification uses managed execution. A
package-version change can retain earlier Stanza model weights because the
resource namespace remains 1.15.0, so release evidence must name the actual
catalog and model files used. This is a dependency and real-model review.
A new CLIARE measurement has not been performed for this candidate.

## Timestamp dependency review, November 15, 2026

Jiff 1.0 uses `ZonedDateTime` and `to_zoned_datetime` at the existing typed
time boundaries. `MachineTime` continues to admit offset-bearing instants and
carry normalized millisecond UTC values through storage and JSON. Local
cancellation displays and provenance formatting consume those typed instants
and zones. Qualification includes the timestamp, SQLite, provenance and
local-day audit contracts, plus an optimized CLI build. The dependency review
uses the existing CLI grammar and retained compatibility pathways. Current
CLIARE measurement remains a separate release observation.

## Retained legacy pathways

Compatibility is a product requirement, not an automatic compliance failure.
These are verified examples from the current argument model, not a claim of a
complete compatibility audit:

| Pathway | Required disposition |
| --- | --- |
| Hidden alignment aliases `--whisper-fa` and `--wav2vec` | Keep accepted aliases and normalize them to the typed FA engine selection. Prefer the current engine option in new examples. |
| Alignment `--pauses` | Retain its legacy Whisper text-shaping meaning. Do not conflate it with word-gap projection policy. |
| Alignment `--review-level` | Keep argument compatibility. It does not restore `%xalign` or `%xrev`; decisions remain structured run evidence. |
| Positional `jobs <id>` and the existing flag-driven jobs form | Preserve existing job-inspection callers while extending the command family. |
| Existing direct-host CLI pathways, including `--no-server` and `--sequential` | Keep supported CLI compatibility. Assess their admission, output and recovery contracts explicitly; do not delete them to improve a measurement score. Runtime qualification follows the authorized execution environment. |

A compatibility exception must name the exact syntax, current typed destination,
reason it remains, behavior preserved, and qualification evidence. A deliberate
removal needs an explicit product decision and migration guidance; tool feedback
alone does not authorize it.

## Release review, November 7, 2026

The measured CLI source is `a8716f5443bf9143f7d53e535b4bb87532a41343`,
build `0.8.8-v0.8.8-54-ga8716f54-1794054772`. CLIARE0.1.9 binary SHA256:
`a44351b2544dc047b2c91f0c4d68eb0eeda6966c47dee577caa98e4d47044466`.
The launcher SHA256 is
`80d566554223bf44f7c58f21bebcb6716d01c0f2ca2278be6a52373e77b0d68b`;
this identifies the launcher, not its installed implementation. The producing
wheel SHA256 is
`6e63bc7233c8a0db98b3b1e3ea7246c2295028f4af750ab82d19c348d17a50e1`.

The existing isolated deep-profile harness used an empty home, cleared environment
and operating-system network denial. All202 probes completed without timeout or
spawn failure;62 discovered commands were runtime-confirmed. Traversal converged
with no pending frontier, depth/probe-budget skips or exhausted budget. No
persistent filesystem changes were observed in the registered sandbox regions.
This is the first BA3 measurement in this record: **80/100**, labelled
`experimental_partial`, is a diagnostic baseline, not a release-quality score.

| Finding | Evidence and disposition |
| --- | --- |
| `issue.precondition_blocked`, `models train` | Misclassification. The cited probe supplied an unknown flag; the retained Python training CLI explicitly rejected it with `No such option` and exit2. This is not evidence of a missing runtime precondition. Direct training help also succeeded. Preserve the legacy route. |
| `finding.output.no_machine_readable_mode` | Discovery limitation. The run discovered zero flags/output modes. `jobs --help` advertises `--json`; a separate read-only `jobs <id> --json --server <url>` journey parsed the existing native job successfully. Do not describe the CLI as lacking JSON, or claim every command has a machine-readable contract. |
| `issue.alternate_help_form_unavailable`, `help` | Optional compatibility advisory for `help --help`. Canonical direct command help remains available; this does not block alignment. |
| `issue.invalid_flag_diagnostics_unknown`, `models train` | The same cited unknown-flag probe already has an explicit diagnostic and nonzero exit2 from the retained training CLI. No repeated parser or new test is needed to change this measurement classification. |

A subsequent CI-fixture repair changes no CLI or runtime inference contract:
worker-dependent library controls run with the required worker environment,
and synthetic loaded hosts declare their complete interface and kernel route.
The measured executable behavior remains applicable; the follow-up source still
requires its own gate and hosted CI results.

All four findings are dispositioned above. No finding establishes an alignment
correctness defect; no legacy pathway was removed to improve the score. Full
raw evidence and producer identities are retained with the release qualification.
A later CLI-affecting implementation requires new review; documentation-only
recording does not rerun unchanged executable probes. Broader resource work
remains follow-up unless an observed functional failure requires it.

## Chatter 0.35 migration review, December 1, 2026

BA3 moved to Chatter 0.35, which removes the lenient parse and writes only
valid transcripts. No command, flag, subcommand or exit-code meaning changed;
these commands now refuse or skip input they used to read through a
recovered model:

| Command | Before | After |
| --- | --- | --- |
| `batchalign3 models prep` | read every `.cha` file, recovered or not | skips a file that does not parse without errors and logs a warning naming it; the run continues |
| `batchalign3 eval l2-morphotag` | analysed a recovered model | refuses the file with an error naming it and the number of parse errors |
| `batchalign3 eval utseg-replay` | parsed leniently, then applied a partial structural check | admits its input through the same complete source admission `utseg` runs, and its retained output only if it parses without errors; each refusal names the file and the line of each finding, and a tool fault (internal failure or unreported parser recovery) exits 6, not 2 |
| `batchalign3 merge-verify` | wrote a review note without checking it | refuses a session whose note cannot be written as `%com` text, naming the session, as a tool failure |
| every processing command | output failures named by BA3's partial check (for example "lost its terminator") | output failures carry Chatter's codes (for example E305); preservation findings BA3 alone can make keep their wording |

Input that Chatter 0.35 refuses (an old `@Media: name, missing`, an empty or
unreadable `@Languages:`, an empty `@Participants:`, a terminator-only
utterance, timing without `@Media`, a redundant `@s:` marker) is reported
as invalid input with Chatter's code, through the existing input-refusal
category and exit code. Candidate-wide CLIARE measurement remains part of
release qualification.

## Current change inventory

`transcribe --speaker-roster FILE` (new, additive) gives each recording its
own speaker count, exact or a lower bound, from a tab-separated file. Every
input needs a row and every row an input, or the job is refused at
submission; a lower bound is refused where only Rev.AI's or Tencent's own
diarization would take it. The worker speaker request now carries a required
tagged count (`estimate`, `exactly`, `at_least`) in place of the optional
`expected_speakers`; earlier speaker-evidence cache keys are unchanged for
estimate and exact counts. `--num-speakers` and `--auto-speakers` keep their
forms and meaning, and `--dry-run` lists the roster. Roster parsing,
submission policy and both engines' parameter mapping have focused tests;
the final candidate still needs CLI measurement.

Chatter 0.39.0 generates `%wor` with the utterance language precode left
on the main tier. Alignment refresh consumes Chatter's ordered stretch
dispositions, so omitted or untimed markers clear their old timing and
timed markers keep their own intervals. Existing CLI forms and exit statuses
apply. The authored refresh journey checks the written tiers. The final
candidate still needs CLI measurement.

`morphotag --retokenize` now emits partially shared tokens once and
reports `merge_crosses_content` when a lexicon expansion shares several
pieces across a main-tier boundary. The authored writer journey covers
both outcomes. Command forms, diagnostic names, and legacy routes stay the
same. See the [retokenization rules](../reference/morphotag-retokenization.md#splits-of-one-source-word).

`morphotag` now identifies a compound special-form placeholder as a mapping
failure at that item, before writing morphology. The reason reports the
mapped chunk count. The preserve-mode writer control exercises the refusal
and a correctly placed one-chunk form after a contraction. Existing command
forms and legacy pathways apply.

| Area | Source status | Qualification still required |
| --- | --- | --- |
| Content submission split to the server's limit | An explicit non-loopback `--server` submission larger than the server's `max_body_bytes_mb` (now reported on `/health`) is sent as several jobs in order instead of failing with 413. New refusals, both before anything is sent: an input over the limit alone (`InputOverBodyLimit`), and a same-build server whose `/health` lacks the limit (`ServerHealthIncomplete`), both exit 5. Each job runs to its end: failed or diagnosed files do not stop the later jobs; a cancelled or interrupted job stops the run. The outcome is one message at the end listing the jobs: `FailedParts` (exit 5) when any file failed, else `DiagnosedParts` (exit 7). The dashboard opens for the first job only. `--dry-run` prints a `requests:` line when the run would split. No flag, command form or legacy pathway changes; loopback and auto-daemon submissions send paths and are unchanged. | A live split against a remote server with a small configured limit, observing each job and the written outputs. |
| Paid-call notice | Before a job sends work to a hosted service that bills (Rev.AI, Tencent or Aliyun recognition, Rev.AI or Tencent timing recovery, pyannoteAI diarization, Google, Tencent or Aliyun translation), the server counts what the job will send and the CLI progress display prints one note per paid stage, once, before the first file's progress line, in both server-poll and direct mode; the TUI shows the same lines in a panel. While the server counts, the display shows `counting paid work N/M`. The run continues without a prompt: no new option, no confirmation, no change to stdout data, output files or exit-code meaning. A job whose engines all run locally prints nothing. `JobInfo` gains an optional `paid_work` field (absent when nothing is paid), regenerated into `openapi.json` and the dashboard's generated types; older clients ignore it. The count for timing recovery is exact for Tencent (a read-only peek through the function `cache inspect-utr` uses), "up to" for Rev.AI (stored transcripts are not looked up), and "not checked" for Rev.AI and pyannoteAI recognition and diarization; Tencent and Aliyun recognition and all translation say every item is billed. A paid `align` or `check-pairing` job now prepares each file once, in the count (transcript read and admitted, recording resolved, timing need decided, by the task's own functions), and carries that preparation into the file's task; `align --main-bullets exact` runs no timing recovery and prints no note for it. | Authored tests cover the align decision on CHAT (fully timed, windowed, whole recording), the read-only peek against a real SQLite cache (saved, sent, unavailable, no write), and the CLI printing once before the first file. A managed paid run, and help-text and progress measurement on the final candidate, remain to be shown. |
| Transcript/recording pairing check | New command `check-pairing` (`--utr-engine`, `--media-dir`, the shared input/output options; no `--lang`, each file is recognized in its `@Languages:` primary). Writes `<stem>_pairing.json` beside each transcript and never rewrites the transcript. Recognition is align's whole-recording UTR request, so it shares align's cache key. No existing command, option or exit-code meaning changes; `align`'s UTR pass now reads its recognition inputs from one `UtrRecognition` value, with unchanged requests and cache keys. | Projection boundary tests cover Cantonese segmentation and English case and punctuation. A managed run over a folder of real transcripts and recordings, and help-text and exit-code measurement of the new command, remain to be shown on the final candidate. |
| Cache-only UTR refusal | Under a required media cache (`--require-media-cache`, or `--require-media-cache-tasks utr_asr`), a worker-hosted UTR engine (Tencent, Whisper and the like) with no stored recognition is now refused at the cache lookup as missing evidence, category `evidence_unavailable`, naming the cache key and whether the recognition is not stored or can never be stored; no window is cut first. `check-pairing` fails that file with this message instead of "due to an internal error". `align` still continues past an unavailable UTR pass as before; only the category its UTR-unavailable stamp and output-shortfall record carry changes, from `system` to `evidence_unavailable`. Rev.AI under a required cache is unchanged (its raw-evidence refusal). No option or exit-code meaning changes. | The UTR cache-only test asserts the typed refusal, its whole-recording key, its cause and the recorded category and partial stop kind. |
| `check-pairing` engine default | `--utr-engine` now defaults to `whisper` (local, unbilled) instead of `align`'s default, Rev.AI. `CheckPairingOptions::DEFAULT_UTR_ENGINE` owns it, and a compile-time assertion on `ModelLocality::of_utr` refuses a remote (paid) default; `diarize`'s existing local default is now a constant held the same way, with no behaviour change. A command line that names an engine is unchanged; one that relied on the Rev.AI default now recognizes locally and is slower. `align`'s default is unchanged. No exit-code meaning changes. | The assertion fails the build if the default bills. Help text and the book page state the default and which engines bill. |
| FA and UTR cache identity | `align` and `check-pairing` derive new FA and UTR keys from recording content. Eligible legacy entries remain readable under the original path, mtime and size identity. Cache-only refusals and paid-work estimates use the admitted recording identity. | Authored audio, SQLite replay, and cache-miss controls cover unchanged bytes, legacy lookup, and unavailable evidence. See [cache behavior](../user-guide/caching.md). |
| Task-scoped cache help | Long help for `--require-media-cache-tasks` and `--override-media-cache-tasks` prints the names from the same typed list as option admission, including raw speaker and Rev.AI evidence. The override help also documents its accepted legacy no-op names. | Check both help blocks in the built CLI. Required-cache and override admission still apply their existing per-task policies. |
| Complete timing refresh | `align` preserves the timed untranscribed material that an existing complete `%wor` corroborates. Given main bullets keep their admitted media timing across alignment. | Authored refresh and kept-bullet journeys check the final intervals and timing provenance. |
| Diarization participant mapping | `diarize --speaker-map` admits target participant codes as main-tier speakers, including the eight-character limit. Malformed or duplicate mappings fail at argument or job admission. | CLI and job-wire controls exercise the same parser. |
| AVQI result admission | `avqi` uses the slope of Praat's returned trend line for tilt. An unreadable trend or missing mean HNR fails the measurement instead of writing a substitute feature. | A real Praat test measures tilt on seeded noise. CLI command and output discovery are separate from acoustic qualification. |
| Tag-marker `%mor` items | `morphotag` writes `beg\|beg` for `‡` and `end\|end` for `„` in every language (was `punct\|` and, in Japanese, `cm\|`); the `%gra` relation is unchanged. No CLI spelling, option or exit-code meaning changes. | A wire test renders both items through the mapping path from a model token; a managed `morphotag` run over a file with both markers remains to be shown on the final candidate. |
| Fresh transcription donor provenance | The existing `transcribe --debug-dir` option writes a versioned receipt linking exact recording and CHAT bytes, prepared-token ancestry, and per-token dedicated speaker observations. The primary writer records exact retention separately from keeping a different render. | The model-free FBI journey covers a join with contested, fallback, and direct evidence. It exercises fresh and replayed cache decisions plus exact and different output bytes. |
| Whisper seam debug response | The existing ASR response capture includes the exact dropped window observation, the retained review anchor, other compatible observations, and their emitted ASR token positions. The CHAT comment and job shortfall continue to give an utterance-level review location. | An authored repeated-word wire case checks the positions after both interleaving and blank filtering. |
| Whisper seam donor receipt | `transcribe --debug-dir` can link fresh Whisper seam candidates to final main-tier word addresses in the receipt bound to the exact CHAT. Legacy captures without addresses supply no localization. | The offline transcription writer journey verifies distinct candidates in a retrace and the published CHAT digest. |
| Written FA timing evidence | The construction gate captures the final `%wor` census once for completion diagnostics, stamp verification and the debug receipt. `align --debug-dir` writes the stamped companion CHAT before publishing its sidecar. The sidecar carries the final word slots, submitted and compared CHAT hashes, and writer build. Consumers verify the output hash against the companion bytes. Existing command forms, worker wire formats and cache identity remain compatible. Basename-only inputs keep their debug filenames. Nested inputs use the evidence identity for both artifacts. | Boundary coverage exercises complete, partial, incremental and preserved output, and refusal to publish a sidecar when its companion cannot be written. Managed-model command journeys and final candidate CLI measurement remain separate. |
| Two-edge kept-bullet fit | `align --debug-dir` flags a retained word whose two endpoints were replaced. Each reviewed edit links to its verified final `%wor` slot, or gives a null slot when correspondence is unavailable. | Writer controls cover one word clipped at both edges and two different words clipped at one edge each. Receipt controls cover skipped main-tier slots, suppressed `%wor`, and regenerated prior timing. |
| Shared-boundary admission | A word-end heal can use evidence inside its producing request. Rebalancing also requires both the original shared edge and the proposed replacement to fit the two producing limits. | Paired request windows exercise a healed touch beyond one limit, a supported shared move, and a move whose proposed destination crosses a limit. |
| Prepared FA reply ownership | Direct and fallback execution answers retain their window-decoded PCM descriptor and artifact owner through evidence admission. Only a direct answer can transfer its artifacts into a fallback execution. Trace logging reports the window and measured PCM frame count. | The echo-worker roundtrip compares the exact prepared PCM across distinct executions after the original WAV is removed. Acoustic qualification requires a real model. |
| Short FA decode handling | Reported times use the nominal window. The onset-only terminal-duration transition carries the measured rounded PCM end, so later healing respects it even when the initial estimate fits. Raw and derived cache replay retain the bound. Trace logging distinguishes sample overruns and whole-millisecond rounding. | The short-decode fixture covers both reply shapes and rejects an invalid offset. Settlement coverage tests fresh and stored terminals, including the case that first encounters the bound during repair. |
| Contextual FA replay research | The model-free fixture binds the decoder recipe, exact PCM view and unique ticket at submission. Admitted replies expose their full timing population before delivery. Replay retains the original invocation and audio. The ledger projects owned timings. | Authored audio exercises contextual sample agreement and disagreement. A worker reply with an unrelated execution ID leaves the slot unresolved. |
| Kept-bullet removal diagnostics | A source-bound fit drop can explain an untimed final `%wor` slot. The completion account checks lexical correspondence and final timing before publishing the loss, using the same fit edit record as the debug artifact. | The authored controls cover excluded main-tier leaves, a suppressed tier and recovery of an earlier drop. |
| Written boundary origins | `align --debug-dir` emits a versioned slot-aligned origin record beside the existing written timing census. Untimed slots and timed slots with unrecorded origins are explicit. | A model-free receipt journey checks both boundaries through accepted retry and optional repair or ordering. |
| No-recording alignment | Complete `%wor` refresh consumes the admitted CHAT model, and `NoAlign` moves its admitted source to the same output writer. These paths can finish when the worker interpreter is unavailable. The refresh names its timing source and omits the optional reported worker version in debug evidence. Existing CLI syntax and stage names apply. | A live HTTP journey uses a missing interpreter and checks both written transcripts and the digest in the refresh receipt. Focused contracts cover diagnosed output and retryable audio attempts. |
| Final alignment stamp | The completed result supplies its actual worker namespace, admitted main-bullet policy and compared prior. The same recovery report supplies the stamp and file shortfalls. Pass-through publishes original bytes directly. | The incremental fixture checks the written stamp against the actual prior receipt and timeline. The HTTP journey distinguishes local refresh and pass-through from a forced rerun that needs a worker. |
| Timing recovery ownership | The recording-backed source resolves initial recovery before issuing FA attempts. Its fallback permit owns the source borrow and can fill one fallback outcome beside the initial outcome. The same history supplies the stamp, shortfalls and completed observations for the schema-3 sidecar. Pass labels come from their slots, including when only the fallback completed. | Source-bound recognition and fallback fixtures exercise both retained passes, foreign-source refusal and unavailable-provider recovery. The recovery wire and writer controls check failure order, producer attribution, and cancellation before publication. The incremental fixture checks an initial shortfall beside a sole completed fallback in the writer output. |
| Gap healing at missing timing | `--word-gaps heal` respects untimed spoken slots and untranscribed material when choosing the adjacent onset or the utterance end. Existing command syntax and compatible raw timing evidence still apply. | A projection fixture compares written intervals across interior and trailing holes, untranscribed material and an explicitly omitted word. |
| FA projection and `%wor` writing | Resolved groups retain the original evidence and move each timing into a single owning cursor. The projection keeps each mutable CHAT word with its own timing through healing and one write-back. Compound fillers retain their producing edge limits. Neighbour repair moves a shared boundary only when both requests admit it. One ordered write pass handles the final word tier of each affected utterance. | Model-free projection exercises kept bullets, retries, exact written timing, compound healing and shared-boundary refusal across requests. Measure end-to-end runtime on the release candidate. |
| FA reuse before dispatch | Groups carry admitted reuse from preparation to dispatch. Only new geometry needs a new decision. Covered groups skip candidate-cache reads and create no reply slots. `%wor` refresh uses one interval per CHAT word, including compound fillers. | The complete refresh fixture checks the exact filler and following-word intervals. The anchored fixture exercises reuse even across an unavailable range. Measure warm-cache and partially reusable inputs on the release candidate. |
| FA cache admission | A raw replay or derived row must fit the scoped request's word count and audio window before it can skip preparation. An unusable row is a cache miss. Where inference is allowed, BA3 prepares the request normally. Required-cache mode retains its missing-evidence refusal. | A SQLite fixture reproduces an out-of-window row and checks that the real decoder and worker transport can proceed. A warm-cache companion verifies exact intervals with both effects unavailable. |
| FA host refusal with retained timing | A resource split can expose usable `%wor` timing within an originally mixed group. The file can publish the recovered intervals with a shortfall even when no new model request fits. Files with no admitted timing work still report the host refusal. | An authored mixed transcript with a declared memory refusal verifies the exact retained intervals and untimed remaining words. |
| FA bullet repair and timing withdrawal | Gap fills and timing withdrawals carry their source entries through application. Optional repair reports speaker streams in first-appearance order. Timing withdrawal removes nested word bullets from the working model while producing evidence from the actual intervals removed. | Authored fixtures check the exact retained intervals and decision order across speakers, and the absent live timing of a withdrawn quoted word. |
| FA boundary policy admission | Dispatch carries the admitted boundary policy through `FaParams` as one value. The CLI flags and stored job fields retain their existing spelling and defaults. | CLI and stored-request contracts cover decoding. The finalized CHAT fixture checks the actual utterance hull and `%wor` boundaries at the writer. |
| Incremental prior timing | `align --before` admits prior word timing against the destination before replacing its tier. Rejected or missing prior timing can fall back to submitted timing. Debug evidence distinguishes successful tier adoption from comparison. | Fixtures exercise a rejected prior and an actual mixed-source incremental sidecar. Final per-boundary origins require carrying evidence through repair. |
| Kept main-bullet word edits | The source-fit pass carries exact trimmed and dropped word intervals to the debug sidecar and derives `%wor` rewrite targets from the same edits. The sidecar relates the edits to the submitted bound. | The incremental journey checks that a prior tier is adopted, cut to the submitted bound, and persisted with exact pre-fit and post-fit intervals. Final ancestry across subsequent edits remains separate. |
| Kept main-bullet shortfall | The completion account reports corroborated `%wor` slots whose timing was dropped during source fit and is still absent at the writer. It uses the same retained edit data as the debug sidecar. | The incremental journey checks the exact lost interval in the final structured shortfall. Dashboard API artifacts carry the added removal reason. |
| FA model preparation and memory waiting | Typed preparation and lease-owning execution are implemented; `preparing_alignment` distinguishes candidate work from final inference, alongside startup/download/wait progress. | Integrated managed execution and visible CLI progress for the final candidate. |
| Cancellation and file completion | A linear `AdmittedRun` binds the actual store, generation, snapshot and cancellation. Consuming `RunScope` supervises preparation, worker warmup and file dispatch; children inherit context without dispatch authority. Completion consumes the claim and admits generation, file cleanup and derived job status in one registry mutation. | Model-free HTTP failure/restart/cancel controls cover advancing capability loads and pre-scaling before any file starts. Whole-candidate CLI measurement and real-model qualification remain separate; no grammar or legacy route was removed. |
| Resource-constrained alignment | Adaptive source-bound partitioning is integrated in full and incremental FA; exact unavailable constraints are retained in evidence schema 11. Cache-first preparation, unique input owners and retained-input fallback prevent repeated work. | Deterministic cache and seven-case partial-output parity controls pass; final candidate command journeys and managed-model qualification remain pending. |
| UTR search admission | Development source consumes literal preparation into one retained graph survey and its row plan; representation rejection returns that surveyed owner. Execution consumes its plan. The execution work counter can no longer refuse at 64 million operations; preparation/representation work, storage and candidate limits remain. CPU search clears preceding ASR-window counts to show indeterminate recovery. Shared host-memory admission is unfinished; no new CLI switch or compatibility removal is implemented. | Existing correspondence oracles include complete common-pair recovery beyond the former execution cutoff. Qualify prepared-demand admission, cancellable waiting, resource refusals, long-input recovery and visible progress on the final candidate; retain direct-library and legacy CLI routes. |
| Supplied-window recovery under `--main-bullets keep` / `exact` | Actual missing slots after primary projection and kept-bullet imposition grant one consuming exact-window attempt. Complete output cannot trigger retry preparation or inference, including under gap healing. Accepted primary slots remain untouched. Normal cache identity/resource admission apply; optional `RequireCache` misses preserve partial output and never infer. Full/incremental share the exclusive session. Legacy spellings remain accepted. | Complete-output/no-retry, missing-slot recovery, neighbour, preparation-ownership and cache-only controls; final managed-model recovery and candidate measurement remain separate. |
| Recovery fault outcomes | Source-binding and requested-evidence retention faults enter `UtrRecoveryStop::Failed`, preserving their typed cause and preventing output/retry. Provider unavailability remains a recorded shortfall; no CLI spelling changes. | Extend existing source-identity and real writeback policy controls; verify initial and fallback handling. Candidate-wide measurement remains separate. |
| Morphotag worker admission and provenance | An analyzed reply must report its item's language and contain one populated UD sentence with the worker's required fields. Malformed replies yield local worker refusals. An explicit `no_words` reply can still supply CHAT synthesis. The stamp credits evidence after primary installation or a committed secondary splice. | The prepared-attachment fixture checks wrong language, empty or multiple sentences and a missing lemma alongside a valid sibling. The writeback fixtures check producer and repair credit after installation. |
| Morphotag writeback destinations | Source-ordered replies borrow only their selected CHAT destinations. Binding must succeed for the entire batch before any MOR or GRA is installed. Reordered callers retain their submitted reply order. | An authored sparse writeback fixture checks both orders and verifies that duplicate and missing destinations leave the original document untouched. |
| Generated morphotag grammar | The validator resolves relation indices once and preserves root, cycle, and head-range refusal precedence. Primary mapping and secondary splice commit use the same validation. Operator arguments and exit meanings are unchanged. | Authored relation lists exercise overlapping faults, self-headed roots, and reordered duplicate indices. Existing mapper and splice journeys cover written output. |
| Morphotag isolation projection | Isolation-aware rewriting and prior reuse require a complete source projection. An incompatible or incomplete projection gives fresh analysis without an isolation override. Command arguments and exit meanings are unchanged. | The authored projection test refuses a later matching word after divergence and a missing suffix, and admits the corresponding complete source. |
| Incremental morphotag reuse and fresh writeback | A compatible prior pair authorizes reuse. A refused comparison carries any observed current isolation to fresh writeback. The CLI and job report retain their existing behavior. | An authored prior and current revision differ by a filler. The same-word candidate refuses reuse, and the fresh reply is rewritten for the standalone communicator. |
| Morphotag primary payload admission | Wordless utterances stop during preparation. An utterance with words requires its own main-tier terminator before a worker request can be built. Existing CLI arguments, diagnostics, and exit meanings apply. | Authored full-file and incremental cases exercise preparation without a worker or capability substitution. |
| Morphotag POS hints | The default and `--respect-pos-hints` resolve source hints against primary writeback and apply them after secondary splicing. `--no-pos-hints` still bypasses both stages. Operators use the same arguments and exit codes. | An authored sparse transcript proves the hinted word follows retokenization and an intervening unhinted rewrite retains its model POS. |
| ASR fragment preparation | Joining a leading hyphen needs an immediately preceding lexical piece and adjacent positive timings. Separators clear the predecessor. Unjoined fragments retain their timing. | The authored transcript journey reproduces E243, covers coherent joins, boundaries and timing gaps, and checks both historical preparations. |
| ASR closing quote after a sentence mark | A typed same-element suffix keeps the observed sentence mark in the boundary stream and the apostrophe out of timing allocation. Lexical apostrophes continue through word preparation. | The authored writer journey sees E245 in V2 and V3, verifies the full lexical spans and verifies the V4 CHAT construction. The two post-question hyphen shapes pass under the existing fragment rule. |
| Alignment recovery admission | The paid-work pre-pass and utterance timing recovery use the same retained count of timed and untimed utterances. Recovery reaches recognition only for admitted untimed speech. | The authored audio route for forced realignment leaves a fully timed file with a diary note outside recognition. Existing runner journeys cover initial and fallback recognition and paid request planning. |
| Alignment recovery request geometry and evidence | One plan binds recovery to the submitted source, recording, engine and language. Windowed work consumes bounded geometry from the submitted spoken bullets, with a whole-recording fallback for collapsed windows. Paid-work counting, initial recognition and permitted FA fallback share the plan. An unreadable duration counts as unavailable. Each execution owns its response order and model evidence through schema-3 publication. | The authored paid-work control covers skipped, windowed and whole-recording recognition and engine language admission. Cached execution refuses a plan from another source with the same CHAT. A replaced cache row changes the recovered timing and model evidence on the permitted retry, while the initial pass retains its own response and timing. The whole-recording fallback sidecar retains completed windows and the actual extraction failure. |
| Two-pass overlap recovery | The explicit two-pass strategy carries its census and bound destinations from the global plan. The initial buffer can only expand, and only a larger lexical population grants another proof attempt. A local match writes through the exact untimed destination. Empty recognition and off-record notes preserve their existing handling. | Authored controls cover an initially broad window with two competing copies, wider windows, CA onset selection, competing overlaps, empty recognition, and equivalent global output without a second search. |
| Adaptive alignment admission | Packed UTR chooses checkpoint geometry from the graph's observed live rows within the existing allowances. Forced alignment can use a smaller independently prepared trailing extent after a full padding refusal. Both use the existing commands, cache policy and receipt fields. | The authored geometry test compares automatic selection with every spacing on a real projected graph. The audio-limit control verifies recovered context and retention of the base when no extent fits. |
| Local UTR recognition geometry | Local Whisper can now use measured partial audio even in short or mostly untimed inputs. A bounded schedule carries every missing run and saves some audio. Whole-recording replay is preferred when an eligible row is already available. Existing flags, key formats, sidecar schema, exit-code meanings and paid routes are retained. | Authored CHAT distinguishes a short bounded gap, whole-file padded coverage, explicit overlap and reversed bounds. SQLite replay checks that whole evidence reaches the writer without executing either planned window. Model runtime and acoustic accuracy require separate measurement. |
| UTR window execution | Window requests take their backend and bounds from the admitted schedule and borrow one recognition configuration for the pass. Cache lookup still observes current rows, including on a later FA retry. CLI options, requested geometry and retained evidence formats stay the same. | SQLite controls exercise a newly available window row on a retry, a whole-recording hit ahead of window extraction, and retention of completed windows when fallback fails. |
| UTR token lineage | The existing `align --debug-dir` sidecars add exact raw-response addresses for prepared timing tokens and for tokens kept in abandoned windows. Schema-3 fields and the schema-1 failed-attempt wrapper remain readable. Cache keys, command options and matching rules are preserved. | The authored two-window retry resolves an admitted CHAT match back to a replacement raw token after rejection and sorting. Whole-recording and failed-fallback controls verify their separate address spaces. |
| Stock Whisper onset evidence | The existing UTR debug sidecar can report an observed word onset, its exact response token and the decode search limit. This adds no option or retry. Stock Whisper recovery uses a new cache namespace, so cache-required runs need a current row. CLI spellings and the legacy pathways are unchanged. | The authored tokenizer control covers a split word, a pause, a repeated word and a crop-edge observation. The two-window replay control checks surviving response addresses and the UTR clock. Release-candidate CLIARE measurement is pending. |
| UTR shared claims | A claim that two anchored regions contest appears in their withdrawal records. It cannot narrow a measured-neighbour or order-corridor bound for another utterance. The same `align` commands expose the updated search decisions through existing debug evidence. | The marked-overlap control verifies both withdrawals and traces the next turn's search floor to the surviving anchor evidence. |
| Regional UTR fallback replay | The existing single-use fallback can substitute one wider cached Whisper response inside an anchored region. All replay rows are read afresh and reported on the retry. An optional `inputs.region_retry` field records the replacement. Cache-only, refresh, and paid request policies keep their original meanings. | The authored cache-only journey checks recovery from a wider row, preserves the other request, and verifies exactly which raw response supplied the new match. The original-schedule controls cover absent and malformed wider rows. |
| Alignment source binding across attempts | Timing attempts share the submitted census. Grouping refuses a changed recording designation or changed word slots before it can form a request. | Authored CHAT checks refusal when `[+ diary]` is added or removed after admission and when a compound filler is split into equal model labels. The completion control also checks speaker changes. These refusals use the existing internal failure category. |
| Submitted word timing and written slot evidence | `align` consumes the same main-tier projection for reuse eligibility and sidecar binding. With no sidecar it stops lexical discovery at the first word needing audio. Completion and the debug receipt resolve lexical word-tier positions from corroboration. | Authored no-audio and retry fixtures check absent tiers and stretch-only utterances. A kept-bullet receipt control resolves lexical edits across omitted stretches, and the refresh journey verifies that timed stretches keep their own intervals. CLI spellings and receipt fields are unchanged. |
| Alignment write gate for stretch timing | A final output edit must preserve the kind, interval and order of written `xxx`, `yyy` and `www` slots among lexical words. The existing construction refusal applies if this projection changes. | An authored gate test accepts the unchanged transcript and refuses a moved or retimed stretch in otherwise valid CHAT. Lexical diagnostic and receipt indexes retain their current meaning. |
| Coordinated secondary morphology splice | Preflight checks the proposed grammar before installing both tiers. Only the written attachment credits an external relation correction. Existing CLI forms, shortfall categories and the `GrammarRolledBack` detail spelling are retained. | The authored refusal leaves original CHAT in place when an unrelated host cycle survives the proposal. The graph oracle checks root fallback choices, dependency redirects and renumbering. |
| Chatter 0.38 diagnostic compatibility | BA3 links Chatter 0.38. The retired W111 warning no longer appears for custom tier names such as `%xpho`. BA3 has no W111 suppression argument. | Review the [Chatter 0.38 migration notes](https://github.com/TalkBank/chatter/releases/tag/v0.38.0) against the exact dependency pin, parser consumers and CLI diagnostics. |
| Standalone ASR hyphen and generated comments | Transcribe displays a standalone hyphen in an opening comment and carries its original address and times in an optional schema-3 donor field. Multiple review messages share one generated `%com` on a spoken utterance. CLI forms and shortfall categories are unchanged. | The authored writer journeys corroborate the neighboring intervals, historical prepared digest and individual seam events. Chatter and native CHECK accept both output modes. Exact-candidate CLI measurement remains separate. |
| English ASR numeric review | Typed admission preserves original numeric marks and exact observed positions before quote cleanup. Ambiguous fragments remain diagnosed, with opening CHAT comments and structured receipt evidence. | The authored writer journey distinguishes adjacent and separated numeric context and rejects a changed raw mark whose review word stayed the same. Earlier preparation revisions remain addressable. |
| Post-CHAT segmentation | A source-bound leading-separator refusal carries a retained utterance into the splice. The output records the original cut position and applies eligible neighbors. Other partition and worker failures keep their typed refusal paths. | The authored output journey preserves the refused row's timing and annotations, applies the neighboring partition, and checks the written review and tier-loss notes. |
| `eval transcribe-replay reproject-whisper` | Consumes admitted source bytes, PCM clock, prepared-word identity and witnessed speaker turns. The read-only comparison mode verifies both legacy cache rows and preserves the historically unrecorded producer. An explicit terminal clip binds both the archived and projected turns to the comparison receipt. An independently admitted capture can consume verified historical preparation to publish a corrected comparison with a changed-word ledger. | The authored correction journey exercises both lexical repairs and refuses a capture substitution that preserves the historical word digest. Authored WAV, MP3 and MP4 journeys exercise the writer and refuse mismatched source, intermediate WAV, PCM, raw turns and request keys. A retained WAV with a different byte layout from a current conversion is checked against both producer identities. |
| Localized morphotag failures | A worker failure for one item (`UdAnalysis::WorkerFailed`) or one sentence the realigner cannot bind (`RealignRefused`) declines only that utterance; the file is written with diagnostics, not failed. Each declined utterance carries a `%xbatchalign` note built from the same list as the job record's shortfall, replaced on every run. No CLI spelling or exit-code meaning changes; a file that used to fail now exits as written with diagnostics. | Boundary tests cover the worker-failed decline, the per-sentence refusal and note replacement; a managed morphotag run over a file with a known unbindable utterance remains to be shown on the final candidate. |
| Morphotag progress across languages | Per-file analysis progress includes all admitted language groups before the first group starts. Each batch sends one denominator declaration. A busy reporter can omit that batch's advisory counters while inference continues. Workers' counts advance the display only when their total agrees with the submitted chunk size. The existing CLI and TUI read the same progress fields. | A cancelled mixed-language dispatch exercises the real reporter before any model runs. Authored channel controls cover saturation, model-load events and a well-formed count with an incorrect total. |
| Japanese `--retokenize` particle division | Two local Stanza passes divide Japanese words beside admitted independent particles and then analyze the resulting words pretokenized. Observed XPOS protects affix attachment and qualifies ambiguous PART candidates. A missing subtype can keep a word whole with a finding. Failed cuts keep the individual word whole. An authored tier that would go stale withholds the utterance's division. Both forms still go to morphology and produce a `particle_division_incomplete` job diagnostic with corresponding `%xbatchalign` notes. Actual rewrites remove obsolete `%wor` and report it. Only rewritten payloads are prepared again. The file counter tracks work declared by each pass. The worker protocol adds `ud_pieces`; the job record has separate word and utterance finding scopes. An incremental request that needs Japanese division gets an input error with the flag remedy. | Authored transform fixtures cover preserved words and dependent tiers. Tests exercise flag admission through the incremental command and the two progress streams through the job reporter. The [Japanese pipeline](../reference/japanese-morphosyntax.md#particle-division-under---retokenize) documents the workflow. |
| Japanese lemma attribution | The existing morphotag commands preserve observed lexical, copular and plain past lemmas in `%mor`. The curated auxiliary type closes the set of lemmas a rule can supply. | The authored mapper test checks the written category and stem, including identical surface text with copular and past analyses. Exact-candidate CLI measurement remains pending. |
| Retokenize and authored word content | Exclusive token splits cut the original typed word. A shortening moves with its piece. A cut that cannot preserve word content or scope declines the utterance's split analysis through the existing job diagnostics and `%xbatchalign` note. Keep-tokens remains available for analysis of the original boundaries. Explicit multiword expansions retain their source ownership and can still change a plain unmarked word's spelling. | An authored Mandarin fixture reproduces shortening loss and checks written morphology for both bare and bracketed words. The marked-word control exercises the refusal and retained source timing. The Spanish explicit-expansion control covers the spelling-changing path. |
| Retokenize and word-aligned tiers | `morphotag --retokenize` removes the `%wor` of an utterance whose words it splits or merges (the utterance bullet stays) and reports a new `word_timing_removed` shortfall naming those utterances; an utterance with `%pho`, `%mod` or `%sin` whose words would change is declined with the new cause `authored_tier_blocks_rewrite`. No CLI spelling or exit-code meaning changes; such a file is written with diagnostics. The job record gains one shortfall kind and one decline cause, regenerated into `openapi.json` and the dashboard's generated types. | Authored Mandarin controls cover the removed `%wor`, the authored-tier refusal and the unchanged-words case at the transform; a pipeline fixture covers the job record and review lines. A managed `--retokenize` run on a timed file remains to be shown on the final candidate. |
| Unterminated utterances under `--ca-policy analyze` | An utterance whose main tier has no terminator (possible in a CA transcript) gets no `%mor` or `%gra`: it is declined at collection, before the model, with the new cause `no_main_tier_terminator`, and carries a `%xbatchalign` note. The period that used to be invented for its `%mor` is never written. Terminated CA utterances keep their own terminator in `%mor`. `--ca-policy honor` (the default) is unchanged. No CLI spelling or exit-code meaning changes; such a file is written with diagnostics. The job record gains one decline cause, regenerated into `openapi.json` and the dashboard's generated types. | `MainTierTerminator` makes an invented terminator unwritable at compile time. Authored CA pipeline fixtures cover the analyze decline (job record, review note, untouched utterance, own terminator on the analysed one), honor pass-through and the incremental route without inference. A managed `--ca-policy analyze` run remains to be shown on the final candidate. |
| FA cache retention | The storage owner derives disjoint raw/derived addresses from admitted evidence. Writers cannot supply a separate request key or engine namespace. Older raw and timing-only entries remain readable; raw-first replay and CLI cache policy are unchanged. | Actual SQLite retention, derived fallback and legacy-cache controls; final candidate measurement remains separate. |
| Speaker invocation and cache evidence | The existing `diarize` and `transcribe` debug option publishes a schema-2 speaker-stage receipt. It retains the original worker and observed model evidence across raw and derived cache hits, with explicit evidence gaps for older rows. Existing command forms and cache identities are preserved. | Focused worker-wire, SQLite replay and debug-writer contracts cover the changed boundary. Managed-model command journeys and candidate-wide CLI measurements remain separate. |
| Worker launch admission | Internal worker argv rejects ambiguous targets and invalid transport parameters before startup. Supported Rust-generated launches, targetless echo, TCP automatic port selection and the ready envelope retain their existing forms. | Qualify with native argv refusals, model-free stdio/TCP launches and the startup identity contract. The worker checks do not produce a CLIARE score. |
| `doctor` worker checks | `doctor` starts its workers through the pool's own launch path (`PoolConfig::spawn_standalone`: the worker key and config a pool derives for the morphotag request), sends the `execute_v2` request a morphotag job sends, and admits the reply with the job's decoder (`admit_morphosyntax_result`). Before this, the worker refused doctor's launch (no `--serving`), the smoke check could pass with "0 words", and it sent `batch_infer`, which jobs no longer send. Command form and exit-code meaning are unchanged. Two visible differences: a broken worker fails the check instead of passing it, and on a busy host the morphosyntax check waits for memory as a job would, instead of starting a worker regardless. A silent worker now times out at the configured stall windows instead of hanging doctor. | A real `batchalign3 doctor` run passes every check with a non-zero word count; `doctor --lang qaa` fails the morphosyntax check with the Stanza catalog's refusal; a pure verdict test covers analyzed, failed, wordless and empty replies. |
| Media lookup, export and speaker turns | Lookup skips non-files and reused directory observations. Export binds its primary and optional staged roles before encoding and retains the encoded header for duration measurement. Speaker turns carry admitted intervals into the existing JSON format. Existing command forms are retained. | Native lookup, export, publication and JSON contracts qualify these boundaries. Candidate-wide CLI measurements remain a separate step. |
| Alignment media measurement | Native preparation consumes the admitted header for duration. Every conversion reads its produced WAV's length before publication and carries it across. Initial and fallback UTR and FA reuse the prepared timeline or its original probe refusal. Timing-only output and existing command forms are retained. | Native header reuse, converted PCM duration, damaged decode, MPEG packet bounds and retained-refusal controls cover the changed boundaries. Managed-model and candidate-wide CLI measurements remain separate. |
| Alignment anchors past the recording | With the default `align --main-bullets derive`, a main-tier bullet ending past the measured recording is withheld before UTR. The paid-work notice and the job plan the same recovery, which can now include an utterance that arrived with a bullet. A recovered source window's debug trace records the refusal and the measured recording end. Argument forms and exit-code meanings stay the same. | The authored measured-WAV control observes the tail request for an end 1 ms beyond the recording and no recovery for an end exactly on it. The serialized source-window test retains the refused anchor after recovery. Candidate-wide CLI measurement remains open. |
| Text worker submission | Prepared reads transfer single-use authority to the command gateway. The original source retains publication ownership. The worker retry loop owns its packet and observes pre-cancellation before creating an attempt. Existing command forms and batching policies are retained. | Compiler admission, model-free gateway and publication journeys, and the cold-cancellation control cover this boundary. Managed-model and candidate-wide CLI measurements remain separate. |
| Translation source admission | The named CHAT parse and diagnostics reach complete validation before language routing. Collection consumes the admitted model. Invalid sources report a located refusal before gateway submission, and valid sources without translatable items retain their original bytes. | Model-free dispatch and publication cover corrupt tiers, a missing language header, filename mismatch and bilingual routing. Managed-model and candidate-wide CLI measurements remain separate. |
| Retained command forms | Examples above were checked against the current argument definitions and CLI reference. | Full compatibility inventory and affected command journeys; no BA3-wide compliance claim. |
| CLIARE measurement | On December 5, CLIARE 0.1.9 scored local CLI candidate `ab711f0c1` at 80/100. The isolated deep run confirmed 64 command paths in 208 probes and converged. It extracted no flags or JSON output contracts. Direct probes on the same binary checked the changed help, error exits, and JSON from `openapi` and `ipc-schema`. | Real managed command journeys remain separate. The isolated run does not qualify model execution or training. |

FA dispatch now consumes each completed request into its cache/ledger sink
before releasing the next request. Each awaited slot has one non-cloneable
reply ticket; cache lookup, inference authorization and preparation carry that
same capability. The producer uses the ticket's request, and retention consumes
the ticket, so consumers cannot choose another ledger or complete twice.
Reused and unavailable populations mint no ticket. Actual missing replies and
malformed model populations remain boundary failures; loss of the receiving
owner is an internal failure, never a fabricated cancellation.
Progress derives from those slots and advances as each canonical or shared
projection completes its ticket. Completed raw
results are no longer collected for the entire batch. Optional supplied recovery
has one authorized input and one direct result, removing the impossible empty
batch branch. Command forms, progress schema, cache identity and retained legacy
routes are unchanged; completion counts describe handled output units, including
unaligned outcomes. Existing boundary controls and final managed-model progress
qualification remain distinct from candidate CLIARE measurement, which is
pending. See [completion ownership](adaptive-fa-admission.md#each-completion-owns-the-next-dispatch).

Canonical UTR witness preparation now consumes the observed matching edges and
trimmed interior into a resource-admitted scorer. Empty interiors cannot allocate
a score row. Literal representation refusal retains the alternate projection
before either executes; the one-million-cell selection constant is removed.
This changes internal preparation/refusal behavior without adding CLI switches,
removing legacy paths, or completing adaptive shared-memory admission. Independent
exactness, cancellation and admission controls cover this boundary; final
candidate command journeys and CLIARE measurement remain pending. See the
[witness ownership flow](backchannel-aware-alignment.md#packed-feasible-score-producer-and-ownership).

UTR graph preparation now owns its actual turns, prefix boundaries and observed
episode geometry. Construction consumes that owner; completed proof alone
consumes the retained turn-frontier preparation. Detached input/count arguments,
repeated classification and the missing-end-offset fallback are removed. Existing
numerical, source-order, policy and cancellation controls remain; no new trivial
state tests or CLI switches. Matching policy, output schemas, cache identity and
legacy command paths are unchanged. The legacy graph quota and shared host-memory
admission remain unfinished; current-candidate command journeys and CLIARE
measurement remain pending. See [graph preparation ownership](backchannel-aware-alignment.md#input-owned-graph-preparation).

Packed UTR proof now owns compressed per-word candidate domains and admits newly
observed bits before mutation. Partial candidates cannot escape the pending
proof, and checkpoint fixtures use real input-bound admission instead of mutable
post-admission geometry or fabricated dimensions. Exactness, candidate refusal
and cancellation controls remain; the word-boundary oracle is extended without
increasing test count. CLI spellings, output/cache schemas, matching policy and
retained legacy routes are unchanged. Existing UTR resource caps remain pending
adaptive admission; current-candidate CLIARE measurement is still required at
release review. See [candidate ownership](backchannel-aware-alignment.md#proof-owned-candidate-blocks).

The monotonic literal proof also removes its universal 64-million prospective
work ceiling. A consuming storage-admitted operation retains the exact input,
checkpoint stride and candidate allowance; CPU estimates cannot become a data
refusal. The reproduced 5,000-word boundary and every-checkpoint cancellation
control extend existing tests. Legacy storage/candidate and independent inspection
policies remain explicit unfinished adaptive-admission work. Command forms,
wire/cache schemas and retained legacy routes are unchanged; final candidate
measurement remains pending. See [monotonic proof ownership](backchannel-aware-alignment.md#packed-monotonic-common-proof).

Monotonic fuzzy proof also removes its universal word-pair work cutoff. One
input-owned preparation retains exact spelling classes, policy and candidate
allowance; only completed rows can supply reusable reference addresses. Sparse
forward and backward scores have separate consuming states, with no uncomputed
rank sentinels or simultaneously retained Fenwick scratch. Genuine candidate
refusal reports the actual caller's allowance. The historical
`fuzzy_comparisons` diagnostic variant remains for recorded-result compatibility;
current native proof cannot emit it. The large empty-relation boundary,
nontransitive fuzzy relation controls and every-checkpoint cancellation extend
existing tests without increasing test count. Command forms, matching policy,
cache schemas and legacy routes are unchanged. Candidate/storage policies and
shared-memory admission remain unfinished; final candidate command journeys and
CLIARE measurement are pending. See [fuzzy and sparse ownership](backchannel-aware-alignment.md#owned-fuzzy-preparation-and-sparse-score-phases).

MMS loaded-fact ownership is an internal preparation change: the loaded handle
owns its admitted alphabet, and the preparer retains fixed model metadata or a
qualification refusal. Request-shaped projection and memory admission remain
required. No command spelling, option, output schema or legacy pathway changes;
this source change does not supply a new CLIARE measurement or memory-envelope
qualification. See [loaded facts and request facts](adaptive-fa-admission.md#loaded-facts-are-retained-request-facts-are-prepared).

Native CPU convolution preparation now includes source-qualified hidden scratch
in addition to virtual output tensors. The actual selected backend supplies
its matching MM allocation rule or NNPACK sizing-only query. Unqualified layouts,
exports and sizing outcomes use the existing projection-unavailable refusal;
command spelling, wire schema and legacy routes are unchanged. Native retained
workspace and full model/host memory qualification remain open. See
[native scratch ownership](adaptive-fa-admission.md#native-cpu-scratch-belongs-to-the-observed-operation).

Shared virtual preparation now admits the copied model, numerical-fallback-free
epoch and storage census together. Unsupported metadata cannot run a numerical
kernel to discover shapes. Copy rejection precedes serving-mode changes, and
attention calls retain their actual ledger instead of accepting a substitute
tracker. This internal boundary changes explicit preparation failure behavior;
CLI forms, output schemas and retained legacy routes are unchanged. Foreign
kernel/copy controls and final candidate measurement remain separate evidence.
See [owned virtual epochs](adaptive-fa-admission.md#virtual-model-preparation-admits-an-owned-epoch).

Attention projection now binds registered foreign composite capabilities to
one virtual epoch and the original inputs. The same allocation ledger observes
internal score/softmax/mask lifetimes; unavailable composites refuse rather than
reuse an opaque output-only estimate. Request-shaped demand can therefore grow
through the existing admission/partition path. Command forms, cache identities,
wire schemas and legacy routes are unchanged. Final candidate measurement,
backend-specific refinement and managed-memory qualification remain pending.
See [attention projection ownership](adaptive-fa-admission.md#attention-composites-expose-their-internal-virtual-allocations).

FA full/incremental execution, population/worker preparation, UTR ASR fetch and
legacy direct CLI execution now issue compact heap-owned futures at their
producers. This changes ownership/layout, not command syntax, output schemas,
cache identities or compatibility routes. Size diagnostics, existing functional
controls and optimized-build qualification are recorded separately from CLIARE
measurement. See [asynchronous ownership](adaptive-fa-admission.md#compact-ownership-at-asynchronous-boundaries).

Whisper and Qwen preparation now retain admitted fixed model facts at load
alongside MMS. Qwen's prepared input owns the coupled native model/geometry;
fixed metadata refusal remains unavailable for that epoch. Per-request
constraints, tokenization and isolated projection still run. No command form,
wire schema, cache identity or legacy pathway changes; this is not a new CLIARE
measurement or managed-model memory qualification. See
[loaded preparation facts](adaptive-fa-admission.md#loaded-facts-are-retained-request-facts-are-prepared).

Runner admission now binds the granting store and raw registry claim together.
Only the resulting `AdmittedRun` can derive execution contexts or consume
completion, failure and release. A stopped admission can only complete.
The shared event recorder replaces empty-store policy fixtures. This refines
internal ownership and keeps the existing current-generation checks at mutable
registry boundaries. Final-candidate CLI journeys and CLIARE measurement remain
pending. See the [runner boundary](../architecture/server-architecture.md#runner-boundary).

Input fixture construction now uses complete per-file records and real path-set
admission. The unused copied I/O-mode field leaves the internal job plan.
Native writer proofs, explicit clock advancement and the completed backend echo
journey strengthen local qualification. The actual input-mode variants continue
to determine file resolution and publication. Current-candidate CLI measurement
remains pending. See [input fixture ownership](testing.md#complete-per-file-input-fixtures).

Update this table as work lands; do not leave completed or changed behavior
described as pending, or promote a source implementation to runtime-qualified
status without its evidence. See [adaptive FA admission](adaptive-fa-admission.md),
the [contributor workflow](workflow-contributor-guide.md), and the
[release checklist](release-checklist.md).
