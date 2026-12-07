# align

**Status:** Current
**Last modified:** {{git-dates:page}}

Add word-level and utterance-level timestamps to an existing CHAT transcript
by running forced alignment against the corresponding audio file.

The [bullet policy reference](../../reference/bullet-policies.md) collects the
current defaults and explains word overlap versus utterance overlap, positive
duration, kept boundaries, partial timing, and final validation.

**Requires:** a `.cha` file whose `@Media` header names its recording and
whose `@Languages:` header names the file's language. The recording itself
must be visible to the server (or to the local daemon) when words need
aligning: a file whose every word already carries `%wor` timing is refreshed
from it without the recording (its stamp then says
`timing=refreshed_from_wor`), and a `NoAlign` file is returned unchanged.
Both routes work with the model worker unavailable. Use
`--override-media-cache` to align a fully timed file against its recording
again. See
[Media Resolution](../../reference/command-io.md#1-align) and the
[reference's Step 0](../../reference/forced-alignment.md#step-0-cheap-reuse-for-already-word-timed-files).

`align` takes no `--lang`. Each file is aligned under the language its own
`@Languages:` header declares: the aligner and the timing-recovery engine are
admitted against that header (primary and secondary entries alike), the worker
the file reaches is keyed by it, and the provenance stamp names it. The job
record says `per-file`. A file with no header, or whose first entry is not an
ISO 639-3 code, is failed by name; there is no job language to stand in for
it. Files of several languages may share one job.

`@Options: NoAlign` opts valid CHAT out of alignment and returns its exact
original bytes, without timing changes, cleanup or processing stamps. It does
not waive validation: a defective retained header, main tier or dependent tier
must be repaired before the file can be returned successfully. Produced output
that fails complete construction is refused rather than written as partial
CHAT. See the [command contract](../../architecture/command-contracts.md).

`CA` is different from `NoAlign`: current code still runs alignment on CA
files but suppresses requested `%wor` output. CA notation does not require the
header, and that inherited suppression is not evidence of an alignment
limitation. Internal word-timing counts do not prove those timings survived
serialization. Read the [Options reference](../../reference/chat-options.md)
before interpreting coverage or carrying a legacy CA declaration into new data.

Alignment aims to time every alignable lexical word. When some words cannot
be timed (their audio window was refused, the audio left for them could not
contain them, or the aligner gave no usable interval),
the file is still
written with the timings admitted by its configured finalization policies.
Words without a final timing stay in the transcript without bullets, and the file is reported
`diagnosed`, not done, with a `timing_incomplete` record giving the
required and untimed word counts and the first untimed utterances with their
cause. The CLI exits with code 7 when any file is diagnosed. This holds even
when no word could be timed. Existing valid word timing counts as timing.
Complete timing coverage is not a guarantee of acoustic accuracy; assumptions
and review evidence remain visible.

When Tencent refuses UTR with `FailedOperation.UserHasNoAmount`, its ASR
resource pack is exhausted. Restore the account's ASR quota/resource pack
before retrying, or explicitly select a different supported UTR engine.
BA3 reports this as `provider_quota_exhausted`, retains any existing timing,
and does not grant a same-engine fallback retry (any other provider failure
of the first UTR pass keeps it, since the fallback is a different request). Without existing timing or
successful recovery, output can remain entirely untimed and diagnosed (exit 7).

Whisper UTR decodes in the transcript's resolved language, Cantonese
included, with the transcription task. That fixes what Whisper is asked to
recognize; it does not guarantee recognition or alignment accuracy.

Tencent UTR requests the engine the account names in `engine.tencent.model`
(see [Credential Configuration](../cantonese-processing.md#tencent-cloud)),
whatever the language, and refuses a language that engine does not recognize.
The engine is also part of the recognition-cache identity: a response from
one engine never satisfies a request to another. This is recognition used to
locate untimed speech; the separately selected forced aligner still places
the supplied transcript's words. The Tencent account needs the applicable
speech-recognition service and recording-recognition entitlement; a speaker-
recognition purchase or storage quota alone does not establish that entitlement.

An answered alignment request does not mean every returned timing survives
into the output. Finalization can remove a backwards-starting utterance's
timings or discard words when resolving same-speaker overlap. Those words
remain in the transcript and count as untimed. A short acknowledgement can
also remain untimed when its uncertain search window cannot pass the selected
model's input or resource checks; this does not mean the spoken acknowledgement
itself was long.
A reply from the aligner that does not fit its request (timings for a
different number of words, or a time outside the stretch it was asked about)
leaves just that stretch's words untimed, counted as `refused` in the file's
review, and the rest of the file is still aligned.
Keep the diagnostic or debug evidence when asking which stage left a word
untimed; the missing-timing count alone does not identify an acoustic failure.

**Missing localization:** speech without supplied timing or source-bound UTR
search evidence receives no alignment request and is reported as
`localization_unavailable`. Grouping no longer guesses positions from word
counts. Supplied timing and ASR correspondence can still select the wrong
speech, so do not treat additional timed words as an accuracy improvement
without checking their location against the recording. The
[decision contract](../../reference/forced-alignment.md#current-decision-contract-and-evidence-limits)
documents the request boundary and its evidence limits.

An utterance that is not in the recording at all is different: an utterance
marked `[+ diary]`, a written diary note, is never looked for in the audio and
gets no word timing, and no bullet unless `--main-bullets keep` or `exact`
keeps the one it was given (see
[Utterances not in the recording](../../reference/forced-alignment.md#utterances-not-in-the-recording)).
That is align doing what the transcript asks, so it never counts against the
file: the note is listed under the file as information ("left out of
alignment by design: ..."), and a file whose only untimed utterances are notes
is done, with exit code 0.

When corrupt `%wor` was the only timing, regeneration must establish real
timing before output can be written. A fallback window that cannot be admitted
is refused, not clipped to invent word positions. Keep the diagnostic naming
the affected window and constraint; a compatible UTR backend or corrected
supplied timing may provide better localization. A planned alignment
request alone is not evidence of successful regeneration.
If the model produces no usable timing, the same obligation remains outstanding
and the file is refused as unavailable evidence, with no output written.

**Adaptive admission is implemented in development source.** Joining nearby utterances into a
request is a preference, not a fixed duration limit on one utterance. The new
path keeps a long supplied window intact for checks against the loaded model
and host resources. Temporary memory pressure waits rather than changing the
transcript. Source-anchor partitioning and context checks now use actual model admission.
Real-input qualification is still pending; this is not a claim about an already
deployed release. Cached answers skip preparation, and fallback reuses prepared
audio and text. The CLI shows `Preparing alignment` during that work. The [developer explanation](../../developer/adaptive-fa-admission.md)
records those boundaries.

Whisper alignment uses only the supplied audio's real duration, not the silence
its model adds to fill a fixed input window. This prevents padding from acquiring
word timestamps. Decoder-conditioning tokens also cannot constrain the lexical
alignment path. Neither restriction guarantees every word can be aligned or
that model timing is acoustically correct.
Its revised cache identity avoids reusing earlier grid results. For
unbulleted turns, postprocessing retains the model-bound timing end instead of
re-extending a fallback that was already cut to the recording.

UTR's provisional interval covers all matched ASR timing evidence, including
an earlier word whose end extends beyond the last word. Unmatched ASR text
does not widen that interval. This fixes truncated hints for nested provider
timestamps without changing lexical matching or certifying acoustic accuracy.

UTR also leaves an utterance unresolved when a matched ASR interval is zero/reversed, or
when non-overlap adjustment would consume its entire observed interval. It
does not invent a 1 ms duration to make recovery look successful. Existing
bullets and marked-overlap policy are preserved; forced alignment may supply
new timing, but final output must still pass the complete checks.

## What a paid timing engine will cost

When timing recovery uses a paid engine (`--utr-engine rev`, the default, or
`tencent`), the server first counts what this run will send, and the
progress display prints one note before the first file starts. The run then
continues without asking.

```text
Paid: Tencent recognition (pack: 16k_zh_en_2.0 (Large Model 2.0)) for 12 of 40 recordings, 3.4 hours of audio. 28 are already saved and cost nothing. 9 of those sent send only their untimed stretches.
```

- The count is exact for Tencent: each recording's saved recognition is
  looked up, read only, exactly as the run will look it up. When more than half of a recording’s utterances are
  timed and the audio exceeds 60 seconds, Tencent uses windows around its untimed
  stretches. Only windows without saved recognition are counted.
- For Rev.AI the note says "up to": saved timing results are looked up, but
  stored Rev.AI transcripts (which the run can reuse too) are not, so some
  recordings counted may cost nothing.
- Files that are fully timed, refused before timing recovery, or aligned
  from existing `%wor` are not counted. A recording that cannot be found or
  read is listed separately and is never sent.
- `--override-media-cache` says every recording is billed again;
  `--require-media-cache-tasks utr_asr` says nothing will be billed.
- `--utr-engine whisper` or `--no-utr` runs locally and prints no note;
  so does `--main-bullets exact`, which runs no timing recovery.

While the count runs, the display shows "counting paid work N/M". How the count is
made: [Paid-Work Notice](../../developer/paid-work-notice.md).

---

## Quick start

```bash
# Align one file in place
batchalign3 align file.cha

# Cantonese / other non-RevAI languages: choose a compatible UTR backend explicitly
batchalign3 align yue_file.cha --utr-engine whisper

# Align a corpus directory, writing results to a separate output directory
batchalign3 align corpus/ -o aligned/

# Audio lives in a different directory from the .cha files
batchalign3 align transcripts/ -o out/ --media-dir /path/to/audio/

# Align a curated list of files against a remote server
batchalign3 --server http://your-server:8001 align --file-list rerun.txt
```

---

## Pipeline

`align` is **FA-first**. It does not always need utterance timing recovery
(UTR), and the selected UTR backend only matters when the parsed CHAT file
actually contains untimed utterances.

In practice that means:

- files whose spoken utterances have usable timing can skip UTR and go straight to FA
- partially timed or untimed files may require UTR before FA
- backend/language errors should be read as “this file needs UTR, and the
  selected UTR backend cannot support it”, not as “forced alignment itself is
  unavailable for this language”

When Batchalign opens the recording under the default `--main-bullets derive`
policy, a supplied main-tier timestamp that ends past the measured audio cannot
anchor the search. Batchalign treats that utterance as needing timing and can
use UTR to look for it while keeping the in-range anchors. A timestamp exactly
at the measured end is eligible. Check the recording and transcript pairing if
many timestamps lie outside the recording. UTR can recover timing for speech
it finds in the supplied audio.
On this recording-backed route, Batchalign also clears submitted `%wor`
word and stretch intervals that end past the recording. It keeps the
words and other tier content. A saved complete refresh of an edited tier
can no longer supply its old timing to the alignment.

The diagram below shows how CLI flags control the alignment pipeline at
runtime. Source: `crates/batchalign/src/runner/dispatch/`.

```mermaid
flowchart TD
    start([align invoked]) --> read[Read CHAT file]
    read --> parse[Parse and admit → ChatFile]
    parse --> reuse_check{"AlignRoute::decide:\ncomplete reusable %wor and\nno --override-media-cache?"}
    reuse_check -->|Yes: no recording read| reuse["Refresh main-tier bullets from %wor\nmechanically, then resolve overlap\n(--end-overlap-policy) and only THEN\noptionally regenerate %wor from the\nresolved state"]
    reuse_check -->|No: NeedsAudio| resolve_audio[Resolve audio file]
    resolve_audio --> ensure_wav[ensure_wav: convert mp4→wav if needed]
    ensure_wav --> measure["Measure the prepared recording"]
    measure --> clock_check["With derive, withhold main and word-tier timing past the measured end"]
    clock_check --> count["Count usable timing for UTR"]
    reuse --> done([Output .cha file])

    count --> utr_check{untimed > 0?}
    utr_check -->|No| skip_utr[Skip UTR, all timed]
    utr_check -->|Yes| utr_engine_check{UTR enabled\nand selected backend\nsupports this file?}

    utr_engine_check -->|Yes| run_utr_pass["run_utr_pass()"]
    utr_engine_check -->|No: --no-utr| warn_interp[Log warning\nFall back to interpolation]

    run_utr_pass --> utr_done[Re-serialize CHAT\nwith recovered timing]
    utr_done --> group

    warn_interp --> group
    skip_utr --> group

    group[group_utterances → time windows]

    group --> before_check{--before path\nprovided?}
    before_check -->|Yes| incremental[process_fa_incremental\nDiff old vs new, copy stable %wor,\nreuse preserved groups]
    before_check -->|No| full[run_fa_from_ast\nProcess all groups]

    incremental --> engine_select
    full --> engine_select

    engine_select{--fa-engine?}
    engine_select -->|whisper| whisper_fa[Whisper engine\nonset times only\nloaded-model input and memory checks]
    engine_select -->|wav2vec / cantonese| wav2vec_fa[Wave2Vec engines\nword start+end\nloaded-model input and memory checks]
    engine_select -->|qwen3_fa| qwen3_fa[Qwen3 aligner\nword start+end\nyue/zho/cmn/eng only\nloaded-model input and memory checks]

    whisper_fa --> pause_check
    wav2vec_fa --> pause_check
    qwen3_fa --> pause_check

    pause_check{--word-gaps?}
    pause_check -->|preserve-measured default| preserve[WordGapHealing::PreserveMeasured\nkeep each word's own end]
    pause_check -->|heal explicit| heal[WordGapHealing::Heal\nbridge small plausible gaps]

    preserve --> cache_check
    heal --> cache_check

    cache_check[Cache lookup: BLAKE3 keys]
    cache_check --> worker_infer["execute_v2(task=#quot;fa#quot;) misses → Python FA worker\nprepared audio + prepared text"]
    worker_infer --> response_shape{Worker response shape?}
    response_shape -->|Wave2Vec / Cantonese indexed intervals| indexed_fa[Validate one timing per requested word]
    response_shape -->|Whisper token onsets| dp_align_fa[DP-align returned tokens → transcript words]
    indexed_fa --> inject_fa[Inject word-level timings into AST]
    dp_align_fa --> inject_fa

    inject_fa --> retry_check{FA\nsucceeded?}
    retry_check -->|Yes| prior_boundary_check{"--existing-wor-boundaries?"}
    prior_boundary_check -->|preserve| preserve_prior[Clamp against prior authoritative bounds<br/>and preserve compatible edge coverage]
    prior_boundary_check -->|rebuild-from-evidence| rebuild_prior[Keep fresh word extents<br/>rebuild main bullet from word hull]
    preserve_prior --> overlap_policy
    rebuild_prior --> overlap_policy
    retry_check -->|No + retryable| fallback_check{Untimed utts\nnot recovered?}
    fallback_check -->|Yes + not tried| fallback_utr["Fallback: run_utr_pass()\n(at most once)"]
    fallback_utr --> retry_loop[Retry FA with\nrecovered timing]
    retry_loop --> cache_check
    fallback_check -->|No or already tried| backoff[Backoff + retry]
    backoff --> cache_check

    overlap_policy{"--end-overlap-policy?\n(default: preserve-cross-speaker)"}
    overlap_policy -->|preserve-cross-speaker default, ALWAYS| resolve_same[Resolve same-speaker overlap BY SPEAKER STREAM\nnot file adjacency: skips an intervening\nother-speaker line. CoverageOnly / BoundaryFromWords /\nInterleavedWords, from measured word hulls.\ncross-speaker overlap untouched]
    resolve_same -->|clamp-all-adjacent ADDITIONALLY| resolve_all[Also resolve every PHYSICALLY adjacent overlap\nsame rule, any speaker pair\ncannot undo resolve_same: only shrinks]

    resolve_same -->|preserve-cross-speaker| wor_check
    resolve_all --> wor_check

    wor_check{--wor / --nowor?}
    wor_check -->|--wor| gen_wor["Generate %wor tier\n(from the RESOLVED state)"]
    wor_check -->|--nowor| skip_wor[Omit %wor tier]

    gen_wor --> validate[Post-validate → serialize CHAT output]
    skip_wor --> validate

    validate --> done([Output .cha file])
```

### Validation model

`align` uses staged validation:

1. request-shape validation
   Invalid path-mode shapes, malformed flags, and incompatible option payloads
   fail immediately.
2. file-state inspection
   After parsing the CHAT file, Batchalign inspects whether the file is already
   timed well enough to skip UTR.
3. stage-specific backend validation
   If the file needs UTR, Batchalign validates the selected UTR backend against
   the file's language before running timing recovery.

This is why `--utr-engine` matters for some files but is irrelevant for others.

### UTR strategy selection (Auto disabled)

When `--utr-strategy auto` (the default), the strategy is currently
always `GlobalUtr` regardless of file content or language. The
previous content/language-aware auto-routing (which auto-picked
`TwoPassOverlapUtr` for English files containing `+<` or `⌊` markers)
was disabled 2026-03-30. `ResolvedUtrStrategy` in
`crates/batchalign/src/runner/dispatch/options.rs` resolves this policy once. Two-pass overlap-aware
recovery is reachable only via the explicit `--utr-strategy two-pass`
override.

```mermaid
flowchart TD
    auto(["--utr-strategy auto\n(default)"]) --> always_global["GlobalUtr\n(monotonic single-pass)"]
    explicit_global(["--utr-strategy global"]) --> force_global["GlobalUtr\n(explicit override)"]
    explicit_two(["--utr-strategy two-pass"]) --> force_two["TwoPassOverlapUtr\n(explicit override)"]
```

Why Auto was disabled: an operator reported alignment regressions on
real files; investigation found that `enforce_monotonicity()` only
checks start times, not end times, so overlapping utterance bullets
go uncorrected. The two-pass tuning was also based on only four
corpora and not broadly validated. The previously-measured gains
under that mechanism (English: +4.3pp SBCSAE, +3.8pp Jefferson;
non-English on Hakka/Welsh/German/Serbian: GlobalUtr matched or beat
TwoPassOverlapUtr) are retained here as historical context for the
benchmark numbers that motivated the original gate, not as a
description of current default behavior.

### UTR internals: partial vs full-file ASR

Local Whisper uses windows around missing timing when BA3 can locate every
missing run inside the recording and the padded windows cover less audio than
the whole file. Turns marked as overlapping may need speech outside these gaps,
so an untimed overlap uses the whole file. With cache reads enabled, an eligible
whole-recording result is used before cutting new windows. Rev.AI always uses
the whole recording. Tencent uses its paid schedule described above.

```mermaid
flowchart TD
    source[Admitted CHAT and measured recording] --> need{Needs timing recovery?}
    need -->|No| skip([Continue to alignment])
    need -->|Yes| engine{UTR engine}
    engine -->|Whisper| gaps{All missing runs bounded and padded windows shorter?}
    engine -->|Tencent| paid{More than half timed and audio over 60 s?}
    engine -->|Rev.AI| whole[Read or recognize whole recording]
    gaps -->|No| whole
    gaps -->|Yes| cached{Eligible whole cache hit?}
    cached -->|Yes| replay[Reuse whole response]
    cached -->|No| windows[Read or recognize each window]
    paid -->|Yes| windows
    paid -->|No| whole
    windows --> search[Search for correspondence using timed tokens]
    whole --> search
    replay --> search
    search --> hints([Pass timing evidence to forced alignment])
```

### Rerun hardening rules

`align` does not blindly trust existing `%wor` timing on reruns. Several
regression-driven safeguards now keep stale timing shapes from being refreshed
back into the output:

1. **Cheap `%wor` reuse is health-checked first.** Existing `%wor` timing is
   reused only when the word distribution already looks plausible. Rerun falls
   back to fresh FA instead of reuse when:
   - any `%wor` word is near-zero (`< 40 ms`)
   - a 3+-word utterance has one `%wor` word consuming more than 40% of the
     utterance span
   - the last `%wor` word already overruns the utterance boundary or other
     reuse-shape invariants fail

2. **Measured word ends are preserved by default.** Pass `--word-gaps heal`
   to explicitly enable heuristic smoothing: Batchalign may extend a word
   to the adjacent spoken word's start. An untimed spoken word or an
   untranscribed span such as `xxx` stops the repair. If the final spoken word is untimed, a preceding onset-derived
   word also keeps its existing end. The choice does not change model inputs or
   invalidate compatible raw evidence caches. Smoothing only applies to
   plausibly small internal gaps (currently `<= 1000 ms`). Larger gaps are
   treated as real pauses or mistracks and are left visible unless a more
   specific rerun-healing rule applies.

3. **Gap healing treats boundary-sensitive seams specially.** Several
   traced rerun bugs showed that some words already have the right FA timing
   *before* postprocess, then become dominant only after smoothing, while
   others need a targeted heal:
    - merged compound fillers like `&-you_know` are not stretched forward a
      second time after injection merges their split FA parts
    - ordinary lexical words are not stretched into a following timed filler
      span such as `&-um` when that bridge would make the lexical word dominate
      the utterance
    - timed fillers are likewise not stretched across a following pause when
      that smoothing would make the filler itself dominate the utterance
    - a near-zero lexical word may still bridge to the following filler start
      when that heal stays below the same 40% utterance-share plausibility cap
   - if a collapsed lexical word already touches an adjacent word boundary,
     gap healing may move the shared boundary to give the short word 40 ms.
     The other word must retain usable duration, and both producing audio
     requests must allow the move.

4. **Rerun clamping is selective.** Fresh FA timings are not clamped to narrow
   provisional UTR hints, and small final-word overruns can heal instead of
   being chopped back to a near-zero tail. This prevents reruns from preserving
   stale narrow bullet windows that were only ever estimates.

5. **Prior-boundary rebuilding is an explicit v0.4.0 research projection.** The
   default `--existing-wor-boundaries preserve` retains the compatibility
   behavior above. `rebuild-from-evidence` instead treats earlier `%wor` and
   main-tier boundaries as revisable output: it keeps admitted word extents and
   rebuilds the main bullet from their minimum/maximum hull. This flag does not
   change FA raw-evidence cache keys and cannot authorize inference. Use it
   with `--require-media-cache` and `--debug-dir` for controlled replay. It can
   reveal real conflicts between adjacent utterance boundaries; a structurally
   wider word hull is not by itself proof that its acoustic boundaries are
   correct.

   This option does not force new evidence resolution. If every utterance
   qualifies for the reusable-`%wor` fast path, rebuild reconstructs main-tier
   bullets from those existing admitted word timings and does not replay raw FA
   cache entries. A controlled raw-evidence comparison must use an input whose
   intended groups actually reach evidence resolution, then confirm each
   sidecar's evidence source.

6. **The default is `preserve-cross-speaker`: cross-speaker overlap is
   ordinary conversation and is left alone.** `--end-overlap-policy` governs
   same-speaker (and, under `clamp-all-adjacent`, additionally cross-speaker)
   end overlap. Same-speaker overlap is resolved BY SPEAKER STREAM, not by
   file adjacency (2026-09-01 review, item 15): each speaker's own bulleted
   utterances, in file order, are paired and resolved consecutively WITHIN
   THAT SPEAKER'S OWN STREAM, skipping any intervening other-speaker line
   rather than letting it break the pairing. This runs UNCONDITIONALLY,
   under either policy value: E704 (CLAN 133, a speaker may not overlap
   themself) is defined on the speaker's own sequence, not on physical line
   adjacency, so an ordinary A-B-A dialogue must not hide a same-speaker
   overlap from resolution. A pair is resolved from MEASURED word timings,
   never guessed, into one of three cases:
   - The earlier utterance's last measured word already ends before the
     next utterance starts: only the bullet's inherited coverage overshot,
     so the bullet end moves back to the word; no word moves, no review is
     needed.
   - The two utterances' words do not themselves overlap: both bullets take
     their measured word-hull edges instead of an arbitrary clamp; no word
     moves, no review is needed.
   - The two utterances' words genuinely overlap in time (or the next
     utterance has no measured word): the bullet is clamped to the next
     utterance's start AND every word past that bound is clamped with it,
     and the decision is flagged for review, since this is a real conflict
     between segmentation and FA evidence that only a person can adjudicate.
   `clamp-all-adjacent` ADDITIONALLY applies the same three-way resolution to
   every PHYSICALLY adjacent pair, cross-speaker included, instead of
   leaving cross-speaker overlap alone; it cannot undo the speaker-stream
   resolution above, since every resolution only SHRINKS the pair it
   touches, so a pair already resolved there satisfies this pass's own
   overlap check and is silently skipped. Neither value relaxes start-order
   enforcement or changes raw FA cache identity.

7. **Execution shape does not change the declared projection.** The same
   prior-boundary, optional-repair, and end-overlap policies now apply whether
   a run performs fresh injection, reuses every `%wor`, or resolves no FA
   groups, and `%wor` (when requested) is always written AFTER this
   resolution runs, never before, on every path (fresh alignment, the
   all-reusable fast path, and per-utterance partial reuse folded into the
   same write). Optional repair always runs before final monotonicity
   enforcement, and repair's own boundary-averaging step (`--bullet-repair`)
   uses the SAME three-way resolution on measured hulls, so a small overlap
   it splits can only move into a bullet's own inherited coverage, never into
   a real word; where the hulls themselves overlap, it clamps bullet and
   words together exactly as the main resolution does. This is a consistency
   guarantee, not a recommendation to enable the experimental repair flag.

The practical effect is that reruns now prefer **fresh FA over stale reuse**
whenever the old timing distribution already looks suspicious, and postprocess
is more conservative about turning real pauses/fillers into dominant words.

---

### Keeping the input's utterance bullets

By default an utterance bullet is a projection of its words: an existing
bullet is widened to cover any aligned word that falls outside it, and the
widened bullet can then collide with its neighbour and be cut or stripped by
the overlap and monotonicity phases. That is right when the bullets are
estimates. It is wrong when the bullets are the authority, for example a
transcript whose bullets were checked by hand, or one produced by merging two
transcripts where each boundary was adjudicated.

For such a transcript, run `batchalign3 align --main-bullets keep`. Then:

- every utterance bullet present on the input is written back exactly as given;
  no phase widens, cuts or strips it. The run checks this at the end and fails
  the file rather than write a moved bullet;
- word timings are fitted inside their utterance's bullet, on both the main
  tier and `%wor`: a word crossing an edge is cut to that edge, and a word
  wholly outside the bullet (or left with no duration) is written untimed. With
  `--nowor`, or for a CA transcript, an existing `%wor` tier is fitted in place;
- an utterance the input left without a bullet gets one from its words, exactly
  as it would by default. Where that derived bullet overlaps a kept neighbour,
  the derived one gives way: its start moves to the kept bullet's end (cutting
  any word that reached back before it), or, if nothing would be left, its
  timing is removed and recorded as `yielded_to_kept_bullet` or
  `yielded_to_kept_start`;
- only a conflict between two kept bullets (they overlap, or one starts before
  an earlier one) is left in place, recorded as `kept_bullet_left_unresolved`;
  words cut to fit a kept bullet are recorded as `words_clamped_to_kept_bullet`.
  If fitting replaced both endpoints of any one word, the decision flags it
  for review and reports `words_trimmed_at_both_edges`. The fitted word still
  occupies the kept interval, so check its placement against the audio. The
  debug sidecar links the edit to the written `%wor` slot where verified;
- a bullet whose start equals its end is kept as written, with its words
  untimed and a record; a bullet whose end comes before its start cannot be
  kept, and the file is refused;
- the output's `@Comment` provenance stamp records `main_bullets=keep` (or
  `main_bullets=derive` by default).

`--main-bullets exact` does all of that and also keeps the ABSENCE of a bullet:
an utterance the input left without one stays without one. Its words are still
aligned with the rest of their group (they were spoken somewhere, and leaving
them out would shift their neighbours' alignment), but their timings are then
removed on both tiers, so no bullet can be derived from them later. Each such
utterance whose words the aligner had timed is recorded as
`words_untimed_for_kept_absence`, with where the words had been placed. Use it
for a reviewed transcript whose untimed lines are a deliberate status ("not
yet located", or located but in conflict with a neighbour) rather than a gap
to fill. The stamp records `main_bullets=exact`. Because utterance timing
recovery exists to give untimed utterances bullets, `exact` requires
`--no-utr`; with a recovery engine configured, each file is refused with a
message saying so.

All of these records appear in the structured evidence written with
`--debug-dir`.

`--bullet-repair` never moves or strips a kept bullet either: kept bullets are
fixed anchors, and repair still works on the bullets the run derived around
them. Narrow-bullet rescue still widens a kept bullet's window so the aligner
can find its words, recorded as `kept_bullet_window_widened` with
`scope=grouping_only`, since the transcript keeps the given bullet. The flag
affects only how evidence is projected into the transcript, never which audio
is aligned, so switching between `derive` and `keep` on the same input reuses
the same cached alignment evidence.

## Options

### Path options (shared with all processing commands)

| Option | Meaning |
| --- | --- |
| `PATHS...` | Input `.cha` files or directories |
| `-o`, `--output DIR` | Output directory (omit to overwrite inputs in place) |
| `--file-list FILE` | Read input paths from a text file (one path per line; `#` comments and blank lines ignored; relative paths resolve against the list file's directory; directories expand like positional directories; duplicates are processed once). Cannot be combined with positional `PATHS`. Full rules: [CLI reference](../cli-reference.md) |
| `--in-place` | Explicit in-place flag |

### Alignment options

| Option | Default | Meaning |
| --- | --- | --- |
| `--media-dir PATH` | alongside `.cha` | Directory to search for the recording named like the transcript (which CHAT requires to equal its `@Media` name) |
| `--utr-engine {rev,whisper,tencent}` | `rev` | UTR backend; `--help` lists the accepted values. `rev` needs Rev.AI credentials and has no Cantonese support; `whisper` is local; `tencent` uses the account's chosen Tencent engine (`engine.tencent.model`), which covers Chinese varieties and, for some engines, English. A rejection names the engines that would work for the file's language. |
| `--utr-engine-custom NAME` |: | **Deprecated alias for `--utr-engine`**, still honoured, hidden from `--help`. |
| `--utr` / `--no-utr` | enabled | Enable or skip the UTR pre-pass entirely |
| `--utr-strategy {auto,global,two-pass}` | `auto` | Overlap strategy: `auto` currently always returns `GlobalUtr` (the language/content-aware gate was disabled 2026-03-30; see §"UTR strategy selection" above). `two-pass` is the only way to reach `TwoPassOverlapUtr` today. |
| `--utr-fuzzy THRESHOLD` | `0.85` | Two-pass only: Jaro-Winkler similarity threshold. Global/auto remain case-insensitive exact; `1.0` = exact only |
| `--utr-ca-markers {enabled,disabled}` | `enabled` | Use CA overlap markers (⌈⌉⌊⌋) to set alignment windows |
| `--utr-density-threshold N` | `0.30` | Max overlap fraction before skipping pass-1 exclusion (0.0-1.0) |
| `--utr-tight-buffer MS` | `500` | Initial pass-2 buffer in milliseconds. Retries only widen the search when they can add unclaimed words. |
| `--fa-engine {wav2vec,whisper,cantonese,qwen3_fa}` | `wav2vec` (reports word start and end; see §"Forced alignment reference") | Forced-alignment model. `cantonese` is the jyutping-preprocessing engine, formerly reachable only as `wav2vec_fa_canto` through the flag below. `qwen3_fa` (also spelled `qwen3-fa` or `qwen3`) is `Qwen/Qwen3-ForcedAligner-0.6B-hf`, the SAME aligner the Qwen3-ASR engine uses for its own word timestamps, run here against a transcript you already have; it reports word start and end, and it supports only `yue`, `zho`, `cmn` and `eng`, refusing any file that DECLARES another language in `@Languages:`, primary or secondary, by name at admission rather than falling back to another engine. |
| `--fa-engine-custom NAME` |: | **Deprecated alias for `--fa-engine`**, still honoured, hidden from `--help`. |
| `--wor` / `--nowor` | `--wor` | Include or suppress the `%wor` word-timing tier |
| `--word-gaps {preserve-measured,heal}` | `preserve-measured` | Preserve measured word ends; opt into bounded heuristic healing with `heal`. Does not change raw inference or cache identity. |
| `--pauses` | off | Select legacy character-spaced Whisper input independently of gap policy. No effect on interval-model input. |
| `--existing-wor-boundaries {preserve,rebuild-from-evidence}` | `preserve` | v0.4.0 option controlling how a rerun projects fresh FA evidence when the input already has `%wor`. `preserve` keeps compatibility; the experimental rebuild mode keeps fresh word extents and reconstructs the main bullet from their hull. It is a local projection only and does not change raw-evidence cache identity. |
| `--end-overlap-policy {clamp-all-adjacent,preserve-cross-speaker}` | `preserve-cross-speaker` | Controls the same-speaker/cross-speaker resolution described above. The default leaves cross-speaker overlap alone; `clamp-all-adjacent` resolves it the same way as a same-speaker pair. It does not change raw-evidence cache identity. |
| `--main-bullets {derive,keep,exact}` | `derive` | Whether utterance bullets already on the input may change. `derive` recomputes each bullet from its aligned words (it may be widened, cut or stripped). `keep` leaves every bullet the input carried exactly as given and fits the `%wor` word timings inside it; `exact` also leaves every utterance without a bullet without one; see [Keeping the input's utterance bullets](#keeping-the-inputs-utterance-bullets). Primary requests retain their normal cache identity. Missing positive timings inside a supplied bullet may receive one exact-window retry, with a separate request key; accepted timings stay unchanged. Cache-only runs never infer. |
| `--before PATH` |: | Previous version of the file for incremental alignment (skip unchanged utterances) |

Both UTR fraction options are validated before a command is constructed:
non-finite values and values outside the closed interval `0.0` through `1.0`
are rejected by the CLI and by configuration deserialization.
| `--bullet-repair` | off | Post-FA bullet repair for timing violations (experimental) |
| `--review-level {none,low-confidence,all}` | `none` | Legacy compatibility option. All values now leave CHAT free of `%xalign`/`%xrev`; omit it in new scripts. |

---

## What changes in the `.cha` file

- `%wor` tier added or replaced with word-level timestamps (`word ·start_end·`)
- Utterance-level bullet times (`·start_end·`) updated (see below for how)
- Existing `%mor` and `%gra` tiers are preserved and untouched
- The audio file is read but never modified

During **Aligning**, the counter advances as each request's result is retained.
It includes reused and cached results. A long utterance may need several
requests, while shared requests may resolve several output units. An unaligned
result also counts as processed: `N/N` means those units were handled, not that
every word received timing. Check the final file status and diagnostics for
remaining untimed words.

### Research evidence without CHAT clutter

`%wor` deliberately stores only display words and timing bullets. It cannot
represent model score, cache/reuse source, or the provenance chain of a timing
that was clamped, derived, or repaired. For an alignment experiment, pass
`--debug-dir DIR`; a successful run then writes
`DIR/<stem>_fa_evidence.json` alongside the ordinary debug artifacts.
Read `written_boundary_origins` alongside `written_timing` to see how each
written word's start and end reached the output, including changes from
kept-bullet fitting, supplied-window retry, repair, or ordering. A timed
word whose producer origin was unavailable is marked `unrecorded`.
For a bare input filename, `<stem>` is the familiar file stem. If the submitted
filename contains directories, Batchalign appends a short digest of that full
identity so equal basenames from different corpus branches cannot overwrite
one another.

Version 0.3.0 writes evidence schema version 2, version 0.4.0 schema version 3,
and the release after 0.4.4 schema version 4, which adds a flat `dropped_word_timings`
section listing every word timing the run measured and then discarded (with the
speaker, utterance, tier, word position, measured span, and the bound it
exceeded). That section is always present, and empty when nothing was
discarded. Schema version 5 adds a `refused_window` object to each
`window_refused` decision, tagged by `cause` (`over_budget` with `start_ms`,
`end_ms` and `budget_ms`; `empty` with `at_ms`; `inverted` with `start_ms` and
`end_ms`; `past_recording` with `start_ms`, `end_ms` and `exceeds_by_ms`), so a
refused window's length is data rather than prose in `reason`. Schema version 6
records how each group was executed: every entry of `groups` carries a `span`,
`single` (one request, with its evidence source and cache key) or `anchored`
(an utterance partitioned under a declared capacity, aligned as several requests cut at
words utterance timing recovery heard, each piece with its window, first and
last word, source and cache key); the top-level `evidence_sources` and
`cache_keys` arrays are gone. Such a split is a `window_split_at_anchors`
decision with a `split_window` object (`start_ms`, `end_ms`, `budget_ms`,
`pieces`), and `refused_window` gains two causes: `anchor_gap` (the recovered
anchors leave a stretch longer than the budget, `gap_start_ms` to
`gap_end_ms`; the utterance's placement needs review) and `anchors_unusable`
(recovery matched the utterance but gave no usable cut; `unusable` is
`no_reliable_anchors`, `anchors_refused`, `anchors_describe_other_words` or
`no_interior_cut`). In retained sidecars from the earlier duration-budget policy, `over_budget` means recovery had nothing to say about
the utterance. All of them record the selected engine and build/model version,
the cache key and evidence source for every request (`wor_reuse`, `cache`,
`raw_evidence_replay`, `inference`, or `unaligned`), stable word identifiers, pre-injection timings, Wave2Vec-family
model scores when available, complete start/end provenance chains, and every
typed decision that later clamped or removed timing. Those decisions remain in
the JSON while CHAT output contains no review-tier projection. A model
score is evidence emitted by the aligner, **not** a calibrated probability
that a boundary is correct. Schema 3 additionally records stable utterance
ordinals beside the input-AST line indices for numeric monotonicity effects;
this lets a consumer survive an inserted provenance header without attaching
the decision to the preceding utterance.

The `written_timing` section of the debug sidecar records the final
`%wor` labels and intervals in output order. An absent tier has `wor: null`.
An untimed word in a present tier has `interval: null`. The section's
`chat_blake3` identifies the stamped CHAT candidate in the companion
`_fa_output.cha` dump. On a repeat run the regular output writer can keep an
existing file when only the provenance timestamp changes. Use the companion
dump and verify the digest against its exact bytes. Nested input names use the same
digest-suffixed stem in both debug filenames. The section also records the
submitted CHAT digest and the BA3 writer build. An incremental run records the
prior CHAT digest when it actually compares the two files, including when
that comparison leads to full alignment. If BA3 compares a prior, the
`prior_wor_adoptions` section lists which prior tiers BA3 used to refresh the
submitted CHAT before final timing repair. An empty list means no prior tier
was adopted. If a prior tier is missing or fails the reuse checks, BA3 can
still use valid timing from the submitted transcript. The timeline separately
records pre-injection boundary origins and repair decisions.

When fitting timing to a kept main bullet changes any words,
`kept_word_edits` lists the shortened or dropped intervals for both tiers.
Those edits describe that step before retries and ordering. Use
`written_timing` to see the final `%wor` intervals.
The alignment diagnostics report a removed interval from either tier when
BA3 can link it to a written `%wor` word that remains untimed after any retry.

Batchalign writes the companion CHAT before publishing the sidecar. The job
reports a persistence error if either file cannot be written.

When untimed utterance recovery uses Rev, the same debug directory also gets
one or more `*_rev_evidence.json` sidecars. They record the exact prepared
media, provider presentation, raw cache key/outcome, request identity, and
named UTR projection revision. A partial-window run keys each filename by its
raw evidence identity so several windows cannot overwrite one another.

### Bounded recovery inside a supplied bullet

With `--main-bullets keep` or `exact`, a contextual model answer can point to
nearby speech outside the supplied utterance interval. After projecting the
primary answer and restoring kept bullets, Batchalign checks the actual missing
word slots. Only a missing slot permits an alternative for that utterance once,
over its **complete original words and exact supplied interval**, with no
trailing padding or neighbouring audio. Complete output grants no retry
preparation or inference, including with gap healing. Only missing slots can be filled;
accepted timings are retained. A recovered timing must fit the source interval
and retained neighbours. Unsuccessful recovery leaves an honest missing timing.

This uses the same loaded-model constraints, host-memory admission and cache
validation as primary alignment. An identical scope already evaluated is not
executed again; an unused prepared exact scope is reused. The retry has its own
actual text/window cache key. `--require-cache` never authorizes inference, and
an optional retry cache miss preserves the accepted primary partial output.
A cached interval outside its request window counts as a miss. For a primary
alignment request, BA3 prepares it normally when inference is allowed.
If resource-based splitting reveals reusable `%wor` timing, BA3 retains it
even when the machine cannot fit any of the remaining inference requests.
The output keeps the reusable intervals and reports the unavailable ranges.
Empty, out-of-record and absent source bullets provide no retry authority; a
UTR-generated working bullet cannot substitute for an original supplied one.
Full and incremental alignment share this behavior. Durable timing-provenance
decisions record the exact window, terminal outcome and filled slots. Schema-13
timeline evidence retains actual retry observations, including unsuccessful
ones or answers that fill no admissible slot. Complete primary output creates
no retry observation.
Primary group evidence remains the primary pre-injection snapshot; final
selection still follows the existing sequential policy.

### How utterance bullet times are set

Utterance bullet timing goes through two stages and the result depends on
whether this is the file's first alignment or a re-alignment.

**First alignment (UTR → FA):**

1. UTR runs first, setting a provisional timing hint on each untimed utterance.
   These hints are rough estimates, they come from a global DP alignment of
   ASR tokens against transcript words and serve as grouping windows for the FA
   step. They are not written to the output.
2. FA runs within those windows and aligns each word individually.
3. After injection, each utterance bullet is **replaced** with the span derived
   from the FA word timings (first aligned word start → last aligned word end).
   This is the self-healing property: valid FA word timings produce a valid
   utterance bullet by construction, regardless of how accurate the UTR hint was.

**Re-alignment, default `preserve` policy (file already has FA word timings):**

When all required `%wor` timings pass reuse checks, Batchalign refreshes them
without opening the recording. A compound filler keeps its own interval and
has no effect on the timing of the following word.

If the file already has utterance bullets set by a previous FA run (or
hand-linked by an annotator), the bullet is **expanded but never shrunk**:

- The new bullet covers `min(word_start, existing_start)` →
  `max(word_end, existing_end)`.
- This preserves timing coverage around fillers (`&-uh`), pauses, gestures
  (`&=laughs`), and other elements that FA cannot align but whose timing was
  already captured in the original bullet.

**Re-alignment, experimental v0.4.0 `rebuild-from-evidence` policy:**

- Admitted word extents are not clamped to the prior authoritative bullet.
- The main bullet is replaced by the exact minimum-start/maximum-end hull of
  the admitted word evidence.
- The raw FA cache key remains unchanged, so a cache-required comparison can
  vary this projection without rerunning the model.
- A later monotonicity pass applies the selected `--end-overlap-policy`,
  resolving each same-speaker pair -- by that speaker's OWN stream, not file
  order, so an intervening other-speaker line never hides the pair -- (and,
  under `clamp-all-adjacent`, additionally each physically adjacent pair,
  cross-speaker included) from measured word hulls into one of three cases
  (see above); the default, `preserve-cross-speaker`, leaves a cross-speaker
  pair alone entirely. A genuine word conflict remains explicit evidence for
  adjudication; do not equate CHAT validity or word containment counts with
  boundary accuracy.

**FA failure fallback:**

If FA produces no aligned words for an utterance (audio quality too poor,
utterance skipped by the engine), the UTR hint is kept unchanged and written
as the utterance bullet. This is the safe fallback: approximate timing is
better than no timing.

The following diagram shows the decision logic inside
`update_utterance_bullet_with_boundary_policy()` (`chat_ops/fa/bullet_extent.rs`):

```mermaid
flowchart TD
    start(["After FA word injection"]) --> any_words{"Any FA words\naligned?"}
    any_words -->|No| keep_existing["Keep existing bullet\n(UTR hint or authoritative)"]
    any_words -->|Yes| source_check{"Existing bullet\nsource?"}
    source_check -->|"No bullet"| set_word_span["Set bullet =\nword span\n(first start → last end)"]
    source_check -->|"UTR hint\n(provisional)"| overwrite["Overwrite with word span\n(UTR estimate → FA precision)"]
    source_check -->|"Authoritative\n(hand-linked or prior FA)"| boundary_policy{"Prior-boundary policy?"}
    boundary_policy -->|preserve| union["Union compatible coverage\nmin(word_start, existing_start)\n→ max(word_end, existing_end)"]
    boundary_policy -->|rebuild-from-evidence| exact_hull["Replace with exact\nfresh word hull"]
    keep_existing --> result(["Utterance bullet written"])
    set_word_span --> result
    overwrite --> result
    union --> result
    exact_hull --> result
```

---

## Gotchas

**`@Media: unlinked` is not an error.** `unlinked` means the transcript
exists but utterances have not yet been aligned to timestamps, it is the
normal pre-alignment state. `align` is precisely the command that creates
those links. The audio file is still resolved and used normally. When an
alignment run produces timing evidence, its output consumes the `unlinked`
status before writing the file. A pass-through file, or a run that produces no
timing evidence, preserves the status. A transcript whose `@Media` is
absent, declares the recording `missing`, or says `notrans` is refused before
any work, with the header change named; a plain `@Media: name, audio` on a
never-aligned transcript is aligned, and its output must then carry timing.
See [What align accepts](../../reference/forced-alignment.md#what-align-accepts).

**Re-aligning an already-aligned file does not shrink utterance bullets under
the default `preserve` policy.**
If an utterance already has a bullet from a previous FA run or from
hand-linking, the new bullet will cover _at least_ as wide a span as the
original. This is intentional: the original bullet may cover fillers,
pauses, and gestures at the edges of the utterance that FA itself cannot
align (because they produce no acoustic signal the aligner recognises).
The union policy ensures that re-running `align` on the same file is safe
and idempotent. The experimental `rebuild-from-evidence` policy deliberately
does not make that guarantee; use it only when testing whether prior boundaries
are stale, with evidence retention and output comparison.

**With `--server` on another host, only the transcript is sent; the server
finds the recording itself.** It searches its `media_mappings`, selected
automatically when a component of your input path equals a mapping key such
as a corpus repository name, and then its `media_roots`. Paths valid on your
machine mean nothing on the server, so a `--media-dir` must name a
server-visible directory. A recording that exists only on your machine cannot
be aligned on a remote server; run `align` where the recording is, or against
a loopback server. What `align` reads and uploads, including the whole-file
upload to Rev.AI for utterance timing, is on
[Network and Transfer Costs](../network-costs.md); the routing rules are on
[Server Mode](../server-mode.md).

`--media-dir` is resolved before submission: relative CLI values are anchored
to the directory from which you invoked the command; absolute values are kept
unchanged. A direct API request must supply an absolute, nonempty Unicode path.
Neither admission nor resolution proves that the directory or recording exists.
For a remote server, use an explicit absolute server-visible directory rather
than relying on a client-relative value. See the
[media-root admission contract](../../developer/commands/align.md#media-root-admission)
for storage and execution boundaries.

**`--utr-strategy global` is the default behavior anyway.** Since the
`auto` routing currently always returns `GlobalUtr` (see §"UTR strategy
selection"), passing `global` explicitly produces identical behavior.
If you see timing regressions and want to try the two-pass overlap-aware
mechanism, use `--utr-strategy two-pass`: that's the only way to
reach it today.

**For large re-run lists**, split the list into batches and submit
each batch as a separate `batchalign3 align --file-list <batch>`
invocation rather than passing thousands of files at once. Each
invocation gets a fresh worker pool, which keeps memory pressure
predictable.

---

## Related documentation

- [Forced Alignment](../../reference/forced-alignment.md), algorithm details, prerequisites, media resolution
- [%wor Tier](../../reference/wor-tier.md), %wor tier semantics and format
- [Overlapping Speech](../../reference/overlap-markers.md), CA overlap markers and `+<` encoding
- [Command I/O: align](../../reference/command-io.md#1-align), I/O patterns, server vs local, mutation behavior
- [Command Flowcharts: align](../../architecture/command-flowcharts.md#align), full architecture flowchart
- [Dynamic Programming](../../../architecture/parser-and-grammar/dynamic-programming.md), Hirschberg alignment algorithm
- [Incremental Processing](../../architecture/incremental-processing.md), `--before` flag mechanics
