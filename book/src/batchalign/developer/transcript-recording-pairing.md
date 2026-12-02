# Transcript and recording pairing check

**Status:** Scorer implemented in `batchalign-transform` (`pairing` module); not yet wired into `align` or any command.
**Last modified:** {{git-dates:page}}

`align` aligns whatever transcript and recording it is given. When the
recording holds a different conversation, alignment cannot succeed, yet
nothing beyond a low timing count tells the user. The pairing check compares
a transcript with what a recognizer heard in its recording and says one of
three things: the pairing is supported, it is unsupported although a correct
pairing would have shown ample evidence (a warning), or there is too little
evidence to tell.

The module is a pure function of word sequences. It does no I/O, parses no
CHAT and runs no recognizer. Later steps feed it the transcript's lexical
units from Chatter's typed model and the recognition `align`'s UTR stage
already produces, so the check costs no extra recognition.

## The measurement

**Units and phrases.** Each side is a sequence of lexical units: words, or
single Han characters for Chinese scripts. Units are lowercased at
admission. A phrase is two consecutive units.

The Han-character qualification used these units. Transcript side: the
words of each main tier as Chatter's word walker yields them for `%mor`
alignment (its cleaned text; a replaced word contributes its original
form), keeping only their Han characters, each a unit. Recognition side:
the Han characters of the recognizer's tokens. The English qualification
used word tokens prepared by an earlier pipeline, lowercased; their exact
projection is not restated here and should be fixed when the wiring step
chooses BA3's own. The module does not project; the caller must, the same
way on both sides of a job.

**Distinctive phrases.** A phrase heard in the recognitions of many
recordings of the job (a read passage, a routine greeting, a song) cannot
say which recording a transcript belongs to. Only phrases contained in the
recognitions of at most three distinct recordings of the job count. Two
recognitions of one recording count once.

**Anchors.** An anchor is a distinctive phrase that occurs exactly once in
the transcript and exactly once in the recognition. *Testable* phrases are
the distinctive phrases occurring once in the transcript: what any recording
could confirm.

**Order, not count.** Chance anchors exist between any two conversations in
one language, but they fall in random order. In a true pairing they fall in
the same order on both sides. The scorer takes the longest chain of anchors
increasing on both sides (patience sorting with back-pointers) and compares
its length with the longest increasing subsequence of a random permutation
of the same number of anchors. For up to 400 anchors the null's mean and
standard deviation are simulated (1,000 replicates, a fixed xorshift seed);
above that the Baik-Deift-Johansson limit is used. The moments depend only
on the anchor count, so each is computed once per process. The result is a
z score.
Fewer than two anchors give a null with no spread, and no score.

**Spread.** The tenths of the transcript in which chain anchors start. A
chain in at most four tenths is support for part of the transcript (a clip,
an excerpt, or recognition that heard only part).

## Exposure: what a correct pairing should have shown

A low z means "wrong recording" only if a right recording would have given
strong evidence. Three exposures measure the recognition's opportunity:

- **Raw**: every recognized unit.
- **Distinctive**: recognition phrases occurring once in the recognition and
  distinctive in the job.
- **Repeat-discounted**: distinctive phrases neither of whose units lies in
  a repetition of an exact eight-unit phrase that recurs at least eight
  units after its first occurrence. The mask is computed on the original
  sequence; it never joins the surviving pieces into new phrases.

A recognizer stuck in a loop produces many raw units. When the loop is
interrupted (a new word each cycle) it also produces many distinctive
phrases at the interruptions, but nearly all of them touch the repetition,
so the repeat-discounted exposure stays small.

## The batch rate and the decision

The job's own supported pairs say what a correct pairing looks like here.
For each supported pair, the ordered anchors beyond the null's mean are
divided by its testable phrases, its raw exposure and its repeat-discounted
exposure (pairs with no repeat-discounted exposure do not contribute to that
rate). The batch rates are the medians. For an unsupported pair, the
expected ordered anchors are

- raw: `min(rate per testable phrase x testable, rate per raw unit x raw)`
- discounted: `min(rate per testable phrase x testable, rate per discounted unit x discounted)`

and a warning needs both to reach 25.

```mermaid
flowchart TD
    pair["Transcript and recognition of one recording"] --> z{"Order z of distinctive anchors >= 4?"}
    z -->|yes| spread{"Chain starts in more than 4 tenths?"}
    spread -->|yes| broad["Supported (broad)"]
    spread -->|no| partial["Supported (partial)"]
    z -->|no| rate{"Job has a batch rate (at least 2 supported pairs)?"}
    rate -->|no| uncal["Too little: uncalibrated"]
    rate -->|yes| gate{"Raw and repeat-discounted expectations both >= 25?"}
    gate -->|yes| warn["Unsupported: may not match its recording"]
    gate -->|no| below["Too little: below expectation"]
```

## The thresholds

All in `QUALIFIED_RULE`, one constant set, read by every computation; no
function takes a rule as a parameter.

| Field | Value | Meaning |
| --- | ---: | --- |
| `phrase_width` | 2 | units per phrase |
| `distinctive_recordings` | 3 | a phrase in more recordings is not evidence |
| `support_z` | 4 | order z for support |
| `partial_spread` | 4 | at most this many tenths is partial support |
| `expected_floor` | 25 | both expectations must reach this to warn |
| `repeat_width` | 8 | exact phrase whose repetition masks exposure |
| `min_supported` | 2 | supported pairs a job needs for a batch rate |

## The types

```mermaid
flowchart LR
    tw["TranscriptWords&lt;R&gt; = Words&lt;Transcript, R&gt;"] --> bind["PairingEvidence::bind"]
    rw["RecognitionWords&lt;R&gt; = Words&lt;Recognition, R&gt;"] --> bind
    bind -->|same R| pe["PairingEvidence&lt;R&gt;"]
    bind -->|different R| err["DifferentRecordings (both sides returned)"]
    pe --> job["PairingJob&lt;F, R&gt;"]
    job -->|assess| ja["JobAssessment&lt;F, R&gt;: AssessedPair per file + Calibration"]
```

| Type | What it makes unrepresentable |
| --- | --- |
| `LexicalUnit` | an empty or differently cased unit on one side |
| `Words<Side, R>` | a transcript passed where a recognition belongs: the side is a type parameter |
| `PairingEvidence<R>` | a pair whose two sides are labelled with different recordings: `bind` is the only constructor and refuses them. The label is the caller's; the guarantee is as strong as where each side is built |
| `PairingOutcome::Unsupported(SufficientExposure)` | a warning without enough evidence: `SufficientExposure` wraps `Expectations` privately and only `BatchRate::judge` builds it, after the joint gate |
| `BatchRate` | a calibrated expectation from too few pairs or another job: built only inside `PairingJob::assess` from that job's supported pairs, and a compile-time assertion keeps `min_supported` at least 2, so a job of one file has none |
| `Shortfall` | an abstention without its reason: `Uncalibrated` or `BelowExpectation` with both expectations |
| `OrderEvidence` | a z score where order says nothing (`NoSpread`); `OrderScore` keeps the chain length it scored, so its excess over the null cannot be taken against another count |
| `PhraseIndex<Side>`, `Position<Side>` | a transcript index or position used as a recognition one, inside the anchor chain above all |
| `CalibrationSet` | a median over no pairs: a job's supported pairs are admitted only when there are at least `min_supported` |
| count newtypes (`TestablePhrases`, `SharedAnchors`, `OrderedAnchors`, `RawExposure`, `DistinctiveExposure`, `DiscountedExposure`, `ExpectedAnchors`, ...) | one count passed for another; each rate's `expect` takes only its own kind of count |

`R` is the caller's recording identity and `F` the caller's file key, so
results are returned per file rather than by position. Which identity
`align` uses is decided in the step that wires the check in: its recording
identity can be unreadable (no stable metadata), and such a recording needs
either a job-local key or a "not checked" outcome.

## Qualification

The rule is a port of an offline research scorer. Its thresholds were fixed
before a held-out test and scored on it in November 2026: a held-out set of
staged swapped pairings, the same transcripts with their correct
recordings, correct pairings and truncated recordings, recognized by a
different engine from the design set. No swap and no pairing of a transcript
with another file's recording (several thousand) was called supported; 19 of
20 swaps warned and one abstained for too little evidence. One pairing
believed correct also warned; its recognition had partly degenerated into
a loop and stock subtitle text, and whether its transcript belongs to that
recording was not established.

The exposure gate followed on 2026-11-30. In controlled failures, correct
recognitions were cut to a short prefix and given a long invented tail. Raw
exposure alone warned on most of them. Requiring distinctive exposure
removed the warnings for an exact loop but not for a loop interrupted by a
new unit each cycle; requiring repeat-discounted exposure removed both.
On the held-out test the joint gate kept every swap warning, and also kept
the warning on the partly degenerate recognition above: the discount
removed only 2 of its 1,133 distinctive phrases. The set was adopted on
2026-12-01.

## Parity with the research scorer

`test-fixtures/pairing/research-parity.json` holds a synthetic batch
(generated pseudo-words, no corpus data): eight correct pairings (one heard
only in its first fifth, one a second session of the same recording, one
whose recognition echoes a segment and stutters), a transcript beside
another conversation's recognition, a 20-word recognition, a looping
recognition, and a one-word recognition. It also holds, for each pair, what
the research scorer and classifier computed. The test
`the_port_reproduces_the_research_scorer` requires identical counts,
identical null moments and z to three decimals, identical exposures and
outcomes, and expectations and rates within rounding. The fixture is frozen
test data; BA3 runs nothing from the research workspace.

Two deliberate differences from the research pipeline, neither changing an
outcome on the fixture:

- The research pipeline passes null means and z scores through a TSV at
  three decimals before classifying; the port classifies on full precision.
- The research scorer emits no row when a side has no phrase at all. The
  port measures such a pair; the same formulas give too little evidence.

## Limits

- **A job of one file cannot warn.** It has no batch rate. Its "supported"
  is also weaker: with one recording, nothing in the job marks a shared
  script as common. In the parity fixture, the swapped pair assessed alone
  is supported in part through the read passage its transcript shares with
  the wrong recording.
- **The exposure gate was qualified on Han-character recognition only.** The
  base rule was qualified on both English words and Han characters.
- **`min_supported` is not qualified.** The research rule calibrated from
  any number of supported pairs; 2 is the smallest value under which a job
  of one file has no rate.
- **Diverse invented text passes every gate.** A recognizer that
  hallucinates varied text looks like real speech to these statistics.
- **Nothing enforces one projection per job.** A job mixing word units
  with Han-character units, or a transcript cut one way beside a
  recognition cut the other, would get near-zero anchors with high
  expectations: a false warning. UTR already chooses one projection per
  transcript language; the wiring step should make the projection a type
  that builds both sides, so a mixed job cannot be assembled.
- **Transcripts with times skip UTR**, so `align` has no recognition to
  score; they will be "not checked" until a sampled-window scheme is
  qualified.

## Not yet built

Wiring into `align`'s UTR stage (outcome in the job result and the file's
evidence, a warning for `Unsupported`), and a command that checks a folder
of transcripts against recognitions.
