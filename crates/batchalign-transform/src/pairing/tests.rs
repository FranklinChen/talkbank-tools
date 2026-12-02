//! Tests of the pairing check on authored word sequences.
//!
//! The batch fixture `test-fixtures/pairing/research-parity.json` holds
//! synthetic sequences (generated pseudo-words, no corpus data) and, for each
//! own pairing, the counts and outcome the offline research scorer computed
//! for them. It is frozen test data: nothing here runs the research code.

use super::*;

// Test state pairing-parity-batch: the twelve-pair synthetic batch of
// `test-fixtures/pairing/research-parity.json` (eight correct pairings: one
// recognized only in its first fifth, one a second session of the same
// recording, one whose recognition echoes a segment and stutters; one
// transcript beside another conversation's recognition; one with a 20-word
// recognition; one whose recognition loops; one with a single recognized
// word), embedded at compile time and assessed in memory by `assess_fixture`.

const FIXTURE: &str = include_str!("../../../../test-fixtures/pairing/research-parity.json");

#[derive(serde::Deserialize)]
struct Fixture {
    members: Vec<Member>,
    research: Research,
}

#[derive(serde::Deserialize)]
struct Member {
    id: String,
    recording: String,
    transcript: String,
    recognition: String,
}

#[derive(serde::Deserialize)]
struct Research {
    supported_for_rates: usize,
    rate_per_testable_phrase: f64,
    rate_per_raw_unit: f64,
    rate_per_discounted_unit: f64,
    pairs: Vec<ResearchPair>,
    unscored: Vec<String>,
}

/// One own pairing as the research scorer reported it.
#[derive(serde::Deserialize)]
struct ResearchPair {
    #[serde(flatten)]
    counts: PairCounts,
    expected_raw: f64,
    expected_discounted: f64,
}

/// The exact part of a research row. The research pipeline passes the null
/// moments and z through a three-decimal TSV, so they are compared as those
/// strings (empty when the null has no spread).
#[derive(serde::Deserialize, Debug, PartialEq)]
struct PairCounts {
    id: String,
    transcript_units: usize,
    recognition_units: usize,
    testable: usize,
    shared: usize,
    ordered: usize,
    null_mean: String,
    null_sd: String,
    z: String,
    deciles: usize,
    distinctive_exposure: usize,
    discounted_exposure: usize,
    outcome: String,
}

fn units(text: &str) -> Vec<LexicalUnit> {
    text.split_whitespace()
        .map(|word| LexicalUnit::new(word).expect("fixture words are nonempty"))
        .collect()
}

fn bound(member: &Member) -> PairingEvidence<String> {
    PairingEvidence::bind(
        TranscriptWords::new(member.recording.clone(), units(&member.transcript)),
        RecognitionWords::new(member.recording.clone(), units(&member.recognition)),
    )
    .expect("each fixture member names one recording")
}

fn fixture() -> Fixture {
    serde_json::from_str(FIXTURE).expect("the parity fixture is valid JSON")
}

/// Assess `members` as one job keyed by member id.
fn assess<'a>(members: impl IntoIterator<Item = &'a Member>) -> JobAssessment<String, String> {
    PairingJob::new(
        members
            .into_iter()
            .map(|member| (member.id.clone(), bound(member))),
    )
    .assess()
}

fn assess_fixture() -> (Fixture, JobAssessment<String, String>) {
    let fixture = fixture();
    let assessment = assess(&fixture.members);
    (fixture, assessment)
}

fn pair<'a>(
    assessment: &'a JobAssessment<String, String>,
    id: &str,
) -> &'a AssessedPair<String, String> {
    assessment
        .pairs()
        .iter()
        .find(|pair| pair.file() == id)
        .expect("every fixture member is assessed")
}

fn member<'a>(fixture: &'a Fixture, id: &str) -> &'a Member {
    fixture
        .members
        .iter()
        .find(|member| member.id == id)
        .expect("the fixture names this member")
}

/// The research scorer's exact view of one assessed pair.
fn research_view(pair: &AssessedPair<String, String>) -> PairCounts {
    let measurement = pair.measurement();
    let (null_mean, null_sd, z) = match measurement.order() {
        OrderEvidence::Scored(score) => (
            format!("{:.3}", score.null().mean()),
            format!("{:.3}", score.null().sd()),
            format!("{:.3}", score.z().get()),
        ),
        OrderEvidence::NoSpread => (String::new(), String::new(), String::new()),
    };
    PairCounts {
        id: pair.file().clone(),
        transcript_units: measurement.transcript_units().get(),
        recognition_units: measurement.exposure().raw().get(),
        testable: measurement.testable().get(),
        shared: measurement.shared().get(),
        ordered: measurement.ordered().get(),
        null_mean,
        null_sd,
        z,
        deciles: measurement.deciles().get(),
        distinctive_exposure: measurement.exposure().distinctive().get(),
        discounted_exposure: measurement.exposure().discounted().get(),
        outcome: match pair.outcome() {
            PairingOutcome::Supported(support) => match support.spread() {
                Spread::Broad(_) => "supported",
                Spread::Partial(_) => "supported_partial",
            },
            PairingOutcome::Unsupported(_) => "possible_mismatch",
            PairingOutcome::TooLittle(_) => "insufficient",
        }
        .to_owned(),
    }
}

/// The raw and discounted expectations an outcome carries, when it was
/// judged against a batch rate.
fn expectations(outcome: PairingOutcome) -> Option<(f64, f64)> {
    let expected = match outcome {
        PairingOutcome::Unsupported(sufficient) => sufficient.expectations(),
        PairingOutcome::TooLittle(Shortfall::BelowExpectation(expected)) => expected,
        PairingOutcome::Supported(_) | PairingOutcome::TooLittle(Shortfall::Uncalibrated) => {
            return None;
        }
    };
    Some((expected.raw().get(), expected.discounted().get()))
}

/// Guards: every count, null moment, z, spread, exposure, expectation and
///   outcome the port computes for the authored batch equals what the
///   qualified research scorer and classifier computed for the same
///   sequences, so the port is the qualified rule and not a reinterpretation
///   of it.
/// Kind: contract
/// Not a type: the claim is arithmetic agreement between two programs on
///   concrete data (hash-map phrase indexes, a seeded permutation null,
///   medians of float ratios); types fix which quantities exist and how they
///   flow, not their values.
/// State: [pairing-parity-batch] Compared against the research outputs
///   frozen in the same fixture.
/// Concurrency: none
#[test]
fn the_port_reproduces_the_research_scorer() {
    let (fixture, assessment) = assess_fixture();
    let research = &fixture.research;
    let Calibration::Calibrated(rate) = assessment.calibration() else {
        panic!("the batch has eight supported pairs");
    };
    assert_eq!(rate.supported().get(), research.supported_for_rates);
    for (ported, reported) in [
        (rate.per_testable().get(), research.rate_per_testable_phrase),
        (rate.per_raw().get(), research.rate_per_raw_unit),
        (
            rate.per_discounted().get(),
            research.rate_per_discounted_unit,
        ),
    ] {
        assert!(
            (ported - reported).abs() < 1e-4,
            "rate {ported} against {reported}"
        );
    }
    for reported in &research.pairs {
        let ported = pair(&assessment, &reported.counts.id);
        assert_eq!(research_view(ported), reported.counts);
        // A pair judged against the batch rate carries both expectations;
        // the research ones are rounded and come from rates over
        // three-decimal null means. A supported pair carries none.
        match expectations(ported.outcome()) {
            Some((raw, discounted)) => {
                assert!(
                    (raw - reported.expected_raw).abs() < 0.01,
                    "{}",
                    reported.counts.id
                );
                assert!(
                    (discounted - reported.expected_discounted).abs() < 0.01,
                    "{}",
                    reported.counts.id
                );
            }
            None => assert!(matches!(ported.outcome(), PairingOutcome::Supported(_))),
        }
    }
    // The research scorer emits no row when a side has no phrase at all;
    // the same formulas give too little evidence.
    assert!(!research.unscored.is_empty());
    for id in &research.unscored {
        assert!(
            matches!(
                pair(&assessment, id).outcome(),
                PairingOutcome::TooLittle(_)
            ),
            "{id}"
        );
    }
    assert_eq!(
        assessment.pairs().len(),
        research.pairs.len() + research.unscored.len()
    );
}

/// Guards: a transcript beside another conversation's recognition, with
///   plenty of distinctive recognized speech, is the one case that warns,
///   and its warning carries both expectations at or above the floor.
/// Kind: policy
/// Not a type: `SufficientExposure` already makes a warning without both
///   expectations unbuildable; what remains is that this input, whose
///   transcript shares a read passage with its wrong recording, is judged
///   unsupported rather than supported or abstained, which depends on the
///   sequences.
/// State: [pairing-parity-batch] The warning is read from the transcript
///   placed beside another conversation's recognition.
/// Concurrency: none
#[test]
fn another_conversations_recording_with_ample_speech_warns() {
    let (_, assessment) = assess_fixture();
    let PairingOutcome::Unsupported(warning) = pair(&assessment, "swap-7").outcome() else {
        panic!("a swap with ample exposure warns");
    };
    let floor = QUALIFIED_RULE.expected_floor;
    let expected = warning.expectations();
    assert!(expected.raw() >= floor && expected.discounted() >= floor);
}

/// Guards: a recognition of 20 words cannot accuse its transcript; the
///   pair abstains because the raw expectation is below the floor.
/// Kind: policy
/// Not a type: which expectation falls short is a property of the counts
///   (twenty recognized units against the batch rate), not of any state a
///   type could forbid.
/// State: [pairing-parity-batch] Inspects the member whose recognition
///   was cut to twenty words.
/// Concurrency: none
#[test]
fn a_short_recognition_is_too_little_to_judge() {
    let (_, assessment) = assess_fixture();
    let PairingOutcome::TooLittle(Shortfall::BelowExpectation(expected)) =
        pair(&assessment, "short-8").outcome()
    else {
        panic!("a short recognition abstains against the batch rate");
    };
    assert!(expected.raw() < QUALIFIED_RULE.expected_floor);
}

/// Guards: a correct pairing whose recognition degenerated into a long loop
///   interrupted by a new word each cycle does not warn. Raw exposure would
///   have warned, and the interruptions keep distinctive exposure high, so
///   only the repeat discount stops it, as in the controlled loop
///   experiments that qualified the gate.
/// Kind: policy
/// Not a type: the loop is recognized content; whether repetition masks it
///   is decided by the sequence, which no type of the input can express.
/// State: [pairing-parity-batch] Uses the correct pairing whose
///   recognition keeps six real words and then loops for 96 cycles.
/// Concurrency: none
#[test]
fn a_recognition_loop_does_not_warn() {
    let (_, assessment) = assess_fixture();
    let looped = pair(&assessment, "loop-9");
    let PairingOutcome::TooLittle(Shortfall::BelowExpectation(expected)) = looped.outcome() else {
        panic!("a looping recognition abstains");
    };
    let floor = QUALIFIED_RULE.expected_floor;
    assert!(expected.raw() >= floor, "raw exposure alone would warn");
    assert!(
        expected.discounted() < floor,
        "the repeat discount abstains"
    );
    let exposure = looped.measurement().exposure();
    assert!(exposure.distinctive().get() >= 10 * exposure.discounted().get());
}

/// Guards: a job of one file reports support when the order test passes
///   but never warns, because it has no batch rate: a transcript beside
///   the recognition that warns inside the calibrated batch abstains when
///   it is the whole job.
/// Kind: policy
/// Not a type: `BatchRate` is only built from at least two supported pairs
///   (a compile-time assertion on the rule), but that a lone pair still
///   reaches `Supported` through the order test, while an unsupported one
///   ends in `Uncalibrated`, is the flow of `assess` over real input.
/// State: [pairing-parity-batch] Assesses `own-1` alone, and the transcript
///   of `partial-6` (no shared passage) beside the recognition of `swap-7`
///   alone.
/// Concurrency: none
#[test]
fn a_single_file_job_can_be_supported_but_never_warns() {
    let fixture = fixture();
    let supported = assess([member(&fixture, "own-1")]);
    assert!(matches!(
        supported.pairs()[0].outcome(),
        PairingOutcome::Supported(_)
    ));
    // Not `swap-7` itself: alone, its transcript and its wrong recording
    // share a read passage that one recording cannot mark as common, so it
    // is supported in part (the single-file limit the book page records).
    let mismatched = Member {
        id: "mismatched".to_owned(),
        recording: "recording-x".to_owned(),
        transcript: member(&fixture, "partial-6").transcript.clone(),
        recognition: member(&fixture, "swap-7").recognition.clone(),
    };
    let swapped = assess([&mismatched]);
    assert_eq!(
        swapped.pairs()[0].outcome(),
        PairingOutcome::TooLittle(Shortfall::Uncalibrated)
    );
    for job in [supported, swapped] {
        assert!(matches!(
            job.calibration(),
            Calibration::Uncalibrated(Uncalibrated::TooFewSupported { .. })
        ));
    }
}

/// Guards: binding refuses a transcript and a recognition that name
///   different recordings and hands both back, so evidence can never
///   describe a transcript against another recording.
/// Kind: boundary
/// Not a type: the recording identities are runtime values from the job's
///   inputs; equality is checked once here, at the only constructor.
/// State: none
/// Concurrency: none
#[test]
fn binding_refuses_a_recognition_of_another_recording() {
    let words = units("one two three");
    let refused = PairingEvidence::bind(
        TranscriptWords::new("first", words.clone()),
        RecognitionWords::new("second", words),
    )
    .expect_err("different recordings cannot be bound");
    assert_eq!(*refused.transcript.recording(), "first");
    assert_eq!(*refused.recognition.recording(), "second");
}
