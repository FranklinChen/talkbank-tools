//! Outcomes, the job's batch rate, and the job that ties them together.
//!
//! ```text
//! PairMeasurement --z >= support_z--> Support ---------------------------> Supported
//!        |                               |
//!        |                      (>= min_supported in this job)
//!        |                               v
//!        +--- otherwise ----> BatchRate::judge --both expectations >= floor--> Unsupported(SufficientExposure)
//!                                  |            \--otherwise--> TooLittle(BelowExpectation(Expectations))
//!                     (no BatchRate) +--> TooLittle(Uncalibrated)
//! ```

use std::hash::Hash;

use super::counts::{
    AnchorsPerDiscountedUnit, AnchorsPerRawUnit, AnchorsPerTestablePhrase, ExpectedAnchors,
    SupportedCount, TranscriptDeciles,
};
use super::input::{PairingEvidence, Recognition, Transcript};
use super::measure::PairMeasurement;
use super::order::{OrderEvidence, OrderScore};
use super::phrases::{PhraseIndex, PhraseReference};
use super::rule::QUALIFIED_RULE;

/// How much of the transcript a supported pairing covers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Spread {
    /// The ordered chain starts in more than `partial_spread` tenths.
    Broad(TranscriptDeciles),
    /// At most `partial_spread` tenths: the recording holds part of the
    /// conversation (a clip, an excerpt) or recognition heard only part.
    Partial(TranscriptDeciles),
}

/// Measured support: an ordered chain at or above the rule's z.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Support {
    score: OrderScore,
    spread: Spread,
}

impl Support {
    /// The order test that passed.
    #[must_use]
    pub const fn score(self) -> OrderScore {
        self.score
    }

    /// How much of the transcript the chain covers.
    #[must_use]
    pub const fn spread(self) -> Spread {
        self.spread
    }

    /// The pair's support, when its order test passes the rule.
    fn screen(measurement: &PairMeasurement) -> Option<Self> {
        match measurement.order() {
            OrderEvidence::Scored(score) if score.z() >= QUALIFIED_RULE.support_z => Some(Self {
                score,
                spread: match measurement.deciles() {
                    deciles if deciles <= QUALIFIED_RULE.partial_spread => Spread::Partial(deciles),
                    deciles => Spread::Broad(deciles),
                },
            }),
            OrderEvidence::Scored(_) | OrderEvidence::NoSpread => None,
        }
    }
}

/// Ordered anchors a correct pairing would have shown, from raw and from
/// repeat-discounted exposure. Built only by [`BatchRate::judge`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Expectations {
    raw: ExpectedAnchors,
    discounted: ExpectedAnchors,
}

impl Expectations {
    /// From raw exposure.
    #[must_use]
    pub const fn raw(self) -> ExpectedAnchors {
        self.raw
    }

    /// From repeat-discounted exposure.
    #[must_use]
    pub const fn discounted(self) -> ExpectedAnchors {
        self.discounted
    }
}

/// Proof that an unsupported pairing had enough exposure for its lack of
/// support to mean something: both expectations reached the rule's floor.
/// The field is private and [`BatchRate::judge`] is the only constructor, so
/// a warning without enough evidence cannot be built.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SufficientExposure(Expectations);

impl SufficientExposure {
    /// The expectations that passed the gate.
    #[must_use]
    pub const fn expectations(self) -> Expectations {
        self.0
    }
}

/// Why a pairing could be judged neither supported nor unsupported.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Shortfall {
    /// The job has no batch rate, so nothing says what a correct pairing
    /// would have shown (a job of one file, or too few supported pairs).
    Uncalibrated,
    /// A correct pairing would have shown too few ordered anchors to tell:
    /// little recognized speech, little distinctive content, or a
    /// recognition dominated by repetition.
    BelowExpectation(Expectations),
}

/// The outcome for one pairing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PairingOutcome {
    /// The transcript's distinctive phrases occur in the recording's
    /// recognition, in order, far beyond chance.
    Supported(Support),
    /// They do not, although a correct pairing would have shown ample
    /// evidence: the transcript may not match its recording.
    Unsupported(SufficientExposure),
    /// Too little evidence to tell.
    TooLittle(Shortfall),
}

/// What a correct pairing shows in this job: ordered anchors beyond chance
/// per opportunity, as medians over the job's own supported pairs.
///
/// Built only inside [`PairingJob::assess`] from that job's supported pairs,
/// and only when there are at least `min_supported` of them, so no value
/// exists for a job of one file.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BatchRate {
    per_testable: AnchorsPerTestablePhrase,
    per_raw: AnchorsPerRawUnit,
    per_discounted: AnchorsPerDiscountedUnit,
    supported: SupportedCount,
}

/// Why a job has no batch rate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Uncalibrated {
    /// Fewer supported pairs than the rule requires.
    TooFewSupported {
        /// Supported pairs in the job.
        found: SupportedCount,
    },
    /// No supported pair has any repeat-discounted exposure.
    NoDiscountedExposure,
}

/// Whether the job could say what a correct pairing looks like.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Calibration {
    /// It could.
    Calibrated(BatchRate),
    /// It could not, and why.
    Uncalibrated(Uncalibrated),
}

/// A job's supported pairs, admitted only when there are at least
/// `min_supported` of them (so never empty).
struct CalibrationSet<'s, 'm> {
    pairs: &'s [(Support, &'m PairMeasurement)],
}

/// Ratios observed on a calibration set, never empty.
struct Ratios(Vec<f64>);

impl<'s, 'm> CalibrationSet<'s, 'm> {
    fn admit(pairs: &'s [(Support, &'m PairMeasurement)]) -> Result<Self, SupportedCount> {
        let found = SupportedCount::new(pairs.len());
        match found >= QUALIFIED_RULE.min_supported {
            true => Ok(Self { pairs }),
            false => Err(found),
        }
    }

    /// One ratio per pair.
    fn ratios(&self, ratio: fn(&Support, &PairMeasurement) -> f64) -> Ratios {
        Ratios(self.pairs.iter().map(|(s, m)| ratio(s, m)).collect())
    }

    /// One ratio per pair that has one; none when no pair has.
    fn ratios_where(&self, ratio: fn(&Support, &PairMeasurement) -> Option<f64>) -> Option<Ratios> {
        let values: Vec<f64> = self.pairs.iter().filter_map(|(s, m)| ratio(s, m)).collect();
        (!values.is_empty()).then_some(Ratios(values))
    }
}

impl Ratios {
    /// The median as the research rule computes it: the middle value, or
    /// the mean of the two middle values.
    fn median(mut self) -> f64 {
        self.0.sort_by(f64::total_cmp);
        let middle = self.0.len() / 2;
        match self.0.len() % 2 {
            1 => self.0[middle],
            _ => (self.0[middle - 1] + self.0[middle]) / 2.0,
        }
    }
}

impl BatchRate {
    fn calibrate(supported: &[(Support, &PairMeasurement)]) -> Calibration {
        let set = match CalibrationSet::admit(supported) {
            Ok(set) => set,
            Err(found) => {
                return Calibration::Uncalibrated(Uncalibrated::TooFewSupported { found });
            }
        };
        // A supported chain has at least two shared anchors, each a testable
        // phrase starting at a recognized unit, so these denominators are
        // positive. The discounted one can be zero, and such pairs do not
        // contribute to that rate, as in the research rule.
        let per_testable = set
            .ratios(|support, m| support.score.excess() / m.testable().get() as f64)
            .median();
        let per_raw = set
            .ratios(|support, m| support.score.excess() / m.exposure().raw().get() as f64)
            .median();
        let per_discounted = set.ratios_where(|support, m| match m.exposure().discounted().get() {
            0 => None,
            units => Some(support.score.excess() / units as f64),
        });
        match per_discounted {
            Some(per_discounted) => Calibration::Calibrated(Self {
                per_testable: AnchorsPerTestablePhrase::new(per_testable),
                per_raw: AnchorsPerRawUnit::new(per_raw),
                per_discounted: AnchorsPerDiscountedUnit::new(per_discounted.median()),
                supported: SupportedCount::new(supported.len()),
            }),
            None => Calibration::Uncalibrated(Uncalibrated::NoDiscountedExposure),
        }
    }

    /// Judge a pair that was not supported: a warning only when both
    /// expectations of a correct pairing reach the floor.
    fn judge(self, measurement: &PairMeasurement) -> PairingOutcome {
        let exposure = measurement.exposure();
        let from_testable = self.per_testable.expect(measurement.testable());
        let expectations = Expectations {
            raw: from_testable.min(self.per_raw.expect(exposure.raw())),
            discounted: from_testable.min(self.per_discounted.expect(exposure.discounted())),
        };
        let floor = QUALIFIED_RULE.expected_floor;
        match expectations.raw >= floor && expectations.discounted >= floor {
            true => PairingOutcome::Unsupported(SufficientExposure(expectations)),
            false => PairingOutcome::TooLittle(Shortfall::BelowExpectation(expectations)),
        }
    }

    /// Ordered anchors beyond chance per testable transcript phrase.
    #[must_use]
    pub const fn per_testable(self) -> AnchorsPerTestablePhrase {
        self.per_testable
    }

    /// Per recognized unit.
    #[must_use]
    pub const fn per_raw(self) -> AnchorsPerRawUnit {
        self.per_raw
    }

    /// Per repeat-discounted recognition phrase.
    #[must_use]
    pub const fn per_discounted(self) -> AnchorsPerDiscountedUnit {
        self.per_discounted
    }

    /// Supported pairs the rate was calibrated on.
    #[must_use]
    pub const fn supported(self) -> SupportedCount {
        self.supported
    }
}

/// The pairs of one job, each keyed by the caller's file `F`. The phrase
/// reference and the batch rate are both taken from this job and only from
/// it.
pub struct PairingJob<F, R> {
    members: Vec<(F, PairingEvidence<R>)>,
}

/// One assessed pair.
#[derive(Debug, Clone)]
pub struct AssessedPair<F, R> {
    file: F,
    recording: R,
    measurement: PairMeasurement,
    outcome: PairingOutcome,
}

impl<F, R> AssessedPair<F, R> {
    /// The caller's file key.
    pub fn file(&self) -> &F {
        &self.file
    }

    /// The recording the pair was bound to.
    pub fn recording(&self) -> &R {
        &self.recording
    }

    /// The measurement the outcome was decided from.
    pub fn measurement(&self) -> &PairMeasurement {
        &self.measurement
    }

    /// The outcome.
    pub fn outcome(&self) -> PairingOutcome {
        self.outcome
    }

    /// The caller's file key, given back once the pair has been read.
    pub fn into_file(self) -> F {
        self.file
    }
}

/// Every pair of a job assessed, in the order given, with the job's
/// calibration.
#[derive(Debug, Clone)]
pub struct JobAssessment<F, R> {
    pairs: Vec<AssessedPair<F, R>>,
    calibration: Calibration,
}

impl<F, R> JobAssessment<F, R> {
    /// The assessed pairs, in the order the job was given.
    pub fn pairs(&self) -> &[AssessedPair<F, R>] {
        &self.pairs
    }

    /// Whether the job had a batch rate.
    pub fn calibration(&self) -> Calibration {
        self.calibration
    }

    /// The assessed pairs, owned, in the order the job was given: a caller
    /// whose file key carries what each file is answered with takes them
    /// here instead of matching pairs to answers by position.
    pub fn into_pairs(self) -> impl ExactSizeIterator<Item = AssessedPair<F, R>> {
        self.pairs.into_iter()
    }
}

impl<F, R: Eq + Hash> PairingJob<F, R> {
    /// A job of bound pairs.
    pub fn new(members: impl IntoIterator<Item = (F, PairingEvidence<R>)>) -> Self {
        Self {
            members: members.into_iter().collect(),
        }
    }

    /// Measure every pair against the job's phrase reference, screen for
    /// support, calibrate from the supported pairs, then judge the rest.
    pub fn assess(self) -> JobAssessment<F, R> {
        let measurements: Vec<PairMeasurement> = {
            let recognitions: Vec<PhraseIndex<'_, Recognition>> = self
                .members
                .iter()
                .map(|(_, evidence)| PhraseIndex::observe(evidence.recognition()))
                .collect();
            let reference = PhraseReference::observe(
                self.members
                    .iter()
                    .map(|(_, evidence)| evidence.recording())
                    .zip(&recognitions),
            );
            // Each transcript index serves one pair, so it lives only for it.
            self.members
                .iter()
                .zip(&recognitions)
                .map(|((_, evidence), recognition)| {
                    let transcript = PhraseIndex::<Transcript>::observe(evidence.transcript());
                    PairMeasurement::observe(&transcript, recognition, &reference)
                })
                .collect()
        };
        let screened: Vec<Option<Support>> = measurements.iter().map(Support::screen).collect();
        let supported: Vec<(Support, &PairMeasurement)> = screened
            .iter()
            .zip(&measurements)
            .filter_map(|(support, measurement)| Some(((*support)?, measurement)))
            .collect();
        let calibration = BatchRate::calibrate(&supported);
        let outcomes: Vec<PairingOutcome> = screened
            .iter()
            .zip(&measurements)
            .map(|(support, measurement)| match (support, calibration) {
                (Some(support), _) => PairingOutcome::Supported(*support),
                (None, Calibration::Calibrated(rate)) => rate.judge(measurement),
                (None, Calibration::Uncalibrated(_)) => {
                    PairingOutcome::TooLittle(Shortfall::Uncalibrated)
                }
            })
            .collect();
        let pairs = self
            .members
            .into_iter()
            .zip(measurements)
            .zip(outcomes)
            .map(|(((file, evidence), measurement), outcome)| AssessedPair {
                file,
                recording: evidence.into_recording(),
                measurement,
                outcome,
            })
            .collect();
        JobAssessment { pairs, calibration }
    }
}
