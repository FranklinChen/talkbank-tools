//! Admit a speaker projection against the verified Whisper sample clock.

use std::num::ParseIntError;
use std::str::FromStr;

use batchalign_types::interval::AdmittedInterval;
use serde::Serialize;

use super::refuse;
use crate::cache::UtteranceCache;
use crate::error::ServerError;
use crate::transcribe::SpeakerEvidenceTrace;
use crate::transcribe::donor::WhisperPcmClock;
use crate::transcribe::evidence_cache::{
    RetainedSpeakerWitness, SpeakerEvidenceRequest, SpeakerReplayPolicy,
    SpeakerReplayQualification, SpeakerSegmentsDigest,
};
use crate::types::worker_v2::SpeakerSegmentV2;

/// A zero-based ordinal in the original normalized turn population.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(transparent)]
pub(crate) struct TerminalTurnOrdinal(usize);

impl FromStr for TerminalTurnOrdinal {
    type Err = ParseIntError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        value.parse().map(Self)
    }
}

enum ReplaySpeakerAuthority {
    ProducerWitnessed,
    LegacyComparison,
    ClipLegacyTerminal(TerminalTurnOrdinal),
}

/// A clock adjustment is available only under explicit legacy comparison.
pub(crate) struct ReplaySpeakerMode(ReplaySpeakerAuthority);

impl ReplaySpeakerMode {
    pub(crate) fn admit(
        evidence: SpeakerReplayPolicy,
        clip: Option<TerminalTurnOrdinal>,
    ) -> Result<Self, ServerError> {
        let authority = match (evidence, clip) {
            (SpeakerReplayPolicy::ProducerWitnessed, None) => {
                ReplaySpeakerAuthority::ProducerWitnessed
            }
            (SpeakerReplayPolicy::ProducerWitnessed, Some(_)) => {
                return Err(refuse(
                    "clipping an archived turn requires comparison-only legacy turns",
                ));
            }
            (SpeakerReplayPolicy::LegacyComparison, None) => {
                ReplaySpeakerAuthority::LegacyComparison
            }
            (SpeakerReplayPolicy::LegacyComparison, Some(ordinal)) => {
                ReplaySpeakerAuthority::ClipLegacyTerminal(ordinal)
            }
        };
        Ok(Self(authority))
    }

    fn evidence(&self) -> SpeakerReplayPolicy {
        match self.0 {
            ReplaySpeakerAuthority::ProducerWitnessed => SpeakerReplayPolicy::ProducerWitnessed,
            ReplaySpeakerAuthority::LegacyComparison
            | ReplaySpeakerAuthority::ClipLegacyTerminal(_) => {
                SpeakerReplayPolicy::LegacyComparison
            }
        }
    }

    pub(super) async fn replay(
        self,
        request: SpeakerEvidenceRequest,
        cache: &UtteranceCache,
        witness: RetainedSpeakerWitness,
        clock: &WhisperPcmClock,
    ) -> Result<ClockBoundSpeakerReplay, ServerError> {
        let (mut turns, trace, qualification) = request
            .replay(cache, witness, self.evidence())
            .await
            .map_err(refuse)?
            .into_parts();
        let enclosing_end = clock.enclosing_end_ms();
        let outside = |segment: &SpeakerSegmentV2| {
            segment.interval.start_millis() >= enclosing_end
                || segment.interval.end_millis() > enclosing_end
        };
        let terminal_clip = match self.0 {
            ReplaySpeakerAuthority::ProducerWitnessed
            | ReplaySpeakerAuthority::LegacyComparison => {
                if turns.is_empty() || turns.iter().any(outside) {
                    return Err(refuse(
                        "retained speaker turns are empty or outside the prepared audio clock",
                    ));
                }
                None
            }
            ReplaySpeakerAuthority::ClipLegacyTerminal(ordinal) => {
                let Some((terminal, earlier)) = turns.split_last_mut() else {
                    return Err(refuse("no archived speaker turn to clip"));
                };
                if ordinal.0 != earlier.len() || earlier.iter().any(outside) {
                    return Err(refuse("only the named terminal overrun may be clipped"));
                }
                let original = terminal.interval;
                let end = clock.in_bounds_end_ms();
                if original.end_millis() <= enclosing_end || original.start_millis() >= end {
                    return Err(refuse(
                        "the named turn must overrun the clock and retain a positive in-bounds interval",
                    ));
                }
                let projected =
                    AdmittedInterval::admit_unsigned_millis(original.start_millis(), end)
                        .map_err(refuse)?;
                terminal.interval = projected;
                Some(TerminalSpeakerTurnClip {
                    ordinal,
                    original,
                    projected,
                    archived_segments_blake3: trace.normalized_segments_digest().clone(),
                    projected_segments_blake3: SpeakerSegmentsDigest::from_segments(&turns),
                })
            }
        };
        Ok(ClockBoundSpeakerReplay {
            turns,
            trace,
            qualification,
            terminal_clip,
        })
    }
}

/// One admitted projection adjustment. The original producer trace stays
/// intact and continues to describe the untouched archived turns.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub(super) struct TerminalSpeakerTurnClip {
    ordinal: TerminalTurnOrdinal,
    original: AdmittedInterval,
    projected: AdmittedInterval,
    archived_segments_blake3: SpeakerSegmentsDigest,
    projected_segments_blake3: SpeakerSegmentsDigest,
}

pub(super) struct ClockBoundSpeakerReplay {
    pub(super) turns: Vec<SpeakerSegmentV2>,
    pub(super) trace: SpeakerEvidenceTrace,
    pub(super) qualification: SpeakerReplayQualification,
    pub(super) terminal_clip: Option<TerminalSpeakerTurnClip>,
}
