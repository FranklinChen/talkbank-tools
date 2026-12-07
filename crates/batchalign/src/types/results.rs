//! Structured result types for server-side orchestrators.
//!
//! Each orchestrator returns a rich result type that includes both the
//! serialized CHAT output and any intermediate data produced during
//! processing.  The dispatch layer decides what to write to disk vs.
//! what to store in the trace cache.

use crate::chat_ops::fa::WordGapHealing;
use crate::chat_ops::morphosyntax_ops::RetokenizationInfo;
use crate::engine_reports::FaCacheNamespace;
use batchalign_transform::asr_postprocess::AsrPipelineSnapshot;

use super::traces::{
    AsrPipelineTrace, AsrTokenTrace, FaFallbackEventTrace, FaGroupTrace, FaTimelineTrace,
    FaTimingDecisionTrace, RetokenizationTrace, TimedWordTrace, TimingTrace, UtteranceTrace,
    WordTrace,
};

// ---------------------------------------------------------------------------
// Forced alignment
// ---------------------------------------------------------------------------

/// Whether a forced-alignment run read the recording.
///
/// A fact about the run that its completion account needs: an utterance whose
/// retained timing the finalizer removed as out of order is, on a run that
/// read no audio (bullets refreshed from a complete `%wor`), an utterance that
/// now needs a run WITH the recording, and the account says so by name rather
/// than describing the removal as if a measurement stood behind it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RecordingRead {
    /// Audio was opened: every untimed word was requested against it, or
    /// could have been.
    Read,
    /// No audio was opened: nothing in this run could measure a word.
    NotRead,
}

/// Couples the run's evidence to the document through its output transitions.
pub(crate) struct FaResult<O> {
    /// The CHAT document in its current phase.
    pub(crate) output: O,
    /// Evidence produced by the same run as the document.
    pub(crate) evidence: FaRunEvidence,
}

/// The run facts needed by completion and the timeline. Carries no CHAT AST.
pub(crate) struct FaRunEvidence {
    /// The configured aligner. Only recording-backed alignment has a
    /// reported engine identity or per-request evidence.
    pub(crate) engine: String,
    pub(crate) execution: FaExecutionEvidence,
    /// Decisions made while injecting and enforcing final timing invariants,
    /// typed until the trace is written ([`Self::into_timeline_trace`]).
    pub(crate) decisions: Vec<batchalign_transform::decisions::DecisionRecord>,
    /// Numeric monotonicity effects corresponding to the generic decisions.
    pub(crate) timing_decisions: Vec<FaTimingDecisionTrace>,
    /// Exact word edits made while fitting the kept input bullets.
    pub(crate) kept_word_cuts: crate::chat_ops::fa::KeptWordCuts,
    /// Boundary ancestry already bound to the final word-tier coordinates.
    pub(crate) boundary_origins: crate::chat_ops::fa::WrittenBoundaryOrigins,
    /// Gap-healing policy used for this run.
    pub(crate) gap_healing: WordGapHealing,
}

/// Execution evidence follows the chosen input route. Transcript-only
/// operations have no worker or audio facts to contribute.
pub(crate) enum FaExecutionEvidence {
    TranscriptOnly,
    WithRecording(FaRecordingEvidence),
}

pub(crate) struct FaRecordingEvidence {
    /// The admitted worker identity and namespace used for FA cache rows.
    pub(crate) cache_namespace: FaCacheNamespace,
    /// Per-group evidence paired with the request that produced it.
    pub(crate) group_evidence: Vec<FaGroupEvidence>,
    /// Engine fallback events captured during worker inference.
    pub(crate) fallback_events: Vec<FaFallbackEventTrace>,
    /// Retry observations, absent on routes that did not collect retries.
    pub(crate) supplied_retries: Option<Vec<super::traces::FaSuppliedRetryTrace>>,
    /// Source-bound recognizer observations retained for this alignment.
    pub(crate) recovery: crate::provenance::UtrContribution,
}

impl FaRecordingEvidence {
    /// A recording-backed route can complete without issuing any FA groups,
    /// while still retaining observations from earlier timing recovery.
    pub(crate) fn without_groups(
        cache_namespace: &FaCacheNamespace,
        recovery: crate::provenance::UtrContribution,
    ) -> Self {
        Self {
            cache_namespace: cache_namespace.clone(),
            group_evidence: Vec::new(),
            fallback_events: Vec::new(),
            supplied_retries: None,
            recovery,
        }
    }
}

impl FaExecutionEvidence {
    pub(crate) fn recording_without_groups(
        cache_namespace: &FaCacheNamespace,
        recovery: crate::provenance::UtrContribution,
    ) -> Self {
        Self::WithRecording(FaRecordingEvidence::without_groups(
            cache_namespace,
            recovery,
        ))
    }
}

/// One FA group inseparably paired with the evidence that produced its timing.
///
/// Each request's source and cache key live inside `group.span`, one per
/// dispatch unit, so a group's evidence is one value rather than three
/// parallel fields kept the same length by a cardinality check.
#[derive(Debug)]
pub(crate) struct FaGroupEvidence {
    pub(crate) group: FaGroupContents,
    pub(crate) pre_injection_timings: Vec<Option<TimingTrace>>,
}

/// What one FA group held and how it was executed, typed: the run's
/// completion account reads it, and its wire form ([`FaGroupTrace`]) is
/// written from it only when the timeline trace is ([`Self::into_trace`]),
/// so there is no second copy of the group's utterances to keep in step.
#[derive(Debug)]
pub(crate) struct FaGroupContents {
    pub(crate) audio_start_ms: crate::api::DurationMs,
    pub(crate) audio_end_ms: crate::api::DurationMs,
    /// The utterances the group's requests covered.
    pub(crate) utterances: Vec<talkbank_model::UtteranceIdx>,
    pub(crate) words: Vec<String>,
    pub(crate) word_ids: Vec<String>,
    pub(crate) source_windows: Option<Vec<crate::types::traces::FaSourceWindowTrace>>,
    /// How the group was executed, with each request's evidence.
    pub(crate) span: crate::types::traces::FaGroupSpanTrace,
}

impl FaGroupContents {
    /// The group's wire trace.
    fn into_trace(self) -> FaGroupTrace {
        FaGroupTrace {
            audio_start_ms: self.audio_start_ms,
            audio_end_ms: self.audio_end_ms,
            utterance_indices: self.utterances.iter().map(|idx| idx.raw()).collect(),
            words: self.words,
            word_ids: self.word_ids,
            source_windows: self.source_windows,
            span: self.span,
        }
    }
}

impl FaResult<talkbank_model::ChatFileEdit> {
    /// Pair the current CHAT draft with the execution facts it actually used.
    /// The draft is the working edit of an admitted source; the media and
    /// timing transition that completes it belongs to `FaAdmission::finish`.
    pub(crate) fn from_execution(
        chat_file: talkbank_model::ChatFileEdit,
        gap_healing: WordGapHealing,
        engine: &str,
        execution: FaExecutionEvidence,
    ) -> Self {
        Self {
            output: chat_file,
            evidence: FaRunEvidence::from_execution(gap_healing, engine, execution),
        }
    }
}

impl FaRunEvidence {
    /// Start the final evidence account with the execution already observed.
    pub(crate) fn from_execution(
        gap_healing: WordGapHealing,
        engine: &str,
        execution: FaExecutionEvidence,
    ) -> Self {
        Self {
            engine: engine.to_owned(),
            execution,
            decisions: Vec::new(),
            timing_decisions: Vec::new(),
            kept_word_cuts: Default::default(),
            boundary_origins: Default::default(),
            gap_healing,
        }
    }

    pub(crate) const fn recording(&self) -> RecordingRead {
        match self.execution {
            FaExecutionEvidence::TranscriptOnly => RecordingRead::NotRead,
            FaExecutionEvidence::WithRecording(_) => RecordingRead::Read,
        }
    }

    pub(crate) fn group_evidence(&self) -> &[FaGroupEvidence] {
        match &self.execution {
            FaExecutionEvidence::TranscriptOnly => &[],
            FaExecutionEvidence::WithRecording(recording) => &recording.group_evidence,
        }
    }
}

impl<O> FaResult<O> {
    /// Replace the document while carrying the same run evidence forward.
    pub(crate) fn try_map_output<P, E>(
        self,
        transition: impl FnOnce(O) -> Result<P, E>,
    ) -> Result<FaResult<P>, E> {
        Ok(FaResult {
            output: transition(self.output)?,
            evidence: self.evidence,
        })
    }

    /// Attach the exact decision set after it has passed through CHAT
    /// projection, for a legitimate path with no fresh FA groups.
    pub(crate) fn with_written_decisions(
        mut self,
        written: crate::chat_ops::fa::WrittenFaDecisions,
    ) -> Self {
        let retained = written.into_retained();
        self.evidence.decisions = retained.records;
        self.evidence.timing_decisions = retained
            .timing_effects
            .into_iter()
            .map(Into::into)
            .collect();
        self.evidence.kept_word_cuts = retained.kept_word_cuts;
        self.evidence.boundary_origins = retained.origins;
        self
    }
}

impl FaRunEvidence {
    #[cfg(test)]
    pub(crate) fn into_timeline_trace(self) -> FaTimelineTrace {
        self.into_timeline_and_recovery().0
    }

    /// Consume the execution evidence once, carrying its history beside the
    /// dashboard timeline to the debug writer.
    pub(crate) fn into_timeline_and_recovery(
        self,
    ) -> (FaTimelineTrace, crate::provenance::UtrContribution) {
        let (engine_version, group_evidence, fallback_events, supplied_retries, recovery) =
            match self.execution {
                FaExecutionEvidence::TranscriptOnly => (
                    None,
                    Vec::new(),
                    Vec::new(),
                    None,
                    crate::provenance::UtrContribution::NotRun,
                ),
                FaExecutionEvidence::WithRecording(recording) => (
                    Some(recording.cache_namespace.name().to_string()),
                    recording.group_evidence,
                    recording.fallback_events,
                    recording.supplied_retries,
                    recording.recovery,
                ),
            };
        let mut groups = Vec::with_capacity(group_evidence.len());
        let mut pre_injection_timings = Vec::with_capacity(group_evidence.len());
        for evidence in group_evidence {
            groups.push(evidence.group.into_trace());
            pre_injection_timings.push(evidence.pre_injection_timings);
        }
        let trace = FaTimelineTrace {
            evidence_schema_version: crate::types::traces::CURRENT_FA_EVIDENCE_SCHEMA_VERSION,
            engine: self.engine,
            engine_version,
            groups,
            pre_injection_timings,
            post_injection_timings: Vec::new(), // TODO Phase 4
            decisions: self.decisions.into_iter().map(Into::into).collect(),
            // Derived from the effects immediately above, never carried
            // beside them: one producer, so the flat section and the tagged
            // union cannot drift, and no drop can reach one without the
            // other. Present and empty when this run discarded nothing.
            dropped_word_timings: self
                .timing_decisions
                .iter()
                .flat_map(FaTimingDecisionTrace::dropped_word_timings)
                .collect(),
            timing_decisions: self.timing_decisions,
            gap_healing: format!("{:?}", self.gap_healing),
            // Post-validation is a fail-closed gate: a violating file fails
            // the command and no trace is produced for it, so there are never
            // violations to report. The wire format still declares the field,
            // and this is the one place that has to say so.
            violations: Vec::new(),
            fallback_events,
            supplied_retries,
        };
        (trace, recovery)
    }
}

// ---------------------------------------------------------------------------
// ASR pipeline trace conversion
// ---------------------------------------------------------------------------

/// Lossy conversion from the chat-ops-side per-stage snapshot to the
/// dashboard-facing `AsrPipelineTrace`.
///
/// Drops timing and structural detail not surfaced in the trace shape
/// (e.g. `AsrWord::kind`). The trace shape is the dashboard contract;
/// the snapshot is the wire-protocol-free internal capture.
pub fn snapshot_into_pipeline_trace(snapshot: AsrPipelineSnapshot) -> AsrPipelineTrace {
    AsrPipelineTrace {
        raw_tokens: snapshot
            .raw_elements
            .iter()
            .map(|e| AsrTokenTrace {
                value: e.value.as_str().to_owned(),
                ts: e.ts,
                end_ts: e.end_ts,
                token_type: format!("{:?}", e.kind).to_lowercase(),
            })
            .collect(),
        after_compound_merge: snapshot
            .after_compound_merge
            .iter()
            .map(|e| WordTrace {
                text: e.value.as_str().to_owned(),
            })
            .collect(),
        after_timing_extract: snapshot
            .after_timing_extract
            .iter()
            .map(asr_word_to_timed_trace)
            .collect(),
        after_multiword_split: snapshot
            .after_multiword_split
            .iter()
            .map(asr_word_to_timed_trace)
            .collect(),
        after_number_expand: snapshot
            .after_number_expand
            .iter()
            .map(asr_word_to_timed_trace)
            .collect(),
        after_han_script_norm: snapshot
            .after_han_script_norm
            .map(|words| words.iter().map(asr_word_to_timed_trace).collect()),
        after_word_segmentation: snapshot
            .after_word_segmentation
            .map(|words| words.iter().map(asr_word_to_timed_trace).collect()),
        after_long_turn_split: snapshot
            .after_long_turn_split
            .iter()
            .map(|chunk| chunk.iter().map(asr_word_to_timed_trace).collect())
            .collect(),
        final_utterances: snapshot
            .final_utterances
            .iter()
            .map(|u| UtteranceTrace {
                speaker: u.speaker.as_usize(),
                words: u.words.iter().map(asr_word_to_timed_trace).collect(),
                end: match &u.end {
                    batchalign_transform::asr_postprocess::UtteranceEnd::Observed(terminator) => {
                        crate::traces::UtteranceEndTrace::Observed {
                            terminator: talkbank_model::model::WriteChat::to_chat_string(
                                terminator,
                            ),
                        }
                    }
                    batchalign_transform::asr_postprocess::UtteranceEnd::Synthesized(cause) => {
                        crate::traces::UtteranceEndTrace::Synthesized { cause: *cause }
                    }
                },
            })
            .collect(),
    }
}

fn asr_word_to_timed_trace(w: &batchalign_transform::asr_postprocess::AsrWord) -> TimedWordTrace {
    TimedWordTrace {
        text: w.text.as_str().to_owned(),
        start_ms: w.start_ms,
        end_ms: w.end_ms,
    }
}

// ---------------------------------------------------------------------------
// Morphosyntax
// ---------------------------------------------------------------------------

/// Structured result from a single-file morphosyntax run.
pub struct MorphosyntaxResult {
    /// Serialized CHAT text with %mor/%gra injected.
    pub chat_text: String,
    /// Retokenization mappings (empty when retokenization is off).
    pub retokenizations: Vec<RetokenizationInfo>,
}

impl MorphosyntaxResult {
    /// Convert retokenization info into dashboard trace format.
    #[must_use]
    pub fn into_retokenization_traces(self) -> Vec<RetokenizationTrace> {
        self.retokenizations
            .into_iter()
            .map(|info| {
                let (utterance_index, original_words, stanza_tokens, mapping) =
                    info.into_debug_parts();
                RetokenizationTrace {
                    utterance_index,
                    original_words,
                    stanza_tokens,
                    mapping,
                }
            })
            .collect()
    }
}

#[cfg(test)]
mod fa_result_tests {
    use super::*;

    #[test]
    fn asr_trace_preserves_missing_and_zero_endpoints() {
        use crate::api::AudioPositionSeconds;
        use batchalign_transform::asr_postprocess::{AsrElement, AsrElementKind, AsrRawText};
        let zero = Some(AudioPositionSeconds::try_from(0.0).expect("zero is a position"));
        let snapshot = AsrPipelineSnapshot {
            raw_elements: vec![AsrElement {
                value: AsrRawText::new("hello"),
                ts: None,
                end_ts: zero,
                kind: AsrElementKind::Text,
            }],
            ..Default::default()
        };
        let trace = snapshot_into_pipeline_trace(snapshot);
        let json = serde_json::to_value(&trace).unwrap();
        assert!(json["raw_tokens"][0]["ts"].is_null());
        assert_eq!(json["raw_tokens"][0]["end_ts"], 0.0);
        let decoded: AsrPipelineTrace = serde_json::from_value(json).unwrap();
        assert_eq!(decoded.raw_tokens[0].ts, None);
        assert_eq!(decoded.raw_tokens[0].end_ts, zero);
    }
}
