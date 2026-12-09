//! Admit a prepared-word replay against an earlier schema-3 donor receipt.

use std::path::{Path, PathBuf};

use batchalign_transform::asr_postprocess::{
    AsrPreparationRevision, CapturedWhisperPreparation, LexicalReplayRevision, RecognitionReviews,
};
use serde::{Deserialize, Serialize};

use crate::cache::UtteranceCache;
use crate::chat_ops::speaker::PreparedSpeakerInput;
use crate::ensure_wav::{ReplayConversion, ReplayWav};
use crate::error::ServerError;
use crate::media::probe::{MediaContainer, MediaProbe};
use crate::recipe_runner::runtime::WrittenChatFingerprints;
use crate::types::worker_v2::{
    AsrModelIdentityV2, LoadedModelV2, ObservedRevisionV2, SpeakerSegmentV2,
};

use super::donor::{AsrAudioObservation, PreparedPcmEvidence, SuppliedRecording, WhisperPcmClock};
pub(crate) use super::evidence_cache::SpeakerReplayPolicy;
use super::evidence_cache::{RetainedSpeakerWitness, SpeakerReplayQualification};

mod clock;
mod correction;
use super::{AsrResponse, SpeakerCount, SpeakerEvidenceRequest, SpeakerEvidenceTrace};
use clock::{ClockBoundSpeakerReplay, TerminalSpeakerTurnClip};
pub(crate) use clock::{ReplaySpeakerMode, TerminalTurnOrdinal};
use correction::{AdmittedCapture, LexicalCorrection};

#[derive(Deserialize)]
struct SourceReceipt {
    schema_version: u32,
    ba3_build: String,
    supplied_recording_blake3: String,
    position_units: String,
    output: WrittenChatFingerprints,
    asr: SourceRecognizer,
    asr_audio: AsrAudioObservation,
    speaker_projection: SourceProjection,
    whisper_replay: Option<serde::de::IgnoredAny>,
}

#[derive(Deserialize)]
struct SourceRecognizer {
    engine: String,
    model: AsrModelIdentityV2,
}

#[derive(Deserialize)]
struct SourceProjection {
    schema_version: u32,
    evidence: PreparedFingerprint,
}

#[derive(Deserialize)]
struct PreparedFingerprint {
    input_chunks_blake3: String,
    preparation_revision: Option<AsrPreparationRevision>,
}

#[derive(Deserialize)]
struct SpeakerDonorReceipt {
    schema_version: u32,
    supplied_recording_blake3: String,
    speaker_producer: RetainedSpeakerWitness,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum SpeakerWitnessInput {
    DonorReceipt(SpeakerDonorReceipt),
    RetainedTrace(RetainedSpeakerWitness),
}

#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum SpeakerWitnessOrigin {
    DonorReceipt { blake3: String },
    RetainedTrace { blake3: String },
}

impl SpeakerWitnessInput {
    fn admit(
        bytes: &[u8],
        recording: &SuppliedRecording,
    ) -> Result<(RetainedSpeakerWitness, SpeakerWitnessOrigin), ServerError> {
        let input = serde_json::from_slice(bytes).map_err(refuse)?;
        let blake3 = blake3::hash(bytes).to_hex().to_string();
        match input {
            Self::DonorReceipt(receipt) => {
                if receipt.schema_version != 3
                    || receipt.supplied_recording_blake3 != recording.blake3()
                {
                    return Err(refuse(
                        "speaker donor receipt does not bind the same supplied recording",
                    ));
                }
                Ok((
                    receipt.speaker_producer,
                    SpeakerWitnessOrigin::DonorReceipt { blake3 },
                ))
            }
            Self::RetainedTrace(trace) => {
                Ok((trace, SpeakerWitnessOrigin::RetainedTrace { blake3 }))
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
struct WhisperSource {
    original_ba3_build: String,
    original_donor_receipt_blake3: String,
    original_written_chat_blake3: String,
    prepared_word_input_blake3: String,
    original_preparation_revision: AsrPreparationRevision,
}

/// Attribution of a prepared-word replay. The source receipt attests its
/// producer and projection input. An approved capture can supply additional
/// lexical evidence. The historical worker request ID remains unrecorded.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub(crate) struct WhisperReplayAttribution {
    #[serde(flatten)]
    source: WhisperSource,
    speaker_witness: SpeakerWitnessOrigin,
    speaker_qualification: SpeakerReplayQualification,
    speaker_input: SpeakerInputIdentity,
    #[serde(skip_serializing_if = "Option::is_none")]
    terminal_speaker_turn_clip: Option<TerminalSpeakerTurnClip>,
    original_worker_invocation: OriginalInvocation,
    #[serde(flatten)]
    qualification: ReplayQualification,
}

/// Provenance of the exact bytes that keyed Precision-2. The outer receipt
/// already records the supplied recording and Whisper's decoded PCM.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum SpeakerInputIdentity {
    SuppliedRecording,
    ConvertedWav {
        blake3: String,
        origin: ReplayWavOrigin,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum ReplayWavOrigin {
    Regenerated,
    Retained,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "qualification", rename_all = "snake_case")]
enum ReplayQualification {
    VerifiedPreparedWords,
    ComparisonCorrectedFromCapturedResponse {
        lexical_correction: LexicalCorrection,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
enum OriginalInvocation {
    Unrecorded,
}

/// Both routes carry the historical digest into the only transition that
/// admits words for projection.
pub(crate) enum PendingWhisperInput {
    Historical(HistoricalWhisperInput),
    Correctable(CorrectableWhisperInput),
}

pub(crate) struct HistoricalWhisperInput {
    expected: blake3::Hash,
    source: WhisperReplayAttribution,
    turns: Vec<SpeakerSegmentV2>,
}

impl HistoricalWhisperInput {
    pub(crate) fn preparation_revision(&self) -> AsrPreparationRevision {
        self.source.source.original_preparation_revision
    }

    fn verify(
        self,
        input: PreparedSpeakerInput,
    ) -> Result<VerifiedHistoricalPreparation, ServerError> {
        if input.revision() != self.preparation_revision() || *input.digest() != self.expected {
            return Err(refuse(
                "prepared words, timings, or source observations differ from the original speaker input",
            ));
        }
        Ok(VerifiedHistoricalPreparation {
            input,
            evidence: self.source,
            turns: self.turns,
        })
    }

    pub(crate) fn project(
        self,
        input: PreparedSpeakerInput,
    ) -> Result<ReplayProjectionInput, ServerError> {
        let verified = self.verify(input)?;
        Ok(ReplayProjectionInput {
            input: verified.input,
            turns: verified.turns,
            evidence: verified.evidence,
        })
    }
}

/// Owns the shared lexical source prepared from the exact admitted capture.
pub(crate) struct CorrectableWhisperInput {
    historical: HistoricalWhisperInput,
    authority: AdmittedCapture,
    shared: CapturedWhisperPreparation,
    revision: LexicalReplayRevision,
}

impl CorrectableWhisperInput {
    pub(crate) fn project(self) -> Result<ReplayProjectionInput, ServerError> {
        let verified = self.historical.verify(PreparedSpeakerInput::with_revision(
            self.shared.prepare(self.revision),
            self.revision.into(),
            &RecognitionReviews::empty(),
        ))?;
        verified.correct(self.authority, self.shared)
    }
}

pub(crate) struct ReplayProjectionInput {
    pub input: PreparedSpeakerInput,
    pub turns: Vec<SpeakerSegmentV2>,
    pub evidence: WhisperReplayAttribution,
}

/// The exact historical token stream and the evidence that admitted it.
struct VerifiedHistoricalPreparation {
    input: PreparedSpeakerInput,
    evidence: WhisperReplayAttribution,
    turns: Vec<SpeakerSegmentV2>,
}

impl VerifiedHistoricalPreparation {
    fn correct(
        self,
        capture: AdmittedCapture,
        shared: CapturedWhisperPreparation,
    ) -> Result<ReplayProjectionInput, ServerError> {
        let revision = self.input.revision();
        // The earlier ellipsis change also preserves explicit trailing-off marks.
        // Keep that separate behavior out of an approved two-repair comparison.
        if revision == AsrPreparationRevision::BeforeUnicodeEllipsis
            && shared
                .source_pieces()
                .any(|piece| piece.text.as_str().contains("+..."))
        {
            return Err(refuse(
                "the captured input also exercises a separate trailing-off change",
            ));
        }
        let corrected = LexicalReplayRevision::LexicalHyphensV2;
        let mut corrected = PreparedSpeakerInput::with_revision(
            shared.prepare(corrected),
            corrected.into(),
            &RecognitionReviews::empty(),
        );
        let lexical_correction = capture.describe_correction(
            &shared,
            self.input.chunks(),
            corrected.chunks(),
            *corrected.digest(),
        )?;
        corrected.assign_written_ancestry();
        let mut evidence = self.evidence;
        evidence.qualification =
            ReplayQualification::ComparisonCorrectedFromCapturedResponse { lexical_correction };
        Ok(ReplayProjectionInput {
            input: corrected,
            turns: self.turns,
            evidence,
        })
    }
}

/// The stock Whisper checkpoint observed in the prior writer receipt.
pub(crate) struct ObservedStockWhisper(LoadedModelV2);

impl ObservedStockWhisper {
    pub(crate) fn into_model(self) -> AsrModelIdentityV2 {
        AsrModelIdentityV2::Whisper { asr: self.0 }
    }
}

/// Read bytes have been bound to a single recording and source writer receipt.
/// Its recognition still has to pass the prepared-input check.
pub(crate) struct WhisperReplayCandidate {
    recording: MatchedReplayRecording,
    source: WhisperSource,
    expected: blake3::Hash,
    correction: Option<AdmittedCapture>,
    response: AsrResponse,
    observed_model: ObservedStockWhisper,
}

/// The historical WAV is captured from a read-only source and never used
/// by reference to the caller's mutable path.
struct RetainedReplayWav(SuppliedRecording);

impl RetainedReplayWav {
    async fn admit(_conversion: ReplayConversion, path: &Path) -> Result<Self, ServerError> {
        let wav = SuppliedRecording::capture(path.to_owned())
            .await
            .map_err(refuse)?;
        let header = MediaProbe::new(wav.path().to_owned())
            .observe()
            .await
            .map_err(refuse)?;
        if header.container() != MediaContainer::Wav {
            return Err(refuse("the retained conversion is not a WAV"));
        }
        Ok(Self(wav))
    }
}

enum ReplayInferenceInput {
    Original,
    Regenerated(ReplayWav),
    Retained(RetainedReplayWav),
}

impl ReplayInferenceInput {
    fn path<'a>(&'a self, supplied: &'a SuppliedRecording) -> &'a Path {
        match self {
            Self::Original => supplied.path(),
            Self::Regenerated(wav) => wav.path(),
            Self::Retained(wav) => wav.0.path(),
        }
    }

    fn speaker_identity(&self, supplied: &SuppliedRecording) -> (String, SpeakerInputIdentity) {
        match self {
            Self::Original => (
                supplied.blake3().to_owned(),
                SpeakerInputIdentity::SuppliedRecording,
            ),
            Self::Regenerated(wav) => {
                let blake3 = wav.digest().to_hex().to_string();
                (
                    blake3.clone(),
                    SpeakerInputIdentity::ConvertedWav {
                        blake3,
                        origin: ReplayWavOrigin::Regenerated,
                    },
                )
            }
            Self::Retained(wav) => {
                let blake3 = wav.0.blake3().to_owned();
                (
                    blake3.clone(),
                    SpeakerInputIdentity::ConvertedWav {
                        blake3,
                        origin: ReplayWavOrigin::Retained,
                    },
                )
            }
        }
    }
}

/// The exact captured recording and its admitted inference input share
/// the original Whisper PCM clock. The temporary WAV is owned here.
struct MatchedReplayRecording {
    supplied: SuppliedRecording,
    inference: ReplayInferenceInput,
    audio: AsrAudioObservation,
    clock: WhisperPcmClock,
}

impl MatchedReplayRecording {
    async fn admit(
        supplied: SuppliedRecording,
        audio: AsrAudioObservation,
        retained_wav: Option<&Path>,
    ) -> Result<Self, ServerError> {
        let (expected, clock) = prepared_clock(&audio)?;
        let conversion = crate::ensure_wav::plan_replay_conversion(supplied.path())
            .await
            .map_err(refuse)?;
        let inference = match (conversion, retained_wav) {
            (None, None) => ReplayInferenceInput::Original,
            (Some(conversion), None) => {
                ReplayInferenceInput::Regenerated(conversion.regenerate().await.map_err(refuse)?)
            }
            (Some(conversion), Some(wav)) => {
                ReplayInferenceInput::Retained(RetainedReplayWav::admit(conversion, wav).await?)
            }
            (None, Some(_)) => {
                return Err(refuse(
                    "a retained intermediate WAV requires source media routed through conversion",
                ));
            }
        };
        PreparedPcmEvidence::verify_replay_clock(inference.path(&supplied), expected).await?;
        Ok(Self {
            supplied,
            inference,
            audio,
            clock,
        })
    }

    fn speaker_request(
        &self,
        count: SpeakerCount,
    ) -> Result<(SpeakerEvidenceRequest, SpeakerInputIdentity), ServerError> {
        let (digest, identity) = self.inference.speaker_identity(&self.supplied);
        let request = SpeakerEvidenceRequest::for_reprojection(
            self.inference.path(&self.supplied),
            digest,
            count.for_diarizer(),
        )
        .map_err(refuse)?;
        Ok((request, identity))
    }
}

pub(crate) struct ReplayFiles<'a> {
    pub media: PathBuf,
    pub retained_wav: Option<&'a Path>,
    pub chat: &'a Path,
    pub receipt: &'a Path,
    pub response: &'a Path,
    pub correction_authority: Option<&'a Path>,
}

/// The cache supplied exact Precision-2 turns for the admitted inference input.
pub(crate) struct WhisperReplay(WhisperReplayParts);

pub(crate) struct WhisperReplayParts {
    pub recording: SuppliedRecording,
    pub anchor: PendingWhisperInput,
    pub response: AsrResponse,
    pub observed_model: ObservedStockWhisper,
    pub audio: AsrAudioObservation,
    pub speaker: SpeakerEvidenceTrace,
    pub count: SpeakerCount,
}

impl WhisperReplay {
    pub(crate) fn into_parts(self) -> WhisperReplayParts {
        self.0
    }
}

fn refuse(reason: impl std::fmt::Display) -> ServerError {
    ServerError::Validation(format!("Whisper prepared-word replay: {reason}"))
}

async fn read_evidence(path: &Path) -> Result<Vec<u8>, ServerError> {
    tokio::fs::read(path)
        .await
        .map_err(|error| refuse(format!("{}: {error}", path.display())))
}

fn prepared_clock(
    audio: &AsrAudioObservation,
) -> Result<(&PreparedPcmEvidence, WhisperPcmClock), ServerError> {
    match audio {
        AsrAudioObservation::PreparedPcm { audio } => audio
            .whisper_clock()
            .map(|end| (audio, end))
            .ok_or_else(|| refuse("invalid prepared Whisper audio clock")),
        AsrAudioObservation::NotCollected
        | AsrAudioObservation::HostedDecodeUnobserved
        | AsrAudioObservation::WorkerDecodeUnobserved => {
            Err(refuse("missing prepared Whisper audio clock"))
        }
    }
}

impl WhisperReplayCandidate {
    pub(crate) async fn admit(files: ReplayFiles<'_>) -> Result<Self, ServerError> {
        let receipt_bytes = read_evidence(files.receipt).await?;
        let receipt: SourceReceipt = serde_json::from_slice(&receipt_bytes).map_err(refuse)?;
        if receipt.schema_version != 3
            || receipt.speaker_projection.schema_version != 2
            || receipt.position_units != "milliseconds"
            || receipt.ba3_build.is_empty()
        {
            return Err(refuse("unsupported source donor receipt or projection"));
        }
        if receipt.whisper_replay.is_some() {
            return Err(refuse(
                "use the original Whisper donor receipt for another reprojection",
            ));
        }
        let chat_bytes = read_evidence(files.chat).await?;
        let chat_digest = blake3::hash(&chat_bytes);
        if !receipt.output.admits(&chat_digest) {
            return Err(refuse("original CHAT differs from its writer receipt"));
        }
        let AsrModelIdentityV2::Whisper { asr } = &receipt.asr.model else {
            return Err(refuse("source receipt names a different recognizer model"));
        };
        if receipt.asr.engine.as_str() != "whisper"
            || asr.id.as_str() != "openai/whisper-large-v3"
            || !matches!(asr.observed, ObservedRevisionV2::Commit { .. })
        {
            return Err(refuse(
                "source receipt has no observed stock Whisper large-v3 revision",
            ));
        }
        let response_bytes = read_evidence(files.response).await?;
        let mut response: AsrResponse = serde_json::from_slice(&response_bytes).map_err(refuse)?;
        if response.model.as_ref() != Some(&receipt.asr.model)
            || response.lang.as_ref() != "eng"
            || response.source_monologues.is_some()
        {
            return Err(refuse(
                "response is incompatible with the recorded English Whisper producer",
            ));
        }
        // The prepared-input digest does not authenticate ancillary fields
        // such as seam diagnostics in the old debug dump.
        response.seam_ambiguities.clear();
        let expected =
            blake3::Hash::from_hex(&receipt.speaker_projection.evidence.input_chunks_blake3)
                .map_err(refuse)?;
        let correction = match files.correction_authority {
            Some(path) => Some(
                AdmittedCapture::admit(
                    path,
                    &chat_bytes,
                    &receipt_bytes,
                    &response_bytes,
                    expected,
                )
                .await?,
            ),
            None => None,
        };
        let receipt_digest = blake3::hash(&receipt_bytes);
        drop((chat_bytes, receipt_bytes, response_bytes));
        let recording = SuppliedRecording::capture(files.media)
            .await
            .map_err(refuse)?;
        if recording.blake3() != receipt.supplied_recording_blake3 {
            return Err(refuse("supplied media differs from the original recording"));
        }
        let recording =
            MatchedReplayRecording::admit(recording, receipt.asr_audio, files.retained_wav).await?;
        let revision = match receipt.speaker_projection.evidence.preparation_revision {
            Some(recorded) => recorded,
            None => AsrPreparationRevision::BeforeUnicodeEllipsis,
        };
        let source = WhisperSource {
            original_ba3_build: receipt.ba3_build,
            original_donor_receipt_blake3: receipt_digest.to_hex().to_string(),
            original_written_chat_blake3: chat_digest.to_hex().to_string(),
            prepared_word_input_blake3: expected.to_hex().to_string(),
            original_preparation_revision: revision,
        };
        Ok(Self {
            recording,
            expected,
            correction,
            source,
            response,
            observed_model: ObservedStockWhisper(asr.clone()),
        })
    }

    /// Obtain the original Precision-2 segments without any provider authority.
    pub(crate) async fn with_retained_speakers(
        self,
        cache: &UtteranceCache,
        speaker_witness: &Path,
        count: SpeakerCount,
        mode: ReplaySpeakerMode,
    ) -> Result<WhisperReplay, ServerError> {
        let witness_bytes = read_evidence(speaker_witness).await?;
        let (witness, witness_origin) =
            SpeakerWitnessInput::admit(&witness_bytes, &self.recording.supplied)?;
        let (request, speaker_input) = self.recording.speaker_request(count)?;
        let ClockBoundSpeakerReplay {
            turns,
            trace: speaker,
            qualification: speaker_qualification,
            terminal_clip: terminal_speaker_turn_clip,
        } = mode
            .replay(request, cache, witness, &self.recording.clock)
            .await?;
        let source = WhisperReplayAttribution {
            source: self.source,
            speaker_witness: witness_origin,
            speaker_qualification,
            speaker_input,
            terminal_speaker_turn_clip,
            original_worker_invocation: OriginalInvocation::Unrecorded,
            qualification: ReplayQualification::VerifiedPreparedWords,
        };
        let historical = HistoricalWhisperInput {
            expected: self.expected,
            source,
            turns,
        };
        let anchor = match self.correction {
            Some(authority) => {
                let revision = match historical.preparation_revision() {
                    AsrPreparationRevision::BeforeUnicodeEllipsis => {
                        LexicalReplayRevision::BeforeUnicodeEllipsis
                    }
                    AsrPreparationRevision::TypedEllipsisV1 => {
                        LexicalReplayRevision::TypedEllipsisV1
                    }
                    AsrPreparationRevision::LexicalHyphensV2
                    | AsrPreparationRevision::NumericObservationsV3
                    | AsrPreparationRevision::QuotedSentenceEndV4
                    | AsrPreparationRevision::StandaloneHyphenV5 => {
                        return Err(refuse(
                            "the historical preparation already has the lexical repairs",
                        ));
                    }
                };
                let output = super::convert_asr_response(&self.response);
                let shared = CapturedWhisperPreparation::new(&output).map_err(refuse)?;
                PendingWhisperInput::Correctable(CorrectableWhisperInput {
                    historical,
                    authority,
                    shared,
                    revision,
                })
            }
            None => PendingWhisperInput::Historical(historical),
        };
        Ok(WhisperReplay(WhisperReplayParts {
            recording: self.recording.supplied,
            anchor,
            response: self.response,
            observed_model: self.observed_model,
            audio: self.recording.audio,
            speaker,
            count,
        }))
    }
}
