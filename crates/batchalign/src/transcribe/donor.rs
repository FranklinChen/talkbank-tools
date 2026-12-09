//! Producer-owned transcription evidence, bound at primary publication.

use std::io::{self, BufRead, Read, Seek, Write};
use std::path::{Path, PathBuf};

use batchalign_transform::asr_postprocess::PreparedTokenAddress;
use batchalign_transform::build_chat::{EmittedWordAncestry, EmittedWordSource};
use serde::{Deserialize, Serialize};
use talkbank_model::alignment::helpers::{WordItem, walk_words};

use crate::chat_ops::speaker::{AdmittedSpeakerProjectionEvidence, SpeakerCoordinate};
use crate::pipeline::post_validate::ProducedOutput;
use crate::recipe_runner::runtime::{FingerprintedChat, WrittenChatFingerprints};
use crate::revai::RevAsrEvidenceTrace;

use super::evidence_cache::SpeakerEvidenceTrace;
use super::types::AsrIdentity;

mod seams;
pub(crate) use seams::PreparedWindowSeams;
use seams::WrittenWindowSeam;

/// Collection is opted into with the donor receipt. Ordinary inference
/// avoids rereading its full PCM artifact just to compute a digest.
#[derive(Debug, Clone, Copy)]
pub(crate) enum AudioEvidencePolicy {
    Skip,
    Retain,
}

impl AudioEvidencePolicy {
    pub(crate) const fn for_debug(enabled: bool) -> Self {
        if enabled { Self::Retain } else { Self::Skip }
    }

    /// Observe the PCM view of this exact prepared request while its backing
    /// artifact is still owned by the invocation. Current request builders
    /// attach precisely one recording.
    pub(crate) async fn observe_pcm(
        self,
        request: &crate::types::worker_v2::ExecuteRequestV2,
    ) -> Result<Option<PreparedPcmEvidence>, crate::error::ServerError> {
        use crate::types::worker_v2::ArtifactRefV2;

        match self {
            Self::Skip => Ok(None),
            Self::Retain => {
                let [ArtifactRefV2::PreparedAudio(prepared)] = request.attachments.as_slice()
                else {
                    return Err(crate::error::ServerError::Persistence(
                        "Expected one owned prepared PCM attachment for donor evidence".into(),
                    ));
                };
                let prepared = prepared.clone();
                crate::blocking::spawn_in_span(move || PreparedPcmEvidence::observe(&prepared))
                    .await
                    .map_err(io::Error::other)
                    .and_then(|result| result)
                    .map(Some)
                    .map_err(|error| {
                        crate::error::ServerError::Persistence(format!(
                            "Could not bind the prepared PCM used for inference: {error}"
                        ))
                    })
            }
        }
    }
}

/// Exact raw PCM view presented to a worker, with the clock used to interpret
/// its frames. Host paths are deliberately omitted.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct PreparedPcmEvidence {
    pcm_blake3: String,
    encoding: crate::types::worker_v2::PreparedAudioEncodingV2,
    channels: u16,
    sample_rate_hz: u32,
    frame_count: u64,
    byte_len: u64,
}

/// The exact end of an admitted mono 16 kHz Whisper sample clock.
pub(crate) struct WhisperPcmClock {
    frames: u64,
}

impl WhisperPcmClock {
    /// The enclosing millisecond boundary used for archived, integral offsets.
    pub(crate) fn enclosing_end_ms(&self) -> u64 {
        self.frames.div_ceil(16)
    }

    /// The last whole millisecond at or before the exact final sample end.
    pub(crate) fn in_bounds_end_ms(&self) -> u64 {
        self.frames / 16
    }
}

impl PreparedPcmEvidence {
    pub(crate) fn whisper_clock(&self) -> Option<WhisperPcmClock> {
        let frames = self.frame_count;
        if self.channels != 1
            || self.sample_rate_hz != 16_000
            || frames == 0
            || self.encoding != crate::types::worker_v2::PreparedAudioEncodingV2::PcmF32le
            || frames.checked_mul(4)? != self.byte_len
            || blake3::Hash::from_hex(&self.pcm_blake3).is_err()
        {
            return None;
        }
        Some(WhisperPcmClock { frames })
    }

    #[cfg(feature = "whisper-rs-backend")]
    pub(crate) fn from_native_mono(samples: &[f32], sample_rate_hz: u32) -> Self {
        let mut hash = blake3::Hasher::new();
        let mut buffer = Vec::with_capacity(4096 * size_of::<f32>());
        for chunk in samples.chunks(4096) {
            buffer.extend(chunk.iter().flat_map(|sample| sample.to_le_bytes()));
            hash.update(&buffer);
            buffer.clear();
        }
        Self {
            pcm_blake3: hash.finalize().to_hex().to_string(),
            encoding: crate::types::worker_v2::PreparedAudioEncodingV2::PcmF32le,
            channels: 1,
            sample_rate_hz,
            frame_count: samples.len() as u64,
            byte_len: std::mem::size_of_val(samples) as u64,
        }
    }

    /// Prepare and verify a replay's admitted inference input through the same PCM recipe
    /// used to build the stock Whisper request.
    pub(crate) async fn verify_replay_clock(
        inference_path: &Path,
        expected: &Self,
    ) -> Result<(), crate::error::ServerError> {
        let artifacts =
            crate::worker::artifacts_v2::PreparedArtifactRuntimeV2::new("reprojection_clock")
                .map_err(|error| crate::error::ServerError::Persistence(error.to_string()))?;
        let attachment = artifacts
            .store()
            .prepare_audio_file_f32le(
                &crate::types::worker_v2::WorkerArtifactIdV2::from("reprojection-clock"),
                inference_path,
            )
            .await
            .map_err(|error| crate::error::ServerError::Validation(error.to_string()))?;
        let observed = crate::blocking::spawn_in_span(move || Self::observe(&attachment))
            .await
            .map_err(io::Error::other)
            .and_then(|result| result)
            .map_err(|error| crate::error::ServerError::Persistence(error.to_string()))?;
        if &observed != expected {
            return Err(crate::error::ServerError::Validation(
                "Whisper prepared-word replay: the original PCM clock does not match the prepared inference input".into(),
            ));
        }
        Ok(())
    }

    pub(crate) fn observe(
        prepared: &crate::types::worker_v2::PreparedAudioRefV2,
    ) -> io::Result<Self> {
        let mut artifact = std::fs::File::open(&*prepared.path)?;
        artifact.seek(io::SeekFrom::Start(prepared.byte_offset.0))?;
        let mut view = artifact.take(prepared.byte_len.0);
        let mut hash = blake3::Hasher::new();
        hash.update_reader(&mut view)?;
        if view.limit() != 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "prepared PCM view is truncated",
            ));
        }
        Ok(Self {
            pcm_blake3: hash.finalize().to_hex().to_string(),
            encoding: prepared.encoding,
            channels: prepared.channels.0,
            sample_rate_hz: prepared.sample_rate_hz.0,
            frame_count: prepared.frame_count.0,
            byte_len: prepared.byte_len.0,
        })
    }
}

/// What the recognizer lets Rust attest about the exact audio clock.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub(crate) enum AsrAudioObservation {
    NotCollected,
    HostedDecodeUnobserved,
    WorkerDecodeUnobserved,
    PreparedPcm { audio: PreparedPcmEvidence },
}

/// File-backed snapshot given to preparation in place of the mutable submitted
/// path. Its digest was computed from the same bytes that entered the copy.
#[derive(Debug)]
pub(crate) struct SuppliedRecording {
    _directory: tempfile::TempDir,
    path: PathBuf,
    digest: RecordingDigest,
}

#[derive(Debug, Serialize)]
#[serde(transparent)]
struct RecordingDigest(String);

impl SuppliedRecording {
    pub(crate) fn blake3(&self) -> &str {
        &self.digest.0
    }

    pub(crate) async fn capture(source: PathBuf) -> io::Result<Self> {
        crate::blocking::spawn_in_span(move || {
            let directory = tempfile::tempdir()?;
            let basename = source.file_name().ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "recording path has no filename",
                )
            })?;
            let path = directory.path().join(basename);
            let mut input = io::BufReader::new(std::fs::File::open(source)?);
            let mut snapshot = std::fs::File::create_new(&path)?;
            let mut hash = blake3::Hasher::new();
            loop {
                let bytes = input.fill_buf()?;
                if bytes.is_empty() {
                    break;
                }
                snapshot.write_all(bytes)?;
                hash.update(bytes);
                let length = bytes.len();
                input.consume(length);
            }
            drop(snapshot);
            Ok(Self {
                _directory: directory,
                path,
                digest: RecordingDigest(hash.finalize().to_hex().to_string()),
            })
        })
        .await
        .map_err(io::Error::other)?
    }

    pub(crate) fn path(&self) -> &Path {
        &self.path
    }
}

/// A final main-tier word in the donor traversal, including words in a
/// retrace. Separators and terminators do not receive ordinals.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
struct MainWordCoordinate {
    utterance: usize,
    word: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
struct DonorWordSlot {
    #[serde(flatten)]
    coordinate: MainWordCoordinate,
    #[serde(flatten)]
    ancestry: SlotAncestry,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "correspondence", rename_all = "snake_case")]
enum SlotAncestry {
    NoCorrespondence,
    OneToOne {
        source: PreparedTokenAddress,
    },
    ManyToOne {
        sources: Box<[PreparedTokenAddress]>,
    },
}

/// The speaker written on a final main tier and the producer that selected it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
struct DonorUtteranceSpeaker {
    utterance: usize,
    speaker_code: String,
    source: UtteranceSpeakerSource,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum UtteranceSpeakerSource {
    Unobserved,
    Observed { coordinate: SpeakerCoordinate },
    Conflicting,
}

impl UtteranceSpeakerSource {
    fn observe(self, coordinate: SpeakerCoordinate) -> Self {
        match self {
            Self::Unobserved => Self::Observed { coordinate },
            Self::Observed {
                coordinate: previous,
            } if coordinate == previous => self,
            Self::Observed { .. } | Self::Conflicting => Self::Conflicting,
        }
    }
}

/// Evidence projected against the model the judged output will serialize.
/// Only publication can turn this into a digest-bound receipt.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub(crate) struct TranscribeDonorEvidence {
    asr: AsrIdentity,
    asr_audio: AsrAudioObservation,
    rev: Option<RevAsrEvidenceTrace>,
    speaker_producer: Option<SpeakerEvidenceTrace>,
    speaker_projection: Option<AdmittedSpeakerProjectionEvidence>,
    slots: Vec<DonorWordSlot>,
    utterance_speakers: Vec<DonorUtteranceSpeaker>,
    #[serde(skip_serializing_if = "Option::is_none")]
    whisper_replay: Option<super::whisper_reprojection::WhisperReplayAttribution>,
    #[serde(flatten)]
    recognition_reviews: batchalign_transform::asr_postprocess::RecognitionReviews,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    whisper_window_seams: Vec<WrittenWindowSeam>,
}

/// Producer observations carried together into slot projection.
pub(crate) struct DonorProducerEvidence {
    pub asr: AsrIdentity,
    pub asr_audio: AsrAudioObservation,
    pub rev: Option<RevAsrEvidenceTrace>,
    pub speaker_producer: Option<SpeakerEvidenceTrace>,
    pub speaker_projection: Option<AdmittedSpeakerProjectionEvidence>,
    pub whisper_replay: Option<super::whisper_reprojection::WhisperReplayAttribution>,
    pub recognition_reviews: batchalign_transform::asr_postprocess::RecognitionReviews,
    pub window_seams: Option<PreparedWindowSeams>,
}

impl TranscribeDonorEvidence {
    pub(crate) fn of_output(
        ancestry: EmittedWordAncestry,
        output: &ProducedOutput,
        producer: DonorProducerEvidence,
    ) -> Self {
        let DonorProducerEvidence {
            asr,
            asr_audio,
            rev,
            speaker_producer,
            speaker_projection,
            whisper_replay,
            recognition_reviews,
            window_seams,
        } = producer;
        let mut window_seams = window_seams.map(PreparedWindowSeams::project);
        let mut slots = Vec::new();
        let mut utterance_speakers = Vec::new();
        for (utterance, row) in output.document().utterances().enumerate() {
            let mut ordinal = 0;
            let mut source = UtteranceSpeakerSource::Unobserved;
            walk_words(&row.main.content.content, None, &mut |item| {
                let word = match item {
                    WordItem::Word(word) => word,
                    WordItem::ReplacedWord(replaced) => &replaced.word,
                    WordItem::Separator(_) => return,
                };
                let emitted = ancestry.get(word);
                if let Some(index) = emitted.and_then(EmittedWordSource::speaker) {
                    let coordinate = match &speaker_projection {
                        Some(projection) => projection.source_coordinate(index),
                        None => SpeakerCoordinate::Asr(index.as_usize()),
                    };
                    source = source.observe(coordinate);
                }
                let coordinate = MainWordCoordinate {
                    utterance,
                    word: ordinal,
                };
                let sources = emitted.map_or(&[][..], EmittedWordSource::tokens);
                if let Some(projection) = window_seams.as_mut() {
                    projection.observe(sources, coordinate);
                }
                let ancestry = match sources {
                    [] => SlotAncestry::NoCorrespondence,
                    [source] => SlotAncestry::OneToOne { source: *source },
                    sources => SlotAncestry::ManyToOne {
                        sources: sources.into(),
                    },
                };
                slots.push(DonorWordSlot {
                    coordinate,
                    ancestry,
                });
                ordinal += 1;
            });
            utterance_speakers.push(DonorUtteranceSpeaker {
                utterance,
                speaker_code: row.main.speaker.to_string(),
                source,
            });
        }
        Self {
            asr,
            asr_audio,
            rev,
            speaker_producer,
            speaker_projection,
            slots,
            utterance_speakers,
            whisper_replay,
            recognition_reviews,
            whisper_window_seams: window_seams
                .map_or_else(Vec::new, |projection| projection.finish()),
        }
    }

    pub(crate) fn bind_recording(
        self: Box<Self>,
        recording: SuppliedRecording,
        debug_dir: &Path,
    ) -> PendingDonorReceipt {
        PendingDonorReceipt {
            directory: debug_dir.to_owned(),
            recording: recording.digest,
            evidence: self,
        }
    }
}

/// The projected transcript and its captured recording are ready for writer
/// admission. The stage cannot publish a receipt independently of CHAT.
#[derive(Debug)]
pub struct PendingDonorReceipt {
    directory: PathBuf,
    recording: RecordingDigest,
    evidence: Box<TranscribeDonorEvidence>,
}

/// The only receipt that can publish: the primary writer captured a render,
/// matched its main tiers to the producer evidence and settled both outputs.
pub(crate) struct VerifiedDonorReceipt {
    directory: PathBuf,
    receipt: WrittenDonorReceipt,
}

#[derive(Serialize)]
struct WrittenDonorReceipt {
    schema_version: u32,
    ba3_build: &'static str,
    supplied_recording_blake3: RecordingDigest,
    position_units: &'static str,
    output: WrittenChatFingerprints,
    #[serde(flatten)]
    evidence: Box<TranscribeDonorEvidence>,
}

impl PendingDonorReceipt {
    pub(crate) fn verify_written(
        self,
        written: FingerprintedChat<'_>,
    ) -> io::Result<VerifiedDonorReceipt> {
        let (render, output) = written.into_parts();
        // Read only the main-tier prefixes of the serializer's exact output.
        // The producer already owns the model and word-slot projection.
        let written_codes = render.lines().filter_map(|line| {
            line.strip_prefix('*')
                .map(|tier| tier.split_once(':').map(|(code, _)| code))
        });
        let projected_codes = self
            .evidence
            .utterance_speakers
            .iter()
            .map(|row| Some(row.speaker_code.as_str()));
        if !written_codes.eq(projected_codes) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "written CHAT speaker codes differ from the donor utterance projection",
            ));
        }
        Ok(VerifiedDonorReceipt {
            directory: self.directory,
            receipt: WrittenDonorReceipt {
                schema_version: 3,
                ba3_build: crate::build_hash(),
                supplied_recording_blake3: self.recording,
                position_units: "milliseconds",
                output,
                evidence: self.evidence,
            },
        })
    }
}

impl VerifiedDonorReceipt {
    pub(crate) fn publish(self, filename: &str) -> io::Result<()> {
        let stem = crate::runner::debug_dumper::DebugDumper::evidence_stem(filename);
        std::fs::create_dir_all(&self.directory)?;
        let path = self.directory.join(format!("{stem}_transcribe_donor.json"));
        let bytes = serde_json::to_vec_pretty(&self.receipt).map_err(io::Error::other)?;
        crate::atomic_file::write_atomically(
            &path,
            &bytes,
            crate::atomic_file::Existing::Replace,
            crate::atomic_file::Audience::Owner,
        )
    }
}

#[cfg(test)]
pub(crate) mod test_support {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::AudioEvidencePolicy;
    use crate::error::ServerError;
    use crate::transcribe::{
        SpeakerEvidenceInference, SpeakerInferenceReply, VerifiedSpeakerEvidenceRun,
    };
    use crate::types::worker_v2::{
        ExecuteResponseV2, SpeakerBackendV2, SpeakerInferenceEvidenceV2, SpeakerResultV2,
        SpeakerSegmentV2, TaskResultV2,
    };
    use crate::worker::{
        artifacts_v2::PreparedArtifactRuntimeV2,
        speaker_request_v2::{
            PreparedSpeakerRequestIdsV2, SpeakerAudioBuildSourceV2, SpeakerBuildInputV2,
            build_speaker_request_v2,
        },
    };

    pub(crate) struct FixtureSpeakerInference {
        calls: AtomicUsize,
        segments: Vec<SpeakerSegmentV2>,
    }

    impl FixtureSpeakerInference {
        pub(crate) fn new(segments: Vec<SpeakerSegmentV2>) -> Self {
            Self {
                calls: AtomicUsize::new(0),
                segments,
            }
        }

        pub(crate) fn calls(&self) -> usize {
            self.calls.load(Ordering::SeqCst)
        }
    }

    #[async_trait::async_trait]
    impl SpeakerEvidenceInference for FixtureSpeakerInference {
        async fn infer(
            &self,
            run: VerifiedSpeakerEvidenceRun,
        ) -> Result<SpeakerInferenceReply, ServerError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            let (source_bytes, backend, speakers) = run.into_worker_input();
            let artifacts =
                PreparedArtifactRuntimeV2::new("donor-fixture").expect("artifact runtime");
            let request = build_speaker_request_v2(
                artifacts.store(),
                SpeakerBuildInputV2 {
                    ids: &PreparedSpeakerRequestIdsV2::fresh(),
                    audio: SpeakerAudioBuildSourceV2::Bytes(source_bytes),
                    backend,
                    speakers,
                },
            )
            .await
            .expect("prepare speaker PCM");
            let pcm = AudioEvidencePolicy::Retain.observe_pcm(&request).await?;
            let evidence = match backend {
                SpeakerBackendV2::Pyannote => SpeakerInferenceEvidenceV2::Pyannote {
                    segments: self.segments.clone(),
                    loaded_graph: None,
                },
                SpeakerBackendV2::PyannoteAiPrecision3 | SpeakerBackendV2::PyannoteAiPrecision2 => SpeakerInferenceEvidenceV2::PyannoteAi {
                    job_id: crate::types::worker_v2::SpeakerProviderJobIdV2::from("fixture-hosted-job"),
                    output: serde_json::from_value(serde_json::json!({
                        "exclusiveDiarization": self.segments.iter().map(|segment| serde_json::json!({
                            "start": segment.interval.start_ms() as f64 / 1000.0,
                            "end": segment.interval.end_ms() as f64 / 1000.0,
                            "speaker": &segment.speaker,
                        })).collect::<Vec<_>>()
                    })).expect("authored provider evidence"),
                    warning: None,
                },
            };
            let response = ExecuteResponseV2::success(
                request.request_id,
                TaskResultV2::SpeakerResult(SpeakerResultV2 { evidence }),
                crate::api::NonNegativeSeconds::ZERO,
            );
            Ok(SpeakerInferenceReply::admit(response, pcm).expect("correlated fixture reply"))
        }
    }
}
