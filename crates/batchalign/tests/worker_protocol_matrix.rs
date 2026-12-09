// Integration test target: Cargo compiles this as a separate crate,
// so the lib's `cfg_attr(test, ...)` allow does not apply. Test code
// uses `unwrap`/`expect` by convention.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable
)]

//! Matrix tests for worker-protocol V2 fixture invariants and live boundary behavior.
//!
//! These tests complement the roundtrip drift suites by asserting properties
//! that serde/Pydantic alone cannot encode:
//!
//! - canonical request fixtures cover the current live backend matrix
//! - task/payload/backend/input invariants hold for valid fixtures
//! - intentionally invalid combinations are rejected before they reach models
//! - a real Rust->Python stdio worker roundtrip returns typed protocol errors
//!   for mismatched execute requests

use crate::common;

use batchalign::api::{LanguageCode3, WorkerLanguage};
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use batchalign::api::NumSpeakers;
use batchalign::types::worker_v2::{
    ArtifactRefV2, AsrBackendV2, AsrInputV2, AsrRequestV2, ExecuteOutcomeRef, ExecuteRequestV2,
    ExecuteResponseV2, FaBackendV2, FaTextModeV2, ForcedAlignmentRequestV2, InferenceTaskV2,
    ProtocolErrorCodeV2, ProviderDiarizationV2, ProviderMediaInputV2, SpeakerBackendV2,
    SpeakerEmbeddingOutcomeV2, SpeakerInferenceEvidenceV2, TaskRequestV2, TaskResultV2,
    WhisperObservationsV2, WorkerArtifactIdV2,
};
use serde::{Deserialize, de::DeserializeOwned};
use serde_json::Value;

/// The schema in each manifest entry controls which decoder can read it.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
enum FixtureSchema {
    HelloRequest,
    HelloResponse,
    ExecuteRequest,
    ExecuteResponse,
    ProgressEvent,
    ShutdownRequest,
}

#[derive(Debug, Deserialize)]
struct FixtureEntry {
    schema: FixtureSchema,
    file: String,
}

#[derive(Debug, Deserialize)]
struct FixtureManifest {
    fixtures: Vec<FixtureEntry>,
}

/// The typed payload still carries the name of the bytes it came from.
struct DecodedFixture<T> {
    file: String,
    value: T,
}

impl<T: DeserializeOwned> DecodedFixture<T> {
    fn read(file: String) -> Self {
        let raw = fs::read_to_string(fixture_root().join(&file))
            .unwrap_or_else(|error| panic!("read fixture {file}: {error}"));
        let value = serde_json::from_str(&raw)
            .unwrap_or_else(|error| panic!("decode fixture {file}: {error}"));
        Self { file, value }
    }
}

enum ExecuteFixtureSource {
    Request(String),
    Response(String),
}

impl FixtureManifest {
    fn read() -> Self {
        let raw = fs::read_to_string(fixture_root().join("manifest.json")).expect("read manifest");
        serde_json::from_str(&raw).expect("decode manifest")
    }

    fn into_execute_sources(self) -> impl Iterator<Item = ExecuteFixtureSource> {
        self.fixtures
            .into_iter()
            .filter_map(|entry| match entry.schema {
                FixtureSchema::ExecuteRequest => Some(ExecuteFixtureSource::Request(entry.file)),
                FixtureSchema::ExecuteResponse => Some(ExecuteFixtureSource::Response(entry.file)),
                FixtureSchema::HelloRequest
                | FixtureSchema::HelloResponse
                | FixtureSchema::ProgressEvent
                | FixtureSchema::ShutdownRequest => None,
            })
    }
}

fn fixture_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/worker_protocol_v2")
}

/// Return the payload-kind label for one typed request payload.
const fn payload_kind_name(payload: &TaskRequestV2) -> &'static str {
    match payload {
        TaskRequestV2::Asr(_) => "asr",
        TaskRequestV2::ForcedAlignment(_) => "forced_alignment",
        TaskRequestV2::Morphosyntax(_) => "morphosyntax",
        TaskRequestV2::Utseg(_) => "utseg",
        TaskRequestV2::Translate(_) => "translate",
        TaskRequestV2::Coref(_) => "coref",
        TaskRequestV2::Speaker(_) => "speaker",
        TaskRequestV2::SpeakerEmbedding(_) => "speaker_embedding",
        TaskRequestV2::Opensmile(_) => "opensmile",
        TaskRequestV2::Avqi(_) => "avqi",
        TaskRequestV2::WordSegmentation(_) => "word_segmentation",
        TaskRequestV2::UdPieces(_) => "ud_pieces",
    }
}

/// Return the expected payload-kind label for one top-level V2 task.
const fn expected_payload_kind(task: InferenceTaskV2) -> &'static str {
    match task {
        InferenceTaskV2::Asr => "asr",
        InferenceTaskV2::ForcedAlignment => "forced_alignment",
        InferenceTaskV2::Morphosyntax => "morphosyntax",
        InferenceTaskV2::Utseg => "utseg",
        InferenceTaskV2::Translate => "translate",
        InferenceTaskV2::Coref => "coref",
        InferenceTaskV2::Speaker => "speaker",
        InferenceTaskV2::SpeakerEmbedding => "speaker_embedding",
        InferenceTaskV2::Opensmile => "opensmile",
        InferenceTaskV2::Avqi => "avqi",
        InferenceTaskV2::WordSegmentation => "word_segmentation",
        InferenceTaskV2::UdPieces => "ud_pieces",
    }
}

/// Return the stable label for one ASR backend.
const fn asr_backend_label(backend: AsrBackendV2) -> &'static str {
    match backend {
        AsrBackendV2::LocalWhisper => "local_whisper",
        AsrBackendV2::WhisperHub => "whisper_hub",
        AsrBackendV2::HkTencent => "hk_tencent",
        AsrBackendV2::HkAliyun => "hk_aliyun",
        AsrBackendV2::HkFunaudio => "hk_funaudio",
        AsrBackendV2::HkQwen => "hk_qwen",
        AsrBackendV2::Revai => "revai",
    }
}

/// Return the stable label for one FA backend.
const fn fa_backend_label(backend: FaBackendV2) -> &'static str {
    match backend {
        FaBackendV2::Whisper => "whisper",
        FaBackendV2::Wave2vec => "wave2vec",
        FaBackendV2::Wav2vecCanto => "wav2vec_canto",
        FaBackendV2::Qwen3 => "qwen3",
    }
}

/// Return the stable label for one speaker backend.
/// Whether a backend must appear in a request fixture.
///
/// A TOTAL match per family, with no catch-all, so adding a backend variant
/// breaks compilation here and its author has to say which side it falls on.
/// A hand-written list of string literals cannot do that, which is how three
/// of the seven ASR backends and one of the three speaker backends came to be
/// uncovered under a comment describing exactly that defect.
enum FixtureCoverage {
    /// The V2 worker wire carries it, so a request fixture must exist.
    Required,
    /// It never reaches the Python V2 worker, so no fixture can be written.
    NotOnThisWire,
}

const fn asr_fixture_coverage(backend: AsrBackendV2) -> FixtureCoverage {
    match backend {
        AsrBackendV2::LocalWhisper
        | AsrBackendV2::WhisperHub
        | AsrBackendV2::HkTencent
        | AsrBackendV2::HkAliyun
        | AsrBackendV2::HkFunaudio
        | AsrBackendV2::HkQwen => FixtureCoverage::Required,
        // The Rust control plane owns the Rev.AI call end to end;
        // `validate_asr_request` refuses a Rev.AI request on this wire, so a
        // fixture would describe a request nobody can send.
        AsrBackendV2::Revai => FixtureCoverage::NotOnThisWire,
    }
}

const fn fa_fixture_coverage(backend: FaBackendV2) -> FixtureCoverage {
    match backend {
        FaBackendV2::Whisper
        | FaBackendV2::Wave2vec
        | FaBackendV2::Wav2vecCanto
        | FaBackendV2::Qwen3 => FixtureCoverage::Required,
    }
}

const fn speaker_fixture_coverage(backend: SpeakerBackendV2) -> FixtureCoverage {
    match backend {
        SpeakerBackendV2::PyannoteAiPrecision3
        | SpeakerBackendV2::PyannoteAiPrecision2
        | SpeakerBackendV2::Pyannote => FixtureCoverage::Required,
    }
}

const fn speaker_backend_label(backend: SpeakerBackendV2) -> &'static str {
    match backend {
        SpeakerBackendV2::PyannoteAiPrecision3 => "pyannote_ai_precision_3",
        SpeakerBackendV2::PyannoteAiPrecision2 => "pyannote_ai_precision_2",
        SpeakerBackendV2::Pyannote => "pyannote",
    }
}

/// Assert that every backend of one family that the wire can name has a
/// request fixture.
///
/// The three families ran the same nine lines, differing only in which `ALL`,
/// which coverage match, which label and which noun. The exhaustive matches
/// above are what buy the invariant, and they stay per family; this loop is
/// the part that was copied.
fn assert_every_required_backend_has_a_fixture<Backend: Copy>(
    family: &str,
    all: &[Backend],
    coverage: impl Fn(Backend) -> FixtureCoverage,
    label: impl Fn(Backend) -> &'static str,
    covered: &BTreeSet<String>,
) {
    for backend in all.iter().copied() {
        match coverage(backend) {
            FixtureCoverage::NotOnThisWire => {}
            FixtureCoverage::Required => assert!(
                covered.contains(label(backend)),
                "request fixtures should cover {family} backend {}",
                label(backend)
            ),
        }
    }
}

/// Return the stable label for one ASR input transport.
const fn asr_input_kind_name(input: &AsrInputV2) -> &'static str {
    match input {
        AsrInputV2::PreparedAudio(_) => "prepared_audio",
        AsrInputV2::ProviderMedia(_) => "provider_media",
        AsrInputV2::SubmittedJob(_) => "submitted_job",
    }
}

/// Return the stable label for one execute result kind.
const fn result_kind_name(result: &TaskResultV2) -> &'static str {
    match result {
        TaskResultV2::FaPreparation(_) => "fa_preparation",
        TaskResultV2::WhisperChunkResult(_) => "whisper_chunk_result",
        TaskResultV2::MonologueAsrResult(_) => "monologue_asr_result",
        TaskResultV2::WhisperTokenTimingResult(_) => "whisper_token_timing_result",
        TaskResultV2::IndexedWordTimingResult(_) => "indexed_word_timing_result",
        TaskResultV2::MorphosyntaxResult(_) => "morphosyntax_result",
        TaskResultV2::UtsegResult(_) => "utseg_result",
        TaskResultV2::TranslationResult(_) => "translation_result",
        TaskResultV2::CorefResult(_) => "coref_result",
        TaskResultV2::SpeakerResult(_) => "speaker_result",
        TaskResultV2::SpeakerEmbeddingResult(_) => "speaker_embedding_result",
        TaskResultV2::OpensmileResult(_) => "opensmile_result",
        TaskResultV2::AvqiResult(_) => "avqi_result",
        TaskResultV2::WordSegmentationResult(_) => "word_segmentation_result",
        TaskResultV2::UdPiecesResult(_) => "ud_pieces_result",
    }
}

/// Return the expected result kind for one canonical execute-response fixture.
fn expected_result_kind(file: &str) -> Option<&'static str> {
    match file {
        "execute_response_asr_success.json" => Some("whisper_chunk_result"),
        "execute_response_asr_monologues.json" => Some("monologue_asr_result"),
        "execute_response_fa_whisper_tokens.json" => Some("whisper_token_timing_result"),
        "execute_response_fa_indexed_timings.json" => Some("indexed_word_timing_result"),
        "execute_response_fa_prepared.json" | "execute_response_fa_preparation_refused.json" => {
            Some("fa_preparation")
        }
        "execute_response_morphosyntax_success.json" => Some("morphosyntax_result"),
        "execute_response_utseg_success.json" => Some("utseg_result"),
        "execute_response_translate_success.json" => Some("translation_result"),
        "execute_response_word_segmentation_success.json" => Some("word_segmentation_result"),
        "execute_response_ud_pieces_success.json" => Some("ud_pieces_result"),
        "execute_response_coref_success.json" => Some("coref_result"),
        "execute_response_protocol_error.json" => None,
        "execute_response_speaker_segments.json" => Some("speaker_result"),
        "execute_response_speaker_embedding_spans.json" => Some("speaker_embedding_result"),
        "execute_response_opensmile_success.json" => Some("opensmile_result"),
        "execute_response_avqi_success.json" => Some("avqi_result"),
        other => panic!("missing expected result-kind mapping for {other}"),
    }
}

/// Return the stable id of one attachment descriptor.
const fn attachment_id(attachment: &ArtifactRefV2) -> &WorkerArtifactIdV2 {
    match attachment {
        ArtifactRefV2::PreparedAudio(value) => &value.id,
        ArtifactRefV2::PreparedText(value) => &value.id,
        ArtifactRefV2::InlineJson(value) => &value.id,
    }
}

/// Return the stable kind label of one attachment descriptor.
const fn attachment_kind_name(attachment: &ArtifactRefV2) -> &'static str {
    match attachment {
        ArtifactRefV2::PreparedAudio(_) => "prepared_audio",
        ArtifactRefV2::PreparedText(_) => "prepared_text",
        ArtifactRefV2::InlineJson(_) => "inline_json",
    }
}

/// Return the attachment with the requested id if present.
fn attachment_by_id<'a>(
    attachments: &'a [ArtifactRefV2],
    artifact_id: &WorkerArtifactIdV2,
) -> Option<&'a ArtifactRefV2> {
    attachments
        .iter()
        .find(|attachment| attachment_id(attachment) == artifact_id)
}

/// Require that one request attachment exists and has the expected kind.
fn require_attachment_kind(
    request: &ExecuteRequestV2,
    artifact_id: &WorkerArtifactIdV2,
    expected_kind: &'static str,
) -> Result<(), String> {
    let Some(attachment) = attachment_by_id(&request.attachments, artifact_id) else {
        return Err(format!("missing attachment {artifact_id}"));
    };
    let actual_kind = attachment_kind_name(attachment);
    if actual_kind != expected_kind {
        return Err(format!(
            "attachment {artifact_id} had kind {actual_kind}, expected {expected_kind}"
        ));
    }
    Ok(())
}

/// The frame count of one prepared-audio attachment.
///
/// The only thing on the wire that relates a frame index to a particular
/// decode, which is why the span-containment check above has to come through
/// here rather than comparing two integers the request happens to carry.
fn prepared_audio_frame_count(
    request: &ExecuteRequestV2,
    artifact_id: &WorkerArtifactIdV2,
) -> Result<u64, String> {
    let Some(attachment) = attachment_by_id(&request.attachments, artifact_id) else {
        return Err(format!("missing attachment {artifact_id}"));
    };
    match attachment {
        ArtifactRefV2::PreparedAudio(audio) => Ok(audio.frame_count.0),
        other => Err(format!(
            "attachment {artifact_id} had kind {}, expected prepared_audio",
            attachment_kind_name(other)
        )),
    }
}

/// Require that one request attachment exists and carries JSON data.
fn require_json_attachment<'a>(
    request: &'a ExecuteRequestV2,
    artifact_id: &WorkerArtifactIdV2,
) -> Result<Option<&'a Value>, String> {
    let Some(attachment) = attachment_by_id(&request.attachments, artifact_id) else {
        return Err(format!("missing attachment {artifact_id}"));
    };
    match attachment {
        ArtifactRefV2::PreparedText(_) => Ok(None),
        ArtifactRefV2::InlineJson(value) => Ok(Some(&value.value)),
        ArtifactRefV2::PreparedAudio(_) => Err(format!(
            "attachment {artifact_id} had kind prepared_audio, expected prepared_text or inline_json"
        )),
    }
}

/// Require that one inline JSON field exists and is an array.
fn require_array_field<'a>(
    value: &'a Value,
    field: &'static str,
) -> Result<&'a Vec<Value>, String> {
    value
        .get(field)
        .and_then(Value::as_array)
        .ok_or_else(|| format!("forced-alignment inline JSON missing array field {field}"))
}

/// Require that all values in one JSON array are strings.
fn require_string_array(values: &[Value], field: &'static str) -> Result<(), String> {
    if values.iter().all(Value::is_string) {
        Ok(())
    } else {
        Err(format!(
            "forced-alignment inline JSON field {field} must be a string array"
        ))
    }
}

/// Require that all values in one JSON array are unsigned integers.
fn require_u64_array(values: &[Value], field: &'static str) -> Result<(), String> {
    if values.iter().all(|value| value.as_u64().is_some()) {
        Ok(())
    } else {
        Err(format!(
            "forced-alignment inline JSON field {field} must be a u64 array"
        ))
    }
}

/// Validate the FA inline JSON fallback shape used by canonical fixtures.
fn validate_forced_alignment_inline_json(value: &Value) -> Result<(), String> {
    let words = require_array_field(value, "words")?;
    require_string_array(words, "words")?;
    let expected_len = words.len();

    let word_ids = require_array_field(value, "word_ids")?;
    require_string_array(word_ids, "word_ids")?;
    if word_ids.len() != expected_len {
        return Err(format!(
            "forced-alignment inline JSON field word_ids had length {}, expected {expected_len}",
            word_ids.len()
        ));
    }

    let utterance_indices = require_array_field(value, "word_utterance_indices")?;
    require_u64_array(utterance_indices, "word_utterance_indices")?;
    if utterance_indices.len() != expected_len {
        return Err(format!(
            "forced-alignment inline JSON field word_utterance_indices had length {}, expected {expected_len}",
            utterance_indices.len()
        ));
    }

    let word_indices = require_array_field(value, "word_utterance_word_indices")?;
    require_u64_array(word_indices, "word_utterance_word_indices")?;
    if word_indices.len() != expected_len {
        return Err(format!(
            "forced-alignment inline JSON field word_utterance_word_indices had length {}, expected {expected_len}",
            word_indices.len()
        ));
    }

    Ok(())
}

/// Validate live-boundary invariants for one typed execute request.
fn validate_execute_request_invariants(request: &ExecuteRequestV2) -> Result<(), String> {
    let mut attachment_ids = BTreeSet::new();
    for attachment in &request.attachments {
        let inserted = attachment_ids.insert(attachment_id(attachment).to_string());
        if !inserted {
            return Err(format!(
                "duplicate attachment id {} in request {}",
                attachment_id(attachment),
                request.request_id
            ));
        }
    }

    if payload_kind_name(&request.payload) != expected_payload_kind(request.task) {
        return Err(format!(
            "task {} expected payload kind {}, got {}",
            expected_payload_kind(request.task),
            expected_payload_kind(request.task),
            payload_kind_name(&request.payload)
        ));
    }

    match &request.payload {
        TaskRequestV2::Asr(asr_request) => validate_asr_request(request, asr_request),
        TaskRequestV2::ForcedAlignment(fa_request) => {
            validate_forced_alignment_request(request, fa_request)
        }
        TaskRequestV2::Morphosyntax(morphosyntax_request) => {
            require_json_attachment(request, &morphosyntax_request.payload_ref_id)?;
            Ok(())
        }
        TaskRequestV2::Utseg(utseg_request) => {
            require_json_attachment(request, &utseg_request.payload_ref_id)?;
            Ok(())
        }
        TaskRequestV2::Translate(translate_request) => {
            require_json_attachment(request, &translate_request.payload_ref_id)?;
            Ok(())
        }
        TaskRequestV2::WordSegmentation(segmentation_request) => {
            require_json_attachment(request, &segmentation_request.payload_ref_id)?;
            Ok(())
        }
        TaskRequestV2::UdPieces(pieces_request) => {
            require_json_attachment(request, &pieces_request.payload_ref_id)?;
            Ok(())
        }
        TaskRequestV2::Coref(coref_request) => {
            require_json_attachment(request, &coref_request.payload_ref_id)?;
            Ok(())
        }
        TaskRequestV2::Speaker(speaker_request) => {
            let audio_ref_id = match &speaker_request.input {
                batchalign::types::worker_v2::SpeakerInputV2::PreparedAudio(value) => {
                    &value.audio_ref_id
                }
            };
            require_attachment_kind(request, audio_ref_id, "prepared_audio")?;
            match speaker_request.backend {
                SpeakerBackendV2::PyannoteAiPrecision3
                | SpeakerBackendV2::PyannoteAiPrecision2
                | SpeakerBackendV2::Pyannote => Ok(()),
            }
        }
        TaskRequestV2::SpeakerEmbedding(embedding_request) => {
            require_attachment_kind(request, &embedding_request.audio_ref_id, "prepared_audio")?;
            // Two invariants the schema cannot state: a request that asks
            // about nothing is a request nobody meant to send, and a span
            // whose end does not follow its start names no audio. Both would
            // otherwise reach the worker and come back as an empty answer that
            // reads like a measurement.
            if embedding_request.spans.is_empty() {
                return Err("speaker embedding request must name at least one span".into());
            }
            for span in &embedding_request.spans {
                if span.end_frame.0 <= span.start_frame.0 {
                    return Err(format!(
                        "speaker embedding span {} covers no frames",
                        span.span_id
                    ));
                }
            }
            // Every span must lie inside the attachment it indexes. Nothing on
            // the wire relates a frame index to a particular decode, so this
            // is the one place the pairing can be checked at all.
            let frames = prepared_audio_frame_count(request, &embedding_request.audio_ref_id)?;
            for span in &embedding_request.spans {
                if span.end_frame.0 > frames {
                    return Err(format!(
                        "speaker embedding span {} ends at frame {} but the prepared audio holds {frames}",
                        span.span_id, span.end_frame.0
                    ));
                }
            }
            Ok(())
        }
        TaskRequestV2::Opensmile(opensmile_request) => {
            require_attachment_kind(request, &opensmile_request.audio_ref_id, "prepared_audio")
        }
        TaskRequestV2::Avqi(avqi_request) => {
            require_attachment_kind(request, &avqi_request.cs_audio_ref_id, "prepared_audio")?;
            require_attachment_kind(request, &avqi_request.sv_audio_ref_id, "prepared_audio")?;
            if avqi_request.cs_audio_ref_id == avqi_request.sv_audio_ref_id {
                return Err("avqi request reused the same audio ref for cs and sv payloads".into());
            }
            Ok(())
        }
    }
}

/// Validate live-boundary invariants for one typed ASR request.
fn validate_asr_request(
    request: &ExecuteRequestV2,
    asr_request: &AsrRequestV2,
) -> Result<(), String> {
    match (&asr_request.backend, &asr_request.input) {
        (
            AsrBackendV2::LocalWhisper | AsrBackendV2::WhisperHub,
            AsrInputV2::PreparedAudio(input),
        ) => require_attachment_kind(request, &input.audio_ref_id, "prepared_audio"),
        (AsrBackendV2::LocalWhisper | AsrBackendV2::WhisperHub, other) => Err(format!(
            "ASR backend {} requires prepared_audio input, got {}",
            asr_backend_label(asr_request.backend),
            asr_input_kind_name(other)
        )),
        (AsrBackendV2::HkTencent, AsrInputV2::ProviderMedia(_))
        | (AsrBackendV2::HkAliyun, AsrInputV2::ProviderMedia(_))
        | (AsrBackendV2::HkFunaudio, AsrInputV2::ProviderMedia(_))
        | (AsrBackendV2::HkQwen, AsrInputV2::ProviderMedia(_)) => Ok(()),
        (AsrBackendV2::HkTencent, other)
        | (AsrBackendV2::HkAliyun, other)
        | (AsrBackendV2::HkFunaudio, other)
        | (AsrBackendV2::HkQwen, other) => Err(format!(
            "ASR backend {} requires provider_media input, got {}",
            asr_backend_label(asr_request.backend),
            asr_input_kind_name(other)
        )),
        (AsrBackendV2::Revai, _) => Err(
            "Rev.AI requests are handled by the Rust control plane, not the Python V2 worker"
                .into(),
        ),
    }
}

/// Validate live-boundary invariants for one typed forced-alignment request.
fn validate_forced_alignment_request(
    request: &ExecuteRequestV2,
    fa_request: &ForcedAlignmentRequestV2,
) -> Result<(), String> {
    if let Some(inline_value) = require_json_attachment(request, &fa_request.payload_ref_id)? {
        validate_forced_alignment_inline_json(inline_value)?;
    }
    require_attachment_kind(request, &fa_request.audio_ref_id, "prepared_audio")?;

    match (fa_request.backend, fa_request.text_mode) {
        (FaBackendV2::Whisper, FaTextModeV2::SpaceJoined)
        | (FaBackendV2::Wave2vec, FaTextModeV2::SpaceJoined)
        // Qwen3 is handed the word list and rebuilds its own transcript, so
        // like wave2vec it never reads this text; space_joined is what the
        // builder emits and the only shape accepted here.
        | (FaBackendV2::Qwen3, FaTextModeV2::SpaceJoined)
        | (FaBackendV2::Wav2vecCanto, FaTextModeV2::CharJoined) => Ok(()),
        // `--pauses` on the onset-only decoder: one token per character, so
        // onsets land inside words. Only Whisper reads this text at all.
        (FaBackendV2::Whisper, FaTextModeV2::CharSpaced) => Ok(()),
        (FaBackendV2::Whisper, FaTextModeV2::CharJoined) => {
            Err("forced-alignment backend whisper requires space_joined or char_spaced text".into())
        }
        (FaBackendV2::Wave2vec, FaTextModeV2::CharJoined | FaTextModeV2::CharSpaced) => {
            Err("forced-alignment backend wave2vec requires space_joined text".into())
        }
        (FaBackendV2::Wav2vecCanto, FaTextModeV2::SpaceJoined | FaTextModeV2::CharSpaced) => {
            Err("forced-alignment backend wav2vec_canto requires char_joined text".into())
        }
        (FaBackendV2::Qwen3, FaTextModeV2::CharJoined | FaTextModeV2::CharSpaced) => {
            Err("forced-alignment backend qwen3 requires space_joined text".into())
        }
    }
}

/// Validate live-boundary invariants for one typed execute response.
fn validate_execute_response_invariants(
    file: &str,
    response: &ExecuteResponseV2,
) -> Result<(), String> {
    // The outcome/result pairing itself is now structural: a success fixture
    // with no result, or an error fixture carrying one, fails DESERIALIZATION
    // in `load_execute_response`, so those two arms stopped being writable
    // here. What remains are the invariants the schema alone cannot encode.
    match response.read() {
        ExecuteOutcomeRef::Success(result) => {
            if response.elapsed().get() <= 0.0 {
                return Err(format!(
                    "success response fixture {file} must record elapsed_s > 0"
                ));
            }
            let expected_kind = expected_result_kind(file)
                .expect("successful response fixtures should declare an expected result kind");
            let actual_kind = result_kind_name(result);
            if actual_kind != expected_kind {
                return Err(format!(
                    "response fixture {file} had result kind {actual_kind}, expected {expected_kind}"
                ));
            }
            validate_task_result_shape(result)
        }
        ExecuteOutcomeRef::Failed { message, .. } => {
            if message.trim().is_empty() {
                return Err(format!(
                    "error response fixture {file} had an empty message"
                ));
            }
            if expected_result_kind(file).is_some() {
                return Err(format!(
                    "error response fixture {file} unexpectedly declared a success result kind"
                ));
            }
            Ok(())
        }
    }
}

/// Validate result-shape invariants that the Rust schema alone cannot encode.
fn validate_task_result_shape(result: &TaskResultV2) -> Result<(), String> {
    match result {
        // Closed preparation variants and positive quantities are admitted
        // by their types. Input binding belongs to the request/reply edge.
        TaskResultV2::FaPreparation(_) => Ok(()),
        TaskResultV2::WhisperChunkResult(value) => {
            // Chunk ORDER is not a wire invariant: seams overlap and chunks
            // arrive inverted from every producer, and the consumer settles
            // them (`batchalign::worker::chunk_spans`). A fixture recorded
            // from a real seam must be admitted here.
            let empty = match &value.chunks {
                WhisperObservationsV2::Monolithic(spans) => {
                    if value.text.trim().is_empty() {
                        return Err("whisper chunk result text must not be empty".into());
                    }
                    spans.is_empty()
                }
                WhisperObservationsV2::Windows(windows) => windows
                    .windows()
                    .iter()
                    .all(|window| window.spans.is_empty()),
            };
            if empty {
                return Err("whisper chunk result must contain at least one chunk".into());
            }
            Ok(())
        }
        TaskResultV2::MonologueAsrResult(value) => {
            if value.monologues.is_empty() {
                return Err("monologue ASR result must contain at least one monologue".into());
            }
            if value
                .monologues
                .iter()
                .flat_map(|monologue| monologue.elements.iter())
                .any(|element| element.value.trim().is_empty())
            {
                return Err("monologue ASR result contained an empty element value".into());
            }
            Ok(())
        }
        TaskResultV2::WhisperTokenTimingResult(value) => {
            if value.tokens.is_empty() {
                return Err("whisper token timing result must contain at least one token".into());
            }
            // Each onset is a finite, non-negative position by type (the
            // fixture would not have deserialized otherwise); what the type
            // cannot hold is their order.
            for (index, pair) in value.tokens.windows(2).enumerate() {
                if pair[1].time_s < pair[0].time_s {
                    return Err(format!("whisper token {} regressed in time", index + 1));
                }
            }
            Ok(())
        }
        TaskResultV2::IndexedWordTimingResult(value) => {
            if value.indexed_timings.is_empty() {
                return Err("indexed timing result must contain at least one slot".into());
            }
            for (index, timing) in value.indexed_timings.iter().enumerate() {
                if let Some(timing) = timing
                    && timing.end_ms < timing.start_ms
                {
                    return Err(format!("indexed timing {index} ended before it started"));
                }
            }
            Ok(())
        }
        TaskResultV2::MorphosyntaxResult(value) => {
            // Every item is a tagged outcome (analyzed, no words, or failed),
            // so "neither data nor an error" is not representable.
            if value.items.is_empty() {
                return Err("morphosyntax result must contain at least one item".into());
            }
            Ok(())
        }
        TaskResultV2::UtsegResult(value) => {
            // Every item is a tagged outcome (boundary model, unattributed,
            // constituency trees, or failed), so "neither data nor an error"
            // is not representable.
            if value.items.is_empty() {
                return Err("utseg result must contain at least one item".into());
            }
            Ok(())
        }
        TaskResultV2::TranslationResult(value) => {
            // Every item is a tagged outcome (translated, blank input, or
            // failed), so "neither text nor an error" is not representable.
            if value.items.is_empty() {
                return Err("translation result must contain at least one item".into());
            }
            Ok(())
        }
        TaskResultV2::WordSegmentationResult(value) => {
            // One token list per run sent; a run is never empty, so neither
            // is its list. Whether the tokens re-spell the run is checked by
            // `SegmentationPlan::apply`, which holds the runs.
            if value.items.is_empty() || value.items.iter().any(Vec::is_empty) {
                return Err(
                    "word segmentation result must hold a non-empty token list per run".into(),
                );
            }
            Ok(())
        }
        TaskResultV2::UdPiecesResult(value) => {
            // One piece list per utterance sent; an utterance sent has at
            // least one word, so its list is never empty. Whether the pieces
            // re-spell the words is checked where the words are held.
            if value.items.is_empty() || value.items.iter().any(Vec::is_empty) {
                return Err("UD pieces result must hold a non-empty piece list per item".into());
            }
            Ok(())
        }
        TaskResultV2::CorefResult(value) => {
            // Every item is a tagged outcome (resolved, no sentences, or
            // failed), so "neither annotations nor an error" is not
            // representable.
            if value.items.is_empty() {
                return Err("coref result must contain at least one item".into());
            }
            Ok(())
        }
        TaskResultV2::SpeakerResult(value) => {
            let segments = match &value.evidence {
                SpeakerInferenceEvidenceV2::PyannoteAi { output, .. } => output
                    .get("exclusiveDiarization")
                    .or_else(|| output.get("diarization"))
                    .and_then(Value::as_array)
                    .ok_or_else(|| {
                        "pyannoteAI speaker result must retain provider segments".to_owned()
                    })?
                    .iter()
                    .map(|raw| {
                        let start_ms = raw.get("start")?.as_f64()? * 1000.0;
                        let end_ms = raw.get("end")?.as_f64()? * 1000.0;
                        Some((start_ms, end_ms))
                    })
                    .collect::<Option<Vec<_>>>()
                    .ok_or_else(|| "pyannoteAI speaker segments must have timings".to_owned())?,
                SpeakerInferenceEvidenceV2::Pyannote { segments, .. } => segments
                    .iter()
                    .map(|segment| {
                        (
                            segment.interval.start_ms() as f64,
                            segment.interval.end_ms() as f64,
                        )
                    })
                    .collect(),
            };
            if segments.is_empty() {
                return Err("speaker result must contain at least one segment".into());
            }
            for (index, (start_ms, end_ms)) in segments.iter().enumerate() {
                if end_ms < start_ms {
                    return Err(format!("speaker segment {index} ended before it started"));
                }
            }
            Ok(())
        }
        TaskResultV2::SpeakerEmbeddingResult(value) => {
            // Two shape invariants the Rust schema cannot state, and both are
            // the difference between a measurement and something that reads
            // like one.
            for span in &value.spans {
                match &span.outcome {
                    SpeakerEmbeddingOutcomeV2::Embedded { vector } => {
                        // The declared width is the loaded model's own
                        // dimension. A vector of some other length means two
                        // models answered one request, and no similarity
                        // between them would mean anything.
                        if vector.len() as u32 != value.dimension {
                            return Err(format!(
                                "speaker embedding span {} has {} components, and the response                                  declares {}",
                                span.span_id,
                                vector.len(),
                                value.dimension
                            ));
                        }
                        // The pinned model returns an all-NaN vector for input
                        // below its minimum length. On the wire that is
                        // indistinguishable from a measurement by shape alone,
                        // which is precisely why it is checked here.
                        if let Some(index) =
                            vector.iter().position(|component| !component.is_finite())
                        {
                            return Err(format!(
                                "speaker embedding span {} has a non-finite component at {index}",
                                span.span_id
                            ));
                        }
                    }
                    SpeakerEmbeddingOutcomeV2::TooShort { frame_count } => {
                        if frame_count.0 >= value.minimum_frames.0 {
                            return Err(format!(
                                "speaker embedding span {} was refused as too short at {} frames,                                  which is not below the declared minimum {}",
                                span.span_id, frame_count.0, value.minimum_frames.0
                            ));
                        }
                    }
                }
            }
            Ok(())
        }
        TaskResultV2::OpensmileResult(value) => {
            if value.success && value.rows.is_empty() {
                return Err("successful openSMILE result must contain at least one row".into());
            }
            if value.audio_file.trim().is_empty() {
                return Err("openSMILE result must echo a non-empty audio label".into());
            }
            Ok(())
        }
        TaskResultV2::AvqiResult(value) => {
            if value.cs_file.trim().is_empty() || value.sv_file.trim().is_empty() {
                return Err("avqi result must echo both audio labels".into());
            }
            if !value.avqi.is_finite()
                || !value.cpps.is_finite()
                || !value.hnr.is_finite()
                || !value.shimmer_local.is_finite()
                || !value.shimmer_local_db.is_finite()
                || !value.slope.is_finite()
                || !value.tilt.is_finite()
            {
                return Err("avqi result contained a non-finite metric".into());
            }
            Ok(())
        }
    }
}

/// Require a Python interpreter for real Rust->Python worker tests.
/// Build one intentionally mismatched execute request that should fail before
/// any model host is required.
fn mismatched_execute_request(request_id: &str, task: InferenceTaskV2) -> ExecuteRequestV2 {
    ExecuteRequestV2 {
        request_id: request_id.into(),
        task,
        payload: TaskRequestV2::Asr(AsrRequestV2 {
            lang: WorkerLanguage::from(LanguageCode3::yue()),
            backend: AsrBackendV2::HkTencent,
            models: batchalign::types::worker_v2::AsrRequestedModelsV2::Tencent {
                engine_model_type: batchalign::types::worker_v2::RequestedModelV2 {
                    id: batchalign::types::worker_v2::ModelIdV2::from_static("tencent-asr"),
                    revision:
                        batchalign::types::worker_v2::RequestedRevisionV2::ProviderParameter {
                            parameter:
                                batchalign::types::worker_v2::ProviderParameterV2::from_static(
                                    "16k_zh_en_2.0",
                                ),
                        },
                },
            },
            input: AsrInputV2::ProviderMedia(ProviderMediaInputV2 {
                media_path: "/tmp/mismatched-provider.wav".into(),
                diarization: ProviderDiarizationV2::for_backend(
                    AsrBackendV2::HkTencent,
                    NumSpeakers(2),
                ),
            }),
            extras: std::collections::BTreeMap::new(),
            decode_budget_seconds: None,
        }),
        attachments: vec![],
    }
}

/// Guards: The manifest covers each required live backend and successful
/// result shape, and its execute fixtures preserve their attachment semantics.
/// Kind: wire
/// Not a type: External manifest rows and fixture bytes can omit a supported
/// backend or name the wrong attachment, despite a structurally valid decoder.
/// State: Read the versioned JSON manifest once and decode each fixture once.
/// Concurrency: The manifest and all decoded values belong to this test.
#[test]
fn worker_protocol_v2_manifest_covers_live_requests_and_responses() {
    let mut asr_backends = BTreeSet::new();
    let mut fa_backends = BTreeSet::new();
    let mut speaker_backends = BTreeSet::new();
    let mut result_kinds = BTreeSet::new();

    for fixture in FixtureManifest::read().into_execute_sources() {
        match fixture {
            ExecuteFixtureSource::Request(file) => {
                let DecodedFixture {
                    file,
                    value: request,
                } = DecodedFixture::<ExecuteRequestV2>::read(file);
                validate_execute_request_invariants(&request)
                    .unwrap_or_else(|error| panic!("request fixture {file} failed: {error}"));
                match request.payload {
                    TaskRequestV2::Asr(value) => {
                        asr_backends.insert(asr_backend_label(value.backend).to_string());
                    }
                    TaskRequestV2::ForcedAlignment(value) => {
                        fa_backends.insert(fa_backend_label(value.backend).to_string());
                    }
                    TaskRequestV2::Speaker(value) => {
                        speaker_backends.insert(speaker_backend_label(value.backend).to_string());
                    }
                    TaskRequestV2::Morphosyntax(_)
                    | TaskRequestV2::Utseg(_)
                    | TaskRequestV2::Translate(_)
                    | TaskRequestV2::WordSegmentation(_)
                    | TaskRequestV2::UdPieces(_)
                    | TaskRequestV2::Coref(_)
                    | TaskRequestV2::SpeakerEmbedding(_)
                    | TaskRequestV2::Opensmile(_)
                    | TaskRequestV2::Avqi(_) => {}
                }
            }
            ExecuteFixtureSource::Response(file) => {
                let DecodedFixture {
                    file,
                    value: response,
                } = DecodedFixture::<ExecuteResponseV2>::read(file);
                validate_execute_response_invariants(&file, &response)
                    .unwrap_or_else(|error| panic!("response fixture {file} failed: {error}"));
                if let ExecuteOutcomeRef::Success(result) = response.read() {
                    result_kinds.insert(result_kind_name(result).to_string());
                }
            }
        }
    }

    assert_every_required_backend_has_a_fixture(
        "ASR",
        &AsrBackendV2::ALL,
        asr_fixture_coverage,
        asr_backend_label,
        &asr_backends,
    );
    // EVERY backend the wire can name, so adding one to `FaBackendV2` without
    // a fixture fails here instead of passing silently. That is what happened
    // to `qwen3`: this list was three literals and the set only had to CONTAIN
    // them, so a fourth backend, its two refusal arms in
    // `validate_forced_alignment_request`, and four regenerated schemas all
    // went unwitnessed.
    assert_every_required_backend_has_a_fixture(
        "forced-alignment",
        &FaBackendV2::ALL,
        fa_fixture_coverage,
        fa_backend_label,
        &fa_backends,
    );
    assert_every_required_backend_has_a_fixture(
        "speaker",
        &SpeakerBackendV2::ALL,
        speaker_fixture_coverage,
        speaker_backend_label,
        &speaker_backends,
    );

    for result_kind in [
        "whisper_chunk_result",
        "monologue_asr_result",
        "whisper_token_timing_result",
        "indexed_word_timing_result",
        "morphosyntax_result",
        "utseg_result",
        "translation_result",
        "coref_result",
        "speaker_result",
        "opensmile_result",
        "avqi_result",
    ] {
        assert!(
            result_kinds.contains(result_kind),
            "response fixtures should cover result kind {result_kind}"
        );
    }
}

/// Guards: Fixture validation rejects unsupported backend/transport and
/// backend/text pairs, and an FA payload missing its utterance-index field.
/// Kind: wire
/// Not a type: A peer can independently choose valid wire discriminants and
/// provide opaque JSON values that fail the backend or attachment contract.
/// State: Three checked-in sources decoded in memory and deliberately corrupted.
/// Concurrency: Each mutation owns its decoded value.
#[test]
fn worker_protocol_v2_request_invariants_reject_invalid_live_combinations() {
    let mut invalid_asr_transport =
        DecodedFixture::<ExecuteRequestV2>::read("execute_request_asr_prepared_audio.json".into())
            .value;
    let TaskRequestV2::Asr(asr_request) = &mut invalid_asr_transport.payload else {
        panic!("asr fixture should deserialize as an ASR request");
    };
    asr_request.input = AsrInputV2::ProviderMedia(ProviderMediaInputV2 {
        media_path: "/tmp/provider.wav".into(),
        diarization: ProviderDiarizationV2::for_backend(AsrBackendV2::HkTencent, NumSpeakers(2)),
    });
    let error = validate_execute_request_invariants(&invalid_asr_transport)
        .expect_err("local whisper with provider_media should fail");
    assert!(error.contains("local_whisper requires prepared_audio"));

    let mut invalid_fa_text_mode = DecodedFixture::<ExecuteRequestV2>::read(
        "execute_request_fa_wave2vec_prepared_audio.json".into(),
    )
    .value;
    let TaskRequestV2::ForcedAlignment(fa_request) = &mut invalid_fa_text_mode.payload else {
        panic!("forced-alignment fixture should deserialize as an FA request");
    };
    fa_request.text_mode = FaTextModeV2::CharJoined;
    let error = validate_execute_request_invariants(&invalid_fa_text_mode)
        .expect_err("wave2vec with char_joined text should fail");
    assert!(error.contains("wave2vec requires space_joined"));

    let mut invalid_fa_inline_json =
        DecodedFixture::<ExecuteRequestV2>::read("execute_request_fa_prepared_audio.json".into())
            .value;
    let TaskRequestV2::ForcedAlignment(fa_request) = &invalid_fa_inline_json.payload else {
        panic!("forced-alignment fixture should deserialize as an FA request");
    };
    let Some(ArtifactRefV2::InlineJson(inline_json)) = invalid_fa_inline_json
        .attachments
        .iter_mut()
        .find(|attachment| attachment_id(attachment) == &fa_request.payload_ref_id)
    else {
        panic!("forced-alignment fixture should use inline_json payload");
    };
    inline_json
        .value
        .as_object_mut()
        .expect("inline JSON payload should be an object")
        .remove("word_utterance_indices");
    let error = validate_execute_request_invariants(&invalid_fa_inline_json)
        .expect_err("incomplete forced-alignment inline JSON should fail");
    assert!(error.contains("word_utterance_indices"));
}

/// Guards: Python's real execute boundary returns the original request ID and a
/// typed `InvalidPayload` response for mismatched task and payload bytes.
/// Kind: contract
/// Not a type: Rust deliberately forwards malformed protocol inputs for native
/// validation, and the independently implemented Python decoder can reject differently.
/// State: an echo worker subprocess exercises real loading and Rust/Python JSON lines.
/// Concurrency: the shared worker pool grants this test an exclusive configured lease.
#[tokio::test]
async fn worker_execute_v2_returns_typed_invalid_payload_for_mismatched_task_matrix() {
    let mut lease = common::echo_worker::EchoWorker::Profile
        .checkout()
        .await
        .expect("checkout failed");

    for (request_id, task) in [
        (
            "req-v2-mismatch-morphosyntax",
            InferenceTaskV2::Morphosyntax,
        ),
        ("req-v2-mismatch-speaker", InferenceTaskV2::Speaker),
        ("req-v2-mismatch-fa", InferenceTaskV2::ForcedAlignment),
    ] {
        let request = mismatched_execute_request(request_id, task);
        let batchalign::worker::pool::DispatchPreparation::Ready(ready) =
            batchalign::worker::pool::DispatchPreparation::begin(&request)
                .expect("malformed task pairs reach native validation unchanged")
        else {
            panic!("a mismatched task must not become a valid FA preparation")
        };
        let response = lease
            .execute_v2(ready)
            .await
            .expect("worker should return a typed invalid-payload response");

        assert_eq!(&**response.request_id(), request_id);
        match response.read() {
            ExecuteOutcomeRef::Failed { code, message } => {
                assert_eq!(code, ProtocolErrorCodeV2::InvalidPayload);
                assert!(
                    !message.trim().is_empty(),
                    "invalid payload responses should carry an error message"
                );
            }
            other => panic!("expected invalid-payload response, got {other:?}"),
        }
    }
}
