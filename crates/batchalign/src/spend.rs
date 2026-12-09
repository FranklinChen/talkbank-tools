//! Where each engine's model runs: on this machine, or at a hosted provider
//! that bills for it.
//!
//! One table per kind of engine says where each engine's model runs: on this
//! machine ([`Placement::Local`]) or at a hosted provider
//! ([`Placement::Hosted`]), naming the provider. Every other question about
//! where a model runs is derived from these tables:
//! [`crate::worker::execute_result_v2::ModelLocality`] (which picks a
//! failure's diagnostic category) reads them, and so does the paid-work
//! count (`runner::dispatch::paid_work`), which reads them off each job's
//! dispatch plan.
//!
//! Every match below is exhaustive with no catch-all arm: a new engine or a
//! new backend does not compile until it says whether it spends money.

use crate::api::TranslationService;
use crate::transcribe::AsrBackend;
use crate::types::engines::UtrEngine;
use crate::types::worker_v2::{AsrBackendV2, SpeakerBackendV2, TranslateBackendV2};

/// Where one engine's model runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Placement<S> {
    /// On this machine, in the worker or in-process. Costs nothing per use.
    Local,
    /// At a hosted provider, which bills the configured account per use.
    Hosted(S),
}

/// A hosted speech recognizer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HostedAsr {
    /// Rev.AI, called from the server.
    RevAi,
    /// Tencent recording recognition, called from the worker.
    Tencent,
    /// Aliyun speech recognition, called from the worker.
    Aliyun,
}

impl HostedAsr {
    /// Where a worker-protocol ASR backend's model runs: the one table.
    pub(crate) const fn placement(backend: AsrBackendV2) -> Placement<Self> {
        match backend {
            AsrBackendV2::LocalWhisper
            | AsrBackendV2::WhisperHub
            | AsrBackendV2::HkFunaudio
            | AsrBackendV2::HkQwen => Placement::Local,
            AsrBackendV2::HkTencent => Placement::Hosted(Self::Tencent),
            AsrBackendV2::HkAliyun => Placement::Hosted(Self::Aliyun),
            AsrBackendV2::Revai => Placement::Hosted(Self::RevAi),
        }
    }

    /// Where a planned ASR backend's model runs. The two in-process routes
    /// name their placement here; a worker route reads the table above.
    pub(crate) const fn of_backend(backend: AsrBackend) -> Placement<Self> {
        match backend {
            AsrBackend::RustRevAi => Placement::Hosted(Self::RevAi),
            AsrBackend::RustWhisperRs => Placement::Local,
            AsrBackend::Worker(mode) => Self::placement(mode.as_v2_backend()),
        }
    }
}

/// A hosted timing-recovery recognizer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HostedUtr {
    /// Rev.AI, uploading the recording as found.
    RevAi,
    /// Tencent recording recognition, on the prepared WAV or windows of it.
    Tencent,
}

impl HostedUtr {
    /// Where a UTR engine's recognizer runs: the one table.
    pub(crate) const fn placement(engine: &UtrEngine) -> Placement<Self> {
        match engine {
            UtrEngine::Whisper => Placement::Local,
            UtrEngine::RevAi => Placement::Hosted(Self::RevAi),
            UtrEngine::HkTencent => Placement::Hosted(Self::Tencent),
        }
    }
}

impl From<HostedUtr> for HostedAsr {
    /// The same provider's recognizer: timing recovery is recognition, billed
    /// as recognition.
    fn from(utr: HostedUtr) -> Self {
        match utr {
            HostedUtr::RevAi => Self::RevAi,
            HostedUtr::Tencent => Self::Tencent,
        }
    }
}

/// A hosted speaker-diarization service.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HostedSpeaker {
    /// pyannoteAI (every model is billed by the same provider account).
    PyannoteAi,
}

impl HostedSpeaker {
    /// Where a speaker backend's model runs: the one table.
    pub(crate) const fn placement(backend: SpeakerBackendV2) -> Placement<Self> {
        match backend {
            SpeakerBackendV2::Pyannote => Placement::Local,
            SpeakerBackendV2::PyannoteAiPrecision3 | SpeakerBackendV2::PyannoteAiPrecision2 => {
                Placement::Hosted(Self::PyannoteAi)
            }
        }
    }
}

/// Where a translation backend's model runs: the one table. A hosted
/// translator is named by the wire type the notice carries.
pub(crate) const fn translation_placement(
    backend: TranslateBackendV2,
) -> Placement<TranslationService> {
    match backend {
        TranslateBackendV2::Seamless | TranslateBackendV2::Nllb => Placement::Local,
        TranslateBackendV2::Google => Placement::Hosted(TranslationService::Google),
        TranslateBackendV2::Tencent => Placement::Hosted(TranslationService::Tencent),
        TranslateBackendV2::Aliyun => Placement::Hosted(TranslationService::Aliyun),
    }
}
