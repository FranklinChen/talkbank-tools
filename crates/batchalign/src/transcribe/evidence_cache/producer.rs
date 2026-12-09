//! Producer observations from the correlated worker result and durable replay.

use serde::{Deserialize, Serialize};

use crate::types::worker_v2::{
    ExecuteResponseV2, SpeakerBackendV2, SpeakerInferenceEvidenceV2, SpeakerLoadedModelGraphV2,
    SpeakerProviderJobIdV2, SpeakerRuntimeV2, WorkerRequestIdV2,
};
use crate::worker::speaker_result_v2::{SpeakerResultParseError, parse_speaker_result_v2};

/// Successful speaker payload paired with the request that produced it.
pub struct SpeakerInferenceReply {
    invocation: SpeakerWorkerInvocation,
    evidence: SpeakerInferenceEvidenceV2,
}

impl SpeakerInferenceReply {
    /// Called after the transport binds the terminal response to its request.
    pub(in crate::transcribe) fn admit(
        response: ExecuteResponseV2,
        prepared_pcm: Option<super::super::donor::PreparedPcmEvidence>,
    ) -> Result<Self, SpeakerResultParseError> {
        let request_id = response.request_id().clone();
        let result = parse_speaker_result_v2(response)?;
        Ok(Self {
            invocation: SpeakerWorkerInvocation {
                request_id,
                prepared_pcm,
                server_build: crate::build_hash().to_owned(),
            },
            evidence: result.evidence,
        })
    }

    pub(super) fn into_parts(self) -> (SpeakerWorkerInvocation, SpeakerInferenceEvidenceV2) {
        (self.invocation, self.evidence)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct SpeakerWorkerInvocation {
    request_id: WorkerRequestIdV2,
    server_build: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    prepared_pcm: Option<super::super::donor::PreparedPcmEvidence>,
}

/// Evidence the adapter actually returned. Hosted job identity does not
/// identify its weights. Older local workers did not report a loaded graph.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub(super) enum ObservedSpeakerModel {
    HostedJob {
        provider_job_id: SpeakerProviderJobIdV2,
    },
    LocalGraph {
        graph: SpeakerLoadedModelGraphV2,
    },
    LocalGraphUnreported,
}

impl ObservedSpeakerModel {
    fn from_result(result: &SpeakerInferenceEvidenceV2) -> Self {
        match result {
            SpeakerInferenceEvidenceV2::PyannoteAi { job_id, .. } => Self::HostedJob {
                provider_job_id: job_id.clone(),
            },
            SpeakerInferenceEvidenceV2::Pyannote {
                loaded_graph: Some(graph),
                ..
            } => Self::LocalGraph {
                graph: graph.clone(),
            },
            SpeakerInferenceEvidenceV2::Pyannote {
                loaded_graph: None, ..
            } => Self::LocalGraphUnreported,
        }
    }

    /// The runtime that produced the evidence. A hosted job's output does not
    /// name its model; the request did, and the cache namespace derived from
    /// that request is what keeps two models' evidence apart.
    const fn runtime(&self) -> SpeakerRuntimeV2 {
        match self {
            Self::HostedJob { .. } => SpeakerRuntimeV2::PyannoteAi,
            Self::LocalGraph { .. } | Self::LocalGraphUnreported => SpeakerRuntimeV2::Pyannote,
        }
    }
}

/// Origin of reusable speaker evidence, independent of the current cache
/// decision. Only the worker result or a retained cache envelope supplies it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub(super) enum SpeakerEvidenceProducer {
    WorkerReply {
        invocation: SpeakerWorkerInvocation,
        model: ObservedSpeakerModel,
    },
    RawWithoutInvocation {
        model: ObservedSpeakerModel,
    },
    Unrecorded,
}

impl SpeakerEvidenceProducer {
    pub(super) fn from_raw(
        invocation: Option<SpeakerWorkerInvocation>,
        result: &SpeakerInferenceEvidenceV2,
    ) -> Self {
        let model = ObservedSpeakerModel::from_result(result);
        match invocation {
            Some(invocation) => Self::WorkerReply { invocation, model },
            None => Self::RawWithoutInvocation { model },
        }
    }

    pub(super) fn matches_backend(&self, backend: SpeakerBackendV2) -> bool {
        match self {
            Self::WorkerReply { model, .. } | Self::RawWithoutInvocation { model } => {
                model.runtime() == backend.runtime()
            }
            Self::Unrecorded => true,
        }
    }

    /// The hosted provider job this evidence came from, when the evidence
    /// records one: `None` for a local producer and for a derived row
    /// written before producers were recorded.
    pub(super) fn hosted_job(&self) -> Option<&SpeakerProviderJobIdV2> {
        match self {
            Self::WorkerReply { model, .. } | Self::RawWithoutInvocation { model } => match model {
                ObservedSpeakerModel::HostedJob { provider_job_id } => Some(provider_job_id),
                ObservedSpeakerModel::LocalGraph { .. }
                | ObservedSpeakerModel::LocalGraphUnreported => None,
            },
            Self::Unrecorded => None,
        }
    }
}
