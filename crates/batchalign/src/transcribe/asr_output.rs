//! ASR response conversion and speaker-track admission.

use batchalign_transform::asr_postprocess::{
    AsrElement, AsrElementKind, AsrMonologue, AsrOutput, AsrPipelineSnapshot,
    AsrPreparationRevision, AsrRawText, AsrTextLanguage, GroupedFlatAsr,
    NormalizationChangedLength, PreparedRecognition, SeamAmbiguity, SeamTokenOutsideResponse,
    SpeakerIndex, TrackedFlatAsr, prepare_recognition, prepare_recognition_from_monologues,
};
use tracing::warn;

use super::types::{AsrResponse, AsrToken};

/// Put the response's window-seam records on the utterances built from it.
///
/// The ONE call for every path that rebuilds utterances from an
/// [`AsrResponse`]: the transcribe pipeline's post-processing stage and the
/// `eval utseg-replay` rebuild. The replay used to skip it and so compared a
/// transcript carrying seam comments against one without them, blaming
/// segmentation for a difference it did not make.
pub fn place_response_seams(
    utterances: &mut [batchalign_transform::asr_postprocess::Utterance],
    response: &AsrResponse,
) -> Result<(), batchalign_transform::asr_postprocess::UnplacedSeams> {
    batchalign_transform::asr_postprocess::place_seam_ambiguities(
        utterances,
        response.seam_ambiguities.clone(),
    )
}

enum RecognitionSource<'a> {
    Provider(&'a [AsrMonologue]),
    Flat(FlatResponse<'a>),
}

struct FlatResponse<'a> {
    tokens: &'a [AsrToken],
    seams: &'a [SeamAmbiguity],
}

impl<'a> RecognitionSource<'a> {
    fn of(response: &'a AsrResponse) -> Self {
        match response.source_monologues.as_deref() {
            Some(monologues) => Self::Provider(monologues),
            None => Self::Flat(FlatResponse {
                tokens: &response.tokens,
                seams: &response.seam_ambiguities,
            }),
        }
    }
}

impl FlatResponse<'_> {
    fn group(&self) -> GroupedFlatAsr {
        GroupedFlatAsr::from_tokens(self.tokens.iter().map(|token| {
            let speaker = admit_token_speaker(token.speaker.as_deref(), &token.text);
            let element = AsrElement {
                value: AsrRawText::new(token.text.clone()),
                ts: token.start_s,
                end_ts: token.end_s,
                kind: AsrElementKind::Text,
            };
            (speaker, element)
        }))
    }
}

/// Convert a response to owned monologues for replay or a standalone transform.
pub fn convert_asr_response(response: &AsrResponse) -> AsrOutput {
    match RecognitionSource::of(response) {
        RecognitionSource::Provider(monologues) => AsrOutput {
            monologues: monologues.to_vec(),
        },
        RecognitionSource::Flat(flat) => flat.group().into_output(),
    }
}

/// Which fresh-recognition preparation retains the observed window seams.
pub(crate) enum SeamEvidencePolicy {
    Omit,
    Retain,
}

#[derive(Debug, thiserror::Error)]
pub(crate) enum ResponsePreparationRefusal {
    #[error(transparent)]
    Seam(#[from] SeamTokenOutsideResponse),
    #[error(transparent)]
    Normalization(#[from] NormalizationChangedLength),
}

/// The prepared words and the admitted seam records from the same response.
pub(crate) struct PreparedAsrResponse {
    recognition: PreparedRecognition,
    observations: Vec<SeamAmbiguity>,
}

impl PreparedAsrResponse {
    pub(crate) fn prepare(
        response: &AsrResponse,
        language: AsrTextLanguage<'_>,
        snapshot: Option<&mut AsrPipelineSnapshot>,
        revision: AsrPreparationRevision,
        seams: SeamEvidencePolicy,
    ) -> Result<Self, ResponsePreparationRefusal> {
        let (recognition, observations) = match (RecognitionSource::of(response), seams) {
            (
                RecognitionSource::Provider(monologues),
                SeamEvidencePolicy::Omit | SeamEvidencePolicy::Retain,
            ) => (
                prepare_recognition_from_monologues(monologues, language, snapshot, revision)?,
                Vec::new(),
            ),
            (RecognitionSource::Flat(flat), SeamEvidencePolicy::Retain)
                if !flat.seams.is_empty() =>
            {
                (
                    TrackedFlatAsr::admit(flat.group(), flat.seams)?
                        .prepare(language, snapshot, revision)?,
                    flat.seams.to_vec(),
                )
            }
            (
                RecognitionSource::Flat(flat),
                SeamEvidencePolicy::Omit | SeamEvidencePolicy::Retain,
            ) => (
                prepare_recognition(&flat.group().into_output(), language, snapshot, revision)?,
                Vec::new(),
            ),
        };
        Ok(Self {
            recognition,
            observations,
        })
    }

    pub(crate) fn into_parts(self) -> (PreparedRecognition, Vec<SeamAmbiguity>) {
        (self.recognition, self.observations)
    }
}

/// The track one flat ASR token belongs to.
///
/// This is the LEGACY admission, and it is the only one left: the live worker
/// path carries a typed `SpeakerAttributionV2` and admits it in
/// `worker::asr_result_v2`. What still arrives here as a bare
/// `Option<String>` is Rev's own projection and replayed
/// `_asr_response.json` evidence, both of which number their speakers, and
/// replayed evidence carrying speaker `"0"` must keep working exactly as it
/// did.
///
/// Absence means the engine attributed nobody, which is the single track of an
/// undiarized recording. A label that is not a speaker NUMBER is reported and
/// takes the first track; it is no longer put through `rsplit('_')`, which
/// silently merged distinct labels (`A_0` and `B_0` became one speaker) and
/// read a suffix out of labels that never had that shape.
pub(super) fn admit_token_speaker(label: Option<&str>, token_text: &str) -> SpeakerIndex {
    let Some(label) = label else {
        return SpeakerIndex(0);
    };
    let trimmed = label.trim();
    match trimmed.parse::<usize>() {
        Ok(speaker) => SpeakerIndex(speaker),
        Err(_) => {
            warn!(
                speaker = %label,
                token = %token_text,
                "ASR token speaker label is not a speaker number; it cannot number a \
                 transcript tier, so this token takes the first track"
            );
            SpeakerIndex(0)
        }
    }
}
