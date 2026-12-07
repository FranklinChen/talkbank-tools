//! Rust-side request builders for batched text worker-protocol V2 execution.
//!
//! Text tasks are performance-sensitive because Rust pools cache misses across
//! files into one worker call. The V2 transport must preserve that property, so
//! each request builder here freezes an entire batch into one prepared-text
//! artifact and returns one typed `execute_v2` envelope.

use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::api::LanguageCode3;
use crate::chat_ops::morphosyntax_ops::{MorphosyntaxBatchItem, MwtDict, TokenizationMode};
use crate::types::worker_v2::{
    ArtifactRefV2, CorefRequestV2, ExecuteRequestV2, InferenceTaskV2, InlineJsonRefV2,
    MorphosyntaxRequestV2, TaskRequestV2, TranslateBackendV2, TranslateRequestV2, UdPiecesModelV2,
    UdPiecesRequestV2, UtsegRequestV2, WordSegmentationRequestV2, WordSegmenterV2,
    WorkerArtifactIdV2, WorkerRequestIdV2,
};
use batchalign_transform::coref::CorefBatchItem;
use batchalign_transform::translate::TranslateBatchItem;
use batchalign_transform::utseg::UtsegBatchItem;

use super::artifacts_v2::PreparedArtifactStoreV2;

/// Monotonic sequence used to make prepared-text request ids unique enough for
/// concurrent runtime use.
static TEXT_REQUEST_SEQUENCE_V2: AtomicU64 = AtomicU64::new(1);

/// Stable ids for one batched prepared-text V2 request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreparedTextRequestIdsV2 {
    /// Top-level request id for the worker envelope.
    pub request_id: WorkerRequestIdV2,
    /// Artifact id for the prepared text payload.
    pub payload_ref_id: WorkerArtifactIdV2,
}

impl PreparedTextRequestIdsV2 {
    /// Construct explicit ids for one prepared-text V2 request.
    pub fn new(
        request_id: impl Into<WorkerRequestIdV2>,
        payload_ref_id: impl Into<WorkerArtifactIdV2>,
    ) -> Self {
        Self {
            request_id: request_id.into(),
            payload_ref_id: payload_ref_id.into(),
        }
    }

    /// Construct unique-enough ids for one task-local prepared-text V2 request.
    pub fn for_task(task: &str) -> Self {
        let sequence = TEXT_REQUEST_SEQUENCE_V2.fetch_add(1, Ordering::Relaxed);
        Self::new(
            format!("{task}-v2-request-{sequence}"),
            format!("{task}-v2-payload-{sequence}"),
        )
    }
}

/// The exact morphosyntax items retained for one worker request. Both
/// storage forms serialize as the same ordered JSON array.
#[derive(Serialize)]
#[serde(untagged)]
pub(crate) enum MorphosyntaxRequestItems<'a> {
    Borrowed(Vec<&'a MorphosyntaxBatchItem>),
    Owned(Vec<MorphosyntaxBatchItem>),
}

impl MorphosyntaxRequestItems<'_> {
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Borrowed(items) => items.len(),
            Self::Owned(items) => items.len(),
        }
    }

    /// Borrow the same ordered item population as the attachment.
    pub(crate) fn iter(&self) -> impl Iterator<Item = &MorphosyntaxBatchItem> {
        let (borrowed, owned) = match self {
            Self::Borrowed(items) => (items.as_slice(), &[][..]),
            Self::Owned(items) => (&[][..], items.as_slice()),
        };
        borrowed.iter().copied().chain(owned)
    }
}

#[derive(Serialize)]
struct PreparedMorphosyntaxBatchV2<'a, 'items> {
    items: &'a MorphosyntaxRequestItems<'items>,
    #[serde(skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    mwt: &'a MwtDict,
}

/// Prepared utterance-segmentation batch payload written by Rust.
#[derive(Clone, Serialize, Deserialize)]
pub struct PreparedUtsegBatchV2 {
    /// Batched utterance payloads in worker order.
    pub items: Vec<UtsegBatchItem>,
}

/// Prepared translation batch payload written by Rust.
#[derive(Clone, Serialize, Deserialize)]
pub struct PreparedTranslateBatchV2 {
    /// Batched utterance payloads in worker order.
    pub items: Vec<TranslateBatchItem>,
}

/// Prepared coreference batch payload written by Rust.
#[derive(Clone, Serialize, Deserialize)]
pub struct PreparedCorefBatchV2 {
    /// Batched document payloads in worker order.
    pub items: Vec<CorefBatchItem>,
}

/// Errors produced while building one batched prepared-text V2 request.
#[derive(Debug, Error)]
pub enum TextRequestBuildErrorV2 {
    /// The batch size exceeded the V2 request field range.
    #[error("worker protocol V2 text batch has {count} items, which exceeds the supported range")]
    ItemCountOverflow {
        /// Number of items Rust attempted to freeze into the prepared payload.
        count: usize,
    },

    /// Prepared-text artifact creation failed.
    #[error("failed to write worker protocol V2 prepared text artifact: {0}")]
    Artifact(#[from] std::io::Error),

    /// An inline payload could not be encoded as JSON.
    #[error("failed to encode worker protocol V2 inline payload: {0}")]
    Inline(#[from] serde_json::Error),
}

/// The effective tokenization of a morphosyntax analysis, bound to the
/// language used to resolve it. A divided language's analysis preserves
/// the tokens supplied by the preceding division step.
#[derive(Clone, Copy)]
pub(crate) struct MorphosyntaxRequestMode<'language> {
    language: &'language LanguageCode3,
    tokenization: TokenizationMode,
}

impl<'language> MorphosyntaxRequestMode<'language> {
    pub(crate) fn for_language(language: &'language LanguageCode3, mode: TokenizationMode) -> Self {
        Self {
            language,
            tokenization: mode.for_analysis(language.as_ref()),
        }
    }

    pub(crate) const fn language(self) -> &'language LanguageCode3 {
        self.language
    }
}

/// Build a batched morphosyntax V2 request. Convert the effective mode to
/// the wire flag here, using the language bound to that mode.
pub(crate) fn build_morphosyntax_request_v2(
    store: &PreparedArtifactStoreV2,
    ids: &PreparedTextRequestIdsV2,
    analysis: MorphosyntaxRequestMode<'_>,
    items: &MorphosyntaxRequestItems<'_>,
    mwt: &MwtDict,
) -> Result<ExecuteRequestV2, TextRequestBuildErrorV2> {
    let count = item_count(items.len())?;
    let payload = PreparedMorphosyntaxBatchV2 { items, mwt };
    let attachment = store.write_prepared_text_json(&ids.payload_ref_id, &payload)?;
    Ok(ExecuteRequestV2 {
        request_id: ids.request_id.clone(),
        task: InferenceTaskV2::Morphosyntax,
        payload: TaskRequestV2::Morphosyntax(MorphosyntaxRequestV2 {
            lang: analysis.language().clone(),
            payload_ref_id: attachment.id.clone(),
            item_count: count,
            retokenize: match analysis.tokenization {
                TokenizationMode::Preserve => false,
                TokenizationMode::StanzaRetokenize => true,
            },
        }),
        attachments: vec![ArtifactRefV2::PreparedText(attachment)],
    })
}

/// Build a batched utterance-segmentation V2 request.
///
/// Takes the servable route, the only proof that its language is admitted
/// for the segmenter it names, and reads both from it: no caller can build a
/// Stanza request for a language the registry never admitted. The worker runs
/// that segmenter and no other.
pub(crate) fn build_utseg_request_v2(
    store: &PreparedArtifactStoreV2,
    ids: &PreparedTextRequestIdsV2,
    route: &crate::utseg_route::ServableUtsegRoute,
    items: &[UtsegBatchItem],
) -> Result<ExecuteRequestV2, TextRequestBuildErrorV2> {
    let payload = PreparedUtsegBatchV2 {
        items: items.to_vec(),
    };
    let attachment = store.write_prepared_text_json(&ids.payload_ref_id, &payload)?;
    Ok(ExecuteRequestV2 {
        request_id: ids.request_id.clone(),
        task: InferenceTaskV2::Utseg,
        payload: TaskRequestV2::Utseg(UtsegRequestV2 {
            lang: route.language().clone(),
            payload_ref_id: attachment.id.clone(),
            item_count: item_count(items.len())?,
            segmenter: route.segmenter(),
        }),
        attachments: vec![ArtifactRefV2::PreparedText(attachment)],
    })
}

/// Build a one-item translation V2 request.
///
/// Translate sends one utterance per request (see `batchalign::translate`),
/// and the item is carried inline in the envelope: a prepared-text file per
/// utterance was seven syscalls and an inode of pure waste, and the inline
/// attachment kind exists for exactly this size of payload. No store is
/// needed, so none is taken.
pub fn build_translate_request_v2(
    ids: &PreparedTextRequestIdsV2,
    source_lang: &LanguageCode3,
    target_lang: &LanguageCode3,
    engine: TranslateBackendV2,
    item: &TranslateBatchItem,
) -> Result<ExecuteRequestV2, TextRequestBuildErrorV2> {
    let payload = PreparedTranslateBatchV2 {
        items: vec![item.clone()],
    };
    let attachment = InlineJsonRefV2 {
        id: ids.payload_ref_id.clone(),
        value: serde_json::to_value(&payload)?,
    };
    Ok(ExecuteRequestV2 {
        request_id: ids.request_id.clone(),
        task: InferenceTaskV2::Translate,
        payload: TaskRequestV2::Translate(TranslateRequestV2 {
            source_lang: source_lang.clone(),
            target_lang: target_lang.clone(),
            engine,
            payload_ref_id: attachment.id.clone(),
            item_count: 1,
        }),
        attachments: vec![ArtifactRefV2::InlineJson(attachment)],
    })
}

/// The prepared batch a word-segmentation request names: one Han run per item.
///
/// Mirrors `batchalign/inference/word_segmentation.py::WordSegmentationPreparedBatchV2`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PreparedWordSegmentationBatchV2 {
    /// The runs, in the order their token lists must come back.
    pub items: Vec<String>,
}

/// Build a word-segmentation V2 request for one file's runs.
///
/// Carried inline, like translation: one transcript's runs are a few
/// kilobytes, which is what the inline attachment kind is for.
pub fn build_word_segmentation_request_v2(
    ids: &PreparedTextRequestIdsV2,
    segmenter: WordSegmenterV2,
    runs: Vec<String>,
) -> Result<ExecuteRequestV2, TextRequestBuildErrorV2> {
    let count = item_count(runs.len())?;
    let attachment = InlineJsonRefV2 {
        id: ids.payload_ref_id.clone(),
        value: serde_json::to_value(PreparedWordSegmentationBatchV2 { items: runs })?,
    };
    Ok(ExecuteRequestV2 {
        request_id: ids.request_id.clone(),
        task: InferenceTaskV2::WordSegmentation,
        payload: TaskRequestV2::WordSegmentation(WordSegmentationRequestV2 {
            segmenter,
            payload_ref_id: attachment.id.clone(),
            item_count: count,
        }),
        attachments: vec![ArtifactRefV2::InlineJson(attachment)],
    })
}

/// One utterance's words in a UD-pieces batch.
///
/// Mirrors `batchalign/inference/ud_pieces.py::UdPiecesItemV2`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PreparedUdPiecesItemV2 {
    /// The utterance's candidate words, in walk order.
    pub words: Vec<String>,
}

/// The prepared batch a UD-pieces request names: one word list per item.
///
/// Mirrors `batchalign/inference/ud_pieces.py::UdPiecesPreparedBatchV2`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PreparedUdPiecesBatchV2 {
    /// The utterances, in the order their pieces must come back.
    pub items: Vec<PreparedUdPiecesItemV2>,
}

/// Build a UD-pieces V2 request for one file's utterances.
///
/// Carried inline, like word segmentation: one transcript's words are a few
/// tens of kilobytes at most.
pub fn build_ud_pieces_request_v2(
    ids: &PreparedTextRequestIdsV2,
    model: UdPiecesModelV2,
    items: Vec<PreparedUdPiecesItemV2>,
) -> Result<ExecuteRequestV2, TextRequestBuildErrorV2> {
    let count = item_count(items.len())?;
    let attachment = InlineJsonRefV2 {
        id: ids.payload_ref_id.clone(),
        value: serde_json::to_value(PreparedUdPiecesBatchV2 { items })?,
    };
    Ok(ExecuteRequestV2 {
        request_id: ids.request_id.clone(),
        task: InferenceTaskV2::UdPieces,
        payload: TaskRequestV2::UdPieces(UdPiecesRequestV2 {
            model,
            payload_ref_id: attachment.id.clone(),
            item_count: count,
        }),
        attachments: vec![ArtifactRefV2::InlineJson(attachment)],
    })
}

/// Build a batched coreference V2 request.
pub fn build_coref_request_v2(
    store: &PreparedArtifactStoreV2,
    ids: &PreparedTextRequestIdsV2,
    lang: &LanguageCode3,
    items: &[CorefBatchItem],
) -> Result<ExecuteRequestV2, TextRequestBuildErrorV2> {
    let payload = PreparedCorefBatchV2 {
        items: items.to_vec(),
    };
    let attachment = store.write_prepared_text_json(&ids.payload_ref_id, &payload)?;
    Ok(ExecuteRequestV2 {
        request_id: ids.request_id.clone(),
        task: InferenceTaskV2::Coref,
        payload: TaskRequestV2::Coref(CorefRequestV2 {
            lang: lang.clone(),
            payload_ref_id: attachment.id.clone(),
            item_count: item_count(items.len())?,
        }),
        attachments: vec![ArtifactRefV2::PreparedText(attachment)],
    })
}

/// Convert one Rust batch length into the V2 request field range.
fn item_count(count: usize) -> Result<u32, TextRequestBuildErrorV2> {
    u32::try_from(count).map_err(|_| TextRequestBuildErrorV2::ItemCountOverflow { count })
}
