//! Particle division before analysis, for `--retokenize` on a language with a
//! dividing model (Japanese).
//!
//! The collected utterances of such a language are sent to the dividing
//! model in one request per model; each utterance's flat pieces come back,
//! and `batchalign_transform::retokenize::divide_utterance` cuts its words
//! by their typed content. Words that cannot be divided keep their existing
//! boundaries and still reach analysis. The report records what changed and
//! why any attempted division was withheld.

use std::collections::HashSet;

use batchalign_transform::morphosyntax::{CollectedUtterance, UtteranceAddress};
use batchalign_transform::retokenize::{
    Division, DivisionCandidates, DivisionWithheld, UdPiece, divide_utterance,
};

use crate::api::{LanguageCode3, UtteranceCount};
use crate::chat_ops::ChatFile;
use crate::chat_ops::morphosyntax_ops::TokenizationMode;
use crate::error::ServerError;
use crate::execution::morphotag::progress::BackendProgressPort;
use crate::infer_retry::{Cancellation, dispatch_execute_v2_with_retry_and_progress};
use crate::morphosyntax::ChunkProgressBridge;
use crate::runner::util::batch_progress::BatchChunkIndex;
use crate::types::worker_v2::UdPiecesModelV2;
use crate::worker::execute_result_v2::ModelLocality;
use crate::worker::pool::WorkerPool;
use crate::worker::text_request_v2::{
    PreparedTextRequestIdsV2, PreparedUdPiecesItemV2, build_ud_pieces_request_v2,
};
use crate::worker::text_result_v2::parse_ud_pieces_result_v2;

/// The effects of division on collected morphology and on the written CHAT.
#[derive(Debug, Default)]
pub(super) struct DivisionReport {
    pub(super) rewritten: HashSet<UtteranceAddress>,
    pub(super) primary: crate::morphosyntax::report::PrimaryReport,
}

/// One utterance to divide: where it is, and the words its request item sends.
struct Target {
    address: UtteranceAddress,
    candidates: DivisionCandidates,
}

/// Divide every collected utterance whose language `tokenization` divides.
///
/// # Errors
///
/// A [`ServerError`] when the request cannot be built or the worker fails;
/// localized division refusals preserve the affected words for analysis.
pub(super) async fn divide_collected(
    chat: &mut ChatFile,
    items: &[CollectedUtterance],
    tokenization: TokenizationMode,
    pool: &WorkerPool,
    progress: Option<&BackendProgressPort>,
    cancellation: Cancellation<'_>,
) -> Result<DivisionReport, ServerError> {
    let mut report = DivisionReport::default();
    let progress = progress.map(BackendProgressPort::for_division);
    // Only one model exists today; grouping by model keeps one request per
    // model when another joins.
    for model in UdPiecesModelV2::ALL {
        let mut targets = Vec::new();
        let mut language = None;
        for collected in items {
            let code = collected.item().lang.as_str();
            if tokenization.divides(code) != Some(model) {
                continue;
            }
            match DivisionCandidates::of(utterance_at(chat, collected.address())?) {
                Ok(candidates) if candidates.is_empty() => {}
                Ok(candidates) => {
                    language.get_or_insert_with(|| code.to_string());
                    targets.push(Target {
                        address: collected.address(),
                        candidates,
                    });
                }
                Err(refusal) => report
                    .primary
                    .record_division(collected.address(), Division::Withheld(refusal)),
            }
        }
        let Some(language) = language else {
            continue;
        };
        let lang = LanguageCode3::try_new(&language).map_err(|error| {
            ServerError::Validation(format!("particle division language {language:?}: {error}"))
        })?;
        let pieces = request_pieces(
            pool,
            &lang,
            model,
            &targets,
            progress.as_ref(),
            cancellation,
        )
        .await?;
        for (target, pieces) in targets.into_iter().zip(pieces) {
            let admitted: Result<Vec<UdPiece>, _> = pieces
                .into_iter()
                .map(|piece| UdPiece::admit(piece.text, &piece.upos, piece.xpos))
                .collect();
            let outcome = match admitted {
                Ok(pieces) => divide_utterance(utterance_at_mut(chat, target.address)?, pieces),
                Err(unknown) => Division::Withheld(DivisionWithheld::from(unknown)),
            };
            if matches!(outcome, Division::Divided { .. }) {
                report.rewritten.insert(target.address);
            }
            report.primary.record_division(target.address, outcome);
        }
    }
    Ok(report)
}

/// Send one model's request and return each target's flat pieces, in order.
async fn request_pieces(
    pool: &WorkerPool,
    lang: &LanguageCode3,
    model: UdPiecesModelV2,
    targets: &[Target],
    progress: Option<&BackendProgressPort>,
    cancellation: Cancellation<'_>,
) -> Result<Vec<Vec<crate::types::worker_v2::UdPieceV2>>, ServerError> {
    let items = targets
        .iter()
        .map(|target| PreparedUdPiecesItemV2 {
            words: target.candidates.words().to_vec(),
        })
        .collect();
    let request = build_ud_pieces_request_v2(
        &PreparedTextRequestIdsV2::for_task("ud_pieces"),
        model,
        items,
    )
    .map_err(|error| ServerError::Validation(format!("UD pieces request: {error}")))?;
    tracing::info!(
        utterances = targets.len(),
        model = model.as_wire_str(),
        "Dividing words at particles before analysis"
    );
    let group_progress = progress
        .and_then(|port| port.declare_batch([(lang, UtteranceCount(targets.len() as u64))]))
        .and_then(|batch| batch.for_group(lang));
    let bridge =
        ChunkProgressBridge::install(group_progress.as_ref(), BatchChunkIndex(0), targets.len());
    let response = dispatch_execute_v2_with_retry_and_progress(
        pool,
        lang,
        request,
        bridge.sender(),
        cancellation,
    )
    .await;
    bridge.close().await;
    let response = response?;
    let result = parse_ud_pieces_result_v2(response)
        .map_err(|refusal| refusal.into_server_error(ModelLocality::Local))?;
    if result.items.len() != targets.len() {
        return Err(ServerError::Validation(format!(
            "UD pieces result had {} items for {} utterances",
            result.items.len(),
            targets.len()
        )));
    }
    Ok(result.items)
}

/// A collected address that no longer names an utterance: collection and
/// division read the same document, so this is a defect, never data.
fn not_an_utterance(address: UtteranceAddress) -> ServerError {
    ServerError::Validation(format!(
        "particle division: collected line {} is not an utterance",
        address.line().raw()
    ))
}

fn utterance_at(
    chat: &ChatFile,
    address: UtteranceAddress,
) -> Result<&talkbank_model::Utterance, ServerError> {
    match chat.lines().get(address.line().raw()) {
        Some(talkbank_model::Line::Utterance(utterance)) => Ok(utterance),
        Some(_) | None => Err(not_an_utterance(address)),
    }
}

fn utterance_at_mut(
    chat: &mut ChatFile,
    address: UtteranceAddress,
) -> Result<&mut talkbank_model::Utterance, ServerError> {
    match chat
        .lines_mut()
        .as_mut_slice()
        .get_mut(address.line().raw())
    {
        Some(talkbank_model::Line::Utterance(utterance)) => Ok(utterance),
        Some(_) | None => Err(not_an_utterance(address)),
    }
}
