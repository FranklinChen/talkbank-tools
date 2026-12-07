//! Admission of utterance-level worker responses before any CHAT mutation.

use super::{CollectedUtterance, UdResponse, UdSentence};

/// A model returned multiple sentences for one submitted utterance or L2 span.
#[derive(Debug, thiserror::Error)]
#[error("morphotag: one payload received {actual} sentences; expected zero or one")]
pub struct UnexpectedSentenceCount {
    /// Number of sentences returned by the model.
    pub actual: usize,
}

/// One admitted analysis: exactly one complete sentence, explicitly empty, or
/// a failure the worker reported for this one item.
///
/// This proves response cardinality, not lexical coverage or linguistic
/// correctness. No raw sentence vector survives admission for consumers to
/// truncate. Empty analyses remain available for typed special-form synthesis.
/// A failed item is an answer about its own utterance only: it is declined
/// (or its span refused) with the worker's reason, and every other item of
/// the batch is applied, so one bad utterance never fails a file.
#[derive(Debug, Clone)]
pub struct AdmittedUdResponse<E = ()> {
    analysis: UdAnalysis<E>,
}

/// What the worker answered for one item.
#[derive(Debug, Clone, PartialEq)]
pub enum UdAnalysis<E = ()> {
    /// One complete sentence and the evidence of its producer.
    Sentence {
        /// The admitted complete sentence.
        sentence: UdSentence,
        /// Evidence that follows this analysis to writeback.
        evidence: E,
    },
    /// No analysis: the item had no words, or the model returned none.
    Empty,
    /// The worker could not analyse this item; the bounded reason it gave.
    WorkerFailed(String),
}

impl TryFrom<UdResponse> for AdmittedUdResponse {
    type Error = UnexpectedSentenceCount;

    fn try_from(mut response: UdResponse) -> Result<Self, Self::Error> {
        match response.sentences.len() {
            0 | 1 => Ok(Self {
                analysis: response
                    .sentences
                    .pop()
                    .map_or(UdAnalysis::Empty, |sentence| UdAnalysis::Sentence {
                        sentence,
                        evidence: (),
                    }),
            }),
            actual => Err(UnexpectedSentenceCount { actual }),
        }
    }
}

impl<E> AdmittedUdResponse<E> {
    /// Add the producer's evidence to an already decoded worker sentence.
    pub fn from_worker_sentence(sentence: super::WorkerUdSentence, evidence: E) -> Self {
        Self {
            analysis: UdAnalysis::Sentence {
                sentence: sentence.into_sentence(),
                evidence,
            },
        }
    }

    /// An explicit absence of model analysis, not completed morphology.
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            analysis: UdAnalysis::Empty,
        }
    }

    /// The worker's failure for this one item, with its reason.
    #[must_use]
    pub const fn worker_failed(reason: String) -> Self {
        Self {
            analysis: UdAnalysis::WorkerFailed(reason),
        }
    }

    /// What the worker answered.
    #[must_use]
    pub const fn analysis(&self) -> &UdAnalysis<E> {
        &self.analysis
    }

    /// Consume the reply to move out its sentence or failure detail.
    #[must_use]
    pub fn into_analysis(self) -> UdAnalysis<E> {
        self.analysis
    }
}

/// A worker returned a different number of utterance responses than requested.
#[derive(Debug, thiserror::Error)]
#[error("morphotag: {expected} payloads received {actual} worker responses")]
pub struct ResponseCountMismatch {
    /// Number of submitted utterance payloads.
    pub expected: usize,
    /// Number of returned utterance responses.
    pub actual: usize,
}

/// Admission failed before any document mutation.
#[derive(Debug, thiserror::Error)]
pub enum ResponseAdmissionError {
    /// Utterance payload and response counts differ.
    #[error(transparent)]
    ResponseCount(#[from] ResponseCountMismatch),
    /// A particular utterance response contains more than one sentence.
    #[error("worker response {index}: {error}")]
    SentenceCount {
        /// Zero-based submitted payload position.
        index: usize,
        /// Retained model response cardinality.
        #[source]
        error: UnexpectedSentenceCount,
    },
}

/// An admitted worker answer with evidence that follows its writeback.
pub type PrimaryResponse<E> = AdmittedUdResponse<E>;

impl AdmittedUdResponse {
    /// Add producer evidence only if the reply contains a sentence.
    pub fn with_evidence<E>(self, evidence: E) -> AdmittedUdResponse<E> {
        self.map_evidence(|()| evidence)
    }
}

impl<E> AdmittedUdResponse<E> {
    /// Change the representation of the evidence carried by a sentence.
    /// Empty and failed replies never call the converter.
    pub fn map_evidence<F>(self, map: impl FnOnce(E) -> F) -> AdmittedUdResponse<F> {
        let analysis = match self.analysis {
            UdAnalysis::Sentence { sentence, evidence } => UdAnalysis::Sentence {
                sentence,
                evidence: map(evidence),
            },
            UdAnalysis::Empty => UdAnalysis::Empty,
            UdAnalysis::WorkerFailed(reason) => UdAnalysis::WorkerFailed(reason),
        };
        AdmittedUdResponse { analysis }
    }
}

/// Items and their admitted worker answers in the worker's contract order.
/// The batch checks cardinality. Worker ordering and linguistic correctness
/// remain external constraints.
pub struct MatchedMorphosyntaxResponses<E = ()> {
    pairs: Vec<(CollectedUtterance, PrimaryResponse<E>)>,
}

impl MatchedMorphosyntaxResponses {
    /// Admit a raw batch before an injector can alter any CHAT data.
    pub fn new(
        items: Vec<CollectedUtterance>,
        responses: Vec<UdResponse>,
    ) -> Result<Self, ResponseAdmissionError> {
        // Preserve count errors even when an unpaired answer is malformed.
        check_response_count(items.len(), responses.len())?;
        let pairs = items
            .into_iter()
            .zip(responses)
            .enumerate()
            .map(|(index, (item, response))| {
                let admitted = AdmittedUdResponse::try_from(response)
                    .map_err(|error| ResponseAdmissionError::SentenceCount { index, error })?;
                Ok((item, admitted))
            })
            .collect::<Result<Vec<_>, ResponseAdmissionError>>()?;
        Ok(Self { pairs })
    }
}

impl<E> MatchedMorphosyntaxResponses<E> {
    /// Pair already-admitted answers with the corresponding submitted items.
    pub fn from_admitted(
        items: Vec<CollectedUtterance>,
        responses: Vec<PrimaryResponse<E>>,
    ) -> Result<Self, ResponseCountMismatch> {
        check_response_count(items.len(), responses.len())?;
        Ok(Self {
            pairs: items.into_iter().zip(responses).collect(),
        })
    }

    /// Whether there is any work to write.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.pairs.is_empty()
    }
}

const fn check_response_count(expected: usize, actual: usize) -> Result<(), ResponseCountMismatch> {
    if expected != actual {
        return Err(ResponseCountMismatch { expected, actual });
    }
    Ok(())
}

/// A matched batch bound to its destinations: every response is paired with
/// the utterance it annotates, borrowed from the document. Binding is the one
/// check that a collected line still names an utterance, and the only route to
/// that utterance, so injection never looks a line up again.
pub(super) struct BoundMorphosyntaxResponses<'chat, E> {
    pairs: Vec<BoundUtterance<'chat, E>>,
}

/// One response, its collected item, and the utterance both describe.
pub(super) struct BoundUtterance<'chat, E> {
    pub(super) utterance: &'chat mut talkbank_model::model::Utterance,
    pub(super) response: PrimaryResponse<E>,
    pub(super) collected: CollectedUtterance,
}

/// Why a collected line could not be bound.
#[derive(Debug, thiserror::Error)]
#[error("Line at index {index} is no longer an utterance, or is claimed twice")]
pub(super) struct InvalidInjectionPosition {
    pub(super) index: usize,
}

/// The as-yet unborrowed source suffix. A successful claim takes its
/// utterance and consumes all earlier positions from the cursor.
struct UnclaimedUtterances<'chat> {
    next_line: usize,
    remaining: std::slice::IterMut<'chat, talkbank_model::Line>,
}

impl<'chat> UnclaimedUtterances<'chat> {
    fn take(&mut self, index: usize) -> Option<&'chat mut talkbank_model::model::Utterance> {
        let line = self.remaining.nth(index.checked_sub(self.next_line)?)?;
        self.next_line = index + 1;
        match line {
            talkbank_model::Line::Utterance(utterance) => Some(&mut **utterance),
            _ => None,
        }
    }
}

impl<E> MatchedMorphosyntaxResponses<E> {
    pub(super) fn bind(
        self,
        chat: &mut talkbank_model::ChatFile,
    ) -> Result<BoundMorphosyntaxResponses<'_, E>, InvalidInjectionPosition> {
        let lines = chat.lines_mut().as_mut_slice();
        if self.pairs.is_sorted_by_key(|(item, _)| item.line().raw()) {
            let mut cursor = UnclaimedUtterances {
                next_line: 0,
                remaining: lines.iter_mut(),
            };
            return self.bind_with(|index| cursor.take(index));
        }

        // A caller can submit responses in a different order. Keep its
        // response order, and remove each destination as it is borrowed.
        let mut utterances: std::collections::HashMap<_, _> = lines
            .iter_mut()
            .enumerate()
            .filter_map(|(index, line)| match line {
                talkbank_model::Line::Utterance(utterance) => Some((index, &mut **utterance)),
                _ => None,
            })
            .collect();
        self.bind_with(|index| utterances.remove(&index))
    }

    fn bind_with<'chat>(
        self,
        mut take: impl FnMut(usize) -> Option<&'chat mut talkbank_model::model::Utterance>,
    ) -> Result<BoundMorphosyntaxResponses<'chat, E>, InvalidInjectionPosition> {
        let pairs = self
            .pairs
            .into_iter()
            .map(|(collected, response)| {
                let index = collected.line().raw();
                let utterance = take(index).ok_or(InvalidInjectionPosition { index })?;
                Ok(BoundUtterance {
                    utterance,
                    response,
                    collected,
                })
            })
            .collect::<Result<_, _>>()?;
        Ok(BoundMorphosyntaxResponses { pairs })
    }
}

impl<'chat, E> BoundMorphosyntaxResponses<'chat, E> {
    pub(super) fn into_pairs(self) -> impl Iterator<Item = BoundUtterance<'chat, E>> {
        self.pairs.into_iter()
    }
}
