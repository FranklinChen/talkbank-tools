//! Result injection, clearing, and alignment validation.

use std::cell::OnceCell;
use std::ops::Range;

use talkbank_model::alignment::{GraHeadRef, MorItemIndex, SemanticWordIndex1};
use talkbank_model::model::dependent_tier::GrammaticalRelation;
use talkbank_model::model::dependent_tier::mor::{Mor, MorWord};
use talkbank_model::model::{FormType, GrammaticalRelationType, LanguageCode, NonEmptyVec};

use crate::retokenize::{
    ExpandedTokenPositions, MappedTokenText, PendingTokenExpansion, Retokenization,
    RetokenizationInfo, TokenExpansion,
};

use super::alignment::{AlignedUd, UdAlignment, UdAlignmentError, UdSentenceError, UdTokens};
use super::invariants::EnglishGrammar;
use super::l2::{ItemPlacement, L2Extraction, RetokenizedItems};
use super::responses::{AdmittedUdResponse, BoundMorphosyntaxResponses, ResponseAdmissionError};
use super::sentence_mapping::{
    MappedTiers, RetokenizedMapping, TokenItems, map_preserved, map_retokenized,
};
use super::synthesis::synthesize_special_form_mor;
use super::{
    BatchWord, CollectedUtterance, MappingContext, MappingError, MatchedMorphosyntaxResponses,
    MwtDict, TokenizationMode, UdResponse, UdSentence, WordRole,
};

/// Completed injection of every requested utterance. Only the injector can
/// construct this value; incomplete analysis returns an [`InjectionError`].
///
/// Completion cannot be fabricated from empty diagnostics and deferred data:
/// ```compile_fail
/// use batchalign_transform::morphosyntax::InjectionResult;
/// let fabricated = InjectionResult {
///     retokenization_traces: Vec::new(),
///     l2: Default::default(),
///     declined: Vec::new(),
///     align_owed: Vec::new(),
/// };
/// ```
#[derive(Debug)]
pub struct InjectionResult<E = ()> {
    written: Vec<WrittenPrimary<E>>,
    /// Per-utterance retokenization traces for debugging.
    pub retokenization_traces: Vec<RetokenizationInfo>,
    /// The `@s` positions of the injected utterances, read from the same
    /// walk of the same (invariant-rewritten) analysis that was mapped to
    /// `%mor`, and named in the item space injection wrote.
    l2: L2Extraction,
    /// Utterances whose morphology was declined, each left exactly as it
    /// was, in batch order.
    declined: Vec<DeclinedUtterance>,
    /// Utterances whose rewrite removed their `%wor`, in batch order.
    align_owed: Vec<super::payload::UtteranceAddress>,
}

/// Producer evidence released only when the model supplied written morphology.
#[derive(Debug)]
pub struct WrittenPrimary<E>(E);

impl<E> WrittenPrimary<E> {
    /// Consume the installation to recover its producer evidence.
    pub fn into_evidence(self) -> E {
        self.0
    }
}

/// A completed injection's parts, by name.
#[derive(Debug)]
pub struct InjectionParts<E = ()> {
    /// Evidence from the model analyses installed in the document.
    pub written: Vec<WrittenPrimary<E>>,
    /// Per-utterance retokenization traces for debugging.
    pub retokenization_traces: Vec<RetokenizationInfo>,
    /// The `@s` positions of the injected utterances.
    pub l2: L2Extraction,
    /// Utterances whose morphology was declined, each left as it was.
    pub declined: Vec<DeclinedUtterance>,
    /// Utterances whose `--retokenize` rewrite changed the words their
    /// `%wor` timed, so the `%wor` was removed: align owes each of them its
    /// word timing. Each keeps its utterance bullet and its new `%mor`.
    pub align_owed: Vec<super::payload::UtteranceAddress>,
}

/// Why one utterance's morphology was declined. The utterance is left exactly
/// as it was (admission precedes its one write), and the rest of the batch is
/// injected: a problem confined to one utterance never fails the file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeclineCause {
    /// The model returned no analysis for an utterance with words to analyse.
    NoAnalysis,
    /// The analysis is not valid UD, or does not map to `%mor`.
    MappingFailed,
    /// The mapped items do not align one-to-one with the utterance's words.
    Misaligned,
    /// The model's tokens could not be written back onto the utterance's words.
    RetokenizationFailed,
    /// Retokenizing would change words that an authored tier (`%pho`, `%mod`,
    /// `%sin`) annotates; no tool regenerates such a tier, so it cannot
    /// follow the rewrite.
    AuthoredTierBlocksRewrite,
    /// The worker reported a failure for this utterance alone.
    WorkerFailed,
    /// The utterance's main tier has no terminator (a CA transcript may leave
    /// an utterance unterminated). `%mor` and `%gra` end with the utterance's
    /// own terminator and none is invented, so no morphology can be written;
    /// decided at collection, before any model sees the utterance.
    NoMainTierTerminator,
}

impl DeclineCause {
    /// Stable label for tracing and records.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NoAnalysis => "no_analysis",
            Self::MappingFailed => "mapping_failed",
            Self::Misaligned => "misaligned",
            Self::RetokenizationFailed => "retokenization_failed",
            Self::AuthoredTierBlocksRewrite => "authored_tier_blocks_rewrite",
            Self::WorkerFailed => "worker_failed",
            Self::NoMainTierTerminator => "no_main_tier_terminator",
        }
    }
}

/// One utterance whose morphology was declined, where it is, and why.
#[derive(Debug, Clone)]
pub struct DeclinedUtterance {
    /// The utterance's line and its position among utterances.
    pub address: super::payload::UtteranceAddress,
    /// Why.
    pub cause: DeclineCause,
    /// The producer's structured explanation.
    pub reason: String,
}

impl DeclinedUtterance {
    /// The utterance at `address` has words but no main-tier terminator, so
    /// it is declined before analysis. The one constructor of this decline,
    /// shared by full collection and incremental selection.
    pub(super) fn unterminated(address: super::payload::UtteranceAddress) -> Self {
        Self {
            address,
            cause: DeclineCause::NoMainTierTerminator,
            reason: "main_tier_terminator=absent".into(),
        }
    }
}

impl<E> InjectionResult<E> {
    /// Inspect the secondary-language evidence produced by completed injection.
    /// ```
    /// use batchalign_transform::morphosyntax::InjectionResult;
    /// fn inspect(completed: &InjectionResult) {
    ///     let _ = completed.l2();
    /// }
    /// ```
    #[must_use]
    pub const fn l2(&self) -> &L2Extraction {
        &self.l2
    }

    /// Consume completed injection into its traces, secondary-language data
    /// and declined utterances.
    #[must_use]
    pub fn into_parts(self) -> InjectionParts<E> {
        InjectionParts {
            written: self.written,
            retokenization_traces: self.retokenization_traces,
            l2: self.l2,
            declined: self.declined,
            align_owed: self.align_owed,
        }
    }
}

/// Mutable progress is not a completed injection result. Only a successful
/// traversal of every requested utterance promotes its data into completion.
#[derive(Default)]
struct InjectionProgress {
    retokenization_traces: Vec<RetokenizationInfo>,
    l2: L2Extraction,
    declined: Vec<DeclinedUtterance>,
    align_owed: Vec<super::payload::UtteranceAddress>,
}

/// A batch cannot establish completed morphology for its destination.
#[derive(Debug, thiserror::Error)]
pub enum InjectionError {
    /// The worker did not return one response per submitted utterance.
    #[error(transparent)]
    ResponseCount(#[from] super::responses::ResponseCountMismatch),
    /// One utterance response contains multiple sentences, none safely selected.
    #[error("worker response {index}: {error}")]
    SentenceCount {
        /// Zero-based submitted payload position.
        index: usize,
        /// Retained cardinality failure from the model boundary.
        #[source]
        error: super::responses::UnexpectedSentenceCount,
    },
    /// A collected destination no longer identifies an utterance.
    #[error("Line at index {index} is no longer an utterance")]
    InvalidPosition {
        /// Collected line that no longer names an utterance.
        index: usize,
    },
}

impl From<ResponseAdmissionError> for InjectionError {
    fn from(error: ResponseAdmissionError) -> Self {
        match error {
            ResponseAdmissionError::ResponseCount(error) => Self::ResponseCount(error),
            ResponseAdmissionError::SentenceCount { index, error } => {
                Self::SentenceCount { index, error }
            }
        }
    }
}

/// Why one utterance was declined, before it is placed in the batch.
struct Declined {
    cause: DeclineCause,
    reason: String,
}

// ---------------------------------------------------------------------------
// Result injection (from NLP callback)
// ---------------------------------------------------------------------------

/// Deprel label written to `%gra` for non-analyzable special-form positions
/// whose head is non-zero (the form-marker token is a dependent of some
/// other chunk). UD `dep` = "no specific role applies." The head=0 case must
/// keep `ROOT` instead: the joint invariant `(head == 0) ⟺ (deprel ==
/// "ROOT")` is enforced by the validator (E722/E723).
const DEP_RELATION_LABEL: &str = "DEP";
/// Deprel label written for the terminator's relation in synthetic (no
/// model) `%gra`.
const PUNCT_RELATION_LABEL: &str = "PUNCT";

/// Every word's `%mor` from its role, when no word is the model's to
/// analyse: special forms from their form type, code-switched words as the
/// `L2|xxx` placeholder the L2 splice fills. `None` for an utterance with a
/// word the model analyses (or no words).
///
/// The model's analysis is bypassed for such an utterance because, for
/// all-placeholder input (`xbxxx .`), Stanza may return no sentence, or
/// split `xbxxx` into `xb` + `xxx` so the item count no longer matches the
/// word count; the morphology of these words is fully determined by their
/// roles.
fn synthesize_all_special_forms(
    item: &super::payload::MorphosyntaxBatchItem,
    words: &[crate::extract::ExtractedWord],
) -> Result<Option<Vec<Mor>>, MappingError> {
    let mut mors = Vec::new();
    for (batch_word, word) in item.words().iter().zip(words) {
        let mor = match batch_word.role() {
            WordRole::CodeSwitched(pending) => Mor::new(pending.staged_mor()),
            WordRole::SpecialForm(form_type) => {
                synthesize_special_form_mor(form_type, word.text.as_str())?
            }
            WordRole::Analysed => return Ok(None),
        };
        mors.push(mor);
    }
    Ok((!mors.is_empty()).then_some(mors))
}

/// The star-shaped `%gra` of a synthesized utterance: the first chunk is the
/// root, every other chunk depends on it, and the terminator on chunk 1.
fn star_gras(mors: &[Mor]) -> Result<Vec<GrammaticalRelation>, MappingError> {
    let dependent = super::mapping_helpers::normalize_deprel(DEP_RELATION_LABEL, || {
        "synthetic special-form structure".to_owned()
    })?;
    let punctuation = super::mapping_helpers::normalize_deprel(PUNCT_RELATION_LABEL, || {
        "synthetic special-form terminator".to_owned()
    })?;
    let chunk_count: usize = mors.iter().map(Mor::count_chunks).sum();
    let first = super::mapping_helpers::chunk_position(1)?;
    let mut gras = Vec::with_capacity(chunk_count + 1);
    for chunk in 1..=chunk_count {
        let index = super::mapping_helpers::chunk_position(chunk)?;
        gras.push(match chunk {
            1 => GrammaticalRelation::new(index, GraHeadRef::Root, GrammaticalRelationType::root()),
            _ => GrammaticalRelation::new(index, GraHeadRef::Word(first), dependent.clone()),
        });
    }
    gras.push(GrammaticalRelation::new(
        super::mapping_helpers::chunk_position(chunk_count + 1)?,
        GraHeadRef::Word(first),
        punctuation,
    ));
    Ok(gras)
}

/// The single chunk that can receive a synthesized special form. The slot
/// exposes only that chunk's main word and existing relation, so writing it
/// cannot remove clitics or change the admitted grammar's coordinates.
struct SpecialFormSlot<'a> {
    main: &'a mut MorWord,
    gra: &'a mut GrammaticalRelation,
}

impl<'a> SpecialFormSlot<'a> {
    fn admit(
        item: MorItemIndex,
        mor: &'a mut Mor,
        gra: &'a mut GrammaticalRelation,
    ) -> Result<Self, MappingError> {
        let chunks = mor.count_chunks();
        if chunks != 1 {
            return Err(MappingError::SpecialFormChunkCount { item, chunks });
        }
        Ok(Self {
            main: &mut mor.main,
            gra,
        })
    }

    fn write(self, form: &FormType, surface: &str) -> Result<(), MappingError> {
        let mor = synthesize_special_form_mor(form, surface)?;
        let relation = match self.gra.head() {
            GraHeadRef::Root => GrammaticalRelationType::root(),
            GraHeadRef::Word(_) => {
                super::mapping_helpers::normalize_deprel(DEP_RELATION_LABEL, || {
                    "special-form attachment".to_owned()
                })?
            }
        };
        *self.main = mor.main;
        *self.gra = GrammaticalRelation::new(self.gra.index(), self.gra.head(), relation);
        Ok(())
    }
}

/// Relabel the items of special-form and code-switched words, in place.
///
/// `items_of` gives, for each CHAT word, the `%mor` items it was written as;
/// a word's relation is found at its items' own chunks (the chunk index of an
/// item counts the chunks of every item before it), never by the item's
/// position, which differs from its chunk after a contraction. A
/// code-switched word's items become the `L2|xxx` placeholder (its chunks
/// keep their relations for the L2 splice); a special form's item is
/// synthesized from its form type, and its relation becomes `DEP`, or stays
/// `ROOT` where the word is the root.
fn relabel_special_forms<'w, Items>(
    mors: &mut [Mor],
    gras: &mut [GrammaticalRelation],
    words: impl Iterator<Item = (&'w BatchWord, &'w crate::extract::ExtractedWord)>,
    items_of: impl Fn(usize) -> Items,
) -> Result<(), MappingError>
where
    Items: IntoIterator<Item = usize>,
{
    let first_chunks = OnceCell::<Vec<usize>>::new();
    for (index, (batch_word, word)) in words.enumerate() {
        match batch_word.role() {
            WordRole::Analysed => {}
            WordRole::CodeSwitched(pending) => {
                for item in items_of(index) {
                    mors[item].main = pending.staged_mor();
                }
            }
            WordRole::SpecialForm(form_type) => {
                // Only special forms touch GRA. Every relabel leaves chunk
                // counts intact, so these offsets can be reused.
                let starts = first_chunks.get_or_init(|| {
                    mors.iter()
                        .scan(0, |chunks, mor| {
                            let first = *chunks;
                            *chunks += mor.count_chunks();
                            Some(first)
                        })
                        .collect()
                });
                for item in items_of(index) {
                    SpecialFormSlot::admit(
                        MorItemIndex::new(item),
                        &mut mors[item],
                        &mut gras[starts[item]],
                    )?
                    .write(form_type, word.text.as_str())?;
                }
            }
        }
    }
    Ok(())
}

/// Inject UD NLP results back into utterances.
///
/// Applies special form overrides (@c -> c|, @s -> L2|xxx) and
/// optionally retokenizes the main tier based on the [`TokenizationMode`].
///
/// # Errors
///
/// Returns `Err` without mutation when payload/response counts differ, an
/// utterance response contains multiple sentences, or a
/// destination index is missing or no longer an utterance. Per-utterance
/// retokenization and linguistic diagnostics retain their existing policy.
pub fn inject_results(
    parser: &talkbank_parser::TreeSitterParser,
    chat_file: &mut talkbank_model::model::ChatFile,
    batch_items: Vec<CollectedUtterance>,
    responses: Vec<UdResponse>,
    _lang: &LanguageCode,
    tokenization_mode: TokenizationMode,
    mwt: &MwtDict,
) -> Result<InjectionResult, InjectionError> {
    MatchedMorphosyntaxResponses::new(batch_items, responses)?.inject(
        parser,
        chat_file,
        tokenization_mode,
        mwt,
    )
}

impl<E> MatchedMorphosyntaxResponses<E> {
    /// Inject an admitted response batch, consuming its payload/response ownership.
    ///
    /// An utterance whose morphology cannot be admitted is declined, left
    /// exactly as it was, and named in the result's `declined`; the rest of
    /// the batch is injected. An error means the batch itself could not be
    /// bound to the document (wrong response count, a line that is not an
    /// utterance), and nothing was written.
    pub fn inject(
        self,
        parser: &talkbank_parser::TreeSitterParser,
        chat_file: &mut talkbank_model::model::ChatFile,
        tokenization_mode: TokenizationMode,
        mwt: &MwtDict,
    ) -> Result<InjectionResult<E>, InjectionError> {
        self.bind(chat_file)
            .map_err(|error| InjectionError::InvalidPosition { index: error.index })?
            .inject(parser, tokenization_mode, mwt)
    }
}

impl<E> BoundMorphosyntaxResponses<'_, E> {
    fn inject(
        self,
        parser: &talkbank_parser::TreeSitterParser,
        tokenization_mode: TokenizationMode,
        mwt: &MwtDict,
    ) -> Result<InjectionResult<E>, InjectionError> {
        let mut result = InjectionProgress::default();
        let mut written = Vec::new();
        for bound in self.into_pairs() {
            let super::responses::BoundUtterance {
                utterance: utt,
                response: ud_resp,
                collected,
            } = bound;
            let address = collected.address();
            let outcome = UtteranceInjection {
                parser,
                utt,
                address,
                item: collected.item(),
                words: collected.words(),
                terminator: collected.terminator(),
                isolation: collected.isolation(),
                result: &mut result,
            }
            .inject(ud_resp, tokenization_mode, mwt);
            // A declined utterance is left exactly as it was; the rest of the
            // batch is still injected.
            match outcome {
                Ok(Some(analysis)) => written.push(analysis),
                Ok(None) => {}
                Err(Declined { cause, reason }) => {
                    tracing::warn!(
                        line = address.line().raw(),
                        cause = cause.as_str(),
                        %reason,
                        "morphology declined for one utterance; it is left as it was"
                    );
                    result.declined.push(DeclinedUtterance {
                        address,
                        cause,
                        reason,
                    });
                }
            }
        }
        Ok(InjectionResult {
            written,
            retokenization_traces: result.retokenization_traces,
            l2: result.l2,
            declined: result.declined,
            align_owed: result.align_owed,
        })
    }
}

/// One utterance's injection: its destination, its batch item and words,
/// and where its outcomes go.
struct UtteranceInjection<'a, 'u> {
    parser: &'a talkbank_parser::TreeSitterParser,
    utt: &'u mut talkbank_model::model::Utterance,
    /// Where the utterance is: its line, for decision records, and its
    /// position among utterances, which the `@s` deferral carries on.
    address: super::payload::UtteranceAddress,
    item: &'a super::payload::MorphosyntaxBatchItem,
    words: &'a [crate::extract::ExtractedWord],
    /// The utterance's own main-tier terminator, admitted at collection: the
    /// only terminator the `%mor` and `%gra` written here can end with.
    terminator: &'a crate::inject::MainTierTerminator,
    isolation: Option<&'a super::evidence::UtteranceEvidence>,
    result: &'a mut InjectionProgress,
}

/// The owned analysis to map, with the source of any retokenization surface
/// fixed before grammatical rewrites can change its rows.
struct PreparedAnalysis {
    sentence: UdSentence,
    placement: PrimaryPlacement,
}

enum PrimaryPlacement {
    Preserve,
    Retokenize(SurfaceSource),
}

enum SurfaceSource {
    /// Capture before consuming the original English analysis. Keep its
    /// refusal until after morphology so that mapping is diagnosed first.
    BeforeGrammar(Result<ModelSurface, UdSentenceError>),
    /// No grammatical rewrite ran. The mapping walk also owns the surface.
    MappingWalk,
}

impl UtteranceInjection<'_, '_> {
    fn mapping_failure(&self, error: MappingError) -> Declined {
        Declined {
            cause: DeclineCause::MappingFailed,
            reason: format!("ud_to_chat_error={error}"),
        }
    }

    /// Apply grammatical invariants using the observed pauses of this utterance.
    fn rewrite_analysis(&self, raw: UdSentence, grammar: Option<EnglishGrammar>) -> UdSentence {
        use std::borrow::Cow;

        let Some(grammar) = grammar else {
            return raw;
        };
        grammar.rewrite(raw, || match self.isolation {
            Some(observed) => Cow::Borrowed(observed),
            None => Cow::Owned(super::evidence::UtteranceEvidence::from_utterance(
                &self.utt.main.content.content,
                self.words,
            )),
        })
    }

    fn prepare_analysis(
        &self,
        raw: UdSentence,
        ctx: &MappingContext,
        mode: TokenizationMode,
    ) -> PreparedAnalysis {
        let grammar = EnglishGrammar::for_context(ctx);
        // Divided languages keep their pre-analysis word divisions.
        let placement = match (mode.for_analysis(self.item.lang.as_str()), &grammar) {
            (TokenizationMode::Preserve, _) => PrimaryPlacement::Preserve,
            (TokenizationMode::StanzaRetokenize, Some(_)) => {
                let original = UdTokens::walk(&raw).map(|tokens| ModelSurface::read(&tokens));
                PrimaryPlacement::Retokenize(SurfaceSource::BeforeGrammar(original))
            }
            (TokenizationMode::StanzaRetokenize, None) => {
                PrimaryPlacement::Retokenize(SurfaceSource::MappingWalk)
            }
        };
        let sentence = self.rewrite_analysis(raw, grammar);
        PreparedAnalysis {
            sentence,
            placement,
        }
    }

    /// Only an installed model sentence can release its producer evidence.
    fn inject<E>(
        self,
        ud_resp: AdmittedUdResponse<E>,
        mode: TokenizationMode,
        mwt: &MwtDict,
    ) -> Result<Option<WrittenPrimary<E>>, Declined> {
        use super::UdAnalysis;

        let ctx = MappingContext {
            lang: self.item.lang.clone(),
        };
        let analysis = match ud_resp.into_analysis() {
            UdAnalysis::Sentence { sentence, evidence } => Some((sentence, evidence)),
            UdAnalysis::Empty => None,
            UdAnalysis::WorkerFailed(reason) => {
                return Err(Declined {
                    cause: DeclineCause::WorkerFailed,
                    reason: format!("worker_failed={reason}"),
                });
            }
        };

        // Utterances whose every word is a special form or a code-switch
        // do not need the model's analysis (see `synthesize_all_special_forms`).
        if let Some(mors) = synthesize_all_special_forms(self.item, self.words)
            .map_err(|error| self.mapping_failure(error))?
        {
            let gras = star_gras(&mors).map_err(|error| self.mapping_failure(error))?;
            let item_count = mors.len();
            let l2_analysis = analysis.map(|(sentence, _)| {
                self.rewrite_analysis(sentence, EnglishGrammar::for_context(&ctx))
            });
            return match crate::inject::inject_morphosyntax(
                self.utt,
                mors,
                self.terminator.clone(),
                gras,
            ) {
                Err(diag) => self.misalignment(diag, DeclineCause::Misaligned),
                Ok(()) => {
                    // The `@s` words still take their primary structure from
                    // the model's analysis, when there is one.
                    if let Some(rescued) = &l2_analysis {
                        let alignment = UdAlignment::<MorItemIndex>::new(rescued, item_count);
                        self.result.l2.defer_utterance(
                            self.address,
                            self.item,
                            alignment.as_ref(),
                            &ItemPlacement::PerChatWord,
                        );
                    }
                    Ok(None)
                }
            };
        }

        let Some((raw, evidence)) = analysis else {
            // The model returned nothing for an utterance with words it
            // must analyse: record it and leave the utterance untouched.
            return Err(Declined {
                cause: DeclineCause::NoAnalysis,
                reason: "stanza_returned_empty_response".into(),
            });
        };

        let PreparedAnalysis {
            sentence,
            placement,
        } = self.prepare_analysis(raw, &ctx, mode);
        let tokens = UdTokens::walk(&sentence)
            .map_err(MappingError::from)
            .map_err(|error| self.mapping_failure(error))?;
        match placement {
            PrimaryPlacement::Preserve => {
                let mapped =
                    map_preserved(&tokens, &ctx).map_err(|error| self.mapping_failure(error))?;
                let alignment = tokens.align::<MorItemIndex>(self.words.len());
                self.inject_preserved(mapped, alignment)
            }
            PrimaryPlacement::Retokenize(source) => {
                let mapped =
                    map_retokenized(&tokens, &ctx).map_err(|error| self.mapping_failure(error))?;
                let surface = match source {
                    SurfaceSource::BeforeGrammar(original) => original
                        .map_err(MappingError::from)
                        .map_err(|error| self.mapping_failure(error))?,
                    SurfaceSource::MappingWalk => ModelSurface::read(&tokens),
                };
                let surface = match surface.place(self.item, self.words) {
                    Ok(placed) => placed,
                    Err(refused) => {
                        return self.misalignment(refused, DeclineCause::RetokenizationFailed);
                    }
                };
                let alignment = tokens.align::<MorItemIndex>(self.words.len());
                self.inject_retokenized(surface, mapped, alignment, mwt)
            }
        }?;
        Ok(Some(WrittenPrimary(evidence)))
    }

    /// Preserve mode: one item per CHAT word, so a word's item is its own
    /// index once the walk aligns to the words.
    fn inject_preserved(
        self,
        mapped: MappedTiers,
        alignment: Result<UdAlignment<'_, MorItemIndex>, UdAlignmentError>,
    ) -> Result<(), Declined> {
        let (mut mors, mut gras) = mapped.into_parts();
        // Without an alignment the item count differs from the word count,
        // and injection below reports the utterance; nothing can be placed.
        if alignment.is_ok() {
            relabel_special_forms(
                &mut mors,
                &mut gras,
                self.item.words().iter().zip(self.words),
                std::iter::once,
            )
            .map_err(|error| self.mapping_failure(error))?;
        }
        match crate::inject::inject_morphosyntax(self.utt, mors, self.terminator.clone(), gras) {
            // Per-utterance injection failure: the 1-to-1 invariant (CHAT
            // alignable-word count == Mor count after mapping) was violated.
            // Refuse the file rather than publishing missing annotations.
            Err(diag) => self.misalignment(diag, DeclineCause::Misaligned),
            Ok(()) => {
                self.result.l2.defer_utterance(
                    self.address,
                    self.item,
                    alignment.as_ref(),
                    &ItemPlacement::PerChatWord,
                );
                Ok(())
            }
        }
    }

    /// Retokenize mode: the main tier is rebuilt from the model's tokens
    /// (`surface`, read from the analysis as the model returned it), one item
    /// per model word (after the MWT lexicon's expansion), and a CHAT word's
    /// items are the tokens the text mapping gives it: the same mapping that
    /// rebuilds the main tier.
    fn inject_retokenized(
        self,
        surface: MappedTokenText<'_>,
        mapped: RetokenizedMapping,
        alignment: Result<UdAlignment<'_, MorItemIndex>, UdAlignmentError>,
        mwt: &MwtDict,
    ) -> Result<(), Declined> {
        let expanded = SurfaceItems::pair(surface, mapped)
            .map_err(ExpansionFailure::Geometry)
            .and_then(|paired| paired.expand(mwt));
        let Expanded {
            text,
            mut mors,
            mut gras,
            token_items,
            expansion,
        } = match expanded {
            Ok(expanded) => expanded,
            // The utterance is left as it was, and the failure reported.
            Err(ExpansionFailure::Relation(error)) => return Err(self.mapping_failure(error)),
            Err(ExpansionFailure::Geometry(refused)) => {
                return self.misalignment(refused, DeclineCause::RetokenizationFailed);
            }
        };

        // The mapping is text-bound ([`build_word_token_mapping`]), so a
        // special form's or code-switched word's items are found through the
        // tokens it actually spells. The positional spread that could hand them
        // another word's items no longer exists to be guarded against here.
        relabel_special_forms(
            &mut mors,
            &mut gras,
            self.item.words().iter().zip(text.source_words()),
            |word| text.mapping().tokens_for_word(word).iter().copied(),
        )
        .map_err(|error| self.mapping_failure(error))?;

        let retokenization = Retokenization {
            address: self.address,
            text,
        };
        match retokenization.write(self.parser, self.utt, mors, self.terminator.clone(), gras) {
            // File-level absorption: the typed diagnostic becomes a
            // `MisalignmentBug` outcome with its own strategy label, loud
            // rather than silently absorbed.
            Err(crate::inject::RewriteRefused::Misaligned(diag)) => {
                self.misalignment(diag, DeclineCause::RetokenizationFailed)
            }
            Err(crate::inject::RewriteRefused::UnsafeSplit(refused)) => Err(Declined {
                cause: DeclineCause::RetokenizationFailed,
                reason: refused.to_string(),
            }),
            // The rewrite is legitimate only if every word-aligned tier can
            // follow it, and an authored one cannot: the utterance is
            // declined and keeps its transcript and its tiers.
            Err(crate::inject::RewriteRefused::AuthoredTiers(stale)) => Err(Declined {
                cause: DeclineCause::AuthoredTierBlocksRewrite,
                reason: stale.to_string(),
            }),
            Ok((word_timing, trace)) => {
                match word_timing {
                    crate::inject::RewrittenWordTiming::Unaffected => {}
                    crate::inject::RewrittenWordTiming::Removed => {
                        tracing::warn!(
                            line = self.address.line().raw(),
                            "retokenization changed the words this utterance's %wor timed; \
                             the %wor was removed and align owes it word timing"
                        );
                        self.result.align_owed.push(self.address);
                    }
                }
                let placement = ItemPlacement::Retokenized(RetokenizedItems {
                    mapped: &token_items,
                    expansion: &expansion,
                    by_text: trace.mapping(),
                });
                self.result.l2.defer_utterance(
                    self.address,
                    self.item,
                    alignment.as_ref(),
                    &placement,
                );
                self.result.retokenization_traces.push(trace);
                Ok(())
            }
        }
    }

    /// Decline the utterance using the diagnostic made by the failing stage.
    fn misalignment<T>(
        self,
        diag: crate::inject::MisalignmentDiagnostic,
        cause: DeclineCause,
    ) -> Result<T, Declined> {
        Err(Declined {
            cause,
            reason: format!(
                "class={} expected={} actual={} chat_words={:?} stanza_tokens={:?}",
                diag.suspected_class.as_str(),
                diag.expected,
                diag.actual,
                diag.chat_words,
                diag.stanza_tokens_after_mapping,
            ),
        })
    }
}

/// Only a range row has separate parent and component spellings.
enum SurfaceToken {
    Word(String),
    Group {
        spelling: String,
        words: Vec<String>,
    },
}

impl SurfaceToken {
    fn read(token: AlignedUd<'_>) -> Self {
        match token {
            AlignedUd::Word(word) => Self::Word(model_spelling(&word.text)),
            AlignedUd::Mwt { range, components } => Self::Group {
                spelling: model_spelling(&range.text),
                words: components
                    .iter()
                    .map(|word| model_spelling(&word.text))
                    .collect(),
            },
        }
    }
}

fn model_spelling(text: &str) -> String {
    text.chars().filter(|c| !c.is_whitespace()).collect()
}

/// Text carried from the admitted original model walk. Grammatical
/// rewrites may replace the analysis without changing this evidence.
enum ModelSurface {
    Plain(Vec<String>),
    Grouped(Vec<SurfaceToken>),
}

impl ModelSurface {
    fn read(tokens: &UdTokens<'_>) -> Self {
        let mut remaining = tokens.iter().map(|(_, token)| token.ud());
        let mut plain = Vec::with_capacity(tokens.len());
        let first_group = loop {
            match remaining.next() {
                Some(AlignedUd::Word(word)) => plain.push(model_spelling(&word.text)),
                Some(group @ AlignedUd::Mwt { .. }) => break group,
                None => return Self::Plain(plain),
            }
        };
        let mut grouped = Vec::with_capacity(tokens.len());
        grouped.extend(plain.into_iter().map(SurfaceToken::Word));
        grouped.extend(
            std::iter::once(first_group)
                .chain(remaining)
                .map(SurfaceToken::read),
        );
        Self::Grouped(grouped)
    }

    /// A model placeholder for a special form takes the original CHAT
    /// spelling. That substitution requires one model token per CHAT word.
    /// A retokenization without placeholders is aligned by text alone.
    fn place<'source>(
        self,
        item: &super::payload::MorphosyntaxBatchItem,
        words: &'source [crate::extract::ExtractedWord],
    ) -> Result<MappedTokenText<'source>, Refused> {
        let has_special_form = item
            .words()
            .iter()
            .any(|word| matches!(word.role(), WordRole::SpecialForm(_)));
        match self {
            Self::Plain(spellings) if !has_special_form => MappedTokenText::admit(words, spellings)
                .map_err(|tokens| crate::inject::MisalignmentDiagnostic::unplaced(words, tokens)),
            Self::Plain(spellings) => Self::place_groups(
                spellings.into_iter().map(SurfaceToken::Word),
                Some(item),
                words,
            ),
            Self::Grouped(tokens) => {
                Self::place_groups(tokens.into_iter(), has_special_form.then_some(item), words)
            }
        }
    }

    fn place_groups<'source>(
        tokens: impl ExactSizeIterator<Item = SurfaceToken>,
        special_forms: Option<&super::payload::MorphosyntaxBatchItem>,
        words: &'source [crate::extract::ExtractedWord],
    ) -> Result<MappedTokenText<'source>, Refused> {
        let unplaced = |tokens| crate::inject::MisalignmentDiagnostic::unplaced(words, tokens);
        if special_forms.is_some() && tokens.len() != words.len() {
            let mut originals = Vec::new();
            for token in tokens {
                match token {
                    SurfaceToken::Word(word) => originals.push(word),
                    SurfaceToken::Group { words, .. } => originals.extend(words),
                }
            }
            return Err(unplaced(originals));
        }

        let mut surfaces = Vec::with_capacity(tokens.len());
        let mut components = TokenExpansion::with_capacity(tokens.len(), tokens.len());
        for (index, token) in tokens.enumerate() {
            if let Some(item) = special_forms
                && matches!(item.words()[index].role(), WordRole::SpecialForm(_))
            {
                let spelling = words[index].text.as_str();
                surfaces.push(model_spelling(spelling));
                components.push(spelling.to_owned(), std::iter::empty());
                continue;
            }
            match token {
                SurfaceToken::Word(word) => {
                    surfaces.push(word.clone());
                    components.push(word, std::iter::empty());
                }
                SurfaceToken::Group { spelling, words } => {
                    surfaces.push(spelling);
                    match NonEmptyVec::try_from(words) {
                        Ok(group) => components.push_group(group),
                        Err(_) => return Err(unplaced(components.into_tokens())),
                    }
                }
            }
        }
        match MappedTokenText::admit(words, surfaces) {
            Ok(by_surface) => {
                let (_, expansion) = by_surface.begin_expansion();
                expansion.finish(components).map(|(text, _)| text)
            }
            // A model may change a range surface while its components still
            // spell the source.
            Err(_) => MappedTokenText::admit(words, components.into_tokens()),
        }
        .map_err(unplaced)
    }
}

/// Deprel label of a later piece of an MWT lexicon expansion: the pieces
/// share the token's one analysis, so a later piece is attached to the first
/// as part of one fixed expression.
const LEXICON_PIECE_RELATION_LABEL: &str = "FIXED";

/// A retokenized utterance's items, each paired with the model token the
/// main tier is rebuilt from, and its relations (one per chunk, in order,
/// then the terminator's). Built only by [`SurfaceItems::pair`], which
/// refuses an analysis whose item count differs from the model's token
/// count: an item a rewrite added (the English contraction table's `have` +
/// `to` for a `hafta` the model left whole) has no token of the model's to
/// be written as, and the main tier never gains a word the transcriber did
/// not write.
struct SurfaceItems<'source> {
    text: MappedTokenText<'source>,
    mapped: RetokenizedMapping,
}

/// A refused retokenization: the diagnostic the utterance is reported with.
type Refused = crate::inject::MisalignmentDiagnostic;

/// A geometry refusal never conceals a relation-admission failure.
#[derive(Debug, thiserror::Error)]
enum ExpansionFailure {
    #[error("retokenization geometry is inconsistent")]
    Geometry(Refused),
    #[error(transparent)]
    Relation(#[from] MappingError),
}

impl From<Refused> for ExpansionFailure {
    fn from(diagnostic: Refused) -> Self {
        Self::Geometry(diagnostic)
    }
}

/// A lexicon entry with at least two output pieces.
struct SplitPieces<'a> {
    first: &'a String,
    second: &'a String,
    rest: &'a [String],
}

/// Apply the lexicon once. A single replacement keeps the item's position.
fn lexicon_split<'a>(token: &mut String, mwt: &'a MwtDict) -> Option<SplitPieces<'a>> {
    let entry = mwt
        .get(&token.to_lowercase())
        .or_else(|| mwt.get(token.as_str()));
    match entry.map(Vec::as_slice) {
        None | Some([]) => None,
        Some([replacement]) => {
            token.clone_from(replacement);
            None
        }
        Some([first, second, rest @ ..]) => Some(SplitPieces {
            first,
            second,
            rest,
        }),
    }
}

enum LexiconPieces<'a> {
    Whole(String),
    Split(SplitPieces<'a>),
}

impl LexiconPieces<'_> {
    fn len(&self) -> usize {
        match self {
            Self::Whole(_) => 1,
            Self::Split(split) => 2 + split.rest.len(),
        }
    }
}

impl<'source> SurfaceItems<'source> {
    /// Pair each item with its token, or refuse.
    fn pair(text: MappedTokenText<'source>, mapped: RetokenizedMapping) -> Result<Self, Refused> {
        if text.tokens().len() == mapped.mors().len() {
            return Ok(Self { text, mapped });
        }
        Err(crate::inject::MisalignmentDiagnostic {
            chat_words: text
                .source_words()
                .iter()
                .map(|w| w.text.as_str().to_string())
                .collect(),
            expected: talkbank_model::alignment::helpers::MorAlignableWordCount::new(
                text.tokens().len(),
            ),
            actual: talkbank_model::alignment::helpers::MorItemCount::new(mapped.mors().len()),
            stanza_tokens_after_mapping: text.into_tokens(),
            suspected_class: crate::inject::MisalignmentClass::Unknown,
        })
    }

    /// Apply the MWT lexicon: a token the lexicon names becomes its pieces,
    /// one item each. The first piece keeps the token's analysis and
    /// relation; each later piece repeats the analysis and is attached to the
    /// first (`FIXED`). Every chunk index and head is renumbered, the
    /// terminator's relation included, so the relations stay one per chunk
    /// and form the tree the analysis did.
    fn expand(self, mwt: &MwtDict) -> Result<Expanded<'source>, ExpansionFailure> {
        let Self { mut text, mapped } = self;
        let first_split = if mwt.is_empty() {
            None
        } else {
            text.rewrite_until_split(|token| lexicon_split(token, mwt))
        };
        let Some((index, first)) = first_split else {
            let (mors, gras, token_items) = mapped.into_indexed();
            return Ok(Expanded {
                expansion: ItemExpansion(ExpansionLayout::Identity { count: mors.len() }),
                text,
                mors,
                gras,
                token_items,
            });
        };

        let (tokens, pending) = text.begin_expansion();
        let mut pieces = Vec::with_capacity(tokens.len());
        let mut tokens = tokens.into_iter();
        // The prefix has already been through the lexicon. The first split
        // carries its pieces, so discard the original token at that position.
        pieces.extend(tokens.by_ref().take(index).map(LexiconPieces::Whole));
        pieces.push(LexiconPieces::Split(first));
        pieces.extend(
            tokens
                .skip(1)
                .map(|mut token| match lexicon_split(&mut token, mwt) {
                    Some(split) => LexiconPieces::Split(split),
                    None => LexiconPieces::Whole(token),
                }),
        );
        SplitPlan::prepare(pending, mapped, pieces)?.write()
    }
}

/// The original MOR item and lexicon pieces, with the exact source-chunk
/// interval in the plan's relation and relocation tables.
struct PlannedItem<'lexicon> {
    mor: Mor,
    pieces: LexiconPieces<'lexicon>,
    chunks: Range<usize>,
}

/// Keeps the checked source grammar with its typed written positions and the
/// corresponding text expansion. Only the split path needs this table.
struct SplitPlan<'source, 'lexicon> {
    text: PendingTokenExpansion<'source>,
    items: Vec<PlannedItem<'lexicon>>,
    relations: Vec<GrammaticalRelation>,
    token_items: TokenItems,
    targets: Vec<SemanticWordIndex1>,
    written_items: usize,
    terminator: SemanticWordIndex1,
}

impl<'source, 'lexicon> SplitPlan<'source, 'lexicon> {
    fn prepare(
        text: PendingTokenExpansion<'source>,
        mapped: RetokenizedMapping,
        pieces: Vec<LexiconPieces<'lexicon>>,
    ) -> Result<Self, MappingError> {
        use super::mapping_helpers::chunk_position;

        let (mors, relations, token_items) = mapped.into_indexed();
        let mut items = Vec::with_capacity(mors.len());
        let mut targets = Vec::with_capacity(relations.len());
        let mut next_chunk = 1usize;
        let mut written_items = 0;
        for (mor, pieces) in mors.into_iter().zip(pieces) {
            let count = mor.count_chunks();
            let first = next_chunk;
            let piece_count = pieces.len();
            next_chunk = count
                .checked_mul(piece_count)
                .and_then(|width| first.checked_add(width))
                .ok_or_else(|| MappingError::InvalidHeadReference {
                    details: "expanded %gra positions overflow the index space".into(),
                })?;
            let start = targets.len();
            for offset in 0..count {
                targets.push(chunk_position(first + offset)?);
            }
            items.push(PlannedItem {
                mor,
                pieces,
                chunks: start..targets.len(),
            });
            written_items += piece_count;
        }
        let terminator = chunk_position(next_chunk)?;
        targets.push(terminator);

        Ok(Self {
            text,
            items,
            relations,
            token_items,
            targets,
            written_items,
            terminator,
        })
    }

    fn write(self) -> Result<Expanded<'source>, ExpansionFailure> {
        use super::mapping_helpers::{chunk_position, normalize_deprel};

        let Self {
            text,
            items,
            relations,
            token_items,
            targets,
            written_items,
            terminator,
        } = self;
        let piece_relation = normalize_deprel(LEXICON_PIECE_RELATION_LABEL, || {
            "MWT lexicon piece attachment".to_owned()
        })?;
        let lookup = |source: SemanticWordIndex1| targets[source.to_chunk_index().as_usize()];
        let mut relations = relations.into_iter().map(|relation| {
            let index = lookup(relation.index());
            let head = match relation.head() {
                GraHeadRef::Root => GraHeadRef::Root,
                GraHeadRef::Word(word) => GraHeadRef::Word(lookup(word)),
            };
            GrammaticalRelation::new(index, head, relation.into_relation())
        });

        let mapped_items = items.len();
        let mut expansion = TokenExpansion::with_capacity(mapped_items, written_items);
        let mut written_mors = Vec::with_capacity(written_items);
        let mut written_gras = Vec::with_capacity(terminator.as_usize());
        for PlannedItem {
            mor,
            pieces,
            chunks,
        } in items
        {
            let count = chunks.len();
            written_gras.extend(relations.by_ref().take(count));
            match pieces {
                LexiconPieces::Whole(token) => expansion.push(token, std::iter::empty()),
                LexiconPieces::Split(split) => {
                    expansion.push(
                        split.first.clone(),
                        std::iter::once(split.second).chain(split.rest).cloned(),
                    );
                    for piece_at in 1..=split.rest.len() + 1 {
                        for &head in &targets[chunks.clone()] {
                            written_gras.push(GrammaticalRelation::new(
                                chunk_position(head.as_usize() + piece_at * count)?,
                                GraHeadRef::Word(head),
                                piece_relation.clone(),
                            ));
                        }
                        written_mors.push(mor.clone());
                    }
                }
            }
            written_mors.push(mor);
        }
        // The terminator travels through the same relocation as every chunk.
        written_gras.extend(relations);
        let (text, positions) = text.finish(expansion).map_err(|tokens| Refused {
            chat_words: Vec::new(),
            expected: talkbank_model::alignment::helpers::MorAlignableWordCount::new(mapped_items),
            actual: talkbank_model::alignment::helpers::MorItemCount::new(tokens.len()),
            stanza_tokens_after_mapping: tokens,
            suspected_class: crate::inject::MisalignmentClass::Unknown,
        })?;
        Ok(Expanded {
            text,
            mors: written_mors,
            gras: written_gras,
            token_items,
            expansion: ItemExpansion(ExpansionLayout::Split(positions)),
        })
    }
}

/// Where a pre-lexicon item appears in the written item space.
pub(super) struct ItemExpansion(ExpansionLayout);

enum ExpansionLayout {
    Identity { count: usize },
    Split(ExpandedTokenPositions),
}

impl ItemExpansion {
    pub(super) fn first_item_of(&self, mapped: usize) -> Option<MorItemIndex> {
        let written = self.items_for(mapped..mapped.checked_add(1)?)?;
        Some(MorItemIndex::new(written.start))
    }

    /// Relocate an entire consecutive run through the installed expansion.
    pub(super) fn items_for(&self, mapped: Range<usize>) -> Option<Range<usize>> {
        match &self.0 {
            ExpansionLayout::Identity { count } => {
                (!mapped.is_empty() && mapped.end <= *count).then_some(mapped)
            }
            ExpansionLayout::Split(positions) => positions.items_for(mapped),
        }
    }
}

/// The items of a retokenized utterance after the MWT lexicon expanded its
/// tokens, with where each mapped item went.
struct Expanded<'source> {
    text: MappedTokenText<'source>,
    mors: Vec<Mor>,
    gras: Vec<GrammaticalRelation>,
    /// The original mapper's index, before lexicon expansion.
    token_items: TokenItems,
    /// Per mapped item, the items it became.
    expansion: ItemExpansion,
}
