//! Structural merge: combine the primary model's attachment with the
//! secondary model's analysis of an `@s` span.
//!
//! Ownership is split by what each model can know. The secondary model
//! knows the language: it owns every word's lexical category, lemma and
//! features. The primary model knows the host utterance: it owns where the
//! span attaches and with which relation. Where the primary's relation
//! contradicts the secondary's category, the RELATION is corrected (and
//! the correction recorded); the category is never changed to fit it.
//! The `%mor` items are the `%mor` mapper's rendering of the secondary
//! analysis (with its language-specific overrides, such as Italian's);
//! the one category the merge itself writes is [`ModelAssignedPos`], which
//! can be built only from the secondary analysis.

use talkbank_model::alignment::MorItemIndex;
use talkbank_model::model::LanguageCode;
#[cfg(test)]
use talkbank_model::model::dependent_tier::GrammaticalRelation;
use talkbank_model::model::dependent_tier::mor::{Mor, PosCategory};
use talkbank_model::model::dependent_tier::{SplicedBlock, SplicedBlockError};

use super::plan::{AsPlanned, ExternalRelation, L2Attachment, L2SpanPlan};
use crate::morphosyntax::alignment::{
    AlignedUd, AlignedWord, SpanWordPosition, UdAlignment, UdAlignmentError,
};
use crate::morphosyntax::sentence_mapping::map_preserved;
use crate::morphosyntax::{
    MappingContext, MappingError, UdPunctable, UdSentence, UdWord, UniversalPos, UtteranceAddress,
};

/// Sentence-level context from the secondary model for a single `@s`
/// word being merged.
///
/// The mapped `Mor` of a span word carries the secondary's UPOS and lemma
/// for that word, but not the structural evidence that identifies a
/// phrasal-verb particle (the `compound:prt` relation). This context is the word's place in the
/// secondary span's [`UdAlignment`], so it is available for every span
/// word: it is built from the alignment, by UD id, and never from a
/// position in `UdSentence::words`.
#[derive(Debug, Clone, Copy)]
pub struct SecondaryUdContext<'a, 's> {
    word: AlignedWord<'a, 's, SpanWordPosition>,
}

impl<'a, 's> SecondaryUdContext<'a, 's> {
    /// The context of one aligned span word.
    #[must_use]
    pub const fn of(word: AlignedWord<'a, 's, SpanWordPosition>) -> Self {
        Self { word }
    }

    /// Whether the current word is the particle of a phrasal verb: the
    /// secondary attached it `compound:prt` to a word it tagged VERB.
    ///
    /// `compound:prt` is Stanza's signal for a verb + particle construction
    /// (`wake up`, `give up`, `figure out`). Recognised by the relation, not
    /// the tag: Stanza tags the English particle `ADP`. The head must be a
    /// verb: Stanza also attaches `out` `compound:prt` to the NOUN `time` in
    /// `time out`, which is a compound noun, and `out` keeps its ADP. A
    /// multi-word token is never a particle: its `%mor` item is the
    /// assembled clitic group.
    #[must_use]
    pub fn is_phrasal_verb_particle(&self) -> bool {
        match self.word.ud() {
            AlignedUd::Word(word) => {
                is_compound_prt(&word.deprel)
                    && self.word.head_word().is_some_and(|head| {
                        matches!(head.upos, UdPunctable::Value(UniversalPos::Verb))
                    })
            }
            AlignedUd::Mwt { .. } => false,
        }
    }

    /// The category the secondary model gave this word: PART for a
    /// phrasal-verb particle, otherwise the tag of the word (for a
    /// multi-word token, of its representative).
    #[must_use]
    pub fn model_pos(&self) -> ModelAssignedPos {
        if self.is_phrasal_verb_particle() {
            ModelAssignedPos {
                pos: UniversalPos::Part,
                source: PosSource::PhrasalParticle,
            }
        } else {
            ModelAssignedPos::tag_of(self.word.representative())
        }
    }
}

/// A part of speech a model assigned to an `@s` word.
///
/// The only category the merge writes or reasons with (the `%mor` mapper
/// renders the rest from the same analysis). Both constructors
/// read the secondary model's own analysis of the span: the tag of a word
/// ([`PosSource::SecondaryTag`]), or PART for a word it attached as a
/// phrasal-verb particle ([`PosSource::PhrasalParticle`]; Stanza tags the
/// English particle ADP). No rule over the primary's relation can build
/// one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelAssignedPos {
    pos: UniversalPos,
    source: PosSource,
}

/// Which part of the secondary analysis a [`ModelAssignedPos`] came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PosSource {
    /// The UPOS column of the word.
    SecondaryTag,
    /// The `compound:prt` relation of the word.
    PhrasalParticle,
}

impl ModelAssignedPos {
    /// The secondary's tag of one UD word. A raw punctuation tag reads as
    /// PUNCT, as the `%mor` mapper reads it.
    const fn tag_of(word: &UdWord) -> Self {
        let pos = match word.upos {
            UdPunctable::Value(pos) => pos,
            UdPunctable::Punct(_) => UniversalPos::Punct,
        };
        Self {
            pos,
            source: PosSource::SecondaryTag,
        }
    }

    /// The category.
    #[must_use]
    pub const fn pos(self) -> UniversalPos {
        self.pos
    }

    /// Where in the secondary analysis it came from.
    #[must_use]
    pub const fn source(self) -> PosSource {
        self.source
    }
}

/// Why a planned secondary span cannot be merged. The span's words fall
/// back to `L2|xxx`, and the caller reports this error.
#[derive(Debug, thiserror::Error)]
pub enum L2MergeError {
    /// The secondary analysis does not align to the span's words.
    #[error("secondary analysis does not align to the span: {0}")]
    Alignment(#[from] UdAlignmentError),
    /// The secondary analysis could not be mapped to `%mor`/`%gra`.
    #[error("secondary analysis does not map: {0}")]
    Mapping(#[from] MappingError),
    /// The secondary analysis has no root word.
    #[error("secondary analysis has no root word")]
    NoSecondaryRoot,
    /// The mapped secondary analysis is not an admitted rooted block.
    #[error("secondary block refused: {0}")]
    Block(#[from] SplicedBlockError),
}

/// Deprel-base comparison against the UD phrasal-verb particle
/// relation. Matches `compound:prt` exactly; the only other
/// `compound:*` subtype we have seen in Stanza output is `compound:svc`
/// (serial verb construction), which has a different semantics and
/// must not trigger phrasal-verb promotion.
fn is_compound_prt(deprel: &str) -> bool {
    deprel == "compound:prt"
}

/// A planned span merged with its secondary analysis, ready to splice.
///
/// Made from an [`L2SpanPlan`] by [`merge_planned_secondary_span`], which
/// consumes the plan, and consumed by the splice.
#[derive(Debug)]
pub struct MergedL2Span<E = ()> {
    /// Where to write the span and where to report it after header edits.
    pub(super) address: UtteranceAddress,
    /// The language the span was analysed in (for reports).
    pub(super) target_lang: LanguageCode,
    /// The host word the span starts at; the span covers
    /// `first_word .. first_word + block.items().len()`.
    pub(super) first_word: MorItemIndex,
    /// Morphology and its admitted, immutable block-relative graph.
    pub(super) block: SplicedBlock,
    /// Mapped grammar retained for diagnostics, never reparsed as evidence.
    pub(super) grammar_summary: String,
    /// How the secondary root attaches to the host, with the span's one
    /// external relation (the primary's, or its correction).
    pub(super) attachment: L2Attachment<ExternalRelation>,
    /// Released to the caller only if this span is installed.
    pub(super) evidence: E,
}

impl<E> MergedL2Span<E> {
    /// The span's `%mor` items.
    #[must_use]
    pub fn mors(&self) -> &[Mor] {
        self.block.items()
    }

    /// The mapped grammar's diagnostic spelling, not mutable graph data.
    #[must_use]
    pub fn grammar_summary(&self) -> &str {
        &self.grammar_summary
    }

    /// How the span root attaches to the host.
    #[must_use]
    pub const fn attachment(&self) -> &L2Attachment<ExternalRelation> {
        &self.attachment
    }

    /// The host word the span starts at.
    #[must_use]
    pub const fn first_word(&self) -> MorItemIndex {
        self.first_word
    }
}

impl MergedL2Span {
    /// Admit fixture graph evidence through the same block boundary as production.
    #[cfg(test)]
    pub(super) fn for_splice_test(
        line_idx: usize,
        first_word: MorItemIndex,
        mors: Vec<Mor>,
        gras: Vec<GrammaticalRelation>,
        attachment: L2Attachment<ExternalRelation>,
    ) -> Result<Self, SplicedBlockError> {
        Ok(Self {
            address: UtteranceAddress::for_test(line_idx, 0),
            target_lang: LanguageCode::new("spa").expect("valid language code"),
            first_word,
            grammar_summary: gras
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(" "),
            block: SplicedBlock::new(mors, gras)?,
            attachment,
            evidence: (),
        })
    }
}

/// Merge one planned span with the secondary model's analysis of it.
///
/// Consumes the plan. The secondary sentence is aligned to the span's words
/// first ([`UdAlignment`]); the merge then takes, from the secondary, every
/// word's `%mor` item and every relation inside the span, unchanged except
/// that a phrasal particle is written PART; and from the plan, the one
/// external relation, checked against the category of the secondary root
/// (the word that carries it) and corrected where it contradicts it and a
/// correction is implied by the observed governor; where none is implied
/// the primary's relation stands.
///
/// A sentence that does not align, does not map, or has no root is an
/// error for the whole span; its words stay `L2|xxx`.
pub fn merge_planned_secondary_span(
    span: L2SpanPlan,
    sentence: &UdSentence,
) -> Result<MergedL2Span, L2MergeError> {
    merge_planned_secondary_span_with_evidence(span, sentence, ()).map_err(|error| error.1)
}

/// Merge the span and carry its producer evidence into writeback. If mapping
/// fails, return the original plan so the caller can report its address.
pub fn merge_planned_secondary_span_with_evidence<E>(
    span: L2SpanPlan,
    sentence: &UdSentence,
    evidence: E,
) -> Result<MergedL2Span<E>, Box<(L2SpanPlan, L2MergeError)>> {
    let (block, grammar_summary, root) = match map_secondary_block(&span, sentence) {
        Ok(mapped) => mapped,
        Err(error) => return Err(Box::new((span, error))),
    };
    Ok(MergedL2Span {
        address: span.address(),
        target_lang: span.target_lang().clone(),
        first_word: span.first_word(),
        grammar_summary,
        block,
        attachment: external_relation(span.into_attachment(), root),
        evidence,
    })
}

fn map_secondary_block(
    span: &L2SpanPlan,
    sentence: &UdSentence,
) -> Result<(SplicedBlock, String, ModelAssignedPos), L2MergeError> {
    let words = span.len();
    let alignment = UdAlignment::<SpanWordPosition>::new(sentence, words)?;
    let mapping_ctx = MappingContext {
        lang: span.target_lang().clone(),
    };
    // The mapper consumes the alignment's own walk: one item per aligned
    // span word, so the two cannot disagree on which UD words a word covers.
    let (mors, gras) = map_preserved(alignment.tokens(), &mapping_ctx)?.into_span_parts();

    let root = alignment
        .root()
        .map(|(_, word)| ModelAssignedPos::tag_of(word))
        .ok_or(L2MergeError::NoSecondaryRoot)?;

    // Two sequences of one length (one item per aligned token), walked
    // together rather than indexed.
    let mors = alignment
        .words()
        .zip(mors)
        .map(|(word, mor)| with_model_pos(mor, SecondaryUdContext::of(word).model_pos()))
        .collect();

    let grammar_summary = gras
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(" ");
    Ok((SplicedBlock::new(mors, gras)?, grammar_summary, root))
}

/// A span word's `%mor` item with its model-assigned category.
///
/// The mapped item already carries the secondary's tag; only a phrasal
/// particle is rewritten (to PART).
fn with_model_pos(mut mor: Mor, pos: ModelAssignedPos) -> Mor {
    match pos.source() {
        PosSource::SecondaryTag => {}
        PosSource::PhrasalParticle => {
            mor.main.pos = PosCategory::from(pos.pos().to_chat_pos());
        }
    }
    mor
}

/// The span's external relation, corrected where the primary's relation
/// contradicts the category of the secondary root that carries it.
///
/// Only a host-governed attachment has a relation from the primary to
/// check: an utterance-root attachment's relation is `root`, and an
/// internal root has none. The correction is recorded, never applied to
/// the category. A contradiction no rule corrects (a VERB root under
/// `obj`) keeps the primary's relation; the book lists this as a
/// limitation.
fn external_relation(
    attachment: L2Attachment<AsPlanned>,
    root: ModelAssignedPos,
) -> L2Attachment<ExternalRelation> {
    match attachment {
        L2Attachment::HostGovernor {
            source_word,
            source,
            relation: AsPlanned,
        } => {
            let relation = if source.deprel().licenses_attachment(root.pos()) {
                ExternalRelation::Primary
            } else {
                source
                    .infer_relation(root.pos())
                    .map_or(ExternalRelation::Primary, ExternalRelation::Corrected)
            };
            L2Attachment::HostGovernor {
                source_word,
                source,
                relation,
            }
        }
        L2Attachment::UtteranceRoot { source_word } => L2Attachment::UtteranceRoot { source_word },
        L2Attachment::InternalRoot => L2Attachment::InternalRoot,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::morphosyntax::alignment::CaseMarking;
    use crate::morphosyntax::l2::PrimaryStructuralInfo;
    use crate::morphosyntax::l2::deprel::{ObservedGovernor, UdDeprel};
    use crate::morphosyntax::l2::extract::PrimaryHead;
    use crate::morphosyntax::l2::pipeline_tests::ud_sentence;
    use crate::morphosyntax::l2::{L2DeferredPosition, plan_dispatch_spans};

    /// One planned span of `@s` words at host words `first..`, each
    /// attached by the primary as `(deprel, head)` (`None` for the root).
    fn planned_span(first: usize, words: &[(&str, &str, Option<usize>)]) -> L2SpanPlan {
        let deferred = words
            .iter()
            .enumerate()
            .map(|(offset, (word, deprel, head))| {
                L2DeferredPosition::for_test(
                    3,
                    MorItemIndex::new(first + offset),
                    "spa",
                    word,
                    PrimaryStructuralInfo::for_test(
                        deprel,
                        head.map_or(PrimaryHead::Root, |word| PrimaryHead::Word {
                            item: MorItemIndex::new(word),
                            observed: Some(ObservedGovernor {
                                pos: UniversalPos::Verb,
                                case_marking: CaseMarking::Absent,
                            }),
                        }),
                    ),
                )
            });
        let mut plan = plan_dispatch_spans(deferred);
        assert_eq!(plan.spans.len(), 1, "one contiguous span");
        plan.spans.remove(0)
    }

    /// The merge keeps the secondary's relations inside the span, writes a
    /// phrasal particle PART, and carries the planned attachment.
    /// Guards: Secondary mapping writes PART and its compound relation,
    /// excludes the synthesized punctuation relation from the span, and
    /// preserves the primary host attachment.
    /// Kind: policy
    /// Not a type: The model supplies lexical POS and UD dependency labels,
    /// and their CHAT projection and attachment policy must agree.
    /// State: An authored secondary sentence and the matching owned L2 span.
    /// Concurrency: Each structure belongs to this test.
    #[test]
    fn merge_keeps_secondary_relations_and_carries_the_attachment() {
        let span = planned_span(1, &[("wake", "obj", Some(0)), ("up", "obj", Some(0))]);
        let sentence = ud_sentence(
            "1 wake wake VERB _ 0 root
             2 up up ADP _ 1 compound:prt
             3 . . PUNCT _ 1 punct",
        );

        let merged = merge_planned_secondary_span(span, &sentence).expect("the span merges");

        let pos: Vec<&str> = merged.mors().iter().map(|m| m.main.pos.as_str()).collect();
        assert_eq!(pos, ["verb", "part"]);
        assert_eq!(merged.grammar_summary(), "1|0|ROOT 2|1|COMPOUND-PRT");
        assert!(matches!(
            merged.attachment(),
            L2Attachment::HostGovernor { source_word, source, relation: ExternalRelation::Primary }
                if *source_word == MorItemIndex::new(1) && source.deprel().as_str() == "obj"
        ));
    }

    /// The external relation is corrected against the secondary root's
    /// category, and the correction is recorded.
    #[test]
    fn a_contradicting_external_relation_is_corrected_and_recorded() {
        // The primary says `advmod`; the secondary root is a NOUN under a
        // verb, so the relation becomes `obj`.
        let span = planned_span(1, &[("camino", "advmod", Some(0))]);
        let sentence = ud_sentence(
            "1 camino camino NOUN _ 0 root
             2 . . PUNCT _ 1 punct",
        );

        let merged = merge_planned_secondary_span(span, &sentence).expect("the span merges");

        assert_eq!(merged.mors()[0].main.pos.as_str(), "noun");
        assert_eq!(
            merged.attachment().corrected_deprel(),
            Some(&UdDeprel::new("obj"))
        );
        assert_eq!(
            merged.attachment().external_root_deprel(),
            Some(UdDeprel::new("obj"))
        );
    }

    /// A secondary analysis with more words than the span is an error for
    /// the span, not a partial merge.
    #[test]
    fn a_secondary_analysis_that_does_not_align_is_an_error() {
        let span = planned_span(1, &[("extranjero", "obj", Some(0))]);
        let sentence = ud_sentence(
            "1 extran extran NOUN _ 0 root
             2 jero jero NOUN _ 1 flat",
        );

        assert!(matches!(
            merge_planned_secondary_span(span, &sentence),
            Err(L2MergeError::Alignment(
                UdAlignmentError::WordCountMismatch {
                    chat_words: 1,
                    ud_tokens: 2
                }
            ))
        ));
    }

    /// A span word's category is the secondary's tag, PART for a word the
    /// secondary attached as a phrasal particle, and a contraction's is its
    /// representative's. Nothing else can produce one.
    #[test]
    fn model_pos_reads_only_the_secondary_analysis() {
        let sentence = ud_sentence(
            "1-2 it's _ X _ 0 dep
             1 it it PRON _ 3 nsubj
             2 's be AUX _ 3 aux
             3 wake wake VERB _ 0 root
             4 up up ADP _ 3 compound:prt",
        );
        let alignment =
            UdAlignment::<SpanWordPosition>::new(&sentence, 3).expect("the sentence aligns");
        let pos: Vec<(UniversalPos, PosSource)> = alignment
            .words()
            .map(|word| {
                let pos = SecondaryUdContext::of(word).model_pos();
                (pos.pos(), pos.source())
            })
            .collect();
        assert_eq!(
            pos,
            [
                (UniversalPos::Pron, PosSource::SecondaryTag),
                (UniversalPos::Verb, PosSource::SecondaryTag),
                (UniversalPos::Part, PosSource::PhrasalParticle),
            ]
        );
    }

    /// A `compound:prt` word whose head is not a verb is no phrasal-verb
    /// particle: in `time out` (Stanza: `out` `compound:prt` under the NOUN
    /// `time`) `out` keeps the secondary's ADP.
    #[test]
    fn a_particle_of_a_noun_keeps_its_tag() {
        let sentence = ud_sentence(
            "1 time time NOUN _ 0 root
             2 out out ADP _ 1 compound:prt
             3 . . PUNCT _ 1 punct",
        );
        let alignment =
            UdAlignment::<SpanWordPosition>::new(&sentence, 2).expect("the sentence aligns");
        let out = alignment.words().nth(1).expect("span word");
        let pos = SecondaryUdContext::of(out).model_pos();
        assert_eq!(
            (pos.pos(), pos.source()),
            (UniversalPos::Adp, PosSource::SecondaryTag)
        );
    }
}
