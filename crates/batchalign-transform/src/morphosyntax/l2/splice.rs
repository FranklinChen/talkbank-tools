//! Splice merged L2 morphology back into a `ChatFile`.
//!
//! Overwrites `L2|xxx` MOR items with pre-mapped `Mor` items from the
//! structural merge algorithm, and optionally corrects GRA deprels.

use super::merge::MergedL2Span;
use super::plan::{L2Attachment, RelationStage};
use crate::morphosyntax::{MappingError, UtteranceAddress, gra_validate::validate_generated_gra};
use talkbank_model::alignment::{GraHeadRef, MorItemIndex};
use talkbank_model::model::dependent_tier::mor::tier::CoordinatedMutationError;
use talkbank_model::model::dependent_tier::{
    AttachmentRelation, BlockChunk, CoordinatedSplicePlan, GraTier, GrammaticalRelation,
    HostRedirects, ItemTarget, MorTier, RootPlacementRefusal, RootRelationUnderHost, SpanRoot,
    SpliceAttachment, SplicedBlock,
};

/// Why the host anchor of a span could not be read.
#[derive(Debug, thiserror::Error)]
enum AnchorError {
    /// A reported primary label cannot be projected as a CHAT relation.
    #[error(transparent)]
    Projection(#[from] crate::morphosyntax::MappingError),
    /// The host tiers do not hold the attachment source's relation.
    #[error("the attachment source's host relation cannot be read: {0}")]
    Unreadable(#[from] CoordinatedMutationError),
    /// A root label cannot attach a span under another chunk.
    #[error(transparent)]
    RootRelation(#[from] RootRelationUnderHost),
    /// The attachment source must belong to the span it describes.
    #[error("attachment source {source_word} is outside span {start}..{end}")]
    SourceOutsideSpan {
        source_word: usize,
        start: usize,
        end: usize,
    },
}

/// Why a merged span retained its primary placeholders.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpliceRetentionReason {
    /// The planned utterance no longer exists at its AST position.
    MissingUtterance,
    /// The host has no morphology tier.
    MissingMorphology,
    /// The planned range does not fit the host morphology tier.
    OutsideMorphology,
    /// The primary attachment cannot be read.
    UnreadableHostAnchor,
    /// Coordinated insertion refused the proposed structure.
    InsertionRefused,
    /// BA3 refused the planned grammar before either tier was changed.
    GrammarRefused,
}

impl SpliceRetentionReason {
    /// Stable spelling for the job's splice-failure detail.
    #[must_use]
    pub const fn report_label(self) -> &'static str {
        match self {
            Self::MissingUtterance => "MissingUtterance",
            Self::MissingMorphology => "MissingMorphology",
            Self::OutsideMorphology => "OutsideMorphology",
            Self::UnreadableHostAnchor => "UnreadableHostAnchor",
            Self::InsertionRefused => "InsertionRefused",
            Self::GrammarRefused => "GrammarRolledBack",
        }
    }
}

/// The producer's disposition of one merged span.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpanSpliceDisposition {
    /// The span's morphology was installed.
    Applied {
        /// Whether its planned external relation correction was installed.
        external_relation_corrected: bool,
    },
    /// Primary placeholders remain; the secondary analysis was not installed.
    Retained(SpliceRetentionReason),
}

/// The original coordinates of the attempted write. The utterance ordinal
/// remains usable for reporting after the writer adds provenance headers.
#[derive(Debug)]
pub struct SpliceTarget {
    address: UtteranceAddress,
    first_word: MorItemIndex,
    words: usize,
    target_lang: talkbank_model::model::LanguageCode,
}

impl SpliceTarget {
    /// Address of the utterance in the source.
    #[must_use]
    pub const fn address(&self) -> UtteranceAddress {
        self.address
    }
    /// First morphology item targeted by this span.
    #[must_use]
    pub const fn first_word(&self) -> MorItemIndex {
        self.first_word
    }
    /// Number of morphology positions targeted by this span.
    #[must_use]
    pub const fn words(&self) -> usize {
        self.words
    }
    /// The secondary language requested for this span.
    #[must_use]
    pub const fn target_lang(&self) -> &talkbank_model::model::LanguageCode {
        &self.target_lang
    }
}

/// A span that could not be installed. No producer evidence is released.
#[derive(Debug)]
pub struct RetainedSplice {
    /// Where the span was meant to write.
    pub target: SpliceTarget,
    /// The decision reached at that destination.
    pub reason: SpliceRetentionReason,
}

/// Proof that a secondary analysis reached the document.
#[derive(Debug)]
pub struct WrittenSplice<E> {
    evidence: E,
    external_relation_corrected: bool,
}

impl<E> WrittenSplice<E> {
    /// Consume writeback authority to credit the exact producer once.
    pub fn into_evidence(self) -> E {
        self.evidence
    }
}

/// A splice result bound to the span that produced it. Only the splice
/// producer constructs this receipt; counts are derived from these receipts.
#[derive(Debug)]
pub struct SpanSpliceOutcome<E = ()> {
    target: SpliceTarget,
    resolution: Result<WrittenSplice<E>, SpliceRetentionReason>,
}

impl<E> SpanSpliceOutcome<E> {
    /// Zero-based position in the source AST's line sequence, not a text line.
    #[must_use]
    pub const fn line_idx(&self) -> usize {
        self.target.address.line().raw()
    }
    /// First morphology item targeted by this span.
    #[must_use]
    pub const fn first_word(&self) -> MorItemIndex {
        self.target.first_word()
    }
    /// Number of morphology positions targeted by this span.
    #[must_use]
    pub const fn words(&self) -> usize {
        self.target.words()
    }
    /// The secondary language requested for this span.
    #[must_use]
    pub const fn target_lang(&self) -> &talkbank_model::model::LanguageCode {
        self.target.target_lang()
    }
    /// What the splice actually installed or retained.
    #[must_use]
    pub const fn disposition(&self) -> SpanSpliceDisposition {
        match &self.resolution {
            Ok(written) => SpanSpliceDisposition::Applied {
                external_relation_corrected: written.external_relation_corrected,
            },
            Err(reason) => SpanSpliceDisposition::Retained(*reason),
        }
    }

    /// Consume the receipt and separate written evidence from a retained span.
    pub fn into_installation(self) -> Result<WrittenSplice<E>, RetainedSplice> {
        self.resolution.map_err(|reason| RetainedSplice {
            target: self.target,
            reason,
        })
    }
}

/// Transcript-ordered outcomes of splicing L2 results into a `ChatFile`.
#[derive(Debug, Default)]
pub struct SpliceOutcome {
    spans: Vec<SpanSpliceOutcome>,
}

impl SpliceOutcome {
    /// Every attempted span, including retained placeholders.
    #[must_use]
    pub fn spans(&self) -> &[SpanSpliceOutcome] {
        &self.spans
    }
    /// Number of positions actually installed.
    #[must_use]
    pub fn spliced(&self) -> usize {
        self.spans
            .iter()
            .filter(|s| s.resolution.is_ok())
            .map(SpanSpliceOutcome::words)
            .sum()
    }
    /// Number of attempted positions retained. Unmerged spans are not counted.
    #[must_use]
    pub fn fallback(&self) -> usize {
        self.spans
            .iter()
            .filter(|s| s.resolution.is_err())
            .map(SpanSpliceOutcome::words)
            .sum()
    }
    /// Number of planned external relation corrections actually installed.
    #[must_use]
    pub fn gra_upgraded(&self) -> usize {
        self.spans
            .iter()
            .filter(|s| {
                matches!(
                    s.disposition(),
                    SpanSpliceDisposition::Applied {
                        external_relation_corrected: true
                    }
                )
            })
            .count()
    }
}

/// Reason an L2 splice retained `L2|xxx` for one or more
/// positions. Each variant doubles as a TODO bucket: a category is
/// a candidate for smarter merge logic that would *recover*
/// secondary morphology instead of falling back to `L2|xxx`.
/// `Display` emits the lower-case `snake_case` tag used in
/// `tracing::warn!` `category` fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SpliceFallbackCategory {
    SecondaryMultiRoot,
    SecondaryNoRoot,
    SecondaryCycle,
    SecondaryHeadOob,
    SpliceInvariantOther,
    HostAnchorUnreadable,
}

impl SpliceFallbackCategory {
    /// Classify the proposed grammar's validation error into a fallback
    /// bucket. Adding a new variant to `MappingError` should add a
    /// new arm here.
    fn from_mapping_error(err: &MappingError) -> Self {
        match err {
            MappingError::InvalidRoot { details } if details.contains("multiple") => {
                Self::SecondaryMultiRoot
            }
            MappingError::InvalidRoot { .. } => Self::SecondaryNoRoot,
            MappingError::CircularDependency { .. } => Self::SecondaryCycle,
            MappingError::InvalidHeadReference { .. } => Self::SecondaryHeadOob,
            MappingError::InvalidFeature(_)
            | MappingError::TerminatorAsWord { .. }
            | MappingError::RefusedStem { .. }
            | MappingError::InvalidDeprel { .. }
            | MappingError::Sentence(_)
            | MappingError::EmptyRangeComponents
            | MappingError::SpecialFormChunkCount { .. }
            | MappingError::TagMarkerAsClitic { .. } => Self::SpliceInvariantOther,
        }
    }
}

impl std::fmt::Display for SpliceFallbackCategory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let s = match self {
            Self::SecondaryMultiRoot => "secondary_multi_root",
            Self::SecondaryNoRoot => "secondary_no_root",
            Self::SecondaryCycle => "secondary_cycle",
            Self::SecondaryHeadOob => "secondary_head_oob",
            Self::SpliceInvariantOther => "splice_invariant_other",
            Self::HostAnchorUnreadable => "host_anchor_unreadable",
        };
        f.write_str(s)
    }
}

/// Render relations for the refusal log, without cloning either tier.
fn join_relations(relations: &[GrammaticalRelation]) -> String {
    relations
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(" ")
}

fn report_grammar_refusal(
    target: &SpliceTarget,
    secondary_gra: &str,
    edit: &CoordinatedSplicePlan<'_>,
    error: &MappingError,
) {
    let line_idx = target.address.line().raw();
    let target_lang = &target.target_lang;
    let category = SpliceFallbackCategory::from_mapping_error(error);
    let pre_splice_gra = join_relations(edit.original_relations());
    let proposed_gra = join_relations(edit.proposed_relations());
    if target.words == 1 {
        tracing::warn!(
            line_idx,
            word_idx = target.first_word.as_usize(),
            %target_lang,
            %category,
            invariant_error = %error,
            secondary_gras = ?[secondary_gra],
            host_pre_splice_gra = %pre_splice_gra,
            host_post_splice_gra = %proposed_gra,
            "L2 splice retained L2|xxx because the proposed grammar failed validation"
        );
    } else {
        tracing::warn!(
            line_idx,
            span_word_start = target.first_word.as_usize(),
            span_size = target.words,
            %target_lang,
            %category,
            invariant_error = %error,
            secondary_gras_per_position = ?[secondary_gra],
            host_pre_splice_gra = %pre_splice_gra,
            host_post_splice_gra = %proposed_gra,
            "L2 splice retained L2|xxx for the span because the proposed grammar failed validation"
        );
    }
}

/// Read the span attachment in the host's pre-splice numbering. Chatter
/// owns translation and refuses an anchor inside or dependent on the span.
fn current_root_anchor_for_attachment(
    mor: &MorTier,
    gra: &GraTier,
    attachment: &L2Attachment<super::plan::ExternalRelation>,
) -> Result<SpanRoot, AnchorError> {
    match attachment {
        L2Attachment::InternalRoot | L2Attachment::UtteranceRoot { .. } => {
            Ok(SpanRoot::UtteranceRoot)
        }
        L2Attachment::HostGovernor {
            source_word,
            source,
            relation,
        } => {
            let head = mor.governing_head_for_item(gra, *source_word)?;
            match head {
                GraHeadRef::Root => Ok(SpanRoot::UtteranceRoot),
                GraHeadRef::Word(chunk) => Ok(SpanRoot::HostChunk {
                    chunk,
                    relation: AttachmentRelation::new(relation.relation(source).to_chat_gra()?)?,
                }),
            }
        }
    }
}

/// Host dependents of the primary attachment source follow the secondary
/// span root. Other words retain their own counterpart's head chunk.
fn host_redirects(
    attachment: &L2Attachment<super::plan::ExternalRelation>,
    range: &std::ops::Range<usize>,
    root: BlockChunk,
) -> Result<HostRedirects, AnchorError> {
    let Some(source) = attachment.source_word() else {
        return Ok(HostRedirects::ByItem);
    };
    let source_word = source.as_usize();
    if !range.contains(&source_word) {
        return Err(AnchorError::SourceOutsideSpan {
            source_word,
            start: range.start,
            end: range.end,
        });
    }
    Ok(HostRedirects::PerItem(
        range
            .clone()
            .map(|item| {
                if item == source_word {
                    ItemTarget::Chunk(root)
                } else {
                    ItemTarget::Counterpart
                }
            })
            .collect(),
    ))
}

/// The attachment actually admitted, distinct from the requested plan.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AppliedAttachment {
    PlannedHost,
    UtteranceRoot,
    PrimaryRootFallback,
}

/// A coordinated edit and the attachment Chatter admitted against its host.
/// Only the BA3 grammar admission can issue write authority.
struct PreparedL2Splice<'a> {
    edit: CoordinatedSplicePlan<'a>,
    attachment: AppliedAttachment,
}

impl<'a> PreparedL2Splice<'a> {
    fn admit(
        self,
        report: impl FnOnce(&CoordinatedSplicePlan<'_>, &MappingError),
    ) -> Result<AdmittedL2Splice<'a>, SpliceRetentionReason> {
        if let Err(error) = validate_generated_gra(self.edit.proposed_relations()) {
            report(&self.edit, &error);
            return Err(SpliceRetentionReason::GrammarRefused);
        }
        Ok(AdmittedL2Splice(self))
    }
}

struct AdmittedL2Splice<'a>(PreparedL2Splice<'a>);

impl AdmittedL2Splice<'_> {
    fn commit(self) -> AppliedAttachment {
        self.0.edit.commit();
        self.0.attachment
    }
}

/// Retain a surviving primary root under BA3's generic DEP policy. When a
/// planned host anchor cannot be placed, try the utterance root. Chatter
/// admits the alternate once against the original host window.
fn fallback_root(refused: RootPlacementRefusal) -> Result<SpanRoot, AnchorError> {
    match refused {
        RootPlacementRefusal::UtteranceRootTaken { host_root } => Ok(SpanRoot::HostChunk {
            chunk: host_root,
            relation: AttachmentRelation::new(
                crate::morphosyntax::mapping_helpers::normalize_deprel("DEP", || {
                    "primary-root attachment policy".to_owned()
                })?,
            )?,
        }),
        RootPlacementRefusal::SpanRootDependsOnSpan { .. }
        | RootPlacementRefusal::SpanRootInReplacedRange { .. }
        | RootPlacementRefusal::SpanRootOutOfHost { .. } => Ok(SpanRoot::UtteranceRoot),
    }
}

fn prepare_with_primary_root_policy<'a>(
    mor: &'a mut MorTier,
    gra: &'a mut GraTier,
    range: std::ops::Range<usize>,
    block: SplicedBlock,
    root: SpanRoot,
    redirects: HostRedirects,
) -> Result<PreparedL2Splice<'a>, AnchorError> {
    let requested = match &root {
        SpanRoot::HostChunk { .. } => AppliedAttachment::PlannedHost,
        SpanRoot::UtteranceRoot => AppliedAttachment::UtteranceRoot,
    };
    let mut policy_error = None;
    let edit = mor
        .prepare_range_coordinated_with_root_fallback(
            gra,
            range,
            block,
            root,
            redirects,
            |refused| match fallback_root(refused) {
                Ok(alternate) => Some(alternate),
                Err(error) => {
                    policy_error = Some(error);
                    None
                }
            },
        )
        .map_err(|error| policy_error.unwrap_or(AnchorError::Unreadable(error)))?;
    let attachment = match edit.attachment() {
        SpliceAttachment::Requested => requested,
        SpliceAttachment::Fallback {
            refused: RootPlacementRefusal::UtteranceRootTaken { .. },
        } => AppliedAttachment::PrimaryRootFallback,
        SpliceAttachment::Fallback {
            refused:
                RootPlacementRefusal::SpanRootDependsOnSpan { .. }
                | RootPlacementRefusal::SpanRootInReplacedRange { .. }
                | RootPlacementRefusal::SpanRootOutOfHost { .. },
        } => AppliedAttachment::UtteranceRoot,
    };
    Ok(PreparedL2Splice { edit, attachment })
}

/// Overwrite `L2|xxx` MOR items with merged spans, consuming them.
///
/// Each [`MergedL2Span`] replaces the `%mor` items of its host words with
/// the secondary's items, and the matching `%gra` relations with the
/// secondary's span-relative relations, the span root reattached to the
/// host as its attachment says. Every span goes through chatter's
/// prepared range splice, which keeps the
/// span's cross-word heads (`la@s fecha@s bien@s`: `la` and `bien` both
/// under `fecha`) in one block.
///
/// BA3 checks the full proposed grammar before committing the splice.
/// A refusal leaves the original tiers, including the `L2|xxx` items.
///
/// Must be called AFTER `inject_results` has set `L2|xxx` on every `@s`
/// position.
pub fn splice_l2_into_chat(
    chat_file: &mut talkbank_model::model::ChatFile,
    merged: Vec<MergedL2Span>,
) -> SpliceOutcome {
    let mut spans = Vec::with_capacity(merged.len());
    splice_l2_with_evidence(chat_file, merged, |receipt| spans.push(receipt));
    SpliceOutcome { spans }
}

/// Splice the batch and release each span's evidence only through its own
/// successful writeback. All spans targeting one utterance share its host
/// tier lookup, in transcript order. The reporter receives each outcome
/// immediately after the splice settles, without buffering a second batch.
pub fn splice_l2_with_evidence<E>(
    chat_file: &mut talkbank_model::model::ChatFile,
    mut merged: Vec<MergedL2Span<E>>,
    mut report: impl FnMut(SpanSpliceOutcome<E>),
) {
    // Transcript order, whatever order the caller merged in (it batches by
    // language): each splice reads the %gra the previous ones left, so the
    // order is part of the result.
    merged.sort_by_key(|span| (span.address.line(), span.first_word));
    let mut merged = merged.into_iter().peekable();
    while let Some(first) = merged.next() {
        let line = first.address.line();
        let mut host = SpliceHost::at(chat_file, line.raw());
        let rest = std::iter::from_fn(|| merged.next_if(|span| span.address.line() == line));
        for span in std::iter::once(first).chain(rest) {
            report(splice_span(&mut host, span));
        }
    }
}

/// Borrows the destination tiers once for all spans at this utterance.
/// Each write uses the grammar the preceding span left in the same pair.
struct SpliceHost<'a> {
    mor: &'a mut MorTier,
    gra: Option<&'a mut GraTier>,
}

impl<'a> SpliceHost<'a> {
    fn at(
        chat: &'a mut talkbank_model::model::ChatFile,
        line_idx: usize,
    ) -> Result<Self, SpliceRetentionReason> {
        use talkbank_model::model::{DependentTier, Line};

        let Some(Line::Utterance(utt)) = chat.lines_mut().as_mut_slice().get_mut(line_idx) else {
            return Err(SpliceRetentionReason::MissingUtterance);
        };
        let mut mor = None;
        let mut gra = None;
        for tier in &mut utt.edit_tiers().dependent_tiers {
            match &mut tier.tier {
                DependentTier::Mor(m) => mor = Some(m),
                DependentTier::Gra(g) => gra = Some(g),
                _ => {}
            }
        }
        let mor = mor.ok_or(SpliceRetentionReason::MissingMorphology)?;
        Ok(Self { mor, gra })
    }
}

/// Settle the evidence together with its original destination, even when
/// looking up the destination already refused the write.
fn splice_span<E>(
    host: &mut Result<SpliceHost<'_>, SpliceRetentionReason>,
    span: MergedL2Span<E>,
) -> SpanSpliceOutcome<E> {
    let MergedL2Span {
        address,
        target_lang,
        first_word,
        block,
        grammar_summary,
        attachment,
        evidence,
    } = span;
    let target = SpliceTarget {
        address,
        first_word,
        words: block.items().len(),
        target_lang,
    };
    let resolution = match host {
        Ok(host) => apply_span(host, &target, block, attachment, grammar_summary).map(
            |external_relation_corrected| WrittenSplice {
                evidence,
                external_relation_corrected,
            },
        ),
        Err(reason) => Err(*reason),
    };
    SpanSpliceOutcome { target, resolution }
}

fn apply_span(
    host: &mut SpliceHost<'_>,
    target: &SpliceTarget,
    block: SplicedBlock,
    attachment: L2Attachment<super::plan::ExternalRelation>,
    secondary_gras: String,
) -> Result<bool, SpliceRetentionReason> {
    let mor = &mut *host.mor;
    let line_idx = target.address.line().raw();
    let start = target.first_word.as_usize();
    let words = target.words;
    let end = start
        .checked_add(words)
        .ok_or(SpliceRetentionReason::OutsideMorphology)?;
    let item_range = start..end;
    if item_range.end > mor.items().len() {
        return Err(SpliceRetentionReason::OutsideMorphology);
    }

    let Some(gra) = host.gra.as_deref_mut() else {
        // No %gra tier: only the %mor items change.
        for (slot, item) in mor.items_mut()[item_range]
            .iter_mut()
            .zip(block.items().iter().cloned())
        {
            *slot = item;
        }
        return Ok(false);
    };

    let anchor = match current_root_anchor_for_attachment(mor, gra, &attachment) {
        Ok(anchor) => anchor,
        Err(error) => {
            tracing::warn!(
                line_idx,
                span_word_start = start,
                span_size = words,
                target_lang = %target.target_lang,
                category = %SpliceFallbackCategory::HostAnchorUnreadable,
                %error,
                "L2 splice fell back to L2|xxx: the host anchor of the span \
                 root cannot be read"
            );
            return Err(SpliceRetentionReason::UnreadableHostAnchor);
        }
    };

    let prepared = (|| {
        let redirects = host_redirects(&attachment, &item_range, block.root_chunk())?;
        prepare_with_primary_root_policy(mor, gra, item_range, block, anchor, redirects)
    })();
    let prepared = match prepared {
        Ok(prepared) => prepared,
        Err(error) => {
            tracing::warn!(
                line_idx,
                span_word_start = start,
                target_lang = %target.target_lang,
                %error,
                "L2 splice refused; the primary placeholders are retained"
            );
            return Err(SpliceRetentionReason::InsertionRefused);
        }
    };

    let applied = prepared
        .admit(|edit, error| report_grammar_refusal(target, &secondary_gras, edit, error))?
        .commit();
    Ok(applied == AppliedAttachment::PlannedHost && attachment.corrected_deprel().is_some())
}

#[cfg(test)]
mod oracle_tests;

#[cfg(test)]
mod cardinality_tests {
    use super::*;
    use crate::morphosyntax::l2::deprel::UdDeprel;
    use crate::morphosyntax::l2::extract::{
        L2DeferredPosition, PrimaryHead, PrimaryStructuralInfo,
    };
    use crate::morphosyntax::l2::merge::MergedL2Span;
    use crate::morphosyntax::l2::plan::ExternalRelation;
    use talkbank_model::WriteChat;
    use talkbank_model::model::dependent_tier::GrammaticalRelation;
    use talkbank_model::model::dependent_tier::mor::{Mor, MorStem, MorWord, PosCategory};
    use talkbank_parser::TreeSitterParser;

    /// Guards: Refusal retains the original tiers and supplies the span's
    /// address and actual cause, including when Chatter prepares a splice
    /// around a host cycle that BA3's full grammar policy refuses.
    /// Kind: journey
    /// Not a type: A stale address or absent tier depends on the destination
    /// document. The coordinated plan also permits pre-existing host defects,
    /// so a real proposal determines whether BA3 may publish that grammar.
    /// State: Two authored utterances and admitted one-word blocks, all in memory.
    /// Concurrency: The test owns the document and consumes each splice once.
    #[test]
    fn refused_spans_keep_their_address_and_cause_without_changing_chat() {
        use talkbank_model::model::Line;

        let parser = TreeSitterParser::new().expect("fixture parser");
        let text = concat!(
            "@UTF8\n",
            "@Begin\n",
            "@Languages:\teng, spa\n",
            "@Participants:\tPAR Participant\n",
            "@ID:\teng|test|PAR|||||Participant|||\n",
            "*PAR:\thello .\n",
            "*PAR:\tI uno@s:spa go now .\n",
            "%mor:\tpron|I L2|xxx verb|go adv|now .\n",
            "%gra:\t1|0|ROOT 2|1|OBJ 3|4|DEP 4|3|DEP 5|1|PUNCT\n",
            "@End\n",
        );
        let mut chat =
            talkbank_parser_tests::test_error::strict_parse(parser.parse_chat_file(text))
                .expect("fixture syntax parses without errors")
                .into_document();
        let mut utterance_lines = chat
            .lines()
            .iter()
            .enumerate()
            .filter_map(|(index, line)| matches!(line, Line::Utterance(_)).then_some(index));
        let no_mor = utterance_lines.next().expect("first utterance");
        let cyclic_host = utterance_lines.next().expect("second utterance");
        let missing_utterance = chat.lines().len();
        let before = chat.unvalidated_text().into_unvalidated_string();
        let span = |line_idx, word| {
            MergedL2Span::for_splice_test(
                line_idx,
                MorItemIndex::new(word),
                vec![Mor::new(MorWord::new(
                    PosCategory::new("num").expect("fixture category"),
                    MorStem::new("uno").expect("fixture stem"),
                ))],
                vec![GrammaticalRelation::new(
                    talkbank_model::alignment::SemanticWordIndex1::new(1).expect("fixture index"),
                    talkbank_model::alignment::GraHeadRef::Root,
                    talkbank_model::GrammaticalRelationType::root(),
                )],
                L2Attachment::InternalRoot,
            )
            .expect("admitted splice fixture")
        };
        let outcome = splice_l2_into_chat(
            &mut chat,
            vec![
                span(missing_utterance, 0),
                span(cyclic_host, 1),
                span(no_mor, 0),
            ],
        );
        assert_eq!(chat.unvalidated_text().into_unvalidated_string(), before);
        let received: Vec<_> = outcome
            .spans()
            .iter()
            .map(|span| (span.line_idx(), span.disposition()))
            .collect();
        assert_eq!(
            received,
            [
                (
                    no_mor,
                    SpanSpliceDisposition::Retained(SpliceRetentionReason::MissingMorphology)
                ),
                (
                    cyclic_host,
                    SpanSpliceDisposition::Retained(SpliceRetentionReason::GrammarRefused)
                ),
                (
                    missing_utterance,
                    SpanSpliceDisposition::Retained(SpliceRetentionReason::MissingUtterance)
                ),
            ]
        );
    }

    /// A deferred position in the primary tree, with no governor category
    /// observation needed for this splice fixture.
    fn deferred_position(
        line_idx: usize,
        word_idx: usize,
        target_lang: &str,
        primary_deprel: &str,
        primary_head: usize,
    ) -> L2DeferredPosition {
        L2DeferredPosition::for_test(
            line_idx,
            MorItemIndex::new(word_idx),
            target_lang,
            "word",
            PrimaryStructuralInfo::for_test(
                primary_deprel,
                // The UD head id the primary gave, as the host word it
                // lies in (fixtures have no contractions, so id `n` is
                // word `n - 1`).
                match primary_head.checked_sub(1) {
                    None => PrimaryHead::Root,
                    Some(word) => PrimaryHead::Word {
                        item: MorItemIndex::new(word),
                        observed: None,
                    },
                },
            ),
        )
    }

    /// Phrasal-verb particle: an `@s` word whose merge corrects the external
    /// relation to `compound:prt`.
    ///
    /// Guards: a `Corrected` external relation is projected to its CHAT form
    ///   (`COMPOUND-PRT`) and written on the span root under the host
    ///   governor read from the host `%gra`, and only then counted in
    ///   `gra_upgraded`.
    /// Kind: policy
    /// Not a type: the splice oracle exercises only primary relations; that a
    ///   correction replaces the primary label, and how a UD label becomes a
    ///   CHAT label, are choices of this crate that no chatter type states.
    /// State: none; one parsed host utterance and one in-memory merged result.
    /// Concurrency: none; a single owned `ChatFile` is spliced and read back.
    #[test]
    fn phrasal_verb_particle_preserves_terminator_gra() {
        // Host: `wake up .` where `up@s` is the L2 particle. Primary says
        // "up" is advmod of "wake".
        let chat_text = "@UTF8\n\
                         @Begin\n\
                         @Languages:\teng, fra\n\
                         @Participants:\tPAR Participant\n\
                         @ID:\teng|test|PAR|||||Participant|||\n\
                         *PAR:\twake up .\n\
                         %mor:\tverb|wake L2|xxx .\n\
                         %gra:\t1|0|ROOT 2|1|DEP 3|1|PUNCT\n\
                         @End\n";
        let parser = TreeSitterParser::new().unwrap();
        let mut chat_file =
            talkbank_parser_tests::test_error::strict_parse(parser.parse_chat_file(chat_text))
                .expect("fixture parses without errors")
                .into_document();
        let line_idx = chat_file
            .lines()
            .iter()
            .position(|l| matches!(l, talkbank_model::model::Line::Utterance(_)))
            .unwrap();

        let deferred = vec![deferred_position(line_idx, 1, "fra", "advmod", 1)];
        let merged = vec![Some(PositionResult {
            mor: Mor::new(MorWord::new(
                PosCategory::new("part").expect("fixture PosCategory"),
                MorStem::new("up").expect("fixture MorStem"),
            )),
            // The secondary's own analysis of the one-word span: its root.
            // The splice writes the corrected relation on it.
            gras: vec![GrammaticalRelation::new(
                talkbank_model::alignment::SemanticWordIndex1::new(1).expect("fixture index"),
                talkbank_model::alignment::GraHeadRef::from_raw(0),
                talkbank_model::GrammaticalRelationType::new("ROOT")
                    .expect("valid fixture relation"),
            )],
            attachment: host_attachment(0, "compound:prt"),
        })];

        let outcome = splice_positions(&mut chat_file, &deferred, merged);
        assert_eq!(outcome.spliced, 1, "{outcome:?}");
        assert_eq!(outcome.fallback, 0);
        assert_eq!(
            outcome.gra_upgraded, 1,
            "the corrected relation was written"
        );
        // The span root takes the corrected relation (CHAT form of
        // `compound:prt`) under `wake`, and the terminator is untouched.
        assert_eq!(
            gra_line(&chat_file, line_idx),
            "%gra:\t1|0|ROOT 2|1|COMPOUND-PRT 3|1|PUNCT"
        );
    }

    /// Spans splice in transcript order whatever order the caller merged
    /// them in (the dispatcher batches by language). Each splice reads the
    /// %gra the previous ones left, so the order is part of the result.
    ///
    /// Guards: two spans handed to `splice_l2_into_chat` in either order
    ///   write the same `%gra`, a growing span before a host-governed one.
    /// Kind: measurement
    /// Not a type: the caller's batching order is a plain `Vec`; a sorted
    ///   span collection would make this unrepresentable, but the splice
    ///   already sorts at its one entry point, so this pins that sort.
    /// State: none; the same authored transcript parsed twice in memory.
    /// Concurrency: none; each rendering owns its own parsed document.
    #[test]
    fn spans_splice_in_transcript_order_whatever_the_input_order() {
        let chat_text = "@UTF8\n\
                         @Begin\n\
                         @Languages:\teng, spa, fra\n\
                         @Participants:\tPAR Participant\n\
                         @ID:\teng|test|PAR|||||Participant|||\n\
                         *PAR:\thost uno bridge dos tail .\n\
                         %mor:\tverb|host L2|xxx noun|bridge L2|xxx noun|tail .\n\
                         %gra:\t1|0|ROOT 2|1|DEP 3|1|OBJ 4|5|DEP 5|1|OBL 6|1|PUNCT\n\
                         @End\n";
        let parser = TreeSitterParser::new().unwrap();
        let line_idx =
            talkbank_parser_tests::test_error::strict_parse(parser.parse_chat_file(chat_text))
                .expect("fixture parses without errors")
                .lines()
                .iter()
                .position(|l| matches!(l, talkbank_model::model::Line::Utterance(_)))
                .expect("fixture has an utterance");
        let spans = |source: &L2DeferredPosition, other: &L2DeferredPosition| {
            vec![
                MergedL2Span::for_splice_test(
                    line_idx,
                    source.word_idx(),
                    vec![
                        Mor::new(MorWord::new(
                            PosCategory::new("noun").expect("fixture PosCategory"),
                            MorStem::new("uno").expect("fixture MorStem"),
                        ))
                        .with_post_clitic(MorWord::new(
                            PosCategory::new("pron").expect("fixture PosCategory"),
                            MorStem::new("lo").expect("fixture MorStem"),
                        )),
                    ],
                    vec![
                        GrammaticalRelation::new(
                            talkbank_model::alignment::SemanticWordIndex1::new(1)
                                .expect("fixture index"),
                            talkbank_model::alignment::GraHeadRef::from_raw(0),
                            talkbank_model::GrammaticalRelationType::new("ROOT")
                                .expect("valid fixture relation"),
                        ),
                        GrammaticalRelation::new(
                            talkbank_model::alignment::SemanticWordIndex1::new(2)
                                .expect("fixture index"),
                            talkbank_model::alignment::GraHeadRef::from_raw(1),
                            talkbank_model::GrammaticalRelationType::new("OBJ")
                                .expect("valid fixture relation"),
                        ),
                    ],
                    L2Attachment::HostGovernor {
                        source_word: source.word_idx(),
                        source: source.primary().clone(),
                        relation: ExternalRelation::Primary,
                    },
                )
                .expect("admitted splice fixture"),
                MergedL2Span::for_splice_test(
                    line_idx,
                    other.word_idx(),
                    vec![Mor::new(MorWord::new(
                        PosCategory::new("noun").expect("fixture PosCategory"),
                        MorStem::new("dos").expect("fixture MorStem"),
                    ))],
                    vec![GrammaticalRelation::new(
                        talkbank_model::alignment::SemanticWordIndex1::new(1)
                            .expect("fixture index"),
                        talkbank_model::alignment::GraHeadRef::from_raw(0),
                        talkbank_model::GrammaticalRelationType::new("ROOT")
                            .expect("valid fixture relation"),
                    )],
                    L2Attachment::HostGovernor {
                        source_word: other.word_idx(),
                        source: other.primary().clone(),
                        relation: ExternalRelation::Primary,
                    },
                )
                .expect("admitted splice fixture"),
            ]
        };
        let uno = deferred_position(line_idx, 1, "spa", "obj", 1);
        let dos = deferred_position(line_idx, 3, "fra", "nmod", 5);
        let render = |reverse: bool| {
            let mut chat_file =
                talkbank_parser_tests::test_error::strict_parse(parser.parse_chat_file(chat_text))
                    .expect("fixture parses without errors")
                    .into_document();
            let mut merged = spans(&uno, &dos);
            if reverse {
                merged.reverse();
            }
            let outcome = splice_l2_into_chat(&mut chat_file, merged);
            assert_eq!(outcome.spliced(), 2, "{outcome:?}");
            let talkbank_model::model::Line::Utterance(utt) = &chat_file.lines()[line_idx] else {
                unreachable!()
            };
            utt.gra_tier().map(|gra| gra.to_chat_string())
        };
        assert_eq!(render(true), render(false));
    }

    /// Where a test position's span root attaches, by index into the
    /// test's `deferred` list.
    enum TestAttachment {
        Internal,
        Host(usize, &'static str),
    }

    /// One word's result as these tests state it. [`splice_positions`]
    /// groups consecutive results into spans the way the plan groups
    /// words, each span taking its first position's attachment.
    struct PositionResult {
        mor: Mor,
        gras: Vec<GrammaticalRelation>,
        attachment: TestAttachment,
    }

    /// Group per-word results into merged spans (a `None` breaks a span and
    /// counts as a fallback) and splice them.
    #[derive(Debug)]
    struct TestSpliceCounts {
        spliced: usize,
        fallback: usize,
        gra_upgraded: usize,
    }

    fn splice_positions(
        chat_file: &mut talkbank_model::model::ChatFile,
        deferred: &[L2DeferredPosition],
        merged: Vec<Option<PositionResult>>,
    ) -> TestSpliceCounts {
        let attachment = |test: &TestAttachment| match *test {
            TestAttachment::Internal => L2Attachment::InternalRoot,
            // The test's relation is the primary's when it matches it, and
            // otherwise the merge's correction.
            TestAttachment::Host(source, deprel) => {
                let primary = deferred[source].primary().clone();
                let relation = if primary.deprel().as_str() == deprel {
                    ExternalRelation::Primary
                } else {
                    ExternalRelation::Corrected(UdDeprel::new(deprel))
                };
                L2Attachment::HostGovernor {
                    source_word: deferred[source].word_idx(),
                    source: primary,
                    relation,
                }
            }
        };
        let mut runs: Vec<Vec<(&L2DeferredPosition, PositionResult)>> = Vec::new();
        let mut unmerged = 0;
        let mut previous: Option<&L2DeferredPosition> = None;
        for (position, result) in deferred.iter().zip(merged) {
            let Some(result) = result else {
                unmerged += 1;
                previous = None;
                continue;
            };
            let extends = previous.is_some_and(|previous| {
                previous.line_idx() == position.line_idx()
                    && previous.target_lang() == position.target_lang()
                    && crate::morphosyntax::l2::plan::follows(
                        previous.word_idx(),
                        position.word_idx(),
                    )
            });
            match runs.last_mut() {
                Some(run) if extends => run.push((position, result)),
                Some(_) | None => runs.push(vec![(position, result)]),
            }
            previous = Some(position);
        }
        let spans = runs
            .into_iter()
            .filter_map(|run| {
                let words = run.len();
                let (first, first_result) = &run[0];
                let span_attachment = attachment(&first_result.attachment);
                let line_idx = first.line_idx();
                let first_word = first.word_idx();
                let (mors, gras): (Vec<Mor>, Vec<Vec<GrammaticalRelation>>) = run
                    .into_iter()
                    .map(|(_, result)| (result.mor, result.gras))
                    .unzip();
                match MergedL2Span::for_splice_test(
                    line_idx,
                    first_word,
                    mors,
                    gras.into_iter()
                        .flatten()
                        .enumerate()
                        .map(|(position, relation)| {
                            let index = u32::try_from(position + 1)
                                .ok()
                                .and_then(|n| {
                                    talkbank_model::alignment::SemanticWordIndex1::new(n).ok()
                                })
                                .expect("fixture position fits a %gra index");
                            let head = relation.head();
                            GrammaticalRelation::new(index, head, relation.into_relation())
                        })
                        .collect(),
                    span_attachment,
                ) {
                    Ok(span) => Some(span),
                    Err(error) => {
                        assert!(!error.to_string().is_empty(), "refusal keeps a diagnostic");
                        unmerged += words;
                        None
                    }
                }
            })
            .collect();
        let outcome = splice_l2_into_chat(chat_file, spans);
        TestSpliceCounts {
            spliced: outcome.spliced(),
            fallback: outcome.fallback() + unmerged,
            gra_upgraded: outcome.gra_upgraded(),
        }
    }

    /// Test helper: a span root attached under the host governor of the
    /// position at `source`, with `deprel`.
    fn host_attachment(source: usize, deprel: &'static str) -> TestAttachment {
        TestAttachment::Host(source, deprel)
    }

    /// A one-utterance file with the given main tier and host tiers.
    fn host_file(main: &str, mor: &str, gra: &str) -> (talkbank_model::model::ChatFile, usize) {
        let chat_text = format!(
            "@UTF8\n@Begin\n@Languages:\teng, spa\n@Participants:\tPAR Participant\n\
             @ID:\teng|test|PAR|||||Participant|||\n*PAR:\t{main}\n%mor:\t{mor}\n\
             %gra:\t{gra}\n@End\n"
        );
        let parser = TreeSitterParser::new().expect("parser");
        let chat_file =
            talkbank_parser_tests::test_error::strict_parse(parser.parse_chat_file(&chat_text))
                .expect("fixture parses without errors")
                .into_document();
        let line_idx = chat_file
            .lines()
            .iter()
            .position(|l| matches!(l, talkbank_model::model::Line::Utterance(_)))
            .expect("fixture has an utterance");
        (chat_file, line_idx)
    }

    /// The `%gra` line of the fixture's utterance.
    fn gra_line(chat_file: &talkbank_model::model::ChatFile, line_idx: usize) -> String {
        let talkbank_model::model::Line::Utterance(utt) = &chat_file.lines()[line_idx] else {
            unreachable!("the fixture line is an utterance")
        };
        utt.gra_tier()
            .map(|gra| gra.to_chat_string())
            .expect("the fixture line has a %gra tier")
    }

    /// A corrected relation is counted only where it was written.
    ///
    /// `dos` attaches outside the span to `casa`, but `casa` depends on the
    /// span (`uno`), so attaching the span root to it would make a cycle:
    /// the span root stays the utterance root, and the corrected relation
    /// is written nowhere. `gra_upgraded` used to count it anyway, one per
    /// span with a correction.
    ///
    /// Guards: when the planned host attachment would close a cycle and the
    ///   span root stays the utterance root instead, the planned correction is
    ///   not reported as written.
    /// Kind: measurement
    /// Not a type: `AppliedAttachment` already separates the planned host from
    ///   the utterance-root retry; this pins that the count is derived from the
    ///   applied attachment and not from the plan.
    /// State: none; an authored host where the governor depends on the span.
    /// Concurrency: none; one owned document, spliced once.
    #[test]
    fn an_unwritten_correction_is_not_counted() {
        let (mut chat_file, line_idx) = host_file(
            "uno@s:spa dos@s:spa casa .",
            "L2|xxx L2|xxx noun|casa .",
            "1|0|ROOT 2|3|OBJ 3|1|NMOD 4|1|PUNCT",
        );
        let deferred = vec![
            deferred_position(line_idx, 0, "spa", "root", 0),
            deferred_position(line_idx, 1, "spa", "obj", 3),
        ];
        let merged = vec![
            Some(PositionResult {
                mor: Mor::new(MorWord::new(
                    PosCategory::new("num").expect("fixture PosCategory"),
                    MorStem::new("uno").expect("fixture MorStem"),
                )),
                gras: vec![GrammaticalRelation::new(
                    talkbank_model::alignment::SemanticWordIndex1::new(1).expect("fixture index"),
                    talkbank_model::alignment::GraHeadRef::from_raw(2),
                    talkbank_model::GrammaticalRelationType::new("NUMMOD")
                        .expect("valid fixture relation"),
                )],
                attachment: host_attachment(1, "nmod"),
            }),
            Some(PositionResult {
                mor: Mor::new(MorWord::new(
                    PosCategory::new("noun").expect("fixture PosCategory"),
                    MorStem::new("dos").expect("fixture MorStem"),
                )),
                gras: vec![GrammaticalRelation::new(
                    talkbank_model::alignment::SemanticWordIndex1::new(2).expect("fixture index"),
                    talkbank_model::alignment::GraHeadRef::from_raw(0),
                    talkbank_model::GrammaticalRelationType::new("ROOT")
                        .expect("valid fixture relation"),
                )],
                attachment: TestAttachment::Internal,
            }),
        ];

        let outcome = splice_positions(&mut chat_file, &deferred, merged);

        assert_eq!(outcome.spliced, 2, "{outcome:?}");
        let gra = gra_line(&chat_file, line_idx);
        assert!(
            gra.contains(" 2|0|ROOT "),
            "the span root stays the root: {gra}"
        );
        assert_eq!(outcome.gra_upgraded, 0, "no corrected relation was written");
    }
}
