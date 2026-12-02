//! Splice merged L2 morphology back into a `ChatFile`.
//!
//! Overwrites `L2|xxx` MOR items with pre-mapped `Mor` items from the
//! structural merge algorithm, and optionally corrects GRA deprels.

use super::merge::MergedL2Span;
use super::plan::{L2Attachment, RelationStage};
use talkbank_model::alignment::{GraHeadRef, MorItemIndex};
use talkbank_model::model::dependent_tier::mor::tier::CoordinatedMutationError;
use talkbank_model::model::dependent_tier::{
    AttachmentRelation, BlockChunk, GraTier, HostRedirects, ItemTarget, MorTier,
    RootRelationUnderHost, SpanRoot, SplicedBlock, SplicedBlockError,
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
    /// The secondary relations do not form an admitted tree.
    #[error(transparent)]
    Block(#[from] SplicedBlockError),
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
    /// The resulting grammar failed validation and was rolled back.
    GrammarRolledBack,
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

/// A splice result bound to the span that produced it. Only the splice
/// producer constructs this receipt; counts are derived from these receipts.
#[derive(Debug)]
pub struct SpanSpliceOutcome {
    line_idx: usize,
    first_word: MorItemIndex,
    words: usize,
    target_lang: talkbank_model::model::LanguageCode,
    disposition: SpanSpliceDisposition,
}

impl SpanSpliceOutcome {
    /// Zero-based position in the source AST's line sequence, not a text line.
    #[must_use]
    pub const fn line_idx(&self) -> usize {
        self.line_idx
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
    /// What the splice actually installed or retained.
    #[must_use]
    pub const fn disposition(&self) -> SpanSpliceDisposition {
        self.disposition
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
            .filter(|s| matches!(s.disposition, SpanSpliceDisposition::Applied { .. }))
            .map(|s| s.words)
            .sum()
    }
    /// Number of attempted positions retained. Unmerged spans are not counted.
    #[must_use]
    pub fn fallback(&self) -> usize {
        self.spans
            .iter()
            .filter(|s| matches!(s.disposition, SpanSpliceDisposition::Retained(_)))
            .map(|s| s.words)
            .sum()
    }
    /// Number of planned external relation corrections actually installed.
    #[must_use]
    pub fn gra_upgraded(&self) -> usize {
        self.spans
            .iter()
            .filter(|s| {
                matches!(
                    s.disposition,
                    SpanSpliceDisposition::Applied {
                        external_relation_corrected: true
                    }
                )
            })
            .count()
    }
}

/// Reason an L2 splice rolled back to `L2|xxx` for one or more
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
    /// Classify the splice's post-validation error into a fallback
    /// bucket. Adding a new variant to `MappingError` should add a
    /// new arm here.
    fn from_mapping_error(err: &crate::morphosyntax::MappingError) -> Self {
        use crate::morphosyntax::MappingError;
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

/// Render a slice of `GrammaticalRelation` as the `%gra` body
/// (`index|head|relation` per relation, space-separated). Used in
/// fallback `tracing::warn!` messages on the rollback path.
fn join_relations(relations: &[talkbank_model::model::GrammaticalRelation]) -> String {
    relations
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(" ")
}

/// Outcome of the post-splice invariant gate; `splice_span` updates its
/// `outcome` counters off this result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SpliceValidationResult {
    /// Splice output passed `validate_generated_gra`; commit.
    Valid,
    /// Splice output failed validation; tiers were restored from the
    /// snapshots and the affected words were reset to `L2|xxx`.
    RolledBack,
}

/// Position descriptor for a splice fallback's `tracing::warn!`
/// payload. A one-word span reports its host word; a longer span
/// reports its first host word and size, matching the shape of
/// `splice_range_coordinated`'s `item_range` argument.
#[derive(Debug, Clone, Copy)]
enum SplicePositionDescriptor {
    SingleWord { word_idx: MorItemIndex },
    Span { range_start: usize, size: usize },
}

/// Bundle of warn-fields that don't depend on the splice outcome.
/// Keeps the `validate_or_rollback_splice` signature compact.
struct SpliceFallbackContext<'a> {
    line_idx: usize,
    target_lang: &'a talkbank_model::model::LanguageCode,
    position: SplicePositionDescriptor,
}

/// Validate the post-splice gra against the structural invariants
/// (`validate_generated_gra`); on failure, restore the pre-splice
/// snapshots, reset the affected `word_indices_to_reset` to
/// `L2|xxx`, and emit a categorized `tracing::warn!`.
///
/// The `secondary_gras_summary` closure is only invoked on the
/// rollback path so the success path pays no diagnostic-building
/// cost. The caller derives a span disposition from this validation result.
///
/// This is the single chokepoint for the "no invalid CHAT shipped
/// downstream" guarantee: any future change to the rollback shape
/// (categories, warn fields, fallback policy) lands here once
/// instead of being mirrored in both branches.
fn validate_or_rollback_splice(
    mor: &mut talkbank_model::model::dependent_tier::MorTier,
    gra: &mut talkbank_model::model::dependent_tier::GraTier,
    mor_snapshot: talkbank_model::model::dependent_tier::MorTier,
    gra_snapshot: talkbank_model::model::dependent_tier::GraTier,
    secondary_gras_summary: impl FnOnce() -> Vec<String>,
    ctx: SpliceFallbackContext<'_>,
) -> SpliceValidationResult {
    let Err(invariant_err) =
        crate::morphosyntax::gra_validate::validate_generated_gra(gra.relations())
    else {
        return SpliceValidationResult::Valid;
    };

    let category = SpliceFallbackCategory::from_mapping_error(&invariant_err);
    let pre_splice_gra = join_relations(gra_snapshot.relations());
    let post_splice_gra = join_relations(gra.relations());
    let secondary_gras = secondary_gras_summary();

    *mor = mor_snapshot;
    *gra = gra_snapshot;

    match ctx.position {
        SplicePositionDescriptor::SingleWord { word_idx } => {
            tracing::warn!(
                line_idx = ctx.line_idx,
                word_idx = word_idx.as_usize(),
                target_lang = %ctx.target_lang,
                category = %category,
                invariant_error = %invariant_err,
                secondary_gras = ?secondary_gras,
                host_pre_splice_gra = %pre_splice_gra,
                host_post_splice_gra = %post_splice_gra,
                "L2 splice fell back to L2|xxx because secondary input \
                 would have produced invalid CHAT (post-splice gra fails \
                 structural invariants); see this warning's category for \
                 the smarter-merge TODO bucket"
            );
        }
        SplicePositionDescriptor::Span { range_start, size } => {
            tracing::warn!(
                line_idx = ctx.line_idx,
                span_word_start = range_start,
                span_size = size,
                target_lang = %ctx.target_lang,
                category = %category,
                invariant_error = %invariant_err,
                secondary_gras_per_position = ?secondary_gras,
                host_pre_splice_gra = %pre_splice_gra,
                host_post_splice_gra = %post_splice_gra,
                "L2 multi-position splice fell back to L2|xxx for the \
                 whole span because secondary input would have produced \
                 invalid CHAT (post-splice gra fails structural \
                 invariants); see this warning's category for the \
                 smarter-merge TODO bucket"
            );
        }
    }

    SpliceValidationResult::RolledBack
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

/// Retain the primary root when the secondary requests the utterance root
/// but a host root survives outside the span. This is the explicit generic
/// DEP policy; the splice itself never invents that relation.
fn splice_with_primary_root_policy(
    mor: &mut MorTier,
    gra: &mut GraTier,
    range: std::ops::Range<usize>,
    block: SplicedBlock,
    root: SpanRoot,
    redirects: HostRedirects,
) -> Result<AppliedAttachment, AnchorError> {
    let planned = match &root {
        SpanRoot::HostChunk { .. } => AppliedAttachment::PlannedHost,
        SpanRoot::UtteranceRoot => AppliedAttachment::UtteranceRoot,
    };
    match mor.splice_range_coordinated(gra, range.clone(), block.clone(), root, redirects.clone()) {
        Ok(()) => Ok(planned),
        Err(CoordinatedMutationError::UtteranceRootTaken { host_root }) => {
            mor.splice_range_coordinated(
                gra,
                range,
                block,
                SpanRoot::HostChunk {
                    chunk: host_root,
                    relation: AttachmentRelation::new(
                        crate::morphosyntax::mapping_helpers::normalize_deprel("DEP", || {
                            "primary-root attachment policy".to_owned()
                        })?,
                    )?,
                },
                redirects,
            )?;
            Ok(AppliedAttachment::PrimaryRootFallback)
        }
        Err(
            CoordinatedMutationError::SpanRootDependsOnSpan { .. }
            | CoordinatedMutationError::SpanRootInReplacedRange { .. }
            | CoordinatedMutationError::SpanRootOutOfHost { .. },
        ) => {
            // Retry as the utterance root only if admission proves the
            // primary root is being replaced, not surviving outside it.
            mor.splice_range_coordinated(gra, range, block, SpanRoot::UtteranceRoot, redirects)?;
            Ok(AppliedAttachment::UtteranceRoot)
        }
        Err(error) => Err(AnchorError::Unreadable(error)),
    }
}

/// Overwrite `L2|xxx` MOR items with merged spans, consuming them.
///
/// Each [`MergedL2Span`] replaces the `%mor` items of its host words with
/// the secondary's items, and the matching `%gra` relations with the
/// secondary's span-relative relations, the span root reattached to the
/// host as its attachment says. Every span goes through chatter's
/// range splice ([`MorTier::splice_range_coordinated`]), which keeps the
/// span's cross-word heads (`la@s fecha@s bien@s`: `la` and `bien` both
/// under `fecha`) in one block.
///
/// Every span is validated after splicing and rolled back to `L2|xxx` if
/// the result breaks a `%gra` invariant.
///
/// Must be called AFTER `inject_results` has set `L2|xxx` on every `@s`
/// position.
///
/// [`MorTier::splice_range_coordinated`]: talkbank_model::model::MorTier::splice_range_coordinated
pub fn splice_l2_into_chat(
    chat_file: &mut talkbank_model::model::ChatFile,
    mut merged: Vec<MergedL2Span>,
) -> SpliceOutcome {
    // Transcript order, whatever order the caller merged in (it batches by
    // language): each splice reads the %gra the previous ones left, so the
    // order is part of the result.
    merged.sort_by_key(|span| (span.line_idx, span.first_word));
    let mut outcome = SpliceOutcome::default();
    for span in merged {
        let line_idx = span.line_idx;
        let first_word = span.first_word;
        let words = span.block.items().len();
        let target_lang = span.target_lang.clone();
        let disposition = splice_span(chat_file, span);
        outcome.spans.push(SpanSpliceOutcome {
            line_idx,
            first_word,
            words,
            target_lang,
            disposition,
        });
    }
    outcome
}

/// Splice one merged span into its host utterance.
fn splice_span(
    chat_file: &mut talkbank_model::model::ChatFile,
    span: MergedL2Span,
) -> SpanSpliceDisposition {
    use SpanSpliceDisposition::{Applied, Retained};
    use talkbank_model::model::DependentTier;
    use talkbank_model::model::Line;

    let words = span.block.items().len();
    let Some(Line::Utterance(utt)) = chat_file.lines_mut().as_mut_slice().get_mut(span.line_idx)
    else {
        return Retained(SpliceRetentionReason::MissingUtterance);
    };
    let mut mor_tier = None;
    let mut gra_tier = None;
    for tier in &mut utt.edit_tiers().dependent_tiers {
        match &mut tier.tier {
            DependentTier::Mor(m) => mor_tier = Some(m),
            DependentTier::Gra(g) => gra_tier = Some(g),
            _ => {}
        }
    }
    let Some(mor) = mor_tier else {
        return Retained(SpliceRetentionReason::MissingMorphology);
    };
    let start = span.first_word.as_usize();
    let item_range = start..start + words;
    if item_range.end > mor.items().len() {
        return Retained(SpliceRetentionReason::OutsideMorphology);
    }

    let Some(gra) = gra_tier else {
        // No %gra tier: only the %mor items change.
        for (slot, item) in mor.items_mut()[item_range]
            .iter_mut()
            .zip(span.block.items().iter().cloned())
        {
            *slot = item;
        }
        return Applied {
            external_relation_corrected: false,
        };
    };

    let anchor = match current_root_anchor_for_attachment(mor, gra, &span.attachment) {
        Ok(anchor) => anchor,
        Err(error) => {
            tracing::warn!(
                line_idx = span.line_idx,
                span_word_start = start,
                span_size = words,
                target_lang = %span.target_lang,
                category = %SpliceFallbackCategory::HostAnchorUnreadable,
                %error,
                "L2 splice fell back to L2|xxx: the host anchor of the span \
                 root cannot be read"
            );
            return Retained(SpliceRetentionReason::UnreadableHostAnchor);
        }
    };

    // Whole-tier snapshot for rollback: chatter's splices re-index and
    // re-head relations across the WHOLE host %gra, not just the block.
    let mor_snapshot = mor.clone();
    let gra_snapshot = gra.clone();
    let secondary_gras = span.grammar_summary;

    let position = match words {
        1 => SplicePositionDescriptor::SingleWord {
            word_idx: span.first_word,
        },
        _ => SplicePositionDescriptor::Span {
            range_start: start,
            size: words,
        },
    };
    let prepared = (|| {
        let block = span.block;
        let redirects = host_redirects(&span.attachment, &item_range, block.root_chunk())?;
        splice_with_primary_root_policy(mor, gra, item_range.clone(), block, anchor, redirects)
    })();
    let applied_attachment = match prepared {
        Ok(applied_attachment) => applied_attachment,
        Err(error) => {
            tracing::warn!(
                line_idx = span.line_idx,
                span_word_start = start,
                target_lang = %span.target_lang,
                %error,
                "L2 splice refused; the primary placeholders are retained"
            );
            return Retained(SpliceRetentionReason::InsertionRefused);
        }
    };

    match validate_or_rollback_splice(
        mor,
        gra,
        mor_snapshot,
        gra_snapshot,
        || vec![secondary_gras],
        SpliceFallbackContext {
            line_idx: span.line_idx,
            target_lang: &span.target_lang,
            position,
        },
    ) {
        SpliceValidationResult::Valid => {
            // A correction counts where it was written.
            Applied {
                external_relation_corrected: applied_attachment == AppliedAttachment::PlannedHost
                    && span.attachment.corrected_deprel().is_some(),
            }
        }
        SpliceValidationResult::RolledBack => Retained(SpliceRetentionReason::GrammarRolledBack),
    }
}

#[cfg(test)]
mod oracle_tests;

#[cfg(test)]
mod cardinality_tests {
    use super::*;
    use crate::morphosyntax::l2::deprel::UdDeprel;
    use crate::morphosyntax::l2::extract::{L2DeferredPosition, PrimaryStructuralInfo};
    use crate::morphosyntax::l2::merge::MergedL2Span;
    use crate::morphosyntax::l2::plan::ExternalRelation;
    use talkbank_model::WriteChat;
    use talkbank_model::model::dependent_tier::GrammaticalRelation;
    use talkbank_model::model::dependent_tier::mor::{Mor, MorStem, MorWord, PosCategory};
    use talkbank_parser::TreeSitterParser;

    /// A span whose utterance or `%mor` tier is missing is retained, not
    /// written, and its receipt keeps its own address and cause.
    ///
    /// Guards: `splice_l2_into_chat` sorts spans into transcript order before
    ///   receipting them, names `MissingUtterance` for a line that is not an
    ///   utterance and `MissingMorphology` for an utterance with no `%mor`, and
    ///   leaves the CHAT text byte-identical when nothing could be written.
    /// Kind: measurement
    /// Not a type: `MergedL2Span` carries a bare AST line position planned
    ///   against an earlier document; whether that line still holds an
    ///   utterance with a `%mor` tier is only known when the splice looks at
    ///   the document it is handed.
    /// State: none; one parsed transcript with no dependent tiers and two
    ///   admitted one-word blocks built in memory.
    /// Concurrency: none; the splice mutates a document owned by this test.
    #[test]
    fn refused_spans_keep_their_address_and_cause_without_changing_chat() {
        let parser = TreeSitterParser::new().unwrap();
        let mut chat = talkbank_parser_tests::test_error::strict_parse(parser.parse_chat_file("@UTF8\n@Begin\n@Languages:\teng\n@Participants:\tPAR Participant\n@ID:\teng|test|PAR|||||Participant|||\n*PAR:\thello .\n@End\n",))
        .expect("fixture parses without errors")
        .into_document();
        let line = chat
            .lines()
            .iter()
            .position(|line| matches!(line, talkbank_model::model::Line::Utterance(_)))
            .unwrap();
        let before = chat.unvalidated_text().into_unvalidated_string();
        let span = |line_idx| {
            MergedL2Span::for_splice_test(
                line_idx,
                MorItemIndex::new(0),
                vec![Mor::new(MorWord::new(
                    PosCategory::new("noun").expect("fixture PosCategory"),
                    MorStem::new("hello").expect("fixture MorStem"),
                ))],
                vec![GrammaticalRelation::new(
                    talkbank_model::alignment::SemanticWordIndex1::new(1).expect("fixture index"),
                    talkbank_model::alignment::GraHeadRef::from_raw(0),
                    talkbank_model::GrammaticalRelationType::root(),
                )],
                L2Attachment::InternalRoot,
            )
            .expect("admitted splice fixture")
        };
        let outcome = splice_l2_into_chat(&mut chat, vec![span(999), span(line)]);
        assert_eq!(chat.unvalidated_text().into_unvalidated_string(), before);
        assert_eq!(outcome.spliced(), 0);
        assert_eq!(outcome.fallback(), 2);
        assert_eq!(outcome.spans()[0].line_idx(), line);
        assert_eq!(outcome.spans()[1].line_idx(), 999);
        let receipts: Vec<_> = outcome.spans().iter().map(|span| serde_json::json!({
            "first_word": span.first_word().as_usize(), "words": span.words(),
            "language": span.target_lang().as_str(), "disposition": format!("{:?}", span.disposition())
        })).collect();
        insta::assert_json_snapshot!(receipts, @r#"
        [
          {
            "disposition": "Retained(MissingMorphology)",
            "first_word": 0,
            "language": "spa",
            "words": 1
          },
          {
            "disposition": "Retained(MissingUtterance)",
            "first_word": 0,
            "language": "spa",
            "words": 1
          }
        ]
        "#);
    }

    /// Helper: construct a deferred position with no head/no `head_upos`
    /// other than what the caller provides. Models the primary analysis
    /// of a single `@s` word.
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
                    None => crate::morphosyntax::alignment::HeadTarget::Root,
                    Some(word) => {
                        crate::morphosyntax::alignment::HeadTarget::Word(MorItemIndex::new(word))
                    }
                },
                None,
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
