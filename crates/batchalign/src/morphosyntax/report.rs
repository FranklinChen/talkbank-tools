//! Analysis and provenance outcomes travel beside CHAT admission. Only their
//! producers record outcomes; valid CHAT does not certify complete analysis
//! or complete attribution.

use crate::api::{
    OutputExclusionRecord, OutputShortfallRecord, ParticleDivisionFinding, ParticleDivisionScope,
    PrimaryMorphologyDeclineCause, PrimaryMorphologyDeclinedUtterance, SecondaryExtractionFailure,
    SecondaryMorphologyFailure, SecondaryMorphologyFailureKind, SecondaryMorphologySpan,
    SecondaryMorphologyUnplacedUtterance, UtteranceLocator, UtteranceNotInDocument,
};
use crate::pipeline::post_validate::PostValidated;
use batchalign_transform::inject::RewrittenWordTiming;
use batchalign_transform::morphosyntax::UtteranceAddress;
use batchalign_transform::retokenize::{Division, DivisionWithheld, WordKeptWhole};
use talkbank_model::UtteranceIdx;

/// Where a secondary-language span is, by utterance index in the document
/// the report describes: the report's own address. It becomes a located
/// [`SecondaryMorphologySpan`] only when the report is recorded against that
/// document, for the spans the record names.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpanAddress {
    utterance: UtteranceIdx,
    /// One-based morphology-item position within that utterance.
    first_word: u64,
    /// Morphology items in the span, not expanded clitic chunks.
    words: u64,
    language: String,
}

impl SpanAddress {
    /// The address of a planned span: the plan carries its utterance's
    /// position from the walk that collected it.
    pub(super) fn of(span: &batchalign_transform::morphosyntax::l2::L2SpanPlan) -> Self {
        Self {
            utterance: span.address().utterance(),
            first_word: span.first_word().as_usize() as u64 + 1,
            words: span.len() as u64,
            language: span.target_lang().as_str().to_owned(),
        }
    }

    /// Use the coordinates retained by writeback after a failed splice.
    pub(super) fn of_failed_splice(
        target: batchalign_transform::morphosyntax::l2::SpliceTarget,
    ) -> Self {
        Self {
            utterance: target.address().utterance(),
            first_word: target.first_word().as_usize() as u64 + 1,
            words: target.words() as u64,
            language: target.target_lang().as_str().to_owned(),
        }
    }

    /// An address from its parts, for tests of the report.
    #[cfg(test)]
    pub(crate) fn for_test(utterance: usize, first_word: u64, words: u64, language: &str) -> Self {
        Self {
            utterance: UtteranceIdx::new(utterance),
            first_word,
            words,
            language: language.to_owned(),
        }
    }

    /// Transcript order: by utterance, then by first word.
    const fn order(&self) -> (UtteranceIdx, u64) {
        (self.utterance, self.first_word)
    }

    fn locate(
        &self,
        chat: &crate::chat_ops::ChatFile,
    ) -> Result<SecondaryMorphologySpan, UtteranceNotInDocument> {
        Ok(SecondaryMorphologySpan {
            location: UtteranceLocator::of(chat, self.utterance)?.into(),
            first_word: self.first_word,
            words: self.words,
            language: self.language.clone(),
        })
    }
}

/// What primary preparation and injection left owing, by utterance index.
/// Division refusals, declined morphology, and removed word timing have
/// independent reasons and consequences.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PrimaryReport {
    declined: Vec<DeclinedPrimary>,
    // Clean outputs are the usual case. Allocate only when the rewrite
    // actually leaves timing or division findings to report.
    tokenization: Option<Box<TokenizationFindings>>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct TokenizationFindings {
    align_owed: Vec<UtteranceIdx>,
    division: Vec<LocatedDivisionNotice>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct DeclinedPrimary {
    utterance: UtteranceIdx,
    cause: PrimaryMorphologyDeclineCause,
    detail: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct LocatedDivisionNotice {
    utterance: UtteranceIdx,
    decision: DivisionNotice,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum DivisionNotice {
    Word(WordKeptWhole),
    Utterance(DivisionWithheld),
}

impl DivisionNotice {
    const fn scope(&self) -> ParticleDivisionScope {
        match self {
            Self::Word(_) => ParticleDivisionScope::Word,
            Self::Utterance(_) => ParticleDivisionScope::Utterance,
        }
    }

    fn detail(&self) -> String {
        let detail = match self {
            Self::Word(reason) => reason.to_string(),
            Self::Utterance(reason) => reason.to_string(),
        };
        detail.chars().take(500).collect()
    }

    const fn note(&self) -> &'static str {
        match self {
            Self::Word(_) => "word kept whole during particle division",
            Self::Utterance(_) => "particle division withheld",
        }
    }
}

impl PrimaryReport {
    /// No primary preparation or analysis findings.
    pub(crate) const fn none() -> Self {
        Self {
            declined: Vec::new(),
            tokenization: None,
        }
    }

    /// Record what one injection left owing: the utterances it declined and
    /// the utterances whose rewrite removed their `%wor`.
    pub(crate) fn record(
        &mut self,
        declined: Vec<batchalign_transform::morphosyntax::DeclinedUtterance>,
        align_owed: Vec<batchalign_transform::morphosyntax::UtteranceAddress>,
    ) {
        self.declined
            .extend(declined.into_iter().map(|utterance| DeclinedPrimary {
                utterance: utterance.address.utterance(),
                cause: utterance.cause.into(),
                detail: utterance.reason.chars().take(500).collect(),
            }));
        if !align_owed.is_empty() {
            self.tokenization
                .get_or_insert_default()
                .align_owed
                .extend(align_owed.into_iter().map(|address| address.utterance()));
        }
    }

    /// Record division separately from morphology, which still receives the
    /// preserved words. Only an actual rewrite can remove word timing.
    pub(crate) fn record_division(&mut self, address: UtteranceAddress, outcome: Division) {
        let utterance = address.utterance();
        let kept_whole = match outcome {
            Division::Divided { timing, kept_whole } => {
                if timing == RewrittenWordTiming::Removed {
                    self.tokenization
                        .get_or_insert_default()
                        .align_owed
                        .push(utterance);
                }
                kept_whole
            }
            Division::Unchanged { kept_whole } => kept_whole,
            Division::Withheld(reason) => {
                self.tokenization
                    .get_or_insert_default()
                    .division
                    .push(LocatedDivisionNotice {
                        utterance,
                        decision: DivisionNotice::Utterance(reason),
                    });
                return;
            }
        };
        if !kept_whole.is_empty() {
            self.tokenization
                .get_or_insert_default()
                .division
                .extend(kept_whole.into_iter().map(|word| LocatedDivisionNotice {
                    utterance,
                    decision: DivisionNotice::Word(word),
                }));
        }
    }

    pub(crate) fn extend(&mut self, other: Self) {
        self.declined.extend(other.declined);
        if let Some(other) = other.tokenization {
            if let Some(current) = &mut self.tokenization {
                current.align_owed.extend(other.align_owed);
                current.division.extend(other.division);
            } else {
                self.tokenization = Some(other);
            }
        }
    }

    /// The primary path left no findings to report.
    const fn is_complete(&self) -> bool {
        self.declined.is_empty() && self.tokenization.is_none()
    }

    /// Write current division and analysis findings as `%xbatchalign` notes.
    /// The job report uses the same findings. Each run replaces its previous
    /// notes, including when there are no findings.
    pub(crate) fn annotate(
        &self,
        chat: &mut crate::chat_ops::ChatFile,
    ) -> Result<(), batchalign_transform::notes::NoteError> {
        use batchalign_transform::notes::{NoteCommand, UtteranceNote, replace_notes};
        // By utterance position, which the provenance stamps written before
        // this do not move; `replace_notes` finds the line.
        let notes = self.declined.iter().map(|declined| {
            UtteranceNote::new(
                declined.utterance,
                format!(
                    "not analysed; {} ({})",
                    declined.cause.describe(),
                    declined.detail
                ),
            )
        });
        let division = self
            .tokenization
            .iter()
            .flat_map(|findings| &findings.division)
            .map(|notice| {
                UtteranceNote::new(
                    notice.utterance,
                    format!("{}; {}", notice.decision.note(), notice.decision.detail()),
                )
            });
        replace_notes(chat, NoteCommand::Morphotag, notes.chain(division))
    }

    /// Locate each populated shortfall against the output CHAT.
    fn into_records(
        mut self,
        chat: &crate::chat_ops::ChatFile,
    ) -> Result<Vec<OutputShortfallRecord>, UtteranceNotInDocument> {
        let limit = crate::api::FileOutputDiagnostics::FIRST_FINDINGS;
        let mut records = Vec::new();
        if !self.declined.is_empty() {
            self.declined.sort_by_key(|declined| declined.utterance);
            records.push(OutputShortfallRecord::PrimaryMorphologyIncomplete {
                utterances: self.declined.len() as u64,
                first_utterances: self
                    .declined
                    .iter()
                    .take(limit)
                    .map(|declined| {
                        Ok(PrimaryMorphologyDeclinedUtterance {
                            location: UtteranceLocator::of(chat, declined.utterance)?.into(),
                            cause: declined.cause,
                            detail: declined.detail.clone(),
                        })
                    })
                    .collect::<Result<_, UtteranceNotInDocument>>()?,
            });
        }
        let Some(mut tokenization) = self.tokenization else {
            return Ok(records);
        };
        if !tokenization.division.is_empty() {
            tokenization.division.sort_by_key(|notice| notice.utterance);
            records.push(OutputShortfallRecord::ParticleDivisionIncomplete {
                findings: tokenization.division.len() as u64,
                first_findings: tokenization
                    .division
                    .iter()
                    .take(limit)
                    .map(|notice| {
                        Ok(ParticleDivisionFinding {
                            location: UtteranceLocator::of(chat, notice.utterance)?.into(),
                            scope: notice.decision.scope(),
                            detail: notice.decision.detail(),
                        })
                    })
                    .collect::<Result<_, UtteranceNotInDocument>>()?,
            });
        }
        if !tokenization.align_owed.is_empty() {
            tokenization.align_owed.sort_unstable();
            records.push(OutputShortfallRecord::WordTimingRemoved {
                utterances: tokenization.align_owed.len() as u64,
                first_utterances: tokenization
                    .align_owed
                    .iter()
                    .take(limit)
                    .map(|&utterance| Ok(UtteranceLocator::of(chat, utterance)?.into()))
                    .collect::<Result<_, UtteranceNotInDocument>>()?,
            });
        }
        Ok(records)
    }
}

/// The analysis reports an output carries: primary declines and secondary
/// outcomes, each its own domain. One value, required by
/// [`MorphosyntaxOutput::new`], so no path can drop one by forgetting it.
#[derive(Debug, Clone, Default)]
pub struct AnalysisReports {
    pub(crate) primary: PrimaryReport,
    pub(crate) secondary: SecondaryReport,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct SpanFailure {
    span: SpanAddress,
    cause: SecondaryMorphologyFailureKind,
    detail: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Unplaced {
    utterance: UtteranceIdx,
    words: u64,
    cause: SecondaryExtractionFailure,
    detail: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SecondaryReport {
    failures: Vec<SpanFailure>,
    exclusions: Vec<SpanAddress>,
    unplaced: Vec<Unplaced>,
}

impl SecondaryReport {
    #[cfg(test)]
    pub(crate) fn for_test(
        failures: Vec<(SpanAddress, SecondaryMorphologyFailureKind, &str)>,
        exclusions: Vec<SpanAddress>,
    ) -> Self {
        Self {
            failures: failures
                .into_iter()
                .map(|(span, cause, detail)| SpanFailure {
                    span,
                    cause,
                    detail: detail.to_owned(),
                })
                .collect(),
            exclusions,
            unplaced: Vec::new(),
        }
    }
    pub(super) fn failed(
        &mut self,
        span: SpanAddress,
        cause: SecondaryMorphologyFailureKind,
        detail: impl std::fmt::Display,
    ) {
        self.failures.push(SpanFailure {
            span,
            cause,
            detail: detail.to_string().chars().take(500).collect(),
        });
    }

    pub(super) fn excluded(&mut self, span: SpanAddress) {
        self.exclusions.push(span);
    }

    pub(super) fn extend(&mut self, other: Self) {
        self.failures.extend(other.failures);
        self.exclusions.extend(other.exclusions);
        self.unplaced.extend(other.unplaced);
    }

    pub(super) fn capture_extraction(
        &mut self,
        extraction: &batchalign_transform::morphosyntax::l2::L2Extraction,
    ) {
        use crate::api::SecondaryExtractionFailure as Cause;
        use batchalign_transform::morphosyntax::l2::L2ExtractError;
        for unplaced in extraction.unaligned() {
            let cause = match &unplaced.error {
                L2ExtractError::LanguageUnresolved => Cause::LanguageUnresolved,
                L2ExtractError::Alignment(_) => Cause::Alignment,
                L2ExtractError::TokenizationDisagrees { .. } => Cause::TokenizationDisagrees,
                L2ExtractError::SplitWord { .. } => Cause::SplitWord,
                L2ExtractError::UnmappedWord { .. } => Cause::UnmappedWord,
            };
            self.unplaced.push(Unplaced {
                utterance: unplaced.address.utterance(),
                words: unplaced.at_s_words as u64,
                cause,
                detail: unplaced.error.to_string().chars().take(500).collect(),
            });
        }
    }

    /// Put the same producer-owned availability facts in the saved transcript.
    /// Replacing only this named comment preserves contributor comments.
    pub(crate) fn annotate(
        &self,
        chat: &mut crate::chat_ops::ChatFile,
    ) -> Result<(), talkbank_model::model::CommentTextError> {
        use talkbank_model::{Header, Line};
        const PREFIX: &str = "[batchalign morphology availability]";
        let preserve = |line: &Line| {
            !matches!(line,
            Line::Header(header_line) if matches!(header_line.header(),
                Header::Comment { content } if content.as_bullet_content().to_chat_string().starts_with(PREFIX)))
        };
        let mut notes = Vec::new();
        if !self.exclusions.is_empty() {
            let languages: std::collections::BTreeSet<_> = self
                .exclusions
                .iter()
                .map(|span| span.language.as_str())
                .collect();
            let words: u64 = self.exclusions.iter().map(|span| span.words).sum();
            notes.push(format!(
                "L2 morphology unsupported for {}: {words} word(s) in {} span(s)",
                languages.into_iter().collect::<Vec<_>>().join(", "),
                self.exclusions.len()
            ));
        }
        if !self.failures.is_empty() {
            notes.push(format!(
                "L2 analysis incomplete for {} span(s); see job diagnostics for causes",
                self.failures.len()
            ));
        }
        if !self.unplaced.is_empty() {
            notes.push(format!("L2 analysis could not be dispatched for {} word(s); see job diagnostics for language or alignment causes", self.unplaced.iter().map(|item| item.words).sum::<u64>()));
        }
        if notes.is_empty() {
            chat.lines_mut().retain(preserve);
            return Ok(());
        }
        let text = format!(
            "{PREFIX} {}. L2|xxx marks unavailable analysis; surrounding morphology is retained.",
            notes.join("; ")
        );
        let content = talkbank_model::model::CommentContent::try_from_text(text)?;
        chat.lines_mut().retain(preserve);
        crate::provenance::CommentSlot::in_preamble(chat).insert(content);
        Ok(())
    }

    /// Counts include every span; inline examples are bounded for job
    /// polling, and only those are located, against `chat`, the document
    /// this report describes.
    pub(crate) fn into_records(
        mut self,
        chat: &crate::chat_ops::ChatFile,
    ) -> Result<(Vec<OutputShortfallRecord>, Vec<OutputExclusionRecord>), UtteranceNotInDocument>
    {
        self.failures.sort_by_key(|failure| failure.span.order());
        self.exclusions.sort_by_key(SpanAddress::order);
        self.unplaced.sort_by_key(|unplaced| unplaced.utterance);
        let limit = crate::api::FileOutputDiagnostics::FIRST_FINDINGS;
        let mut shortfalls = Vec::new();
        if !self.failures.is_empty() {
            shortfalls.push(OutputShortfallRecord::SecondaryMorphologyIncomplete {
                spans: self.failures.len() as u64,
                words: self.failures.iter().map(|failure| failure.span.words).sum(),
                first_spans: self
                    .failures
                    .iter()
                    .take(limit)
                    .map(|failure| {
                        Ok(SecondaryMorphologyFailure {
                            span: failure.span.locate(chat)?,
                            cause: failure.cause.into(),
                            detail: failure.detail.clone(),
                        })
                    })
                    .collect::<Result<_, UtteranceNotInDocument>>()?,
            });
        }
        if !self.unplaced.is_empty() {
            shortfalls.push(OutputShortfallRecord::SecondaryMorphologyUnplaced {
                utterances: self.unplaced.len() as u64,
                words: self.unplaced.iter().map(|unplaced| unplaced.words).sum(),
                first_utterances: self
                    .unplaced
                    .iter()
                    .take(limit)
                    .map(|unplaced| {
                        Ok(SecondaryMorphologyUnplacedUtterance {
                            location: UtteranceLocator::of(chat, unplaced.utterance)?.into(),
                            words: unplaced.words,
                            cause: unplaced.cause,
                            detail: unplaced.detail.clone(),
                        })
                    })
                    .collect::<Result<_, UtteranceNotInDocument>>()?,
            });
        }
        let exclusions = if self.exclusions.is_empty() {
            Vec::new()
        } else {
            vec![OutputExclusionRecord::UnsupportedSecondaryMorphology {
                spans: self.exclusions.len() as u64,
                words: self.exclusions.iter().map(|span| span.words).sum(),
                first_spans: self
                    .exclusions
                    .iter()
                    .take(limit)
                    .map(|span| span.locate(chat))
                    .collect::<Result<_, UtteranceNotInDocument>>()?,
            }]
        };
        Ok((shortfalls, exclusions))
    }
}

/// A judged document and the producer's analysis outcomes. Extracting the
/// document requires handling its report; CHAT validity says nothing about
/// whether secondary morphology was available.
#[derive(Debug, Clone)]
pub struct MorphosyntaxOutput<D = PostValidated> {
    document: D,
    report: MorphologyReport,
}

/// Independent report domains share writeback, not each other's semantics.
#[derive(Debug, Clone)]
pub struct MorphologyReport {
    primary: PrimaryReport,
    secondary: SecondaryReport,
    provenance: crate::provenance::MorphologyProvenanceReport,
}

impl MorphologyReport {
    /// The records of both reports, located against `chat`, the document
    /// they describe.
    pub(crate) fn into_records(
        self,
        chat: &crate::chat_ops::ChatFile,
    ) -> Result<(Vec<OutputShortfallRecord>, Vec<OutputExclusionRecord>), UtteranceNotInDocument>
    {
        let mut shortfalls = self.primary.into_records(chat)?;
        let (secondary, exclusions) = self.secondary.into_records(chat)?;
        shortfalls.extend(secondary);
        shortfalls.extend(self.provenance.into_record());
        Ok((shortfalls, exclusions))
    }
}

/// A text command's output as it will be written, with its records located
/// against that same document. Made only by [`MorphosyntaxOutput::finish`].
#[derive(Debug)]
pub struct FinishedMorphosyntax<D = PostValidated> {
    pub(crate) document: D,
    pub(crate) shortfalls: Vec<OutputShortfallRecord>,
    pub(crate) exclusions: Vec<OutputExclusionRecord>,
}

/// A judged document the reports can be located against: the one written.
pub trait WrittenDocument {
    fn written(&self) -> &crate::chat_ops::ChatFile;
}

impl WrittenDocument for PostValidated {
    fn written(&self) -> &crate::chat_ops::ChatFile {
        self.document()
    }
}

impl WrittenDocument for crate::pipeline::post_validate::ProducedOutput {
    fn written(&self) -> &crate::chat_ops::ChatFile {
        self.document()
    }
}

impl<D: WrittenDocument> MorphosyntaxOutput<D> {
    /// Locate the reports against this output's own document, the one
    /// written, leaving no way to pass a different one. Refused only when a
    /// record cannot name its utterance there: an internal fault.
    pub(crate) fn finish(self) -> Result<FinishedMorphosyntax<D>, UtteranceNotInDocument> {
        let (shortfalls, exclusions) = self.report.into_records(self.document.written())?;
        Ok(FinishedMorphosyntax {
            document: self.document,
            shortfalls,
            exclusions,
        })
    }
}

impl<D> MorphosyntaxOutput<D> {
    pub(crate) fn new(document: D, reports: AnalysisReports) -> Self {
        let AnalysisReports { primary, secondary } = reports;
        Self {
            document,
            report: MorphologyReport {
                primary,
                secondary,
                provenance: crate::provenance::MorphologyProvenanceReport::Complete,
            },
        }
    }

    pub(crate) fn with_provenance(
        mut self,
        provenance: crate::provenance::MorphologyProvenanceReport,
    ) -> Self {
        self.report.provenance = provenance;
        self
    }

    #[cfg(test)]
    pub(crate) fn into_parts(self) -> (D, MorphologyReport) {
        (self.document, self.report)
    }

    /// Consumers without L2 or prior-reuse reporting cannot silently discard
    /// either report if their policy changes later.
    pub(crate) fn without_reports(self) -> Result<D, crate::error::ServerError> {
        if self.report.primary.is_complete()
            && self.report.secondary.failures.is_empty()
            && self.report.secondary.exclusions.is_empty()
            && self.report.secondary.unplaced.is_empty()
            && matches!(
                self.report.provenance,
                crate::provenance::MorphologyProvenanceReport::Complete
            )
        {
            Ok(self.document)
        } else {
            Err(crate::error::ServerError::UnexpectedMorphologyReport)
        }
    }
}

impl From<PostValidated> for MorphosyntaxOutput {
    fn from(document: PostValidated) -> Self {
        Self::new(
            document,
            AnalysisReports {
                primary: PrimaryReport::none(),
                secondary: SecondaryReport::default(),
            },
        )
    }
}

impl MorphosyntaxOutput {
    #[cfg(test)]
    pub(crate) fn as_str(&self) -> &str {
        self.document.as_str()
    }

    #[cfg(test)]
    pub(crate) fn into_text(self) -> String {
        self.without_reports()
            .expect("fixture expects no morphology report")
            .into_text()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The span at `utterance` (counting from 1) of [`document`].
    fn span(utterance: usize) -> SpanAddress {
        SpanAddress::for_test(utterance - 1, 2, 3, "spa")
    }

    /// A document of `utterances` utterances, `*PAR:\tutterance N .`.
    fn document(utterances: usize) -> crate::chat_ops::ChatFile {
        use talkbank_parser_tests::test_error::ParseProductTestExt;
        let mut text = String::from(
            "@UTF8\n@Begin\n@Languages:\teng\n@Participants:\tPAR Participant\n\
             @ID:\teng|test|PAR|||||Participant|||\n",
        );
        for n in 1..=utterances {
            text.push_str(&format!("*PAR:\tutterance {n} .\n"));
        }
        text.push_str("@End\n");
        talkbank_parser::TreeSitterParser::new()
            .expect("parser init")
            .parse_chat_file(&text)
            .expect_error_free()
            .into_document()
    }

    /// Guards: Secondary diagnostics sort, bound and count actual spans without conflating exclusions.
    /// Kind: wire
    /// Not a type: Inputs can arrive out of order with large Unicode details and a separate exclusion population.
    /// State: A synthetic source and numbered span reports produce exact bounded diagnostic records.
    /// Concurrency: One local report owns all span observations.
    #[test]
    fn reports_sort_bound_and_count_every_span_without_conflating_exclusions() {
        let mut report = SecondaryReport::default();
        for utterance in (1..=100).rev() {
            report.failed(
                span(utterance),
                SecondaryMorphologyFailureKind::Merge,
                "é".repeat(1000),
            );
        }
        report.excluded(span(101));
        let (shortfalls, exclusions) = report.into_records(&document(101)).unwrap();
        let OutputShortfallRecord::SecondaryMorphologyIncomplete {
            spans,
            words,
            first_spans,
        } = &shortfalls[0]
        else {
            panic!("expected secondary shortfall");
        };
        assert_eq!((*spans, *words), (100, 300));
        assert_eq!(
            first_spans.len(),
            crate::api::FileOutputDiagnostics::FIRST_FINDINGS
        );
        assert_eq!(first_spans[0].span.location.utterance(), 1);
        assert_eq!(first_spans[0].detail.chars().count(), 500);
        insta::assert_json_snapshot!(exclusions, @r#"
        [
          {
            "kind": "unsupported_secondary_morphology",
            "spans": 1,
            "words": 3,
            "first_spans": [
              {
                "utterance": 101,
                "main_tier": "*PAR:\tutterance 101 .",
                "first_word": 2,
                "words": 3,
                "language": "spa"
              }
            ]
          }
        ]
        "#);
    }

    /// Guards: A consumer that omits reports refuses outstanding exclusions or provenance gaps and preserves their exported meaning.
    /// Kind: contract
    /// Not a type: A completed analysis can still carry lost diagnostics unless the consumer handles its actual outcome.
    /// State: Typed report cases and an exact JSON round trip witness omission and serialization.
    /// Concurrency: Pure report conversion and JSON inspection.
    #[test]
    fn opting_out_consumer_cannot_silently_drop_a_secondary_report() {
        let mut report = SecondaryReport::default();
        report.excluded(span(1));
        let error = MorphosyntaxOutput::new(
            (),
            AnalysisReports {
                primary: PrimaryReport::none(),
                secondary: report,
            },
        )
        .without_reports()
        .unwrap_err();
        assert!(matches!(
            error,
            crate::error::ServerError::UnexpectedMorphologyReport
        ));
        assert_eq!(
            crate::runner::util::classify_server_error(&error),
            crate::scheduling::FailureCategory::System
        );
        assert!(
            MorphosyntaxOutput::new(
                (),
                AnalysisReports {
                    primary: PrimaryReport::none(),
                    secondary: SecondaryReport::default()
                }
            )
            .without_reports()
            .is_ok()
        );
        let reported = MorphosyntaxOutput::new(
            (),
            AnalysisReports {
                primary: PrimaryReport::none(),
                secondary: SecondaryReport::default(),
            },
        )
        .with_provenance(crate::provenance::MorphologyProvenanceReport::Incomplete(
            crate::provenance::IncrementalMorphotagStampError::PriorIncomplete,
        ));
        assert!(reported.clone().without_reports().is_err());
        let (_, report) = reported.into_parts();
        let (shortfalls, exclusions) = report.into_records(&document(1)).unwrap();
        assert!(exclusions.is_empty());
        let wire = serde_json::to_value(&shortfalls).unwrap();
        assert_eq!(
            wire,
            serde_json::json!([{
                "kind": "morphology_provenance_incomplete",
                "detail": "the prior morphology provenance is explicitly incomplete"
            }])
        );
        assert_eq!(
            serde_json::from_value::<Vec<OutputShortfallRecord>>(wire).unwrap(),
            shortfalls
        );
        let diagnostics = crate::api::FileOutputDiagnostics::of_findings(Vec::new(), shortfalls);
        assert!(diagnostics.summary().contains("provenance incomplete"));
    }
}
