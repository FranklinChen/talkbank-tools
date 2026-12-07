//! Transcriber-supplied `$POS` hint application.
//!
//! Capture source positions before retokenization, place them with the
//! installed mapping, and apply them to the final %mor items.

use std::collections::HashMap;

use talkbank_model::UtteranceIdx;
use talkbank_model::alignment::helpers::visit_mor_positions;
use talkbank_model::alignment::{MainWordIndex, MorItemIndex};
use talkbank_model::model::DependentTier;
use talkbank_model::model::dependent_tier::mor::{MorTier, clan_to_ud_upos};
use talkbank_model::model::{ChatFile, Line, Utterance};

use crate::decisions::LineIdx;
use crate::retokenize::RetokenizationInfo;

use super::ud_types::UniversalPos;

/// Counts of hint-application outcomes across one `apply_pos_hints` run.
#[derive(Debug, Default, Clone, Copy)]
pub struct HintOutcome {
    /// Total `$POS`-annotated words encountered.
    pub hints_considered: usize,
    /// Hints where Stanza's POS already matched the transcriber's hint.
    pub hints_agreed: usize,
    /// Hints where Stanza's POS was replaced with the transcriber's hint.
    pub hints_overridden: usize,
    /// CLAN tags with no UD UPOS mapping.
    pub hints_unmapped: usize,
    /// Hints on utterances with no `%mor` tier to modify.
    pub hints_skipped_no_mor: usize,
}

/// Typed `$POS` observations captured before a main-tier rewrite.
#[derive(Debug, Default)]
pub struct PosHintEvidence {
    by_line: Vec<PosHintLineEvidence>,
}

#[derive(Debug)]
struct PosHintLineEvidence {
    line: LineIdx,
    utterance: UtteranceIdx,
    hints: Vec<PosHint>,
}

/// Hint positions resolved against primary morphology. Secondary splices
/// replace an equal-width range, so these positions survive that pass.
#[must_use]
pub struct PlacedPosHints(Vec<PlacedHintLine>);

struct PlacedHintLine {
    line: LineIdx,
    hints: Vec<PlacedHint>,
    unplaced: usize,
}

struct PlacedHint {
    target: MorItemIndex,
    clan_tag: String,
}

/// A hint attached to a position admitted by Chatter's morphology traversal.
#[derive(Debug, PartialEq, Eq)]
pub struct PosHint {
    source: MainWordIndex,
    clan_tag: String,
}

impl PosHint {
    fn place(self, trace: Option<&RetokenizationInfo>) -> Option<PlacedHint> {
        let target = match trace {
            Some(trace) => trace
                .mapping()
                .tokens_for_word(self.source.as_usize())
                .first()
                .copied()
                .map(MorItemIndex::new),
            None => Some(MorItemIndex::new(self.source.as_usize())),
        }?;
        Some(PlacedHint {
            target,
            clan_tag: self.clan_tag,
        })
    }
}

enum RetokenizationLookup<'traces> {
    Ordered(&'traces [RetokenizationInfo]),
    Reordered(HashMap<UtteranceIdx, &'traces RetokenizationInfo>),
}

impl<'traces> RetokenizationLookup<'traces> {
    fn admit(traces: &'traces [RetokenizationInfo]) -> Self {
        if traces.is_sorted_by_key(RetokenizationInfo::utterance_index) {
            return Self::Ordered(traces);
        }
        let mut by_utterance = HashMap::with_capacity(traces.len());
        for trace in traces {
            by_utterance.entry(trace.utterance_index()).or_insert(trace);
        }
        Self::Reordered(by_utterance)
    }

    // Captured hint lines arrive in source order. Each earlier trace is
    // retired once. Keeping the first equal entry preserves first-match
    // behavior if a caller supplies multiple traces for one utterance.
    fn at(&mut self, utterance: UtteranceIdx) -> Option<&'traces RetokenizationInfo> {
        match self {
            Self::Ordered(remaining) => {
                while let [trace, rest @ ..] = *remaining {
                    match trace.utterance_index().cmp(&utterance) {
                        std::cmp::Ordering::Less => *remaining = rest,
                        std::cmp::Ordering::Equal => return Some(trace),
                        std::cmp::Ordering::Greater => break,
                    }
                }
                None
            }
            Self::Reordered(by_utterance) => by_utterance.get(&utterance).copied(),
        }
    }
}

impl PosHintEvidence {
    /// Consume original word coordinates using the actual primary writeback
    /// traces. A rewritten word with no mapped token has no hint destination.
    pub fn place(self, retokenizations: &[RetokenizationInfo]) -> PlacedPosHints {
        if self.by_line.is_empty() {
            return PlacedPosHints(Vec::new());
        }
        let mut traces = RetokenizationLookup::admit(retokenizations);
        PlacedPosHints(
            self.by_line
                .into_iter()
                .map(|line| {
                    let trace = traces.at(line.utterance);
                    let captured = line.hints.len();
                    let hints: Vec<_> = line
                        .hints
                        .into_iter()
                        .filter_map(|hint| hint.place(trace))
                        .collect();
                    PlacedHintLine {
                        line: line.line,
                        unplaced: captured - hints.len(),
                        hints,
                    }
                })
                .collect(),
        )
    }
}

/// Capture `$POS` hints before any retokenization can rewrite main-tier words.
#[must_use]
pub fn collect_pos_hints(chat_file: &ChatFile) -> PosHintEvidence {
    let mut by_line = Vec::new();
    let mut utterance_ordinal = 0usize;
    for (line_idx, line) in chat_file.lines().iter().enumerate() {
        let Line::Utterance(utt) = line else {
            continue;
        };
        let hints = utterance_pos_hints(utt);
        if !hints.is_empty() {
            by_line.push(PosHintLineEvidence {
                line: LineIdx::new(line_idx),
                utterance: UtteranceIdx::new(utterance_ordinal),
                hints,
            });
        }
        utterance_ordinal += 1;
    }
    PosHintEvidence { by_line }
}

/// One owner for the typed hint inputs to application and reuse compatibility.
pub fn utterance_pos_hints(utt: &Utterance) -> Vec<PosHint> {
    let mut hints = Vec::new();
    visit_mor_positions(&utt.main.content.content, &mut |position| {
        if let Some(word) = position.word()
            && let Some(pos) = &word.part_of_speech
        {
            hints.push(PosHint {
                source: position.index(),
                clan_tag: pos.to_string(),
            });
        }
    });
    hints
}

/// Apply previously captured hint evidence to injected `%mor` tiers.
pub fn apply_pos_hint_evidence(
    chat_file: &mut ChatFile,
    evidence: PosHintEvidence,
    retokenizations: &[RetokenizationInfo],
) -> HintOutcome {
    evidence.place(retokenizations).apply(chat_file)
}

fn mor_tier_mut(utt: &mut Utterance) -> Option<&mut MorTier> {
    utt.edit_tiers()
        .dependent_tiers
        .iter_mut()
        .find_map(|t| match &mut t.tier {
            DependentTier::Mor(m) => Some(m),
            _ => None,
        })
}

enum HintResolution {
    Agreed,
    Overridden,
    Unmapped,
    NoMorItem,
}

fn resolve_hint(clan_tag: &str, mor: &mut MorTier, item_idx: MorItemIndex) -> HintResolution {
    let Some(upos_name) = clan_to_ud_upos(clan_tag) else {
        return HintResolution::Unmapped;
    };
    let Some(hinted) = UniversalPos::from_pos_name(upos_name) else {
        return HintResolution::Unmapped;
    };
    let Some(mor_item) = mor.items_mut().get_mut(item_idx.as_usize()) else {
        return HintResolution::NoMorItem;
    };

    let stanza = UniversalPos::from_pos_name(mor_item.main.pos.as_ref());
    if stanza == Some(hinted) {
        return HintResolution::Agreed;
    }
    mor_item.override_main_pos(talkbank_model::model::PosCategory::from(
        hinted.to_chat_pos(),
    ));
    HintResolution::Overridden
}

impl PlacedPosHints {
    /// Apply the resolved positions to the same document, after secondary
    /// morphology and before any operation that moves its utterance lines.
    pub fn apply(self, chat_file: &mut ChatFile) -> HintOutcome {
        let mut outcome = HintOutcome::default();

        for line_evidence in self.0 {
            let Some(Line::Utterance(utt)) = chat_file
                .lines_mut()
                .as_mut_slice()
                .get_mut(line_evidence.line.raw())
            else {
                continue;
            };
            outcome.hints_considered += line_evidence.hints.len() + line_evidence.unplaced;
            outcome.hints_skipped_no_mor += line_evidence.unplaced;
            let Some(mor) = mor_tier_mut(utt) else {
                outcome.hints_skipped_no_mor += line_evidence.hints.len();
                continue;
            };

            for hint in line_evidence.hints {
                match resolve_hint(&hint.clan_tag, mor, hint.target) {
                    HintResolution::Agreed => outcome.hints_agreed += 1,
                    HintResolution::Overridden => outcome.hints_overridden += 1,
                    HintResolution::Unmapped => outcome.hints_unmapped += 1,
                    HintResolution::NoMorItem => outcome.hints_skipped_no_mor += 1,
                }
            }
        }

        outcome
    }
}

/// Capture and immediately apply hints when the main tier will not be mutated
/// between the two operations.
pub fn apply_pos_hints(chat_file: &mut ChatFile) -> HintOutcome {
    let evidence = collect_pos_hints(chat_file);
    apply_pos_hint_evidence(chat_file, evidence, &[])
}
