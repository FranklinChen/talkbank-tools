//! `%xbatchalign` notes: BA3's mark in the CHAT at an utterance it could not
//! fully process.
//!
//! When a localized operation cannot finish, BA3 preserves the affected
//! content and continues independent work. The job record and the
//! `%xbatchalign` tier say what could not be done and where. A word can keep
//! its original boundaries during particle division and still get morphology.
//!
//! ```text
//! *CHI:    hello good world .
//! %xbatchalign:    morphotag: not analysed; the worker could not analyse this utterance (...)
//! ```
//!
//! One tier per utterance holds the findings of all commands. A rerun
//! replaces its command's section and keeps the other sections. The legacy
//! decision tiers are stripped by [`crate::decisions::strip_decision_tiers`].

use std::collections::BTreeMap;

use talkbank_model::model::{
    ChatFile, DependentTier, DependentTierEntry, InvalidUserDefinedDependentTierLabel, Line,
    RecoveryText, UserDefinedDependentTier, UserDefinedDependentTierLabel,
};

use talkbank_model::UtteranceIdx;

/// The tier label, without `%` or colon.
pub const NOTE_TIER: &str = "xbatchalign";

/// Each command gets one bounded section. The job record carries individual findings.
const MAX_SECTION_CHARS: usize = 500;
const SECTION_SEPARATOR: &str = " || ";

/// The command a note belongs to: its text starts with this command's name,
/// and only this command replaces it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum NoteCommand {
    /// `morphotag`.
    Morphotag,
    /// `align`.
    Align,
}

impl NoteCommand {
    /// The name the note's text starts with.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Morphotag => "morphotag",
            Self::Align => "align",
        }
    }
}

/// One note for one utterance: what happened there, in plain words. The
/// command's name is added when it is written.
///
/// The utterance is named by its position among the file's utterances, never
/// by a line index: a command inserts header lines (provenance stamps)
/// between finding an utterance and writing its note, which moves every
/// line after them, while no header edit changes which utterance is the nth.
/// [`replace_notes`] is the one place that turns the position into a line,
/// against the document as it is when the note is written.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UtteranceNote {
    utterance: UtteranceIdx,
    text: String,
}

impl UtteranceNote {
    /// A note on the `utterance`th utterance of the file (from 0).
    pub fn new(utterance: UtteranceIdx, text: impl Into<String>) -> Self {
        Self {
            utterance,
            text: text.into(),
        }
    }
}

/// A note that could not be written.
#[derive(Debug, thiserror::Error)]
pub enum NoteError {
    /// The note names an utterance the file does not have.
    #[error("%{NOTE_TIER} note for utterance {utterance}, past the file's last utterance")]
    NoSuchUtterance {
        /// The position named, from 0.
        utterance: usize,
    },
    /// [`NOTE_TIER`] is not a label Chatter admits (a defect in this module,
    /// which the boundary test below rules out).
    #[error("the note tier label is not a custom tier label: {0}")]
    Label(#[from] InvalidUserDefinedDependentTierLabel),
}

/// Replace this command's findings in the one `%xbatchalign` tier per
/// utterance. All addresses are admitted before any document edit.
pub fn replace_notes(
    chat: &mut ChatFile,
    command: NoteCommand,
    notes: impl IntoIterator<Item = UtteranceNote>,
) -> Result<(), NoteError> {
    let label = UserDefinedDependentTierLabel::new(NOTE_TIER)?;
    let pending = NotesByUtterance::admit(chat, notes)?;
    pending.write(command, label);
    Ok(())
}

/// A prepared section per utterance. The key makes duplicate tier writes
/// from multiple findings unrepresentable.
struct NotesByUtterance<'chat> {
    chat: &'chat mut ChatFile,
    pending: BTreeMap<UtteranceIdx, String>,
}

impl<'chat> NotesByUtterance<'chat> {
    fn admit(
        chat: &'chat mut ChatFile,
        notes: impl IntoIterator<Item = UtteranceNote>,
    ) -> Result<Self, NoteError> {
        let utterance_count = chat
            .lines()
            .iter()
            .filter(|line| matches!(line, Line::Utterance(_)))
            .count();
        let mut pending = BTreeMap::<UtteranceIdx, String>::new();
        for note in notes {
            if note.utterance.raw() >= utterance_count {
                return Err(NoteError::NoSuchUtterance {
                    utterance: note.utterance.raw(),
                });
            }
            let flat = note.text.split_whitespace().collect::<Vec<_>>().join(" ");
            let section = pending.entry(note.utterance).or_default();
            if !section.is_empty() {
                section.push_str("; ");
            }
            section.push_str(&flat.replace(SECTION_SEPARATOR, " ‖ "));
        }
        for section in pending.values_mut() {
            if let Some((cut, _)) = section.char_indices().nth(MAX_SECTION_CHARS) {
                section.truncate(cut);
                section.push('…');
            }
        }
        Ok(Self { chat, pending })
    }

    fn write(mut self, command: NoteCommand, label: UserDefinedDependentTierLabel) {
        let utterances = self
            .chat
            .lines_mut()
            .as_mut_slice()
            .iter_mut()
            .filter_map(|line| match line {
                Line::Utterance(utterance) => Some(utterance),
                _ => None,
            });
        for (position, utterance) in utterances.enumerate() {
            let new = self.pending.remove(&UtteranceIdx::new(position));
            let entries = &mut utterance.edit_tiers().dependent_tiers;
            let position = entries.iter().position(|entry| note_tier(entry).is_some());
            let mut sections = position
                .and_then(|index| note_tier(&entries[index]))
                .and_then(|tier| tier.content.as_ref())
                .map_or_else(NoteSections::default, |text| {
                    NoteSections::read(text.as_str())
                });
            let had_previous = sections.owned.remove(&command).is_some();
            if let Some(new) = new {
                sections.owned.insert(command, new);
            } else if !had_previous {
                continue;
            }
            let tier = sections.into_tier(label.clone());
            match (position, tier) {
                (Some(index), Some(tier)) => entries[index].tier = tier,
                (Some(index), None) => {
                    entries.remove(index);
                }
                (None, Some(tier)) => entries.push(DependentTierEntry::new(tier)),
                (None, None) => {}
            }
        }
    }
}

fn note_tier(entry: &DependentTierEntry) -> Option<&UserDefinedDependentTier> {
    match &entry.tier {
        DependentTier::UserDefined(tier) if tier.label.as_str() == NOTE_TIER => Some(tier),
        _ => None,
    }
}

/// Multiple commands can explain one utterance without duplicating its tier.
/// An existing unattributed note is kept when BA3 adds its own section.
#[derive(Default)]
struct NoteSections {
    owned: BTreeMap<NoteCommand, String>,
    unattributed: Vec<String>,
}

impl NoteSections {
    fn read(text: &str) -> Self {
        let mut notes = Self::default();
        for section in text.split(SECTION_SEPARATOR) {
            let owned = [NoteCommand::Morphotag, NoteCommand::Align]
                .into_iter()
                .find_map(|command| {
                    section
                        .strip_prefix(command.name())?
                        .strip_prefix(':')
                        .map(|detail| (command, detail.trim_start()))
                });
            if let Some((command, detail)) = owned {
                notes.owned.insert(command, detail.to_owned());
            } else {
                notes.unattributed.push(section.to_owned());
            }
        }
        notes
    }

    fn into_tier(self, label: UserDefinedDependentTierLabel) -> Option<DependentTier> {
        let pieces = self
            .owned
            .into_iter()
            .map(|(command, detail)| format!("{}: {detail}", command.name()))
            .chain(self.unattributed)
            .collect::<Vec<_>>();
        if pieces.is_empty() {
            return None;
        }
        Some(DependentTier::UserDefined(UserDefinedDependentTier {
            label,
            content: Some(RecoveryText::observed(&pieces.join(SECTION_SEPARATOR))),
            location: talkbank_model::Location::Unlocated,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use talkbank_parser::TreeSitterParser;
    use talkbank_parser_tests::test_error::ParseProductTestExt;

    fn parse(text: &str) -> ChatFile {
        TreeSitterParser::new()
            .expect("parser")
            .parse_chat_file(text)
            .expect_error_free()
            .into_document()
    }

    /// The file's first utterance.
    fn first() -> UtteranceIdx {
        UtteranceIdx::new(0)
    }

    /// Guards: Multiple findings and two commands serialize as one CHAT tier, then a rerun removes only its own previous findings.
    /// Kind: transcript
    /// Not a type: The output needs to survive serialization and reparsing, with command ownership recovered solely from the written tier text.
    /// State: Authored CHAT with two morphotag findings and one align finding, using the actual note writer and parser.
    /// Concurrency: The test owns the CHAT, its serialized output, and the reparsed document.
    #[test]
    fn multiple_findings_share_one_tier_and_rerun_preserves_other_commands() {
        let mut chat = parse(
            "@UTF8\n@Begin\n@Languages:\teng\n@Participants:\tCHI Target_Child\n\
             @ID:\teng|test|CHI|||||Target_Child|||\n*CHI:\thello world .\n@End\n",
        );
        replace_notes(
            &mut chat,
            NoteCommand::Align,
            [UtteranceNote::new(first(), "not timed")],
        )
        .expect("align note");
        replace_notes(
            &mut chat,
            NoteCommand::Morphotag,
            [
                UtteranceNote::new(first(), "first word stayed whole"),
                UtteranceNote::new(first(), "second word stayed whole"),
            ],
        )
        .expect("division notes");
        let text = chat.unvalidated_text().into_unvalidated_string();
        assert_eq!(text.matches("%xbatchalign:").count(), 1, "{text}");
        assert!(
            text.contains("first word stayed whole; second word stayed whole || align: not timed"),
            "{text}"
        );

        let mut reparsed = parse(&text);
        replace_notes(
            &mut reparsed,
            NoteCommand::Morphotag,
            [UtteranceNote::new(first(), "one new finding")],
        )
        .expect("rerun");
        let text = reparsed.unvalidated_text().into_unvalidated_string();
        assert_eq!(text.matches("%xbatchalign:").count(), 1, "{text}");
        assert!(
            text.contains("%xbatchalign:\tmorphotag: one new finding || align: not timed"),
            "{text}"
        );
    }

    /// A refused note leaves the document as it was: the earlier note of
    /// the same command is not cleared, and no note is half written.
    /// Guards: A batch containing one out-of-range note is refused with NoSuchUtterance and the document keeps its earlier note, with nothing half cleared or half written.
    /// Kind: policy
    /// Not a type: The final document determines whether a finding’s utterance position exists. Test the public writer with mixed admitted and out-of-range positions.
    /// State: A parsed one-utterance transcript given an earlier note, then a two-note batch naming utterance 3.
    /// Concurrency: none
    #[test]
    fn a_refused_note_leaves_the_file_untouched() {
        let mut chat = parse(
            "@UTF8\n@Begin\n@Languages:\teng\n@Participants:\tCHI Target_Child\n\
             @ID:\teng|test|CHI|||||Target_Child|||\n*CHI:\thello .\n@End\n",
        );
        replace_notes(
            &mut chat,
            NoteCommand::Morphotag,
            [UtteranceNote::new(first(), "earlier")],
        )
        .expect("earlier run");
        let before = chat.unvalidated_text().into_unvalidated_string();
        let refused = replace_notes(
            &mut chat,
            NoteCommand::Morphotag,
            [
                UtteranceNote::new(first(), "new"),
                UtteranceNote::new(UtteranceIdx::new(3), "out of range"),
            ],
        );
        assert!(matches!(
            refused,
            Err(NoteError::NoSuchUtterance { utterance: 3 })
        ));
        assert_eq!(chat.unvalidated_text().into_unvalidated_string(), before);
    }
}
