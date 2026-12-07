//! Word extraction for forced alignment (Wor domain).

use std::convert::Infallible;
use std::ops::ControlFlow;
use talkbank_model::alignment::WorSlotMembershipPolicy;

use talkbank_model::alignment::helpers::{WordItem, try_walk_words};
use talkbank_model::model::{Utterance, UtteranceContent, Word, WordCategory};

/// One lexical CHAT slot before it is expanded into model labels. Its
/// treatment stays attached to the cleaned form across source admission.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct ModelWord<Text> {
    text: Text,
    kind: ModelWordKind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ModelWordKind {
    Lexical,
    Filler,
}

impl<'a> ModelWord<&'a str> {
    pub(super) fn of(word: &'a Word) -> Self {
        Self {
            text: word.cleaned_text(),
            kind: if word.category() == Some(&WordCategory::Filler) {
                ModelWordKind::Filler
            } else {
                ModelWordKind::Lexical
            },
        }
    }

    pub(super) fn into_owned(self) -> ModelWord<Box<str>> {
        ModelWord {
            text: self.text.into(),
            kind: self.kind,
        }
    }

    pub(super) fn parts(self) -> impl Iterator<Item = &'a str> {
        let compound = self.kind == ModelWordKind::Filler && self.text.contains('_');
        let unsplit = (!compound).then_some(self.text);
        let split = compound.then(|| self.text.split('_').filter(|part| !part.is_empty()));
        unsplit.into_iter().chain(split.into_iter().flatten())
    }
}

impl ModelWord<Box<str>> {
    pub(super) fn as_borrowed(&self) -> ModelWord<&str> {
        ModelWord {
            text: self.text.as_ref(),
            kind: self.kind,
        }
    }
}

/// The ordered CHAT word slots used by alignment. Compound fillers keep
/// their single destination here and expand only when preparing labels.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct LexicalSlots(Box<[ModelWord<Box<str>>]>);

impl LexicalSlots {
    pub(crate) fn capture(utterance: &Utterance) -> Self {
        let mut words = Vec::new();
        walk_wor_units(&utterance.main.content.content, &mut |word| {
            words.push(ModelWord::of(word).into_owned());
        });
        Self(words.into_boxed_slice())
    }

    pub(crate) fn matches(&self, utterance: &Utterance) -> bool {
        let mut stored = self.0.iter();
        let compared = try_walk_wor_units(&utterance.main.content.content, |word| {
            if stored
                .next()
                .is_some_and(|slot| slot.as_borrowed() == ModelWord::of(word))
            {
                ControlFlow::Continue(())
            } else {
                ControlFlow::Break(())
            }
        });
        compared.is_continue() && stored.next().is_none()
    }

    pub(crate) fn len(&self) -> usize {
        self.0.len()
    }

    pub(super) fn labels(&self) -> impl Iterator<Item = &str> {
        self.0.iter().flat_map(|word| word.as_borrowed().parts())
    }
}

/// Collect alignable word texts from utterance content for forced alignment.
///
/// Uses the `Wor` alignment domain to decide which words are alignable.
/// Extracted texts are the cleaned (CHAT-marker-free) forms.
///
/// Compound fillers (`&-you_know`, `&-sort_of`) are split at underscores
/// into separate words for the FA engine, because ASR models (Whisper,
/// wav2vec) return them as multiple tokens that the DP aligner must
/// match individually.
///
/// * `content` - The top-level content items of an utterance.
/// * `out` - Accumulator that word texts are pushed into.
pub fn collect_fa_words(content: &[UtteranceContent], out: &mut Vec<String>) {
    walk_wor_units(content, &mut |word| push_fa_word(word, out));
}

/// Call `f` for each lexical word that occupies a `%wor` slot, in
/// main-tier order, when a binding does not already supply the projection.
///
/// # Why this exists
///
/// `walk_words`'s domain argument decides only which CONTAINERS the walk
/// enters; it filters no leaf. Whether a word occupies a `%wor` slot is
/// Chatter's one `%wor` membership rule, `WorSlotMembershipPolicy`, the rule
/// the `%wor` projection itself admits slots by. It excludes untranscribed
/// words (`xxx`), phonological fragments (`&+fr`), nonwords (`&~`),
/// omissions and a whole `digits_digits` spelling. Passing
/// `Some(TierDomain::Wor)` and reading every leaf as alignable looks right
/// and is wrong: an utterance-initial `xxx` became the "first alignable
/// word" and hid a leading filler from the edge-filler pass. Owning the walk
/// and the predicate together here removes that choice from every caller.
///
/// A replaced word's FA unit is the original word. The walk includes
/// retraced words and skips separators.
pub fn walk_wor_units<'a>(content: &'a [UtteranceContent], f: &mut impl FnMut(&'a Word)) {
    let _: ControlFlow<Infallible> = try_walk_wor_units(content, |word| {
        f(word);
        ControlFlow::Continue(())
    });
}

/// Use the same membership rule for queries that stop at the first witness.
pub(super) fn try_walk_wor_units<'a, B>(
    content: &'a [UtteranceContent],
    mut f: impl FnMut(&'a Word) -> ControlFlow<B>,
) -> ControlFlow<B> {
    try_walk_words(content, None, &mut |leaf| {
        let word = match leaf {
            WordItem::Word(word) => word,
            WordItem::ReplacedWord(replaced) => &replaced.word,
            WordItem::Separator(_) => return ControlFlow::Continue(()),
        };
        if WorSlotMembershipPolicy::FilteredLexicalV1.admits(word) {
            f(word)
        } else {
            ControlFlow::Continue(())
        }
    })
}

/// Push a word's cleaned text to the FA word list, splitting compound fillers
/// at underscores so each part aligns separately against ASR output.
fn push_fa_word(word: &Word, out: &mut Vec<String>) {
    out.extend(ModelWord::of(word).parts().map(str::to_owned));
}

#[cfg(test)]
mod tests {
    use talkbank_model::model::Line;
    use talkbank_parser_tests::test_error::ParseProductTestExt;

    /// One authored utterance holding every word kind whose `%wor`
    /// membership differs: fillers (one compound), an untranscribed word, a
    /// phonological fragment, a retrace, a replaced word, a whole
    /// `digits_digits` spelling and ordinary words.
    const MAIN: &str =
        "&-um I wanna [: want to] xxx <the dog> [/] the &+fr cat 100_200 &-you_know ran .";

    fn utterance() -> talkbank_model::model::Utterance {
        let chat = talkbank_parser::TreeSitterParser::new()
            .expect("parser")
            .parse_chat_file(&format!(
                "@UTF8\n@Begin\n@Languages:\teng\n@Participants:\tCHI Child\n\
                 @ID:\teng|test|CHI|||||Child|||\n*CHI:\t{MAIN}\n@End\n"
            ))
            .expect_error_free()
            .into_document();
        chat.lines()
            .iter()
            .find_map(|line| match line {
                Line::Utterance(utterance) => Some((**utterance).clone()),
                _ => None,
            })
            .expect("one utterance")
    }

    /// Guards: The words forced alignment sends for an utterance are exactly the `%wor` projection's slots, in order, for every word kind whose membership differs (fillers, a compound filler, `xxx`, a fragment, a retrace, a replaced word and a whole `digits_digits` spelling), so FA timing lands on the slots `%wor` writes.
    /// Kind: contract
    /// Not a type: FA uses the streaming walk where it needs no buffered
    /// projection. Only parsed content can establish that the streaming
    /// traversal enters the same containers and visits the same lexical slots.
    /// State: none
    /// Concurrency: none
    #[test]
    fn fa_units_are_the_wor_projections_slots() {
        let utterance = utterance();
        let mut units = Vec::new();
        super::walk_wor_units(&utterance.main.content.content, &mut |word| {
            units.push(word.cleaned_text().to_owned());
        });
        let projection = utterance.main.wor_projection();
        assert_eq!(units.len(), projection.slot_count().get());
        let slots: Vec<_> = projection
            .source_slots()
            .map(|slot| slot.main_word().cleaned_text())
            .collect();
        assert_eq!(units, slots);
    }
}
