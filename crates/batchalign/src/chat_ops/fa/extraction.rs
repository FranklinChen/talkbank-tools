//! Word extraction for forced alignment (Wor domain).

use talkbank_model::alignment::WorSlotMembershipPolicy;
use talkbank_model::alignment::helpers::{WordItem, walk_words};
use talkbank_model::model::{UtteranceContent, Word};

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

/// Call `f` for each word that occupies a `%wor` slot, in main-tier order:
/// the one walk every FA pass that asks "which words does FA align" uses.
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
/// A replaced word's FA unit is the word the transcriber wrote, not its
/// replacement; separators are never FA units. Containers are walked with
/// no domain, as extraction always has: FA aligns retraced words too. (The
/// `%wor` domain enters exactly the same containers, so this walk visits the
/// projection's words; the projection lends no words of its own to walk.)
pub fn walk_wor_units<'a>(content: &'a [UtteranceContent], f: &mut impl FnMut(&'a Word)) {
    walk_words(content, None, &mut |leaf| {
        let word = match leaf {
            WordItem::Word(word) => word,
            WordItem::ReplacedWord(replaced) => &replaced.word,
            WordItem::Separator(_) => return,
        };
        if WorSlotMembershipPolicy::FilteredLexicalV1.admits(word) {
            f(word);
        }
    });
}

/// Push a word's cleaned text to the FA word list, splitting compound fillers
/// at underscores so each part aligns separately against ASR output.
fn push_fa_word(word: &Word, out: &mut Vec<String>) {
    out.extend(super::model_word_parts(word).map(str::to_owned));
}

#[cfg(test)]
mod tests {
    use talkbank_model::alignment::WorSlotMembershipPolicy;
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
    /// Not a type: The `%wor` projection lends no words, only root positions and a count, so BA3 walks the main tier itself to hand words to the aligner; that its walk and Chatter's projection select the same words is observable only by running both over real parsed content.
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
        let slots: Vec<String> = projection
            .generate_tier()
            .words()
            .filter(|word| WorSlotMembershipPolicy::FilteredLexicalV1.admits(word))
            .map(|word| word.cleaned_text().to_owned())
            .collect();
        assert_eq!(units, slots);
        assert!(!units.iter().any(|unit| unit == "100_200"), "{units:?}");
    }
}
