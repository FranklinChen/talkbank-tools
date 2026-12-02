//! English capitalization helpers for ASR post-processing.
//!
//! THIS PIPELINE'S POLICY, not a CHAT-format fact. These lived in chatter's
//! `talkbank-transform::capitalize` until 2026-08-19 and moved out because
//! chatter is the CHAT-format authority and English orthography is a
//! convention of one language: chatter never called any of it itself.
//!
//! Only the two helpers this crate actually uses came across. The whole-file
//! transform did not: it walks a typed `ChatFile`, and this pipeline
//! capitalizes its own `AsrWord` representation before a `ChatFile` exists.
//! The other former user, the MICASE converter, took that transform instead.
//!
//! `cleanup.rs` already declined the third function chatter offered,
//! `is_capitalizable_initial`, and documented why: it answers "could this token
//! be capitalized" where this pipeline needs "does this token own the
//! utterance-initial slot", and the two diverge on every surface starting with
//! a non-letter. That divergence is the reason the module is split rather than
//! shared, and `owns_initial_capitalization_slot` there remains the local
//! answer.

use talkbank_model::generated::symbol_sets::is_word_segment_rest_char;

/// Lowercased pronoun-"I" surfaces and their capitalized forms.
const I_CAP_REWRITES: &[(&str, &str)] = &[
    ("i", "I"),
    ("i'll", "I'll"),
    ("i'm", "I'm"),
    ("i've", "I've"),
    ("i'd", "I'd"),
];

/// If `word` (case-insensitively) is a pronoun-"I" surface (`i`, `i'm`,
/// `i'll`, `i've`, `i'd`), return its capitalized form.
#[must_use]
pub fn capitalized_pronoun_i(word: &str) -> Option<&'static str> {
    // No `to_lowercase()`: that allocated a `String` for every word of every
    // utterance to compare against five ASCII literals. The table is pure
    // ASCII, and the only characters whose lowercase is ASCII `i` are `i` and
    // `I`, so an ASCII-case-insensitive compare gives identical verdicts on any
    // input. That equivalence depends on the table STAYING ASCII.
    I_CAP_REWRITES
        .iter()
        .find(|(src, _)| src.eq_ignore_ascii_case(word))
        .map(|(_, dst)| *dst)
}

/// What the utterance-initial capital does to a surface: the one decision
/// the pre-CHAT pass and the post-CHAT split's new children share, so the two
/// write the same capital.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InitialCapital {
    /// The surface with its first character uppercased.
    Capitalized(String),
    /// The first character is not a lowercase letter (already capitalized,
    /// uncased, or not a letter): the surface is its own capital.
    AsWritten,
    /// The first letter's capital is a character CHAT reserves for something
    /// other than word text: Greek `ϋ`, `ἡ` and `ᾑ` capitalize to `Ϋ`, `Ἡ`
    /// and `ἩΙ`, which CHAT reads as transcription marks. Writing that capital
    /// would write the mark, so the word keeps its spelling, as a letter form
    /// does (`InitialCapSlot::Letters`). Carries the reserved character.
    Reserved(char),
}

/// Decide the utterance-initial capital of `text`: uppercase its first
/// character when that is a lowercase letter whose capital CHAT word text can
/// hold.
///
/// # This keeps the KNOWN DEFECT `cleanup.rs` documents
///
/// It uppercases the first CHARACTER, so an apostrophe-initial surface gets no
/// capital at all (`'twas` stays `'twas`). That behaviour was preserved
/// deliberately when these helpers moved out of chatter, which was a
/// relocation and not a fix: changing it there would have altered ASR output
/// in the same commit that moved the code, and the two should be separable.
/// The MICASE converter's copy DID fix it, because that fix was part of its
/// own defect work; see `owns_initial_capitalization_slot` in `cleanup.rs`
/// for this pipeline's standing note on the same issue.
#[must_use]
pub fn initial_capital(text: &str) -> InitialCapital {
    let mut chars = text.chars();
    let Some(first) = chars.next().filter(|first| first.is_lowercase()) else {
        return InitialCapital::AsWritten;
    };
    let mut capital: String = first.to_uppercase().collect();
    // The model's word-segment class is the one CHAT word text is admitted
    // by; a capital outside it is a mark, not a letter.
    match capital
        .chars()
        .find(|&character| !is_word_segment_rest_char(character))
    {
        Some(reserved) => InitialCapital::Reserved(reserved),
        None => {
            capital.push_str(chars.as_str());
            InitialCapital::Capitalized(capital)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pronoun_i_forms_capitalize_case_insensitively() {
        assert_eq!(capitalized_pronoun_i("i"), Some("I"));
        assert_eq!(capitalized_pronoun_i("i'm"), Some("I'm"));
        assert_eq!(capitalized_pronoun_i("I'M"), Some("I'm"));
        assert_eq!(capitalized_pronoun_i("in"), None);
    }

    /// Guards: A lowercase first letter takes its capital, a capitalized or non-letter start is kept
    ///   (the `'twas` defect stays pinned), and a capital CHAT reserves for a mark (`ϋ` to `Ϋ`) is
    ///   declined rather than written as that mark.
    /// Kind: policy
    /// Not a type: `InitialCapital` names the three outcomes; which surfaces land in each is an
    ///   orthographic rule over Unicode case mappings and the model's word class.
    /// State: none
    /// Concurrency: none
    #[test]
    fn initial_capital_capitalizes_letters_and_declines_reserved_capitals() {
        let capitalized = |text: &str| InitialCapital::Capitalized(text.to_owned());
        assert_eq!(initial_capital("dog"), capitalized("Dog"));
        assert_eq!(initial_capital("Dog"), InitialCapital::AsWritten);
        // The documented defect, pinned so a change to it is deliberate.
        assert_eq!(initial_capital("'twas"), InitialCapital::AsWritten);
        assert_eq!(
            initial_capital("\u{3cb}"),
            InitialCapital::Reserved('\u{3ab}')
        );
        assert_eq!(
            initial_capital("\u{1f21}"),
            InitialCapital::Reserved('\u{1f29}')
        );
    }

    /// Every capital [`initial_capital`] writes is admitted by the model's
    /// word text constructor, so a split child that takes one is never
    /// refused (`UtsegApplyRefusal::InitialCapital`). Word text is admitted
    /// character by character and the capital changes only the first, so
    /// single characters cover every surface.
    /// Guards: The word-segment class `initial_capital` judges capitals by agrees with
    ///   `WordText::new` on every character, so no capital it writes is refused as word text.
    /// Kind: contract
    /// Not a type: The class predicate and the constructor are both Chatter's; BA3 relies on them
    ///   agreeing and holds no type that ties the two together.
    /// State: none
    /// Concurrency: none
    #[test]
    fn every_capital_written_is_word_text() {
        use talkbank_model::model::WordText;
        let refused: Vec<(char, String)> = (0..=u32::from(char::MAX))
            .filter_map(char::from_u32)
            .filter(|character| WordText::new(character.to_string()).is_ok())
            .filter_map(|character| match initial_capital(&character.to_string()) {
                InitialCapital::Capitalized(capital) => WordText::new(capital.as_str())
                    .is_err()
                    .then_some((character, capital)),
                InitialCapital::AsWritten | InitialCapital::Reserved(_) => None,
            })
            .collect();
        assert!(
            refused.is_empty(),
            "capitals word text refuses: {refused:?}"
        );
    }
}
