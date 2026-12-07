//! Transcriber evidence about an utterance that Stanza never sees.
//!
//! Stanza receives the cleaned words and the terminator. The transcriber
//! wrote more than that: CHAT pauses (`(.)`, `(..)`, timed) mark prosodic
//! breaks, and a word set off by a break on both sides (or by a break and
//! the edge of the utterance) is a discourse element, not a constituent of
//! the clause next to it. `put the lady on the chair (.) okay ?` is a request
//! plus a tag; `you okay ?` is a predicate. Only the pause tells them apart,
//! and only the CHAT AST has the pause.
//!
//! This module reads that evidence off the utterance, aligned to the words
//! the morphosyntax payload was built from, so a rewrite at the post-depparse
//! stage can use it without re-walking the tree.

use std::ops::ControlFlow;

use talkbank_model::WriteChat;
use talkbank_model::alignment::helpers::{
    ContentItem, TierDomain, TierWord, is_tag_marker_separator, walk_content,
};
use talkbank_model::model::UtteranceContent;
use talkbank_transform::extract::ExtractedWord;

/// Whether a transcriber-marked break (a pause or the utterance edge) sits on
/// each side of one payload word.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct WordIsolation {
    /// A pause precedes the word, or it is the first word.
    pub break_before: bool,
    /// A pause follows the word, or it is the last word.
    pub break_after: bool,
}

impl WordIsolation {
    /// Set off on both sides: the shape of a tag or a stand-alone response.
    #[must_use]
    pub const fn is_isolated(self) -> bool {
        self.break_before && self.break_after
    }
}

/// Per-word transcriber evidence for one utterance, in payload word order.
#[derive(Debug, Clone)]
pub struct UtteranceEvidence {
    projection: IsolationProjection,
}

#[derive(Debug, Clone)]
enum IsolationProjection {
    Complete(Vec<WordIsolation>),
    Refused,
    #[cfg(test)]
    Unobserved,
}

impl UtteranceEvidence {
    /// Exercise the rewrite chain without supplying a source observation.
    #[cfg(test)]
    #[must_use]
    pub const fn none() -> Self {
        Self {
            projection: IsolationProjection::Unobserved,
        }
    }

    /// Read the breaks off `content`, aligned to `words`, the payload's
    /// extracted words for the same utterance.
    ///
    /// The walk is the same Mor-domain descent the extractor used, so its
    /// word-like items come in payload order; each is matched to the next
    /// payload word by cleaned text. A word-like item the payload did not
    /// keep (`xxx`, an omitted `0word`, a word under an alignment-ignored
    /// annotation) still occupies a slot in the speech: it is not a break,
    /// and a word next to it is not at the utterance edge. A separator the
    /// payload did keep (a comma or a CHAT tag marker) is a break by
    /// definition. Isolation is usable only after the whole walk matches
    /// the payload. A mismatch cannot resume at a repeated word.
    #[must_use]
    pub fn from_utterance(content: &[UtteranceContent], words: &[ExtractedWord]) -> Self {
        let mut projection = Some(Placer {
            isolation: Vec::with_capacity(words.len()),
            words,
            pending_break: true, // the utterance edge precedes word 0
            slot_after_last: false,
        });
        walk_content(content, Some(TierDomain::Mor), &mut |item| {
            let Some(placer) = projection.as_mut() else {
                return;
            };
            if placer.observe(item).is_break() {
                projection = None;
            }
        });
        Self {
            projection: projection.map_or(IsolationProjection::Refused, Placer::finish),
        }
    }

    /// Assemble the known breaks of an authored model double.
    #[cfg(test)]
    #[must_use]
    pub const fn from_isolation(isolation: Vec<WordIsolation>) -> Self {
        Self {
            projection: IsolationProjection::Complete(isolation),
        }
    }

    /// The isolation observed at a payload slot, after complete projection.
    #[must_use]
    pub fn isolation(&self, index: usize) -> Option<WordIsolation> {
        match &self.projection {
            IsolationProjection::Complete(words) => words.get(index).copied(),
            IsolationProjection::Refused => None,
            #[cfg(test)]
            IsolationProjection::Unobserved => None,
        }
    }

    /// Both walks must have observed matching isolation to justify reuse.
    pub(super) fn corroborates(&self, prior: &Self) -> bool {
        matches!(
            (&self.projection, &prior.projection),
            (IsolationProjection::Complete(current), IsolationProjection::Complete(old))
                if current == old
        )
    }
}

impl Placer<'_> {
    /// Continue this projection while source content agrees with the payload.
    fn observe(&mut self, item: ContentItem<'_>) -> ControlFlow<()> {
        match item {
            ContentItem::Word(word) => return self.place(Kept::from_word(word)),
            ContentItem::ReplacedWord(replaced) => {
                if replaced.replacement.words.is_empty() {
                    return self.place(Kept::from_word(&replaced.word));
                }
                for word in &replaced.replacement.words {
                    self.place(Kept::from_word(word))?;
                }
            }
            ContentItem::Separator(separator) => {
                // A separator is a break. The extractor keeps the tag-marker
                // kinds as `%mor` items, so those also occupy a payload slot.
                if is_tag_marker_separator(separator) {
                    return self.place(Kept::Separator(separator.to_chat_string()));
                }
                self.pending_break = true;
            }
            ContentItem::Pause(_) => self.pending_break = true,
            ContentItem::OrphanAnnotation(_)
            | ContentItem::Event(_)
            | ContentItem::Action(_)
            | ContentItem::OverlapPoint(_)
            | ContentItem::OtherSpokenEvent(_)
            | ContentItem::Freecode(_)
            | ContentItem::InternalBullet(_)
            | ContentItem::LongFeatureBegin(_)
            | ContentItem::LongFeatureEnd(_)
            | ContentItem::UnderlineBegin(_)
            | ContentItem::UnderlineEnd(_)
            | ContentItem::NonvocalBegin(_)
            | ContentItem::NonvocalEnd(_)
            | ContentItem::NonvocalSimple(_) => {}
            // Unreadable material holds no word, and the extractor yields
            // none for it; it is a break like any non-word.
            ContentItem::Unreadable(_) => self.pending_break = true,
        }
        ControlFlow::Continue(())
    }

    fn finish(mut self) -> IsolationProjection {
        if self.isolation.len() != self.words.len() {
            tracing::warn!(
                matched = self.isolation.len(),
                expected = self.words.len(),
                "utterance evidence: walk ended before the payload"
            );
            return IsolationProjection::Refused;
        }
        // The utterance edge follows the last payload word only if nothing
        // word-like came after it.
        if !self.slot_after_last
            && let Some(last) = self.isolation.last_mut()
        {
            last.break_after = true;
        }
        IsolationProjection::Complete(self.isolation)
    }
}

/// One word-like item of the walk, classified the way the extractor
/// classifies it: does it occupy a payload slot, and is it a break.
enum Kept<'a> {
    /// A word the extractor keeps as a `%mor` item.
    Word(&'a str),
    /// A word the extractor drops (`xxx`, an omitted `0word`): speech that
    /// occupies no slot and is not a break.
    Dropped,
    /// A tag-marker separator: kept as a `%mor` item, and a break.
    Separator(String),
}

impl<'a> Kept<'a> {
    fn from_word(word: &'a talkbank_model::model::Word) -> Self {
        // The admitted spelling is the one the extractor sent to Stanza, so
        // the word and its text come from one admission, never two reads.
        match TierWord::admit(word, TierDomain::Mor) {
            Some(admitted) => Self::Word(admitted.text().as_str()),
            None => Self::Dropped,
        }
    }
}

/// The alignment state of one walk over an utterance's content.
struct Placer<'w> {
    isolation: Vec<WordIsolation>,
    words: &'w [ExtractedWord],
    /// A break (pause, separator or the utterance edge) has been seen since
    /// the last placed word.
    pending_break: bool,
    /// A word-like item the payload did not keep came after the last placed
    /// word, so that word is not at the utterance edge.
    slot_after_last: bool,
}

impl Placer<'_> {
    /// Consume one word-like item of the walk.
    fn place(&mut self, item: Kept<'_>) -> ControlFlow<()> {
        let is_break = matches!(item, Kept::Separator(_));
        // A break seen since the last placed word (or this item being one)
        // closes that word off, whatever this item turns out to be.
        if (self.pending_break || is_break)
            && let Some(previous) = self.isolation.last_mut()
        {
            previous.break_after = true;
        }
        let text = match &item {
            Kept::Word(text) => *text,
            Kept::Separator(text) => text.as_str(),
            Kept::Dropped => {
                // Speech, not silence: nothing before it is at the edge.
                self.pending_break = false;
                self.slot_after_last = true;
                return ControlFlow::Continue(());
            }
        };
        let index = self.isolation.len();
        let expected = self.words.get(index);
        if !expected.is_some_and(|word| word.text == text) {
            // The extractor and this walk disagree about what the payload
            // holds. The observer discards the partial projection.
            tracing::warn!(
                item = text,
                expected = expected.map(|w| w.text.as_str()),
                index,
                "utterance evidence: walk does not align with the payload"
            );
            return ControlFlow::Break(());
        }
        self.isolation.push(WordIsolation {
            break_before: self.pending_break || is_break,
            break_after: false,
        });
        self.pending_break = is_break;
        self.slot_after_last = false;
        ControlFlow::Continue(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use talkbank_model::alignment::helpers::PositionalDomain;
    use talkbank_model::model::Line;
    use talkbank_parser::TreeSitterParser;

    fn evidence_for(main_tier: &str) -> (Vec<String>, UtteranceEvidence) {
        let chat = format!(
            "@UTF8\n@Begin\n@Languages:\teng\n@Participants:\tMOT Mother, CHI Target_Child\n\
             @ID:\teng|test|MOT|||||Mother|||\n@ID:\teng|test|CHI|||||Target_Child|||\n{main_tier}\n@End\n"
        );
        let parser = TreeSitterParser::new().expect("parser builds");
        let file = talkbank_parser_tests::test_error::strict_parse(parser.parse_chat_file(&chat))
            .expect("fixture parses without errors")
            .into_document();
        let utt = file
            .lines()
            .as_slice()
            .iter()
            .find_map(|l| match l {
                Line::Utterance(u) => Some(u.as_ref()),
                _ => None,
            })
            .expect("one utterance");
        let mut words = Vec::new();
        talkbank_transform::extract::collect_utterance_content(
            &utt.main.content.content,
            PositionalDomain::Mor,
            &mut words,
        );
        let evidence = UtteranceEvidence::from_utterance(&utt.main.content.content, &words);
        (
            words.iter().map(|w| w.text.as_str().to_string()).collect(),
            evidence,
        )
    }

    fn isolated(evidence: &UtteranceEvidence) -> Vec<bool> {
        let IsolationProjection::Complete(words) = &evidence.projection else {
            panic!("authored fixture should admit complete isolation");
        };
        words
            .iter()
            .copied()
            .map(WordIsolation::is_isolated)
            .collect()
    }

    #[test]
    fn a_pause_before_the_final_word_isolates_it() {
        let (words, evidence) = evidence_for("*MOT:\tput the lady on the chair (.) okay ?");
        assert_eq!(words, ["put", "the", "lady", "on", "the", "chair", "okay"]);
        assert_eq!(
            isolated(&evidence),
            [false, false, false, false, false, false, true]
        );
        assert_eq!(
            evidence.isolation(5),
            Some(WordIsolation {
                break_before: false,
                break_after: true
            })
        );
    }

    #[test]
    fn a_predicate_okay_is_not_isolated() {
        let (words, evidence) = evidence_for("*MOT:\tyou okay ?");
        assert_eq!(words, ["you", "okay"]);
        assert_eq!(isolated(&evidence), [false, false]);
        assert_eq!(
            evidence.isolation(0),
            Some(WordIsolation {
                break_before: true,
                break_after: false
            })
        );
    }

    #[test]
    fn an_initial_word_before_a_pause_is_isolated() {
        let (words, evidence) = evidence_for("*MOT:\tokay (.) I'm gonna get some medicine .");
        assert_eq!(words[0], "okay");
        assert!(
            evidence
                .isolation(0)
                .is_some_and(WordIsolation::is_isolated)
        );
        assert!(
            !evidence
                .isolation(1)
                .is_some_and(WordIsolation::is_isolated)
        );
    }

    #[test]
    fn a_one_word_utterance_is_isolated() {
        let (_, evidence) = evidence_for("*MOT:\tokay .");
        assert_eq!(isolated(&evidence), [true]);
    }

    #[test]
    fn fillers_the_payload_drops_do_not_break_the_alignment() {
        let (words, evidence) = evidence_for("*MOT:\t&-um (.) okay .");
        assert_eq!(words, ["okay"]);
        assert_eq!(isolated(&evidence), [true]);
    }

    #[test]
    fn a_word_the_payload_drops_is_speech_not_a_break() {
        // `xxx` has no `%mor` item, but it was said: `my` is not alone.
        let (words, evidence) = evidence_for("*CHI:\tmy xxx xxx .");
        assert_eq!(words, ["my"]);
        assert_eq!(isolated(&evidence), [false]);
        let (words, evidence) = evidence_for("*CHI:\toh (.) yyy my xxx .");
        assert_eq!(words, ["oh", "my"]);
        assert_eq!(isolated(&evidence), [true, false]);
    }

    #[test]
    fn a_comma_is_a_break_on_both_sides() {
        let (words, evidence) = evidence_for("*MOT:\tthat's the cat , right ?");
        assert_eq!(words, ["that's", "the", "cat", ",", "right"]);
        assert_eq!(isolated(&evidence), [false, false, false, true, true]);
    }

    /// Guards: A divergent source walk cannot resume when a later word
    /// happens to match, and an incomplete walk cannot authorize isolation.
    /// Kind: transcript
    /// Not a type: The real CHAT walker can encounter a different word or
    /// stop early before admitting correspondence to the extracted sequence.
    /// State: Independently parsed authored CHAT supplies expected and observed words.
    /// Concurrency: The fixture owns every document and runs no model.
    #[test]
    fn isolation_projection_refuses_a_matching_word_after_divergence() {
        use crate::morphosyntax::tests::{first_utterance, one_utterance_in, parse_chat};

        let expected = parse_chat(&one_utterance_in("eng", "well (.) okay ."));
        let expected = &first_utterance(&expected).main.content.content;
        let runs = talkbank_transform::extract::collect_mor_runs(expected);
        let words: Vec<_> = runs.words().cloned().collect();
        let complete = UtteranceEvidence::from_utterance(expected, &words);
        assert!(
            complete
                .isolation(1)
                .is_some_and(WordIsolation::is_isolated)
        );

        for main in ["well (.) there (.) okay .", "well ."] {
            let observed = parse_chat(&one_utterance_in("eng", main));
            let projection = UtteranceEvidence::from_utterance(
                &first_utterance(&observed).main.content.content,
                &words,
            );
            assert_eq!(projection.isolation(1), None, "{main}");
            assert_eq!(projection.isolation(0), None, "{main}");
            assert!(!projection.corroborates(&complete), "{main}");
            assert!(!projection.corroborates(&projection), "{main}");
        }
    }
}
