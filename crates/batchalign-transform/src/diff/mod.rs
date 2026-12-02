//! Utterance-level diff engine for incremental CHAT processing.
//!
//! Compares two versions of a CHAT file ("before" and "after") and produces
//! a list of [`UtteranceDelta`] values describing what changed at the
//! utterance level. This enables **smart incremental reprocessing**: only
//! changed utterances are sent to NLP workers, while unchanged utterances
//! preserve their cached dependent tiers (%mor, %gra, %wor, bullets).
//!
//! # Usage
//!
//! ```rust,no_run
//! use batchalign_transform::diff::{DiffSummary, diff_chat};
//! use talkbank_model::ErrorFreeChatFile;
//! use talkbank_parser::TreeSitterParser;
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let parser = TreeSitterParser::new()?;
//! let before_text = std::fs::read_to_string("before.cha")?;
//! let after_text = std::fs::read_to_string("after.cha")?;
//!
//! // Only a document that parsed without errors is compared: a recovered
//! // parse is not a model of what the file says.
//! let (Ok(before), Ok(after)) = (
//!     ErrorFreeChatFile::admit(parser.parse_chat_file(&before_text)),
//!     ErrorFreeChatFile::admit(parser.parse_chat_file(&after_text)),
//! ) else {
//!     return Ok(());
//! };
//!
//! let deltas = diff_chat(before.document(), after.document());
//! let summary = DiffSummary::from_deltas(&deltas);
//!
//! println!(
//!     "{} unchanged, {} need reprocessing",
//!     summary.unchanged,
//!     summary.needs_reprocessing(),
//! );
//! # Ok(())
//! # }
//! ```

mod classify;
/// Dependent tier preservation utilities.
pub mod preserve;
mod types;

pub use classify::diff_chat;
pub use preserve::copy_dependent_tiers;
pub use types::{DiffSummary, UtteranceDelta};

#[cfg(test)]
mod tests {
    use super::*;
    use talkbank_model::UtteranceIdx;
    use talkbank_parser::TreeSitterParser;

    /// Build a minimal valid CHAT file from utterance lines.
    fn make_chat(utterances: &[(&str, &str)]) -> String {
        let mut speakers: Vec<&str> = utterances.iter().map(|(s, _)| *s).collect();
        speakers.sort();
        speakers.dedup();

        let mut lines = vec![
            "@UTF8".to_string(),
            "@Begin".to_string(),
            "@Languages:\teng".to_string(),
        ];

        // Build @Participants line
        let participant_entries: Vec<String> = speakers
            .iter()
            .map(|s| {
                let role = match *s {
                    "CHI" => "Target_Child",
                    "MOT" => "Mother",
                    "FAT" => "Father",
                    "INV" => "Investigator",
                    _ => "Participant",
                };
                format!("{s} {role}")
            })
            .collect();
        lines.push(format!(
            "@Participants:\t{}",
            participant_entries.join(", ")
        ));

        // Build @ID lines
        for s in &speakers {
            let role = match *s {
                "CHI" => "Target_Child",
                "MOT" => "Mother",
                "FAT" => "Father",
                "INV" => "Investigator",
                _ => "Participant",
            };
            let age = if *s == "CHI" { "3;" } else { "" };
            lines.push(format!("@ID:\teng|test|{s}|{age}|female|||{role}|||"));
        }

        for (speaker, text) in utterances {
            lines.push(format!("*{speaker}:\t{text}"));
        }

        lines.push("@End".to_string());
        lines.join("\n")
    }

    /// Build CHAT with utterance-level bullets.
    type BulletedUtterance<'a> = (&'a str, &'a str, Option<(u64, u64)>);

    fn make_chat_with_bullets(utterances: &[BulletedUtterance<'_>]) -> String {
        let mut speakers: Vec<&str> = utterances.iter().map(|(s, _, _)| *s).collect();
        speakers.sort();
        speakers.dedup();

        let mut lines = vec![
            "@UTF8".to_string(),
            "@Begin".to_string(),
            "@Languages:\teng".to_string(),
        ];

        let participant_entries: Vec<String> = speakers
            .iter()
            .map(|s| {
                let role = match *s {
                    "CHI" => "Target_Child",
                    "MOT" => "Mother",
                    _ => "Participant",
                };
                format!("{s} {role}")
            })
            .collect();
        lines.push(format!(
            "@Participants:\t{}",
            participant_entries.join(", ")
        ));

        for s in &speakers {
            let role = match *s {
                "CHI" => "Target_Child",
                "MOT" => "Mother",
                _ => "Participant",
            };
            let age = if *s == "CHI" { "3;" } else { "" };
            lines.push(format!("@ID:\teng|test|{s}|{age}|female|||{role}|||"));
        }

        for (speaker, text, bullet) in utterances {
            let bullet_str = match bullet {
                Some((start, end)) => format!(" \u{0015}{start}_{end}\u{0015}"),
                None => String::new(),
            };
            lines.push(format!("*{speaker}:\t{text}{bullet_str}"));
        }

        lines.push("@End".to_string());
        lines.join("\n")
    }

    /// Parse one authored fixture through the strict admission every test here
    /// relies on: a fixture that needed recovery is a broken test, not input.
    fn parse_fixture(parser: &TreeSitterParser, text: &str) -> talkbank_model::model::ChatFile {
        talkbank_parser_tests::test_error::strict_parse(parser.parse_chat_file(text))
            .expect("fixture parses without errors")
            .into_document()
    }

    /// Diff two authored fixtures with a fresh parser.
    fn diff_texts(before: &str, after: &str) -> Vec<UtteranceDelta> {
        let parser = TreeSitterParser::new().unwrap();
        diff_chat(
            &parse_fixture(&parser, before),
            &parse_fixture(&parser, after),
        )
    }

    // -----------------------------------------------------------------------
    // Word changes
    // -----------------------------------------------------------------------

    /// Guards: One substituted word pairs the before and after utterance into a single WordsChanged delta and leaves the untouched neighbour Unchanged, so incremental morphotag reprocesses one utterance, not two.
    /// Kind: measurement
    /// Not a type: Pairing an adjacent ExtraPayload and ExtraReference into one substitution is a choice inside the classifier's walk over the Hirschberg alignment; the delta enum can name WordsChanged but cannot say the walk produced it here.
    /// State: none
    /// Concurrency: none
    #[test]
    fn single_word_change_detected() {
        let deltas = diff_texts(
            &make_chat(&[("CHI", "hello world ."), ("MOT", "good morning .")]),
            &make_chat(&[("CHI", "hello earth ."), ("MOT", "good morning .")]),
        );
        let summary = DiffSummary::from_deltas(&deltas);

        assert_eq!(summary.words_changed, 1);
        assert_eq!(summary.unchanged, 1);
        assert_eq!(summary.needs_reprocessing(), 1);
    }

    // -----------------------------------------------------------------------
    // Insertions and deletions
    // -----------------------------------------------------------------------

    /// Guards: A new utterance between two kept ones is reported as Inserted while both neighbours stay Unchanged, so their cached %mor and %gra are reused instead of regenerated.
    /// Kind: measurement
    /// Not a type: Whether a lone extra after-utterance is read as an insertion rather than as a substitution of a neighbour depends on the fingerprint sequences, which only parsed files supply.
    /// State: none
    /// Concurrency: none
    #[test]
    fn utterance_inserted() {
        let deltas = diff_texts(
            &make_chat(&[("CHI", "hello ."), ("MOT", "goodbye .")]),
            &make_chat(&[("CHI", "hello ."), ("CHI", "world ."), ("MOT", "goodbye .")]),
        );
        let summary = DiffSummary::from_deltas(&deltas);

        assert_eq!(summary.unchanged, 2); // "hello ." and "goodbye ." preserved
        assert_eq!(summary.inserted, 1); // "world ." is new
    }

    /// Guards: Removing a middle utterance yields one Deleted delta while the surviving utterances stay Unchanged, so a deletion does not cascade into reprocessing its neighbours.
    /// Kind: measurement
    /// Not a type: Deletion is a separate branch of the classifier walk (an ExtraReference with no following ExtraPayload) from insertion, and nothing in the variant shapes forces the two branches to agree.
    /// State: none
    /// Concurrency: none
    #[test]
    fn utterance_deleted() {
        let deltas = diff_texts(
            &make_chat(&[("CHI", "hello ."), ("CHI", "world ."), ("MOT", "goodbye .")]),
            &make_chat(&[("CHI", "hello ."), ("MOT", "goodbye .")]),
        );
        let summary = DiffSummary::from_deltas(&deltas);

        assert_eq!(summary.unchanged, 2);
        assert_eq!(summary.deleted, 1);
    }

    // -----------------------------------------------------------------------
    // Speaker changes
    // -----------------------------------------------------------------------

    /// Guards: The same words moved to another speaker are SpeakerChanged, which requests no NLP reprocessing, instead of WordsChanged.
    /// Kind: policy
    /// Not a type: Treating the speaker code as metadata for morphotag is a decision with a real alternative, and the word fingerprint deliberately omits the speaker; only classification over parsed main tiers shows the speaker is compared at all.
    /// State: none
    /// Concurrency: none
    #[test]
    fn speaker_change_detected() {
        let deltas = diff_texts(
            &make_chat(&[("CHI", "hello world ."), ("MOT", "good morning .")]),
            &make_chat(&[("MOT", "hello world ."), ("MOT", "good morning .")]),
        );
        let summary = DiffSummary::from_deltas(&deltas);

        assert_eq!(summary.speaker_changed, 1);
        assert_eq!(summary.unchanged, 1);
    }

    // -----------------------------------------------------------------------
    // Timing changes
    // -----------------------------------------------------------------------

    /// Guards: A moved utterance bullet over identical words is TimingOnly, which keeps %mor and %gra and schedules forced alignment for that utterance.
    /// Kind: policy
    /// Not a type: Words and bullet live in different parts of the parsed utterance; comparing the bullet separately from the word fingerprint is a choice made in classify_same_words, not a property of either type.
    /// State: none
    /// Concurrency: none
    #[test]
    fn timing_change_detected() {
        let deltas = diff_texts(
            &make_chat_with_bullets(&[
                ("CHI", "hello world .", Some((0, 1000))),
                ("MOT", "good morning .", Some((1000, 2000))),
            ]),
            &make_chat_with_bullets(&[
                ("CHI", "hello world .", Some((0, 1500))),
                ("MOT", "good morning .", Some((1000, 2000))),
            ]),
        );
        let summary = DiffSummary::from_deltas(&deltas);

        assert_eq!(summary.timing_only, 1);
        assert_eq!(summary.unchanged, 1);
    }

    /// Guards: An utterance gaining its first bullet counts as a timing change, so a newly timed transcript is realigned rather than reported unchanged.
    /// Kind: policy
    /// Not a type: Presence or absence of a bullet is an Option the model already carries; counting that difference as TimingOnly rather than Unchanged is a policy with a real alternative.
    /// State: none
    /// Concurrency: none
    #[test]
    fn bullet_added_is_timing_change() {
        let deltas = diff_texts(
            &make_chat(&[("CHI", "hello world .")]),
            &make_chat_with_bullets(&[("CHI", "hello world .", Some((0, 1000)))]),
        );
        let summary = DiffSummary::from_deltas(&deltas);

        assert_eq!(summary.timing_only, 1);
    }

    // -----------------------------------------------------------------------
    // Combined changes
    // -----------------------------------------------------------------------

    /// Guards: A substitution whose bullet also moved keeps timing_changed set, so affects_timing schedules realignment for an utterance that was both edited and retimed.
    /// Kind: measurement
    /// Not a type: timing_changed is a bare bool computed separately on each substitution branch; until it is a timing enum carried by the variant from one comparison, only this test notices a branch forgetting to compare bullets.
    /// State: none
    /// Concurrency: none
    #[test]
    fn words_and_timing_both_changed() {
        let deltas = diff_texts(
            &make_chat_with_bullets(&[("CHI", "hello world .", Some((0, 1000)))]),
            &make_chat_with_bullets(&[("CHI", "hello earth .", Some((0, 1500)))]),
        );
        assert_eq!(deltas.len(), 1);
        match &deltas[0] {
            UtteranceDelta::WordsChanged { timing_changed, .. } => {
                assert!(timing_changed);
            }
            other => panic!("Expected WordsChanged, got {other:?}"),
        }
    }

    // -----------------------------------------------------------------------
    // Property: diff(f, f') is all Unchanged when f and f' parse the same text
    // -----------------------------------------------------------------------

    /// Guards: Two independent parses of the same text classify every utterance Unchanged across untimed, timed, multi-speaker and empty files, so an incremental run with no edit reuses every cached tier.
    /// Kind: measurement
    /// Not a type: The comparison runs over fingerprints and bullet evidence read from two separately parsed models, not over one value compared with itself; no signature can state that equal source text classifies as equal here.
    /// State: none
    /// Concurrency: none
    #[test]
    fn property_self_diff_all_unchanged() {
        let scenarios = vec![
            make_chat(&[("CHI", "hello .")]),
            make_chat(&[("CHI", "a ."), ("MOT", "b ."), ("CHI", "c .")]),
            make_chat_with_bullets(&[
                ("CHI", "hello .", Some((0, 500))),
                ("MOT", "world .", Some((500, 1000))),
            ]),
            // A file with participants and no utterances: an empty
            // `@Participants` is invalid in Chatter 0.35.
            "@UTF8\n@Begin\n@Languages:\teng\n@Participants:\tCHI Target_Child\n@ID:\teng|test|CHI|||||Target_Child|||\n@End".to_string(),
        ];

        for chat_text in &scenarios {
            for delta in &diff_texts(chat_text, chat_text) {
                assert!(
                    matches!(delta, UtteranceDelta::Unchanged { .. }),
                    "Self-diff should be all Unchanged, got {delta:?}"
                );
            }
        }
    }

    // -----------------------------------------------------------------------
    // DiffSummary tests
    // -----------------------------------------------------------------------

    #[test]
    fn diff_summary_total() {
        let deltas = vec![
            UtteranceDelta::Unchanged {
                before_idx: UtteranceIdx::new(0),
                after_idx: UtteranceIdx::new(0),
            },
            UtteranceDelta::Inserted {
                after_idx: UtteranceIdx::new(1),
            },
            UtteranceDelta::Deleted {
                before_idx: UtteranceIdx::new(1),
            },
        ];
        let summary = DiffSummary::from_deltas(&deltas);
        assert_eq!(summary.total(), 3);
        assert_eq!(summary.needs_reprocessing(), 1);
    }

    // -----------------------------------------------------------------------
    // UtteranceDelta helper methods
    // -----------------------------------------------------------------------

    #[test]
    fn delta_needs_nlp_reprocessing() {
        let unchanged = UtteranceDelta::Unchanged {
            before_idx: UtteranceIdx::new(0),
            after_idx: UtteranceIdx::new(0),
        };
        assert!(!unchanged.needs_nlp_reprocessing());

        let words_changed = UtteranceDelta::WordsChanged {
            before_idx: UtteranceIdx::new(0),
            after_idx: UtteranceIdx::new(0),
            timing_changed: false,
        };
        assert!(words_changed.needs_nlp_reprocessing());

        let inserted = UtteranceDelta::Inserted {
            after_idx: UtteranceIdx::new(1),
        };
        assert!(inserted.needs_nlp_reprocessing());

        let speaker = UtteranceDelta::SpeakerChanged {
            before_idx: UtteranceIdx::new(0),
            after_idx: UtteranceIdx::new(0),
        };
        assert!(!speaker.needs_nlp_reprocessing());
    }

    #[test]
    fn delta_affects_timing() {
        let timing_only = UtteranceDelta::TimingOnly {
            before_idx: UtteranceIdx::new(0),
            after_idx: UtteranceIdx::new(0),
        };
        assert!(timing_only.affects_timing());

        let words_no_timing = UtteranceDelta::WordsChanged {
            before_idx: UtteranceIdx::new(0),
            after_idx: UtteranceIdx::new(0),
            timing_changed: false,
        };
        assert!(!words_no_timing.affects_timing());

        let words_with_timing = UtteranceDelta::WordsChanged {
            before_idx: UtteranceIdx::new(0),
            after_idx: UtteranceIdx::new(0),
            timing_changed: true,
        };
        assert!(words_with_timing.affects_timing());

        let deleted = UtteranceDelta::Deleted {
            before_idx: UtteranceIdx::new(0),
        };
        assert!(deleted.affects_timing());
    }
}
