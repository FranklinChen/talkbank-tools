//! Transcribe's word timing through a post-CHAT split, written without `--wor`.
//!
//! The defect this guards (measured 2026-12-09: 28 of 853 utterances untimed
//! on three recordings) was a composition, not one function: the builder took
//! a flag that left `%wor` out, the split times each piece only from `%wor`,
//! and so a run without `--wor` wrote split pieces with no bullet. Each piece
//! was correct alone. This drives the same three production functions in the
//! pipeline's order: the builder, the split the post-CHAT stage applies
//! (`apply_utseg_document`), and the written-file transition
//! (`ProducedOutput::without_word_tiers`).

use super::*;
use crate::api::ReleasedCommand;
use batchalign_transform::asr_postprocess::{
    AsrElement, AsrElementKind, AsrMonologue, AsrOutput, AsrRawText, SpeakerIndex,
};
use batchalign_transform::build_chat::{build_chat, transcript_from_asr_utterances};
use batchalign_types::segmentation::UtteranceSegmentation;
use talkbank_model::model::{BulletState, DependentTier};

/// Guards: A post-CHAT split of a recognizer-timed utterance, written without `--wor`, gives every piece a main-tier bullet and writes no `%wor`.
/// Kind: journey
/// Not a type: The builder no longer takes the option, but a later stage could still remove `%wor` before the split; only running the stages in order shows the pieces keep their timing.
/// State: none; every value is built in memory.
/// Concurrency: none.
#[test]
fn a_split_written_without_wor_keeps_every_piece_timed() {
    // One recognizer turn, five timed words and no internal punctuation, so
    // assembly makes one utterance and the split below makes two.
    let words = [
        ("hello", 0.0, 0.4),
        ("there", 0.4, 0.9),
        ("how", 1.5, 1.8),
        ("are", 1.8, 2.0),
        ("you", 2.0, 2.4),
        (".", 2.4, 2.4),
    ];
    let output = AsrOutput {
        monologues: vec![AsrMonologue {
            speaker: SpeakerIndex(0),
            elements: words
                .iter()
                .map(|(value, start, end)| AsrElement {
                    value: AsrRawText::new(*value),
                    ts: at(*start),
                    end_ts: at(*end),
                    kind: AsrElementKind::Text,
                })
                .collect(),
        }],
    };
    let utterances = batchalign_transform::asr_postprocess::process_raw_asr(&output, "eng")
        .expect("the fixture post-processes");
    let utterances = talkbank_model::model::NonEmptyVec::try_from(utterances)
        .expect("the fixture has an utterance");
    let description = transcript_from_asr_utterances(
        &utterances,
        &["PAR0".to_owned()],
        &["eng".to_owned()],
        Some(talkbank_model::model::MediaFilename::parse("sample").expect("fixture media name")),
    )
    .expect("the fixture builds")
    .description;
    let built = build_chat(description)
        .expect("the fixture assembles")
        .into_file();
    let admitted = match PostValidated::produced(built, ReleasedCommand::Transcribe) {
        ProducedOutput::Admitted(admitted) => admitted,
        ProducedOutput::Diagnosed(diagnosed) => {
            panic!("the fixture is legal CHAT:\n{}", diagnosed.as_str())
        }
    };
    let admitted = admitted
        .into_valid_file()
        .expect("a produced document carries its admission");
    assert_eq!(admitted.document().utterances().count(), 1);

    // The segmenter's answer: the first two words, then the last three.
    let segmentations = std::collections::HashMap::from([(
        0,
        UtteranceSegmentation::unstated(vec![0, 0, 1, 1, 1]),
    )]);
    let split =
        crate::utseg::apply_utseg_document(admitted, &segmentations).expect("the split applies");

    let written = PostValidated::produced(split, ReleasedCommand::Transcribe).without_word_tiers();
    let document = written.document();
    let pieces: Vec<_> = document.utterances().collect();
    assert_eq!(pieces.len(), 2, "the split made two pieces");
    for piece in &pieces {
        assert!(
            matches!(piece.main.content.bullet, Some(BulletState::Parsed(_))),
            "every piece keeps a measured bullet:\n{}",
            written.as_str()
        );
        assert!(
            !piece
                .dependent_tiers
                .iter()
                .any(|entry| matches!(entry.tier, DependentTier::Wor(_))),
            "a run without --wor writes no %wor:\n{}",
            written.as_str()
        );
    }
}
