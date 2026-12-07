//! Local recovery shares the global proposal's checked timing producer.

use super::tests::{expected_interval, make_asr_tokens};
use super::*;

/// Guards: Local recovery takes the hull of matched provider tokens, refuses nonpositive timing, and preserves the full interval of a multiword segment.
/// Kind: policy
/// Not a type: Actual token timings can nest, coincide or surround words that are not part of the match.
/// State: Three lexical words, authored provider spans and one local search window.
/// Concurrency: Every case uses only its local observations.
#[test]
fn local_overlap_hull_uses_the_same_matched_interval_admission() {
    let words = vec!["hello".to_owned(), "world".to_owned(), "again".to_owned()];
    let recover = |tokens: &[(&str, u64, u64)]| {
        let tokens = tokens
            .iter()
            .map(|&(text, start_ms, end_ms)| AsrTimingToken {
                text: text.to_owned(),
                start_ms,
                end_ms,
            })
            .collect::<Vec<_>>();
        recover_overlap_timing(
            &crate::chat_ops::fa::utr::token_text::UtrChatUnits::spaced(&words),
            &crate::chat_ops::fa::utr::PreparedUtrTokens::spaced(&tokens),
            0,
            2_000,
            MatchMode::CaseInsensitive,
        )
        .map(|interval| (interval.start_ms(), interval.end_ms()))
    };
    assert_eq!(
        recover(&[
            ("hello", 100, 200),
            ("world", 150, 1_200),
            ("again", 300, 400)
        ]),
        Some((100, 1_200))
    );
    assert_eq!(
        recover(&[
            ("hello", 100, 200),
            ("world", 300, 300),
            ("again", 400, 500)
        ]),
        None
    );
    assert_eq!(
        recover(&[
            ("hello", 100, 200),
            ("unrelated", 0, 2_000),
            ("world", 200, 300),
            ("again", 400, 500)
        ]),
        Some((100, 500))
    );
    let coarse = make_asr_tokens(&[("outside", 0, 50), ("hello world", 100, 900)]);
    let word = super::super::token_text::UtrChatUnits::spaced(&["world".to_owned()]);
    assert_eq!(
        recover_overlap_timing(
            &word,
            &super::super::PreparedUtrTokens::spaced(&coarse),
            400,
            600,
            MatchMode::Exact,
        ),
        Some(expected_interval(100, 900))
    );
}
