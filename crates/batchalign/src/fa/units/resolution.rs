//! Binding an answer to the request it answers.
//!
//! Cache entries cross this boundary before they can replace preparation.
//! Worker replies cross it when admitted for their unique completion ticket.
//! Both must have one slot per request word and lie inside that request.

use crate::chat_ops::fa::{GroupUnit, WordTiming};

/// Why an answer could not be bound to its request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub(in crate::fa) enum ReplyRefusal {
    /// A timing fell outside the request window.
    #[error(
        "timing {start_ms}..{end_ms} outside its request window {window_start_ms}..{window_end_ms}"
    )]
    OutsideWindow {
        start_ms: u64,
        end_ms: u64,
        window_start_ms: u64,
        window_end_ms: u64,
    },
    /// Timings for another number of words than the request holds.
    #[error("{answered} timings for a request of {expected} words")]
    WordCount { answered: usize, expected: usize },
}

/// Bind timings to the request they claim to answer: one slot per request
/// word, every timing inside the request window, each then carrying it.
pub(super) fn bind_timings(
    request: GroupUnit<'_>,
    timings: Vec<Option<WordTiming>>,
) -> Result<Vec<Option<WordTiming>>, ReplyRefusal> {
    let expected = request.words().len();
    if timings.len() != expected {
        return Err(ReplyRefusal::WordCount {
            answered: timings.len(),
            expected,
        });
    }
    let window = request.window();
    timings
        .into_iter()
        .map(|timing| match timing {
            None => Ok(None),
            Some(timing) => timing.bind_request(window).map(Some).map_err(|refused| {
                ReplyRefusal::OutsideWindow {
                    start_ms: refused.start_ms,
                    end_ms: refused.end_ms,
                    window_start_ms: window.audio_start().get(),
                    window_end_ms: window.end().get(),
                }
            }),
        })
        .collect()
}
