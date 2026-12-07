//! Reconcile independent observations only where their source audio overlaps.
//!
//! Each Whisper window is decoded on its own and shares some audio with its
//! neighbours. A word both windows heard, at the same time, in the shared
//! audio, is one word; the reconciler keeps it once. When it cannot tell
//! WHICH earlier observation an incoming one repeats (two fit, or the one
//! that fits is already claimed, or the matches cross), it keeps the earlier
//! window's copy, drops the later window's, and records the decision as a
//! [`SeamAmbiguity`] for the transcript and the job to carry. Until
//! 2026-11-03 that case refused the whole recording.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};

use batchalign_transform::asr_postprocess::{
    ResponseTokenOrdinal, RetainedWindowObservation, SeamAmbiguity, WindowObservationAddress,
    WindowOrdinal, WindowSeamSupport,
};
use batchalign_types::api::AudioPositionSeconds;
use batchalign_types::interval::AdmittedInterval;
use batchalign_types::worker_v2::{WhisperChunkSpanV2, WhisperObservationsV2, WhisperWordOnsetV2};

use super::chunk_spans::MonotoneChunkSpans;
use crate::api::InvalidAudioPosition;
use crate::transcribe::types::{AsrToken, RetainedWhisperOnset};

/// A window's offset put one of its observations past any audio position.
#[derive(Debug, thiserror::Error)]
#[error("Whisper window offset does not fit an audio position")]
pub(super) struct WindowMergeRefusal;

/// The settled observations of a recording, and every seam decision the
/// settling made by rule rather than by evidence.
pub(super) struct Reconciled<'a> {
    /// The observations in recording order, each shared word once.
    spans: Cow<'a, [WhisperChunkSpanV2]>,
    /// Each repetition at a seam that was kept once, in recording order.
    seams: Vec<PendingSeam>,
    /// Span positions with an onset or a seam reference, in emitted order.
    addressed: Vec<AddressedSpan<'a>>,
}

struct AddressedSpan<'a> {
    position: usize,
    address: WindowObservationAddress,
    onset: Option<WindowOnset<'a>>,
    seam_reference: bool,
}

struct WindowOnset<'a> {
    entry: &'a WhisperWordOnsetV2,
    start_s: f64,
    limit_s: f64,
}

impl WindowOnset<'_> {
    fn retain(
        self,
        source: RetainedWindowObservation,
    ) -> Result<RetainedWhisperOnset, InvalidAudioPosition> {
        Ok(RetainedWhisperOnset {
            source,
            entry: *self.entry,
            onset_s: AudioPositionSeconds::try_from(self.start_s + self.entry.at().get())?,
            window_limit_s: AudioPositionSeconds::try_from(self.limit_s)?,
        })
    }
}

pub(super) struct LoweredWhisperWords {
    pub(super) tokens: Vec<AsrToken>,
    pub(super) seams: Vec<SeamAmbiguity>,
    pub(super) adjusted_boundaries: usize,
    pub(super) onsets: Vec<RetainedWhisperOnset>,
}

struct PendingSeam {
    seam_ms: i64,
    text: String,
    kept: AdmittedInterval,
    dropped: WindowObservationAddress,
    selected_anchor: WindowObservationAddress,
    other_compatible: Vec<WindowObservationAddress>,
}

#[derive(Debug, thiserror::Error)]
pub(super) enum WindowLoweringRefusal {
    /// A fitted boundary exceeds the audio position domain.
    #[error("Whisper chunk boundaries could not be fitted as audio positions: {0}")]
    Timing(#[from] InvalidAudioPosition),
    /// A retained span failed to reach the ASR response.
    #[error("Whisper seam observation {0:?} has no emitted response token")]
    MissingObservation(WindowObservationAddress),
}

impl PendingSeam {
    fn retained_addresses(&self) -> impl Iterator<Item = WindowObservationAddress> + '_ {
        std::iter::once(self.selected_anchor).chain(self.other_compatible.iter().copied())
    }

    fn resolve(
        self,
        tokens: &BTreeMap<WindowObservationAddress, ResponseTokenOrdinal>,
    ) -> Result<SeamAmbiguity, WindowLoweringRefusal> {
        let resolve = |address| {
            tokens
                .get(&address)
                .copied()
                .map(|token| RetainedWindowObservation::new(address, token))
                .ok_or(WindowLoweringRefusal::MissingObservation(address))
        };
        let selected = resolve(self.selected_anchor)?;
        let others = self
            .other_compatible
            .into_iter()
            .map(resolve)
            .collect::<Result<_, _>>()?;
        Ok(SeamAmbiguity::from_observations(
            self.seam_ms,
            &self.text,
            self.kept,
            WindowSeamSupport::new(self.dropped, selected, others),
        ))
    }
}

impl Reconciled<'_> {
    /// Fit the retained spans without reordering them, then bind sparse seam
    /// evidence as nonblank response tokens are emitted.
    pub(super) fn lower(self) -> Result<LoweredWhisperWords, WindowLoweringRefusal> {
        let fitted = MonotoneChunkSpans::project(&self.spans)?;
        let mut addressed = self.addressed.into_iter().peekable();
        let mut emitted = BTreeMap::new();
        let mut onsets = Vec::new();
        let mut tokens = Vec::with_capacity(self.spans.len());
        for (index, chunk) in fitted.iter().enumerate() {
            let address = addressed.next_if(|span| span.position == index);
            let text = chunk.text.trim();
            if text.is_empty() {
                continue;
            }
            if let Some(address) = address {
                let token = ResponseTokenOrdinal::new(tokens.len());
                if address.seam_reference {
                    emitted.insert(address.address, token);
                }
                if let Some(onset) = address.onset {
                    onsets.push(
                        onset.retain(RetainedWindowObservation::new(address.address, token))?,
                    );
                }
            }
            tokens.push(AsrToken {
                text: text.to_owned(),
                start_s: chunk.start_s,
                end_s: chunk.end_s,
                speaker: None,
                confidence: None,
            });
        }
        let seams = self
            .seams
            .into_iter()
            .map(|seam| seam.resolve(&emitted))
            .collect::<Result<_, _>>()?;
        Ok(LoweredWhisperWords {
            tokens,
            seams,
            adjusted_boundaries: fitted.adjusted_boundaries(),
            onsets,
        })
    }
}

struct Observation<'a> {
    address: WindowObservationAddress,
    span: WhisperChunkSpanV2,
    window_start: f64,
    window_end: f64,
    onset: Option<&'a WhisperWordOnsetV2>,
}

enum SeamObservation<'a> {
    Shared(usize),
    Novel(Observation<'a>),
}

impl Observation<'_> {
    /// Whether `other` repeats this observation: same text, both timed, both
    /// inside the audio the two windows share, and intersecting. Answers with
    /// THIS observation's interval, admitted, so a caller that keeps this copy
    /// has its place without a second look at optional fields. An interval
    /// the admission refuses (a position beyond its range) is no authority to
    /// remove a word either, so it answers as no duplicate.
    fn duplicated_by(&self, other: &Self) -> Option<AdmittedInterval> {
        if self.span.text.trim() != other.span.text.trim() || self.span.text.trim().is_empty() {
            return None;
        }
        let (Some(a), Some(b), Some(c), Some(d)) = (
            self.span.start_s,
            self.span.end_s,
            other.span.start_s,
            other.span.end_s,
        ) else {
            // Missing timing provides no authority to remove a word.
            return None;
        };
        // Strict intersection of BOTH observations and BOTH physical windows.
        // Forward timestamps alone are not evidence of a duplicate utterance.
        let shared_start = self.window_start.max(other.window_start);
        let shared_end = self.window_end.min(other.window_end);
        let duplicate = a.get() >= shared_start
            && c.get() >= shared_start
            && b.get() <= shared_end
            && d.get() <= shared_end
            && a.get().max(c.get()) < b.get().min(d.get());
        if !duplicate {
            return None;
        }
        AdmittedInterval::admit_positions(a, b).ok()
    }
}

/// Preserve each input sequence, using time only to interleave unmatched words.
fn interleave<'a>(left: Vec<Observation<'a>>, right: Vec<Observation<'a>>) -> Vec<Observation<'a>> {
    let mut left = left.into_iter().peekable();
    let mut right = right.into_iter().peekable();
    let mut next = Vec::new();
    while let (Some(a), Some(b)) = (left.peek(), right.peek()) {
        let right_first = match (a.span.start_s, b.span.start_s) {
            (Some(a), Some(b)) => b.get() < a.get(),
            _ => false,
        };
        if right_first {
            next.extend(right.next());
        } else {
            next.extend(left.next());
        }
    }
    next.extend(left);
    next.extend(right);
    next
}

pub(super) fn reconcile(raw: &WhisperObservationsV2) -> Result<Reconciled<'_>, WindowMergeRefusal> {
    let windows = match raw {
        WhisperObservationsV2::Monolithic(spans) => {
            return Ok(Reconciled {
                spans: Cow::Borrowed(spans),
                seams: Vec::new(),
                addressed: Vec::new(),
            });
        }
        WhisperObservationsV2::Windows(windows) => windows,
    };
    let rate = f64::from(windows.sample_rate_hz().0);
    let mut merged: Vec<Observation<'_>> = Vec::new();
    let mut seams = Vec::new();
    for (ordinal, window) in windows.windows().iter().enumerate() {
        let start = window.start_sample.0 as f64 / rate;
        let end = start + window.sample_count.0 as f64 / rate;
        // The seam: the first instant this window owns, which is where the
        // previous window's own stretch of the recording ends.
        let seam_ms =
            ((window.start_sample.0 + window.left_context.0) as f64 / rate * 1000.0).round() as i64;
        let shift = |bound: Option<AudioPositionSeconds>| {
            bound
                .map(|bound| {
                    AudioPositionSeconds::try_from(start + bound.get())
                        .map_err(|_| WindowMergeRefusal)
                })
                .transpose()
        };
        let incoming = window
            .spans
            .iter()
            .enumerate()
            .map(|(index, span)| {
                Ok(Observation {
                    address: WindowObservationAddress::new(WindowOrdinal::new(ordinal), index),
                    span: WhisperChunkSpanV2 {
                        text: span.text.clone(),
                        start_s: shift(span.start_s)?,
                        end_s: shift(span.end_s)?,
                    },
                    window_start: start,
                    window_end: end,
                    onset: window
                        .word_onsets
                        .as_ref()
                        .and_then(|onsets| onsets.get(index))
                        .and_then(Option::as_ref),
                })
            })
            .collect::<Result<Vec<_>, WindowMergeRefusal>>()?;

        let mut used = vec![false; merged.len()];
        let mut incoming_plan = Vec::new();
        let mut previous_match = None;
        for observation in incoming {
            let mut matches = merged.iter().enumerate().filter_map(|(index, old)| {
                old.duplicated_by(&observation).map(|kept| (index, kept))
            });
            let Some((index, kept)) = matches.next() else {
                incoming_plan.push(SeamObservation::Novel(observation));
                continue;
            };
            // Two earlier observations fit this one, or the one that fits is
            // already claimed by an earlier incoming word, or the matches
            // cross: which observation is the repeat cannot be told from the
            // evidence. The earlier window's copy stays, this one is dropped,
            // and the decision is recorded for the transcript and the job.
            let another = matches.next();
            let ambiguous = another.is_some()
                || used[index]
                || previous_match.is_some_and(|previous| index <= previous);
            if ambiguous {
                let other_compatible = another
                    .into_iter()
                    .chain(matches)
                    .map(|(position, _)| merged[position].address)
                    .collect();
                seams.push(PendingSeam {
                    seam_ms,
                    text: observation.span.text,
                    kept,
                    dropped: observation.address,
                    selected_anchor: merged[index].address,
                    other_compatible,
                });
                continue;
            }
            used[index] = true;
            previous_match = Some(index);
            incoming_plan.push(SeamObservation::Shared(index));
        }
        // Shared observations are ordered anchors. In particular an untimed
        // word between two anchors must stay between them, not drift to the
        // end just because it cannot participate in a timestamp comparison.
        let mut left = merged.into_iter().enumerate().peekable();
        let mut pending = Vec::new();
        let mut next = Vec::new();
        for item in incoming_plan {
            match item {
                SeamObservation::Novel(observation) => pending.push(observation),
                SeamObservation::Shared(anchor) => {
                    let mut prefix = Vec::new();
                    while let Some((_, observation)) = left.next_if(|(index, _)| *index < anchor) {
                        prefix.push(observation);
                    }
                    next.extend(interleave(prefix, std::mem::take(&mut pending)));
                    next.extend(left.next().map(|(_, observation)| observation));
                }
            }
        }
        next.extend(interleave(
            left.map(|(_, observation)| observation).collect(),
            pending,
        ));
        merged = next;
    }
    let needed: BTreeSet<_> = seams
        .iter()
        .flat_map(PendingSeam::retained_addresses)
        .collect();
    let mut addressed = Vec::with_capacity(needed.len());
    let spans = merged
        .into_iter()
        .enumerate()
        .map(|(position, item)| {
            let seam_reference = needed.contains(&item.address);
            if seam_reference || item.onset.is_some() {
                addressed.push(AddressedSpan {
                    position,
                    address: item.address,
                    onset: item.onset.map(|entry| WindowOnset {
                        entry,
                        start_s: item.window_start,
                        limit_s: item.window_end,
                    }),
                    seam_reference,
                });
            }
            item.span
        })
        .collect();
    Ok(Reconciled {
        spans: Cow::Owned(spans),
        seams,
        addressed,
    })
}
