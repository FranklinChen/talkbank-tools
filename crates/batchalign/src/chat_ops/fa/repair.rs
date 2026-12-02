//! Post-FA bullet repair: fix timing violations without destroying accuracy.
//!
//! Replaces CLAN's FIXBULLETS with three principled strategies, listed
//! below in the order [`repair_bullets`] applies them.
//!
//! The strategies used to carry NUMBERS as well as names, and the two
//! numberings disagreed: this list said 1/2/3 while every comment and
//! constant in the body said 3/1/2 for the same three strategies. A number
//! beside a name is a value proxying for a fact, with no owner and nothing
//! keeping the two in step, so the numbers are gone and the names are the
//! only handle. Nothing outside this file ever referred to them.
//!
//! - **Same-speaker gap filling**: snap small gaps (500-1000ms) between
//!   consecutive same-speaker utterances.
//! - **Boundary averaging**: for small overlaps (≤ threshold), classified
//!   from measured word hulls through the same `EndOverlapResolution` Pass
//!   2 of monotonicity uses (2026-09-01 review, item 7). A cross-speaker
//!   pair is left alone (ordinary conversational overlap) unless the
//!   policy says every adjacent pair clamps; a same-speaker pair whose
//!   hulls do not overlap splits the difference, but never past either
//!   side's own measured hull, so it can only eat inherited coverage,
//!   never a real word; a pair whose hulls DO overlap is a genuine
//!   conflict and is clamped, bullet and words together, through the same
//!   route Pass 2 uses.
//! - **Selective timing removal via LIS**: for large violations, find the
//!   longest increasing subsequence of start times and strip timing from
//!   utterances outside the LIS.
//!
//! Design principle: every bullet either points to the correct audio location
//! or doesn't exist. No lying bullets.

use std::collections::HashMap;

use talkbank_model::model::{ChatFile, Line, Utterance};

use super::EndOverlapPolicy;
use super::boundary_evidence::{BoundaryStage, WorkingBoundaryOrigins};
use super::main_bullets::{BulletMutability, ImposedBullets, KeptBulletError};
use super::orchestrate::{
    ClampedWordCounts, DroppedWordTiming, E704_TOLERANCE_MS, EndOverlapResolution, StrippedTiming,
    clamp_words_past_bound, classify_end_overlap, earliest_word_timing_start,
    first_bullet_start_ms, furthest_word_timing_end, strip_utterance_timing,
};

/// Maximum overlap (ms) eligible for boundary averaging.
/// Beyond this, the overlap is either genuine or a real alignment failure.
/// This IS chatter's own E704 tolerance (2026-09-01 review, item 15): not a
/// second, independently hand-typed 500, but the same shared constant Pass
/// 2 of monotonicity would check the overlap against, if it were
/// threshold-gated (it is not: monotonicity resolves every same-speaker
/// overlap regardless of size; only THIS repair strategy is threshold-gated,
/// on purpose, since a large overlap is repair's OWN signal to leave it for
/// monotonicity's blunter but always-correct resolution, or for LIS removal).
const BOUNDARY_AVERAGING_THRESHOLD_MS: u64 = E704_TOLERANCE_MS;

/// Gap range (ms) eligible for same-speaker gap filling.
const GAP_FILL_MAX_MS: u64 = 1000;

/// Whether the optional post-FA bullet-repair phase runs.
///
/// A closed policy keeps pipeline phase selection out of loosely coordinated
/// booleans. Stored command options remain backward-compatible booleans and
/// cross into this type once, at the projection boundary.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum BulletRepairPolicy {
    /// Skip experimental repair.
    #[default]
    Disabled,
    /// Apply repair before final monotonicity enforcement.
    Enabled,
}

impl From<bool> for BulletRepairPolicy {
    fn from(enabled: bool) -> Self {
        if enabled {
            Self::Enabled
        } else {
            Self::Disabled
        }
    }
}

/// Statistics from a bullet repair pass.
#[derive(Debug, Clone, Default)]
pub struct RepairStats {
    /// Utterances whose bullets were adjusted by boundary averaging.
    pub boundary_averaged: usize,
    /// Utterances whose start was snapped to previous same-speaker end.
    pub gaps_filled: usize,
    /// Utterances whose timing was stripped by LIS removal.
    pub timing_stripped: usize,
    /// Total utterances with bullets before repair.
    pub total_bulleted: usize,
}

impl std::fmt::Display for RepairStats {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "bullet repair: {} boundary-averaged, {} gaps-filled, {} timing-stripped \
             (of {} bulleted utterances)",
            self.boundary_averaged, self.gaps_filled, self.timing_stripped, self.total_bulleted
        )
    }
}

/// A single decision record from the repair pass.
///
/// Each record describes one action taken on one utterance, with enough
/// detail for structured evidence and the evaluation harness.
#[derive(Debug, Clone)]
pub struct RepairDecision {
    /// Index into `chat_file.lines`.
    pub line_idx: usize,
    /// Speaker code.
    pub speaker: String,
    /// Typed FA strategy that produced this decision. Narrower than
    /// the crate-wide [`DecisionStrategy`](batchalign_transform::decisions::DecisionStrategy):
    /// this struct is FA-specific, so the strategy is constrained to
    /// `FaStrategy` at the point of construction.
    pub strategy: batchalign_transform::decisions::FaStrategy,
    /// Human-readable reason string for evidence and tracing. Stays a
    /// SUMMARY (a count, via `words_dropped.len()`, when this decision cut
    /// any words at all): the full per-word records live in
    /// `words_dropped` instead, which is where a reviewer actually needs
    /// them, not duplicated into a string.
    pub reason: String,
    /// Words whose timing was thrown away entirely by THIS decision
    /// (empty for every strategy but `BoundaryAveraged`'s
    /// `InterleavedWords` resolution, which is the only one that ever
    /// clamps a word at all). Carries what `clamp_words_past_bound`
    /// already returns via `ClampedWordCounts::dropped`, so the measured
    /// span survives past this decision instead of being reduced to
    /// `words_clamped.dropped.len()` in the reason string and nothing
    /// else (2026-09-02 review).
    pub words_dropped: Vec<DroppedWordTiming>,
    word_changes: RepairWordChanges,
    /// Whether this decision is low-confidence and needs human review.
    pub needs_review: bool,
}

/// Combined result of a repair pass: aggregate stats + per-utterance decisions.
#[derive(Debug, Clone, Default)]
pub struct RepairResult {
    /// Aggregate statistics.
    pub stats: RepairStats,
    /// Per-utterance decision log (one entry per action taken).
    pub decisions: Vec<RepairDecision>,
}

#[derive(Debug, Clone)]
enum RepairWordChanges {
    None,
    Withdrawn(talkbank_model::UtteranceIdx),
    Clipped {
        utterance: talkbank_model::UtteranceIdx,
        trimmed: Vec<super::TrimmedWordTiming>,
    },
}

impl RepairResult {
    pub(super) fn apply_boundary_edits(&self, origins: &mut WorkingBoundaryOrigins) {
        for decision in &self.decisions {
            match &decision.word_changes {
                RepairWordChanges::None => (),
                RepairWordChanges::Withdrawn(utterance) => origins.withdraw(*utterance),
                RepairWordChanges::Clipped { utterance, trimmed } => origins.edits(
                    *utterance,
                    BoundaryStage::BulletRepair,
                    trimmed,
                    &decision.words_dropped,
                ),
            }
        }
    }
}

/// Info about an utterance's bullet, extracted for gap-filling and LIS
/// analysis. Boundary averaging (2026-09-01 review, item 11) no longer uses
/// this snapshot at all -- it reads bullets and word hulls LIVE, from
/// `chat_file` directly, at the point each pair is resolved.
struct BulletEntry {
    /// Index into `chat_file.lines` (the `Line::Utterance` position).
    line_idx: usize,
    utterance: talkbank_model::UtteranceIdx,
    /// Speaker code.
    speaker: String,
    /// Current bullet `start_ms`.
    start_ms: u64,
    /// Current bullet `end_ms`.
    end_ms: u64,
    /// What repair may do to this bullet (`ReadOnly` under
    /// `--main-bullets keep` for a bullet the input gave).
    mutability: BulletMutability,
}

/// Narrow one observed entry to a target that repair is allowed to edit.
#[derive(Clone, Copy)]
struct RevisableBulletEntry<'document>(&'document BulletEntry);

impl<'document> RevisableBulletEntry<'document> {
    fn admit(entry: &'document BulletEntry) -> Option<Self> {
        match entry.mutability {
            BulletMutability::Revisable => Some(Self(entry)),
            BulletMutability::ReadOnly(_) => None,
        }
    }
}

/// The ordering pass selected this particular revisable entry for removal.
/// Applying the decision consumes it.
struct TimingWithdrawal<'document>(RevisableBulletEntry<'document>);

impl TimingWithdrawal<'_> {
    fn apply(self, document: &mut ChatFile) -> Option<RepairDecision> {
        let Self(RevisableBulletEntry(entry)) = self;
        let utterance = get_utterance_mut(document, entry.line_idx)?;
        let StrippedTiming { words_dropped: _ } = strip_utterance_timing(utterance);
        Some(RepairDecision {
            line_idx: entry.line_idx,
            speaker: entry.speaker.clone(),
            strategy: batchalign_transform::decisions::FaStrategy::LisRemoval,
            words_dropped: Vec::new(),
            word_changes: RepairWordChanges::Withdrawn(entry.utterance),
            reason: format!(
                "lis_removal same_speaker_non_monotonic machine={}_{}",
                entry.start_ms, entry.end_ms
            ),
            needs_review: true,
        })
    }
}

/// A positive, admitted gap and the exact revisable entry it can extend.
struct GapFill<'document> {
    target: RevisableBulletEntry<'document>,
    new_start_ms: u64,
    gap_ms: u64,
}

impl GapFill<'_> {
    fn apply(self, document: &mut ChatFile) -> Option<RepairDecision> {
        let entry = self.target.0;
        let bullet = get_utterance_mut(document, entry.line_idx)?
            .edit_tiers()
            .main
            .content
            .bullet
            .as_mut()
            .and_then(talkbank_model::BulletState::as_parsed_mut)?;
        bullet.timing.start_ms = self.new_start_ms;
        Some(RepairDecision {
            line_idx: entry.line_idx,
            speaker: entry.speaker.clone(),
            strategy: batchalign_transform::decisions::FaStrategy::GapFilled,
            reason: format!(
                "gap_filled gap={}ms same_speaker machine={}_{} snapped_start={}",
                self.gap_ms, entry.start_ms, entry.end_ms, self.new_start_ms
            ),
            // Gap filling widens the main bullet without touching word timing.
            words_dropped: Vec::new(),
            word_changes: RepairWordChanges::None,
            needs_review: true,
        })
    }
}

/// Apply all three repair strategies to a parsed CHAT file.
///
/// Strategies are applied in order:
/// 1. Same-speaker gap filling (conservative, always safe)
/// 2. Boundary averaging (for small overlaps)
/// 3. Selective timing removal via LIS (for large violations)
///
/// Returns statistics describing what was changed.
///
/// `end_overlap_policy` governs boundary averaging exactly as
/// it governs Pass 2 of monotonicity enforcement: a cross-speaker pair is
/// ordinary conversational overlap and is left alone under the default
/// `PreserveCrossSpeaker`, averaged only under `ClampAllAdjacent`
/// (2026-09-01 review, item 7).
///
/// `#[cfg(test)]`: derive-only, with no production caller. Production repairs
/// only inside `FaApplied::then_finalize`, through [`repair_bullets_under`],
/// which requires the kept-bullet proof.
#[cfg(test)]
pub fn repair_bullets(
    chat_file: &mut ChatFile,
    dry_run: bool,
    end_overlap_policy: EndOverlapPolicy,
) -> RepairResult {
    let mut scratch;
    let target = if dry_run {
        scratch = chat_file.clone();
        &mut scratch
    } else {
        chat_file
    };
    repair_bullets_under(target, end_overlap_policy, ImposedBullets::deriving())
        .expect("the default policy refers to no given bullet")
}

/// Repair after the given bullets were imposed.
///
/// Every strategy here rewrites a bullet (gap filling moves a start, boundary
/// averaging moves an end and a start, LIS removal strips a bullet), so under
/// `--main-bullets keep` none of them may touch a kept one, and each entry
/// carries its [`BulletMutability`] from [`collect_bullet_entries`] (checked
/// against the live bullet there). A gap fill never targets a kept bullet; a
/// pair with a kept side is not averaged (monotonicity resolves it next,
/// moving only the revisable side); and kept entries are fixed anchors of
/// their speaker's LIS, which is solved on the revisable entries between
/// consecutive anchors (see [`find_lis_removals`]).
pub(super) fn repair_bullets_under(
    chat_file: &mut ChatFile,
    end_overlap_policy: EndOverlapPolicy,
    imposed: ImposedBullets<'_>,
) -> Result<RepairResult, KeptBulletError> {
    let mut stats = RepairStats::default();
    let mut decisions = Vec::new();

    // Collect bullet entries in document order.
    let entries = collect_bullet_entries(chat_file, imposed)?;
    stats.total_bulleted = entries.len();

    if entries.is_empty() {
        return Ok(RepairResult { stats, decisions });
    }

    // Apply each admitted positive gap before the overlap sweep. Its report
    // comes from the same entry whose bullet changed.
    for fill in find_gap_fills(&entries) {
        if let Some(decision) = fill.apply(chat_file) {
            decisions.push(decision);
            stats.gaps_filled += 1;
        }
    }

    // Boundary averaging for small overlaps, classified from
    // measured word hulls exactly as Pass 2 of monotonicity classifies an
    // end overlap (2026-09-01 review, item 7): a cross-speaker pair is left
    // alone unless the policy says otherwise, a pair whose hulls do not
    // overlap is averaged with each edge clamped to stay inside its own
    // coverage (never past the measured hull, so averaging can never eat a
    // real word), and a pair whose hulls DO overlap is the same conflict
    // Pass 2 calls `InterleavedWords`: the bullet and every affected word
    // are clamped together through `clamp_words_past_bound`, the one route
    // by which either pass may cut a word.
    let (boundary_averaged, boundary_decisions) =
        resolve_boundary_averages(chat_file, end_overlap_policy, imposed)?;
    stats.boundary_averaged = boundary_averaged;
    decisions.extend(boundary_decisions);

    // The overlap sweep may have moved starts. Admit the LIS targets against
    // the current document and carry those exact entries through removal.
    let entries_after_averaging = collect_bullet_entries(chat_file, imposed)?;
    for removal in find_lis_removals(&entries_after_averaging) {
        if let Some(decision) = removal.apply(chat_file) {
            decisions.push(decision);
            stats.timing_stripped += 1;
        }
    }

    Ok(RepairResult { stats, decisions })
}

/// Boundary averaging's live, interleaved sweep (2026-09-01 review, item 11):
/// resolve one eligible small-overlap pair at a time, APPLY it to
/// `chat_file` immediately, then move to the next pair, so a pair's
/// classification always sees what an EARLIER pair in this same sweep
/// already did -- exactly Pass 2's own approach
/// (`orchestrate::enforce_monotonicity_with_policy`), and for the same
/// reason: a two-phase "compute every pair from one snapshot, apply
/// afterward" design lets (A,B) move B's edge and then (B,C) classify
/// against B's STALE, pre-move state. The successor guard input is read
/// live too, via `orchestrate::file_order_successor_start_ms` (2026-09-01
/// review, item 16: the FILE-order successor, any speaker, shared with
/// Pass 2, not a per-sweep substitute), giving `classify_end_overlap`'s
/// `BoundaryFromWords` guard the same protection against creating a fresh
/// file-order start violation that Pass 2 has.
///
/// Two sweeps (2026-09-01 review, item 15), same order and proof as Pass
/// 2's: the per-speaker-stream sweep runs FIRST and UNCONDITIONALLY (E704
/// same-speaker overlap must be caught regardless of policy, and is defined
/// on the speaker's OWN sequence, not on file adjacency); the file-adjacent
/// sweep runs SECOND, honoring `end_overlap_policy`. Every resolution this
/// pass makes only SHRINKS the pair it touches, so a pair the per-speaker
/// sweep already resolved satisfies the file-adjacent sweep's own entry
/// guard (`later.start_ms >= earlier.end_ms`) and is a no-op there; see
/// `orchestrate::enforce_monotonicity_with_policy`'s own doc for the full
/// argument, identical here.
///
/// Returns the number of pairs resolved and their decision records.
fn resolve_boundary_averages(
    chat_file: &mut ChatFile,
    end_overlap_policy: EndOverlapPolicy,
    imposed: ImposedBullets<'_>,
) -> Result<(usize, Vec<RepairDecision>), KeptBulletError> {
    let mut decisions = Vec::new();
    let mut resolved = 0usize;

    resolved += resolve_boundary_averages_same_speaker_stream(chat_file, &mut decisions, imposed)?;

    // IDENTITY ONLY (line index, speaker, mutability), never a timing value,
    // and captured AFTER the per-speaker sweep so it reflects anything that
    // sweep already moved. Every timing this sweep needs is read live, at
    // the point it is used.
    let identity = collect_bullet_entries(chat_file, imposed)?;

    for window_idx in 0..identity.len().saturating_sub(1) {
        let (earlier, later) = (&identity[window_idx], &identity[window_idx + 1]);

        if !end_overlap_policy.should_clamp(&earlier.speaker, &later.speaker) {
            continue;
        }

        if let Some(decision) = resolve_boundary_average_pair(chat_file, earlier, later) {
            decisions.push(decision);
            resolved += 1;
        }
    }

    Ok((resolved, decisions))
}

/// The per-speaker-stream sweep (2026-09-01 review, item 15): each
/// speaker's own bulleted utterances, in file order, paired and resolved
/// consecutively WITHIN that speaker's own stream, skipping any
/// intervening other-speaker utterance -- exactly
/// `orchestrate::resolve_same_speaker_stream_overlaps`, for the same
/// reason (E704 is defined on the speaker's OWN sequence). Speakers are
/// visited in first-appearance order for deterministic decision ordering;
/// a pair is always same-speaker by construction, so the order across
/// speakers cannot change what either speaker's own resolution computes.
///
/// Returns the number of pairs resolved.
fn resolve_boundary_averages_same_speaker_stream(
    chat_file: &mut ChatFile,
    decisions: &mut Vec<RepairDecision>,
    imposed: ImposedBullets<'_>,
) -> Result<usize, KeptBulletError> {
    let entries = collect_bullet_entries(chat_file, imposed)?;
    let mut resolved = 0;
    for stream in speaker_repair_streams(&entries) {
        let mut previous = stream.first;
        for next in stream.following {
            if let Some(decision) = resolve_boundary_average_pair(chat_file, previous, next) {
                decisions.push(decision);
                resolved += 1;
            }
            previous = next;
        }
    }
    Ok(resolved)
}

/// Resolve one eligible small-overlap PAIR, live, against `chat_file`.
/// Shared (2026-09-01 review, item 15) by both sweeps above; only how the
/// pair and its successor are FOUND differs between them. Returns `None`
/// when there is no overlap, the overlap exceeds
/// [`BOUNDARY_AVERAGING_THRESHOLD_MS`], either utterance has no bullet, or
/// either utterance's bullet is kept as given (every resolution here moves the
/// earlier end, and most move the later start too; monotonicity then resolves
/// the pair by moving only its revisable side, or records it).
fn resolve_boundary_average_pair(
    chat_file: &mut ChatFile,
    earlier: &BulletEntry,
    later: &BulletEntry,
) -> Option<RepairDecision> {
    let earlier = RevisableBulletEntry::admit(earlier)?.0;
    let later = RevisableBulletEntry::admit(later)?.0;
    let (earlier_line_idx, earlier_speaker) = (earlier.line_idx, earlier.speaker.as_str());
    let earlier_utterance = earlier.utterance;
    let (later_line_idx, later_speaker) = (later.line_idx, later.speaker.as_str());
    let (pair_lines, successors) = chat_file
        .lines_mut()
        .as_mut_slice()
        .split_at_mut_checked(later_line_idx + 1)?;
    let [Line::Utterance(earlier), Line::Utterance(later)] = pair_lines
        .get_disjoint_mut([earlier_line_idx, later_line_idx])
        .ok()?
    else {
        return None;
    };
    let earlier_end_ms = earlier
        .main
        .content
        .bullet
        .as_ref()?
        .as_parsed()?
        .timing
        .end_ms;
    let later_timing = &later.main.content.bullet.as_ref()?.as_parsed()?.timing;
    let (later_start_ms, later_end_ms) = (later_timing.start_ms, later_timing.end_ms);
    let overlap = earlier_end_ms.checked_sub(later_start_ms)?;
    if overlap == 0 || overlap > BOUNDARY_AVERAGING_THRESHOLD_MS {
        return None;
    }

    let earlier_hull_end_ms = furthest_word_timing_end(earlier);
    let later_hull_start_ms = earliest_word_timing_start(later);
    let next_successor_start_ms = first_bullet_start_ms(successors);

    let resolution = classify_end_overlap(
        earlier_hull_end_ms,
        later_start_ms,
        later_hull_start_ms,
        next_successor_start_ms,
    );

    let (earlier_new_end_ms, later_new_start_ms) = match resolution {
        EndOverlapResolution::InterleavedWords => {
            // A genuine word conflict: clamp fully to the later
            // utterance's own original start, exactly like Pass 2's
            // `InterleavedWords`. The later utterance is not moved.
            (later_start_ms, later_start_ms)
        }
        EndOverlapResolution::BoundaryFromWords {
            prev_hull_end_ms,
            next_hull_start_ms,
        } => {
            // Both hulls measured; assign them DIRECTLY (2026-09-01
            // review, item 10), never a midpoint (see that item's own
            // record for the fresh-overlap bug a midpoint produced
            // here).
            (prev_hull_end_ms, next_hull_start_ms)
        }
        EndOverlapResolution::CoverageOnly { hull_end_ms } => match hull_end_ms {
            Some(hull_end_ms) => (hull_end_ms, later_start_ms),
            None => {
                let midpoint = later_start_ms + overlap / 2;
                (midpoint, midpoint)
            }
        },
    };

    // Both editable destinations stay attached for the whole live edit.
    let earlier_bullet = earlier
        .edit_tiers()
        .main
        .content
        .bullet
        .as_mut()?
        .as_parsed_mut()?;
    let later_bullet = later
        .edit_tiers()
        .main
        .content
        .bullet
        .as_mut()?
        .as_parsed_mut()?;
    earlier_bullet.timing.end_ms = earlier_new_end_ms;
    let words_clamped = match resolution {
        EndOverlapResolution::InterleavedWords => {
            clamp_words_past_bound(earlier, earlier_new_end_ms)
        }
        EndOverlapResolution::CoverageOnly { .. }
        | EndOverlapResolution::BoundaryFromWords { .. } => {
            later_bullet.timing.start_ms = later_new_start_ms;
            ClampedWordCounts::default()
        }
    };

    let reason = match resolution {
        EndOverlapResolution::InterleavedWords => format!(
            "boundary_averaged overlap={overlap}ms resolution=interleaved_words clamped_to={earlier_new_end_ms} machine={}_{} adjacent={earlier_speaker}:{earlier_line_idx} words_trimmed={} words_dropped={}",
            later_start_ms,
            later_end_ms,
            words_clamped.trimmed.len(),
            words_clamped.dropped.len(),
        ),
        EndOverlapResolution::CoverageOnly { .. }
        | EndOverlapResolution::BoundaryFromWords { .. } => format!(
            "boundary_averaged overlap={overlap}ms resolution=hull_respecting earlier_new_end={earlier_new_end_ms} later_new_start={later_new_start_ms} machine={}_{} adjacent={earlier_speaker}:{earlier_line_idx}",
            later_start_ms, later_end_ms,
        ),
    };

    Some(RepairDecision {
        line_idx: later_line_idx,
        speaker: later_speaker.to_string(),
        strategy: batchalign_transform::decisions::FaStrategy::BoundaryAveraged,
        reason,
        // The per-word records `clamp_words_past_bound` already collected
        // (2026-09-02 review): a `CoverageOnly`/`BoundaryFromWords`
        // resolution never calls it at all, so `words_clamped.dropped` is
        // still its `Default`, empty `Vec`, here.
        words_dropped: words_clamped.dropped,
        word_changes: RepairWordChanges::Clipped {
            utterance: earlier_utterance,
            trimmed: words_clamped.trimmed,
        },
        // A hull-respecting average never touches a measured word, same
        // as Pass 2's `CoverageOnly`/`BoundaryFromWords`; only a real
        // word conflict (`InterleavedWords`) needs a human's review.
        needs_review: matches!(resolution, EndOverlapResolution::InterleavedWords),
    })
}

/// Collect bullet entries from all main-tier utterances in document order,
/// each with what repair may do to it (checked against the live bullet).
fn collect_bullet_entries(
    chat_file: &ChatFile,
    imposed: ImposedBullets<'_>,
) -> Result<Vec<BulletEntry>, KeptBulletError> {
    let mut entries = Vec::new();
    for (line_idx, utterance_idx, utt) in super::utterances_indexed(chat_file) {
        let Some(bullet) = utt
            .main
            .content
            .bullet
            .as_ref()
            .and_then(talkbank_model::BulletState::as_parsed)
        else {
            continue;
        };
        entries.push(BulletEntry {
            line_idx,
            utterance: utterance_idx,
            speaker: utt.main.speaker.to_string(),
            start_ms: bullet.timing.start_ms,
            end_ms: bullet.timing.end_ms,
            mutability: imposed.mutability(utterance_idx, bullet)?,
        });
    }
    Ok(entries)
}

/// A same-speaker gap may extend a revisable start to its predecessor's end.
fn find_gap_fills(entries: &[BulletEntry]) -> impl Iterator<Item = GapFill<'_>> + '_ {
    let mut speaker_last_end: HashMap<&str, u64> = HashMap::new();
    entries.iter().filter_map(move |entry| {
        // A kept entry can bound the next gap but cannot be its destination.
        let previous_end = speaker_last_end.insert(entry.speaker.as_str(), entry.end_ms)?;
        let target = RevisableBulletEntry::admit(entry)?;
        let gap_ms = entry.start_ms.checked_sub(previous_end)?;
        (gap_ms > 0 && gap_ms <= GAP_FILL_MAX_MS).then_some(GapFill {
            target,
            new_start_ms: previous_end,
            gap_ms,
        })
    })
}

/// One nonempty speaker stream, with the first appearance kept as its order
/// key. Both live averaging and LIS use the same deterministic traversal.
struct SpeakerRepairStream<'document> {
    first: &'document BulletEntry,
    following: Vec<&'document BulletEntry>,
}

fn speaker_repair_streams(entries: &[BulletEntry]) -> Vec<SpeakerRepairStream<'_>> {
    use std::collections::hash_map::Entry;

    let mut grouped: HashMap<&str, SpeakerRepairStream<'_>> = HashMap::new();
    for entry in entries {
        match grouped.entry(entry.speaker.as_str()) {
            Entry::Occupied(mut stream) => stream.get_mut().following.push(entry),
            Entry::Vacant(stream) => {
                stream.insert(SpeakerRepairStream {
                    first: entry,
                    following: Vec::new(),
                });
            }
        }
    }
    let mut streams: Vec<_> = grouped.into_values().collect();
    streams.sort_unstable_by_key(|stream| stream.first.line_idx);
    streams
}

/// Find utterances to strip timing from using per-speaker LIS.
///
/// For each speaker, computes the Longest Increasing Subsequence of start
/// times. Utterances NOT in their speaker's LIS have same-speaker
/// non-monotonic timing. Their timing is stripped rather than mangled.
///
/// Kept bullets (`--main-bullets keep`) are forced into the LIS as fixed
/// anchors: they split the speaker's entries into segments, and each
/// segment's revisable entries must start within the two anchors around it
/// (at or after the one before, at or before the one after). An entry outside
/// that window is removed; the LIS is solved on the rest. With no kept entry
/// there is one unbounded segment, which is exactly the plain LIS. Two kept
/// anchors out of order cannot be repaired here; monotonicity records them.
///
/// Cross-speaker non-monotonicity is intentionally left alone, it
/// represents normal conversational overlap, not a data error.
///
/// Returns the exact revisable entries selected for removal.
fn find_lis_removals(entries: &[BulletEntry]) -> Vec<TimingWithdrawal<'_>> {
    let mut removals = Vec::new();
    for stream in speaker_repair_streams(entries) {
        let mut segment = Vec::new();
        let mut lower_anchor_ms = None;
        for entry in std::iter::once(stream.first).chain(stream.following) {
            match RevisableBulletEntry::admit(entry) {
                Some(target) => segment.push(target),
                None => {
                    let upper_anchor_ms = Some(entry.start_ms);
                    remove_outside_lis(&segment, lower_anchor_ms, upper_anchor_ms, &mut removals);
                    segment.clear();
                    lower_anchor_ms = upper_anchor_ms;
                }
            }
        }
        remove_outside_lis(&segment, lower_anchor_ms, None, &mut removals);
    }

    removals
}

/// One segment of revisable entries between two kept anchors (either may be
/// absent): remove the entries whose start falls outside the anchors, then
/// the ones outside the LIS of what is left, in document order.
fn remove_outside_lis<'document>(
    segment: &[RevisableBulletEntry<'document>],
    lower_anchor_ms: Option<u64>,
    upper_anchor_ms: Option<u64>,
    removals: &mut Vec<TimingWithdrawal<'document>>,
) {
    let within = |start_ms: u64| {
        lower_anchor_ms.is_none_or(|lower| start_ms >= lower)
            && upper_anchor_ms.is_none_or(|upper| start_ms <= upper)
    };
    let mut inside = Vec::new();
    for &target in segment {
        if within(target.0.start_ms) {
            inside.push(target);
        } else {
            removals.push(TimingWithdrawal(target));
        }
    }
    let Some(segment) = ComparableRepairSegment::admit(&inside) else {
        return;
    };
    let mut retained = segment.retained_positions().into_iter().peekable();
    // Traceback yields positions in document order, so a forward merge
    // identifies each removal without another per-word marker vector.
    for (position, target) in inside.into_iter().enumerate() {
        if retained.next_if_eq(&position).is_none() {
            removals.push(TimingWithdrawal(target));
        }
    }
}

/// Two or more revisable entries whose starts fall within the kept anchors.
struct ComparableRepairSegment<'plan, 'document>(&'plan [RevisableBulletEntry<'document>]);

impl<'plan, 'document> ComparableRepairSegment<'plan, 'document> {
    fn admit(entries: &'plan [RevisableBulletEntry<'document>]) -> Option<Self> {
        match entries {
            [_, _, ..] => Some(Self(entries)),
            [] | [_] => None,
        }
    }

    /// Longest nondecreasing subsequence by patience sorting, in O(n log n).
    /// Retains the original tie policy and returns ordered positions.
    fn retained_positions(self) -> Vec<usize> {
        let entries = self.0;
        let mut tails = vec![0];
        let mut previous = vec![None; entries.len()];
        for (index, entry) in entries.iter().enumerate().skip(1) {
            let position =
                tails.partition_point(|&tail| entries[tail].0.start_ms <= entry.0.start_ms);
            if position == tails.len() {
                tails.push(index);
            } else {
                tails[position] = index;
            }
            if position > 0 {
                previous[index] = Some(tails[position - 1]);
            }
        }
        let mut retained = Vec::with_capacity(tails.len());
        let mut cursor = tails.last().copied();
        while let Some(index) = cursor {
            retained.push(index);
            cursor = previous[index];
        }
        retained.reverse();
        retained
    }
}

/// Get a mutable reference to an utterance by its line index.
fn get_utterance_mut(chat_file: &mut ChatFile, line_idx: usize) -> Option<&mut Utterance> {
    if let Some(Line::Utterance(utt)) = chat_file.lines_mut().as_mut_slice().get_mut(line_idx) {
        Some(utt)
    } else {
        None
    }
}

impl From<&RepairDecision> for batchalign_transform::decisions::DecisionRecord {
    fn from(d: &RepairDecision) -> Self {
        Self {
            line_idx: batchalign_transform::decisions::LineIdx::new(d.line_idx),
            speaker: d.speaker.clone(),
            strategy: batchalign_transform::decisions::DecisionStrategy::Fa(d.strategy),
            reason: d.reason.clone(),
            needs_review: d.needs_review,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Entries as repair sees them under the default policy.
    fn derived_entries(chat_file: &ChatFile) -> Vec<BulletEntry> {
        collect_bullet_entries(chat_file, ImposedBullets::deriving())
            .expect("the default policy refers to no given bullet")
    }

    /// Integration test: parse a real trimmed CHAT file with E704 (same-speaker
    /// overlap) and E701 (cross-speaker non-monotonicity), run bullet repair,
    /// verify that boundary averaging and LIS removal produce correct results.
    ///
    /// The fixture is `include_str!`d rather than read at run time, and that is
    /// load-bearing for more than tidiness. It was the ONLY filesystem call in
    /// `chat_ops`, a 16,000-line module that is otherwise 97% pure and imports
    /// nothing else in the crate, so this one line was what kept the largest
    /// movable block in the crate out of `batchalign-core`. `include_str!` is
    /// resolved by the compiler and the binary touches no disk, the same
    /// distinction the purity gate already draws between `env!` and
    /// `std::env::var`.
    ///
    /// It is also simply a better test: the old form resolved
    /// `../../test-fixtures/...` against the process working directory, so it
    /// failed at run time with a "regenerate the fixture" message whenever the
    /// cwd was not the package root. A missing fixture is now a compile error
    /// that names the path.
    ///
    /// Policy changed 2026-09-01 (review item 7): boundary averaging now
    /// takes an `EndOverlapPolicy` and classifies each pair from measured
    /// word hulls. This test passes `ClampAllAdjacent` deliberately, to keep
    /// exercising the fixture's cross-speaker overlaps (its own comment
    /// below already documents that cross-speaker non-monotonicity survives
    /// repair as normal conversational overlap); a dedicated test below
    /// covers the new default, `PreserveCrossSpeaker`, leaving a
    /// cross-speaker pair untouched. `needs_review` is no longer
    /// unconditionally `true`: a hull-respecting average (no word conflict)
    /// does not need review, matching Pass 2's own `CoverageOnly` /
    /// `BoundaryFromWords`; only a genuine word conflict does.
    /// Guards: Repairing a trimmed real transcript with same-speaker overlap and cross-speaker disorder leaves every speaker's bullet starts non-decreasing, and every recorded decision carries a reason.
    /// Kind: measurement
    /// Not a type: The fixture's bullets come from a hand-edited transcript; per-speaker monotone starts are a postcondition of averaging and LIS removal over that data, not a shape the input can carry (the dry-run flag is recorded as a finding).
    /// State: The compiled-in e704 fixture parsed in memory; repair runs once dry and once for real.
    /// Concurrency: none
    #[test]
    fn test_repair_on_real_bre_fixture() {
        let chat_text = include_str!("../../../../../test-fixtures/bullet_repair_e704.cha");

        let parser = batchalign_transform::parse::TreeSitterParser::new().expect("parser init");
        let mut chat_file =
            talkbank_parser_tests::test_error::strict_parse(parser.parse_chat_file(chat_text))
                .expect("fixture parses without errors")
                .into_document();

        // Dry-run first: verify we detect issues without modifying the file.
        let dry_result = repair_bullets(&mut chat_file, true, EndOverlapPolicy::ClampAllAdjacent);
        assert!(
            dry_result.stats.total_bulleted > 0,
            "fixture should have bulleted utterances"
        );
        // The fixture has cross-speaker overlaps that trigger boundary averaging,
        // and at least one same-speaker overlap. The exact counts may shift if
        // the fixture is re-trimmed, so just verify we found something to repair.
        assert!(
            !dry_result.decisions.is_empty(),
            "expected at least one repair decision"
        );

        // Now apply for real.
        let result = repair_bullets(&mut chat_file, false, EndOverlapPolicy::ClampAllAdjacent);
        assert_eq!(result.stats.total_bulleted, dry_result.stats.total_bulleted);
        // Decisions should include per-utterance records.
        assert!(!result.decisions.is_empty());
        // Every decision should have a non-empty reason; whether it needs
        // review now depends on the resolution (see this test's docstring).
        for d in &result.decisions {
            assert!(!d.reason.is_empty(), "decision has empty reason");
        }

        // After repair: same-speaker bullets should be monotonically increasing.
        // Cross-speaker non-monotonicity is expected (normal conversational overlap).
        let entries_after = derived_entries(&chat_file);
        let mut speaker_last_start: HashMap<&str, u64> = HashMap::new();
        for entry in &entries_after {
            if let Some(&prev) = speaker_last_start.get(entry.speaker.as_str()) {
                assert!(
                    entry.start_ms >= prev,
                    "same-speaker non-monotonic after repair: {} starts at {}ms but \
                     previously started at {}ms",
                    entry.speaker,
                    entry.start_ms,
                    prev,
                );
            }
            speaker_last_start.insert(&entry.speaker, entry.start_ms);
        }
    }

    fn parse(text: &str) -> ChatFile {
        let parser = batchalign_transform::parse::TreeSitterParser::new().expect("parser init");
        talkbank_parser_tests::test_error::strict_parse(parser.parse_chat_file(text))
            .expect("fixture parses without errors")
            .into_document()
    }

    /// 2026-09-01 review, item 7: a cross-speaker overlap is ordinary
    /// conversational overlap and must not be averaged under the default
    /// policy, `PreserveCrossSpeaker`, exactly as Pass 2 of monotonicity
    /// leaves a cross-speaker end overlap alone under that policy.
    #[test]
    fn cross_speaker_overlap_is_untouched_under_preserve_cross_speaker() {
        let mut chat = parse(
            "@UTF8\n@Begin\n@Languages:\teng\n@Participants:\tCHI Child, MOT Mother\n\
             @ID:\teng|x|CHI|||||Child|||\n@ID:\teng|x|MOT|||||Mother|||\n\
             *CHI:\thello . \u{15}1000_3000\u{15}\n*MOT:\tworld . \u{15}2700_4000\u{15}\n@End\n",
        );

        let result = repair_bullets(&mut chat, false, EndOverlapPolicy::PreserveCrossSpeaker);

        assert_eq!(result.stats.boundary_averaged, 0);
        assert!(result.decisions.is_empty());
        assert_eq!(derived_entries(&chat)[0].end_ms, 3000);
        assert_eq!(derived_entries(&chat)[1].start_ms, 2700);
    }

    /// 2026-09-01 review, item 7: a same-speaker overlap whose measured word
    /// hulls do NOT themselves overlap resolves like Pass 2's
    /// `BoundaryFromWords`: both bullet edges move toward a boundary that
    /// respects both hulls (never past either), and neither word is
    /// touched.
    #[test]
    fn same_speaker_overlap_with_non_overlapping_hulls_averages_without_touching_words() {
        let mut chat = parse(
            "@UTF8\n@Begin\n@Languages:\teng\n@Participants:\tCHI Child\n\
             @ID:\teng|x|CHI|||||Child|||\n\
             *CHI:\thello . \u{15}1000_3000\u{15}\n%wor:\thello \u{15}1000_2800\u{15} .\n\
             *CHI:\tworld . \u{15}2700_4000\u{15}\n%wor:\tworld \u{15}2900_4000\u{15} .\n@End\n",
        );

        let result = repair_bullets(&mut chat, false, EndOverlapPolicy::ClampAllAdjacent);

        assert_eq!(result.stats.boundary_averaged, 1);
        assert!(!result.decisions[0].needs_review, "no word conflict");
        let entries = derived_entries(&chat);
        // 2026-09-01 review, item 10: assigned from the measured hulls
        // DIRECTLY, no midpoint, since both hulls are known.
        assert_eq!(
            entries[0].end_ms, 2800,
            "the earlier utterance's own hull end"
        );
        assert_eq!(
            entries[1].start_ms, 2900,
            "the next utterance's own hull start"
        );
        assert_eq!(
            get_utterance_mut(&mut chat, entries[0].line_idx)
                .as_deref()
                .and_then(furthest_word_timing_end),
            Some(2800),
            "earlier word untouched"
        );
        assert_eq!(
            get_utterance_mut(&mut chat, entries[1].line_idx)
                .as_deref()
                .and_then(earliest_word_timing_start),
            Some(2900),
            "later word untouched"
        );
    }

    /// 2026-09-01 review, item 10: the exact failing construction. Close
    /// hulls (2950 / 2960) independently clamped against a shared midpoint
    /// (2850) used to give (2950, 2850): the earlier utterance's new end
    /// STILL past the later utterance's new start, a FRESH 100 ms overlap
    /// the averaging step exists to remove, not create. `BoundaryFromWords`
    /// must assign both hull edges directly, with no midpoint arithmetic in
    /// that arm at all.
    #[test]
    fn boundary_from_words_assigns_hull_edges_directly_no_midpoint() {
        let mut chat = parse(
            "@UTF8\n@Begin\n@Languages:\teng\n@Participants:\tCHI Child\n\
             @ID:\teng|x|CHI|||||Child|||\n\
             *CHI:\thello . \u{15}1000_3000\u{15}\n%wor:\thello \u{15}1000_2950\u{15} .\n\
             *CHI:\tworld . \u{15}2700_4000\u{15}\n%wor:\tworld \u{15}2960_4000\u{15} .\n@End\n",
        );

        let result = repair_bullets(&mut chat, false, EndOverlapPolicy::ClampAllAdjacent);

        assert_eq!(result.stats.boundary_averaged, 1);
        let entries = derived_entries(&chat);
        assert_eq!(
            entries[0].end_ms, 2950,
            "the earlier utterance's own hull end"
        );
        assert_eq!(
            entries[1].start_ms, 2960,
            "the next utterance's own hull start"
        );
        assert!(
            entries[0].end_ms <= entries[1].start_ms,
            "must not create a fresh overlap: earlier ends {} but later starts {}",
            entries[0].end_ms,
            entries[1].start_ms,
        );
    }

    /// 2026-09-01 review, item 11: a chain of three overlapping same-speaker
    /// pairs (A,B) and (B,C). The two-phase design this replaced computed
    /// BOTH pairs from one snapshot before applying either; this asserts
    /// the live, interleaved sweep produces a globally self-consistent
    /// result instead: every bullet still has a positive duration, and no
    /// pair is left overlapping by more than the resolved amount. B
    /// participates in BOTH pairs (as `later` in the first, `earlier` in
    /// the second), which is exactly the shared state a snapshot-based
    /// design risks reading stale.
    #[test]
    fn chained_overlapping_pairs_resolve_against_live_state() {
        let mut chat = parse(
            "@UTF8\n@Begin\n@Languages:\teng\n@Participants:\tCHI Child\n\
             @ID:\teng|x|CHI|||||Child|||\n\
             *CHI:\ta . \u{15}1000_3000\u{15}\n%wor:\ta \u{15}1000_2900\u{15} .\n\
             *CHI:\tb . \u{15}2700_4200\u{15}\n%wor:\tb \u{15}2950_4100\u{15} .\n\
             *CHI:\tc . \u{15}4000_5000\u{15}\n%wor:\tc \u{15}4150_4900\u{15} .\n@End\n",
        );

        let result = repair_bullets(&mut chat, false, EndOverlapPolicy::ClampAllAdjacent);

        assert_eq!(
            result.stats.boundary_averaged, 2,
            "both adjacent pairs overlap and are within threshold"
        );
        let entries = derived_entries(&chat);
        assert_eq!(entries.len(), 3);
        for entry in &entries {
            assert!(
                entry.start_ms < entry.end_ms,
                "every bullet must keep a positive duration: {}..{}",
                entry.start_ms,
                entry.end_ms
            );
        }
        assert!(
            entries[0].end_ms <= entries[1].start_ms,
            "pair (a,b) must not be left overlapping: {} > {}",
            entries[0].end_ms,
            entries[1].start_ms
        );
        assert!(
            entries[1].end_ms <= entries[2].start_ms,
            "pair (b,c) must not be left overlapping: {} > {}",
            entries[1].end_ms,
            entries[2].start_ms
        );
    }

    /// 2026-09-01 review, item 15: the real-data shape, for repair's own
    /// resolver. A small (within-tolerance) same-speaker overlap separated
    /// by an intervening other-speaker utterance must still be resolved by
    /// the per-speaker-stream sweep; the intervening utterance is untouched.
    #[test]
    fn boundary_averaging_resolves_same_speaker_pair_across_an_intervening_speaker() {
        let mut chat = parse(
            "@UTF8\n@Begin\n@Languages:\teng\n@Participants:\tCHI Child, PAR Parent\n\
             @ID:\teng|x|CHI|||||Child|||\n@ID:\teng|x|PAR|||||Parent|||\n\
             *CHI:\tearlier . \u{15}1000_2000\u{15}\n%wor:\tearlier \u{15}1000_1900\u{15} .\n\
             *PAR:\tinterjection . \u{15}1500_1600\u{15}\n\
             *CHI:\tlater . \u{15}1950_3000\u{15}\n%wor:\tlater \u{15}1950_2900\u{15} .\n\
             @End\n",
        );

        let result = repair_bullets(&mut chat, false, EndOverlapPolicy::PreserveCrossSpeaker);

        assert_eq!(result.stats.boundary_averaged, 1);
        let entries = derived_entries(&chat);
        assert_eq!(
            (entries[1].start_ms, entries[1].end_ms),
            (1500, 1600),
            "the intervening PAR utterance must be untouched"
        );
        assert_eq!(
            entries[0].end_ms, 1900,
            "utterance 0's own measured hull end"
        );
        assert_eq!(
            entries[2].start_ms, 1950,
            "utterance 2's own measured hull start"
        );
    }

    /// 2026-09-01 review, item 16: repair's own boundary-averaging must
    /// carry the SAME file-order successor guard Pass 2 does. CHI's own
    /// speaker stream has no utterance after "later" at all, so a
    /// speaker-stream-only guard would see no successor and wrongly permit
    /// the move; PAR, immediately after "later" in FILE order, starts
    /// before that would-be new start.
    #[test]
    fn boundary_from_words_guard_reads_file_order_successor_in_repair_too() {
        let mut chat = parse(
            "@UTF8\n@Begin\n@Languages:\teng\n@Participants:\tCHI Child, PAR Parent\n\
             @ID:\teng|x|CHI|||||Child|||\n@ID:\teng|x|PAR|||||Parent|||\n\
             *CHI:\tearlier . \u{15}1000_2200\u{15}\n%wor:\tearlier \u{15}1000_2150\u{15} .\n\
             *CHI:\tlater . \u{15}2000_3000\u{15}\n%wor:\tlater \u{15}2150_2900\u{15} .\n\
             *PAR:\tresponse . \u{15}2100_2500\u{15}\n\
             @End\n",
        );

        let result = repair_bullets(&mut chat, false, EndOverlapPolicy::PreserveCrossSpeaker);

        assert_eq!(result.stats.boundary_averaged, 1);
        assert!(
            result.decisions[0].needs_review,
            "a real conflict, not hull-respecting"
        );
        let entries = derived_entries(&chat);
        assert_eq!(
            entries[1].start_ms, 2000,
            "CHI's later utterance must not be moved to 2150 (past PAR's 2100)"
        );
        assert_eq!(
            entries[0].end_ms, 2000,
            "CHI's earlier utterance is clamped to the later utterance's ORIGINAL start instead"
        );
        assert!(
            entries[0].start_ms <= entries[0].end_ms && entries[1].start_ms <= entries[2].start_ms,
            "file order stays monotonic"
        );
    }

    /// 2026-09-01 review, item 7: a same-speaker overlap whose measured word
    /// hulls DO overlap is the same conflict Pass 2 calls
    /// `InterleavedWords`: the earlier bullet and its words past the bound
    /// are clamped together, and the later utterance is not moved.
    #[test]
    fn same_speaker_overlap_with_overlapping_hulls_clamps_bullet_and_words_together() {
        let mut chat = parse(
            "@UTF8\n@Begin\n@Languages:\teng\n@Participants:\tCHI Child\n\
             @ID:\teng|x|CHI|||||Child|||\n\
             *CHI:\thello . \u{15}1000_3000\u{15}\n%wor:\thello \u{15}1000_2950\u{15} .\n\
             *CHI:\tworld . \u{15}2700_4000\u{15}\n%wor:\tworld \u{15}2850_4000\u{15} .\n@End\n",
        );

        let result = repair_bullets(&mut chat, false, EndOverlapPolicy::ClampAllAdjacent);

        assert_eq!(result.stats.boundary_averaged, 1);
        assert!(result.decisions[0].needs_review, "a genuine word conflict");
        let entries = derived_entries(&chat);
        assert_eq!(
            entries[0].end_ms, 2700,
            "clamped to the later utterance's own original start"
        );
        assert_eq!(
            get_utterance_mut(&mut chat, entries[0].line_idx)
                .as_deref()
                .and_then(furthest_word_timing_end),
            Some(2700),
            "the earlier word was clamped down, not left at 2950"
        );
        assert_eq!(
            entries[1].start_ms, 2700,
            "the later utterance is not moved"
        );
        assert_eq!(
            get_utterance_mut(&mut chat, entries[1].line_idx)
                .as_deref()
                .and_then(earliest_word_timing_start),
            Some(2850),
            "the later word is untouched"
        );
    }

    /// 2026-09-02 review: repair's `InterleavedWords` resolution goes
    /// through the same `clamp_words_past_bound` Pass 2 uses, so it must
    /// carry the same per-word records forward into `RepairDecision`
    /// rather than reducing them to `words_clamped.dropped.len()` in the
    /// reason string and nothing else. `third` (4100-4300) sits wholly past
    /// the clamp bound (4000: the later utterance's own start); `world`
    /// (3000-4200) straddles it and is merely trimmed.
    #[test]
    fn interleaved_words_repair_decision_carries_the_dropped_word_record() {
        use crate::chat_ops::fa::TimeSpan;
        use crate::chat_ops::fa::orchestrate::WordTier;

        // Overlap must stay within `BOUNDARY_AVERAGING_THRESHOLD_MS` (500ms)
        // or `resolve_boundary_average_pair` skips the pair entirely; the
        // earlier bullet's end (4400) is 400ms past the later bullet's
        // start (4000).
        let mut chat = parse(
            "@UTF8\n@Begin\n@Languages:\teng\n@Participants:\tCHI Child\n\
             @ID:\teng|x|CHI|||||Child|||\n\
             *CHI:\thello world third . \u{15}1000_4400\u{15}\n\
             %wor:\thello \u{15}1000_3000\u{15} world \u{15}3000_4200\u{15} third \u{15}4100_4300\u{15} .\n\
             *CHI:\tnext . \u{15}4000_6000\u{15}\n%wor:\tnext \u{15}4000_6000\u{15} .\n@End\n",
        );

        let result = repair_bullets(&mut chat, false, EndOverlapPolicy::ClampAllAdjacent);

        assert_eq!(result.stats.boundary_averaged, 1);
        assert_eq!(result.decisions.len(), 1);
        let decision = &result.decisions[0];
        assert!(decision.needs_review, "a genuine word conflict");
        assert!(
            decision.reason.contains("words_trimmed=1"),
            "reason stays a summary: {}",
            decision.reason
        );
        assert!(
            decision.reason.contains("words_dropped=1"),
            "reason stays a summary: {}",
            decision.reason
        );

        // The point of this test: the dropped side is not just a count in
        // the reason string. `RepairDecision` itself must carry which word
        // and what was lost.
        assert_eq!(decision.words_dropped.len(), 1);
        let dropped = &decision.words_dropped[0];
        assert_eq!(
            dropped.word_index, 2,
            "third is the third %wor word, index 2 (0-based)"
        );
        assert_eq!(dropped.tier, WordTier::Wor);
        assert_eq!(
            dropped.measured,
            TimeSpan::new(4_100, 4_300),
            "the measured extent that was lost must survive to the RepairDecision"
        );
    }

    /// Guards: Repeated repairs remove the same regressions and report their exact source speakers in first-appearance order.
    /// Kind: transcript
    /// Not a type: Independent speaker streams can interleave, and the chosen subsequences depend on their actual times. The resulting CHAT and repair evidence must agree.
    /// State: Each run owns the same authored alternating-speaker CHAT and observes both the stripped output and its repair decisions.
    /// Concurrency: No files, services or shared mutable state.
    #[test]
    fn lis_repair_keeps_source_order_across_speakers() {
        let input = "@UTF8\n@Begin\n@Languages:\teng\n@Participants:\tCHI Target_Child, MOT Mother, FAT Father\n@ID:\teng|test|CHI|||||Target_Child|||\n@ID:\teng|test|MOT|||||Mother|||\n@ID:\teng|test|FAT|||||Father|||\n*CHI:\talpha . \u{15}6000_6500\u{15}\n*MOT:\tbeta . \u{15}7000_7500\u{15}\n*FAT:\tgamma . \u{15}8000_8500\u{15}\n*CHI:\tdelta . \u{15}1000_1500\u{15}\n*MOT:\tepsilon . \u{15}2000_2500\u{15}\n*FAT:\tzeta . \u{15}3000_3500\u{15}\n@End\n";
        for _ in 0..4 {
            let mut document = parse(input);
            let repair =
                repair_bullets(&mut document, false, EndOverlapPolicy::PreserveCrossSpeaker);
            let removed: Vec<_> = repair
                .decisions
                .iter()
                .map(|edit| edit.speaker.as_str())
                .collect();
            assert_eq!(removed, ["CHI", "MOT", "FAT"]);
            let kept: Vec<_> = document
                .utterances()
                .map(|utterance| {
                    utterance
                        .main
                        .content
                        .bullet
                        .as_ref()
                        .and_then(talkbank_model::BulletState::as_parsed)
                        .map(|bullet| (bullet.timing.start_ms, bullet.timing.end_ms))
                })
                .collect();
            assert_eq!(
                kept,
                [
                    None,
                    None,
                    None,
                    Some((1000, 1500)),
                    Some((2000, 2500)),
                    Some((3000, 3500))
                ]
            );
        }
    }
}
