//! Admission of refreshed transcript word slots for whole-group reuse.

use std::collections::HashMap;

use crate::chat_ops::UtteranceIdx;
use crate::chat_ops::fa::resource_partition::{GroupPlanningInput, PartitionOutcome};
use crate::chat_ops::fa::{FaGroup, GroupSpan, RefreshedWorEntry, RefreshedWordSlots, WordTiming};

/// The refresh producer is the only source of slots. The map lets a later
/// resource partition look up its own utterance without reopening CHAT.
#[derive(Default)]
pub(super) struct PreservedWorTimings(HashMap<UtteranceIdx, RefreshedWordSlots>);

/// The exact group that admitted its own complete population of transcript
/// slots. It keeps the refresh producer's shared intervals until assembly.
#[derive(Debug)]
pub(crate) struct ReusedFaGroup {
    group: FaGroup,
    slots: GroupSlots,
}

#[derive(Debug)]
struct GroupSlots {
    utterances: Vec<RefreshedWordSlots>,
    word_count: usize,
}

impl ReusedFaGroup {
    pub(super) const fn group(&self) -> &FaGroup {
        &self.group
    }

    pub(super) fn project_timings(&self) -> Vec<Option<WordTiming>> {
        let mut timings = Vec::with_capacity(self.slots.word_count);
        for utterance in &self.slots.utterances {
            timings.extend(utterance.timings_for_ledger());
        }
        timings
    }
}

/// A source group with the reuse decision already made. A candidate retains
/// the original following bound if the host needs to partition its geometry.
pub(super) enum SourceFaGroup {
    Reused(ReusedFaGroup),
    Candidate(GroupPlanningInput),
}

impl SourceFaGroup {
    pub(super) fn into_cache_only(self) -> PreparedFaGroup {
        match self {
            Self::Reused(reused) => PreparedFaGroup::Reused(reused),
            Self::Candidate(input) => PreparedFaGroup::Requests(input.into_group()),
        }
    }

    pub(super) fn candidate(&self) -> Option<&FaGroup> {
        match self {
            Self::Reused(_) => None,
            Self::Candidate(input) => Some(input.group()),
        }
    }
}

/// The completed decision consumed by dispatch. It cannot rebuild the group
/// or independently change the provenance of its timing population.
#[derive(Debug)]
pub(super) enum PreparedFaGroup {
    Reused(ReusedFaGroup),
    Requests(FaGroup),
}

impl From<ReusedFaGroup> for PreparedFaGroup {
    fn from(reused: ReusedFaGroup) -> Self {
        Self::Reused(reused)
    }
}

impl PreservedWorTimings {
    pub(super) fn from_refreshed(entries: Vec<RefreshedWorEntry>) -> Self {
        Self(
            entries
                .into_iter()
                .map(RefreshedWorEntry::into_parts)
                .collect(),
        )
    }

    pub(super) fn retain(&mut self, utterance: UtteranceIdx, timing: RefreshedWordSlots) {
        self.0.insert(utterance, timing);
    }

    pub(super) fn touched(&self) -> impl ExactSizeIterator<Item = UtteranceIdx> + '_ {
        self.0.keys().copied()
    }

    pub(super) fn classify_source(&self, input: GroupPlanningInput) -> SourceFaGroup {
        match self.for_group(input.group()) {
            Some(slots) => SourceFaGroup::Reused(ReusedFaGroup {
                group: input.into_group(),
                slots,
            }),
            None => SourceFaGroup::Candidate(input),
        }
    }

    /// Only changed geometry gets another reuse decision after planning.
    pub(super) fn classify_partition(&self, group: FaGroup) -> PartitionOutcome<PreparedFaGroup> {
        match self.for_group(&group) {
            Some(slots) => PartitionOutcome::reused(ReusedFaGroup { group, slots }),
            None => PartitionOutcome::requests(PreparedFaGroup::Requests(group)),
        }
    }

    fn for_group(&self, group: &FaGroup) -> Option<GroupSlots> {
        if self.0.is_empty() {
            return None;
        }
        match group.span() {
            GroupSpan::Single(single) => self.bind_slots(
                single
                    .source_utterances()
                    .map(|source| (source.utterance(), source.words().len())),
            ),
            GroupSpan::Anchored(split) => {
                self.bind_slots(std::iter::once((*split.utterance(), group.word_count())))
            }
            GroupSpan::Resource(split) => {
                self.bind_slots(std::iter::once((*split.utterance(), group.word_count())))
            }
        }
    }

    fn bind_slots(
        &self,
        sources: impl ExactSizeIterator<Item = (UtteranceIdx, usize)>,
    ) -> Option<GroupSlots> {
        let mut utterances = Vec::with_capacity(sources.len());
        let mut word_count = 0;
        for (index, count) in sources {
            let timing = self.0.get(&index)?;
            // Check shape for each source before flattening. An expanded
            // model-token filler cannot take a single canonical CHAT slot.
            if timing.len() != count {
                return None;
            }
            word_count += count;
            utterances.push(timing.clone());
        }
        (!utterances.is_empty()).then_some(GroupSlots {
            utterances,
            word_count,
        })
    }
}
