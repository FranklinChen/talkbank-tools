//! Unique completion rights, minted with their receiving slot and progress.

use super::cache::MatchedCacheReply;
use super::resolution::bind_timings;
use super::*;
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};
use tokio::sync::oneshot;

/// Read-only progress for one ledger. Only its reply tickets can advance it.
#[derive(Clone, Debug)]
pub(super) struct ReplyProgress(Arc<ReplyCounts>);

#[derive(Debug)]
struct ReplyCounts {
    completed: AtomicUsize,
    total: usize,
}

impl ReplyProgress {
    pub(super) fn for_plan(plan: &DispatchPlan<'_>) -> Self {
        Self(Arc::new(ReplyCounts {
            completed: AtomicUsize::new(0),
            total: plan.units().count(),
        }))
    }

    pub(super) fn reused(&self, group: &PlannedGroup<'_>) {
        self.0
            .completed
            .fetch_add(group.units().count(), Ordering::Relaxed);
    }

    pub(super) fn completed(&self) -> usize {
        self.0.completed.load(Ordering::Relaxed)
    }

    pub(super) fn total(&self) -> usize {
        self.0.total
    }
}

/// One request's timings, bound to that request (one slot per request word,
/// every timing inside the request window), and where they came from.
///
/// Its fields are private to this module and only a [`ReplyTicket`] builds
/// one, against its own unit, so the ledger can assemble every resolution it
/// receives without a refusal path: an answer bound for another request, or
/// not bound at all, cannot reach it.
#[derive(Debug)]
pub(in crate::fa) struct UnitResolution {
    timings: Vec<Option<WordTiming>>,
    source: FaEvidenceSourceTrace,
}

impl UnitResolution {
    /// The timings, one per request word, and their source.
    pub(super) fn into_parts(self) -> (Vec<Option<WordTiming>>, FaEvidenceSourceTrace) {
        (self.timings, self.source)
    }
}

/// A receiving slot cannot issue a new completion right.
struct ReplyReceiver(oneshot::Receiver<UnitResolution>);

pub(super) struct ReplySlot<'p, 'g> {
    unit: &'p DispatchUnit<'g>,
    receiver: ReplyReceiver,
}

/// At most one result can complete this exact slot. Never cloneable.
#[derive(Debug)]
#[must_use = "a reply ticket must be resolved or abandoned with its attempt"]
pub(in crate::fa) struct ReplyTicket<'unit> {
    unit: &'unit DispatchUnit<'unit>,
    sender: oneshot::Sender<UnitResolution>,
    progress: ReplyProgress,
}

/// One observed answer with its admission and unique delivery right. Consumers
/// can inspect the admitted population before it is moved into the ledger.
#[must_use = "an admitted answer must be delivered or abandoned with its attempt"]
pub(in crate::fa) struct BoundObservedReply<'unit> {
    ticket: ReplyTicket<'unit>,
    resolution: UnitResolution,
}

impl BoundObservedReply<'_> {
    #[cfg(test)]
    pub(in crate::fa) fn observation(&self) -> (&[Option<WordTiming>], FaEvidenceSourceTrace) {
        (&self.resolution.timings, self.resolution.source)
    }

    pub(in crate::fa) fn deliver(self) -> Result<(), ServerError> {
        self.ticket.deliver(self.resolution)
    }
}

impl<'p, 'g> ReplySlot<'p, 'g> {
    pub(super) fn open(
        unit: &'p DispatchUnit<'g>,
        progress: ReplyProgress,
    ) -> (Self, ReplyTicket<'p>) {
        let (sender, receiver) = oneshot::channel();
        (
            Self {
                unit,
                receiver: ReplyReceiver(receiver),
            },
            ReplyTicket {
                unit,
                sender,
                progress,
            },
        )
    }

    pub(super) fn receive(mut self) -> (&'p DispatchUnit<'g>, Option<UnitResolution>) {
        // Empty and Closed both mean no completed reply at assembly. Neither
        // a pending nor abandoned sender fabricates a timing population.
        let answer = self.receiver.0.try_recv().ok();
        (self.unit, answer)
    }
}

impl<'unit> ReplyTicket<'unit> {
    pub(in crate::fa) const fn unit(&self) -> &'unit DispatchUnit<'unit> {
        self.unit
    }

    /// Consume the pair built from this ticket's own cache lookup.
    pub(super) fn cached(reply: MatchedCacheReply<'unit>) -> Result<(), ServerError> {
        let (ticket, timings, source) = reply.into_parts();
        ticket.deliver(UnitResolution { timings, source })
    }

    /// Deliver a worker's answer, bound to this ticket's own request. A
    /// reply that does not answer for it leaves only its words untimed,
    /// recorded as refused: a defect local to one window never fails the
    /// file.
    pub(in crate::fa) fn observed(
        self,
        timings: Vec<Option<WordTiming>>,
        source: FaEvidenceSourceTrace,
    ) -> Result<(), ServerError> {
        self.bind_observed(timings, source).deliver()
    }

    pub(in crate::fa) fn bind_observed(
        self,
        timings: Vec<Option<WordTiming>>,
        source: FaEvidenceSourceTrace,
    ) -> BoundObservedReply<'unit> {
        let request = self.unit.input();
        let resolution = match bind_timings(request, timings) {
            Ok(timings) => UnitResolution { timings, source },
            Err(refusal) => {
                tracing::warn!(
                    %refusal,
                    request = self.unit.ordinal.0,
                    group = self.unit.group.0,
                    "FA reply does not answer its request; that request's words stay untimed"
                );
                UnitResolution {
                    timings: vec![None; request.words().len()],
                    source: FaEvidenceSourceTrace::Refused,
                }
            }
        };
        BoundObservedReply {
            ticket: self,
            resolution,
        }
    }

    fn deliver(self, answer: UnitResolution) -> Result<(), ServerError> {
        self.sender.send(answer).map_err(|_| {
            crate::error::AlignmentReplyDeliveryFailure::OwnerReleased {
                group: self.unit.group.0,
                request: self.unit.ordinal.0,
            }
        })?;
        self.progress.0.completed.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
}
