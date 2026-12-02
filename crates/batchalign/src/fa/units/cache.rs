//! Cache admission binds timings to request geometry before preparation is skipped.

use std::collections::{HashMap, hash_map::Entry};
use std::sync::Arc;

use super::resolution::{ReplyRefusal, bind_timings};
use super::*;
use crate::fa::cache_storage::read_values;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::fa) enum CacheEvidenceLayer {
    Raw,
    Derived,
}

impl CacheEvidenceLayer {
    const fn source(self) -> FaEvidenceSourceTrace {
        match self {
            Self::Raw => FaEvidenceSourceTrace::RawEvidenceReplay,
            Self::Derived => FaEvidenceSourceTrace::Cache,
        }
    }
}

/// Cache evidence for one checked scope, including its request window.
/// Registry entries and the optional retry share the admitted values until
/// a projection needs independent ownership of its timings.
#[derive(Debug, Clone)]
pub(in crate::fa) struct AdmittedCacheAnswer {
    scope: RequestScope,
    timings: Arc<Vec<Option<WordTiming>>>,
    layer: CacheEvidenceLayer,
}

impl AdmittedCacheAnswer {
    pub(in crate::fa) fn bind(
        request: &ScopedFaRequest<'_>,
        timings: Vec<Option<WordTiming>>,
        layer: CacheEvidenceLayer,
    ) -> Result<Self, ReplyRefusal> {
        Ok(Self {
            scope: request.scope().clone(),
            timings: Arc::new(bind_timings(request.input(), timings)?),
            layer,
        })
    }

    #[cfg(test)]
    pub(in crate::fa) const fn layer(&self) -> CacheEvidenceLayer {
        self.layer
    }

    pub(in crate::fa) fn into_supplied_retry(
        self,
    ) -> crate::chat_ops::fa::supplied_retry::SuppliedRetryAnswer {
        crate::chat_ops::fa::supplied_retry::SuppliedRetryAnswer::Timings {
            timings: Arc::unwrap_or_clone(self.timings),
            source: format!("cache key {}; {:?}", self.scope.key(), self.layer.source()),
        }
    }
}

/// The only way to send an already checked cache answer to a ticket.
/// Only the registry can build this pair by looking up that ticket's scope.
pub(super) struct MatchedCacheReply<'unit> {
    ticket: ReplyTicket<'unit>,
    answer: AdmittedCacheAnswer,
}

impl<'unit> MatchedCacheReply<'unit> {
    pub(super) fn into_parts(
        self,
    ) -> (
        ReplyTicket<'unit>,
        Vec<Option<WordTiming>>,
        FaEvidenceSourceTrace,
    ) {
        let Self { ticket, answer } = self;
        (
            ticket,
            Arc::unwrap_or_clone(answer.timings),
            answer.layer.source(),
        )
    }
}

enum CandidateReceipt {
    Admitted(AdmittedCacheAnswer),
    Miss,
}

impl From<Option<AdmittedCacheAnswer>> for CandidateReceipt {
    fn from(answer: Option<AdmittedCacheAnswer>) -> Self {
        match answer {
            Some(admitted) => Self::Admitted(admitted),
            None => Self::Miss,
        }
    }
}

pub(in crate::fa) struct CandidateCacheReceipts {
    entries: HashMap<RequestScope, CandidateReceipt>,
}

impl CandidateCacheReceipts {
    /// A new preparation or optional retry resolves its exact proposal before
    /// receiving any decoder or model effect. Repeated scopes reuse the result.
    pub(in crate::fa) async fn lookup(
        &mut self,
        request: &ScopedFaRequest<'_>,
        context: FaPreparationContext<'_>,
    ) -> Option<AdmittedCacheAnswer> {
        if context.params.cache_policy == crate::params::CachePolicy::SkipCache {
            return None;
        }
        let receipt = match self.entries.entry(request.scope().clone()) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => {
                let key = request.scope().key().as_str().to_owned();
                let (derived, raw) =
                    read_values(std::slice::from_ref(&key), context.services).await;
                let answer = resolve(request, context, raw.get(&key), derived.get(&key)).await;
                entry.insert(answer.into())
            }
        };
        match receipt {
            CandidateReceipt::Admitted(answer) => Some(answer.clone()),
            CandidateReceipt::Miss => None,
        }
    }

    /// Load only unexamined scopes, in one store batch. Aliases share the
    /// admitted projection or the same miss.
    async fn populate<'g>(
        &mut self,
        requests: impl IntoIterator<Item = ScopedFaRequest<'g>> + Send,
        context: FaPreparationContext<'_>,
    ) {
        if context.params.cache_policy == crate::params::CachePolicy::SkipCache {
            return;
        }
        let requests: HashMap<_, _> = requests
            .into_iter()
            .filter(|request| !self.entries.contains_key(request.scope()))
            .map(|request| (request.scope().clone(), request))
            .collect();
        let mut keys: Vec<_> = requests
            .keys()
            .map(|scope| scope.key().as_str().to_owned())
            .collect();
        keys.sort_unstable();
        keys.dedup();
        let (derived, raw) = read_values(&keys, context.services).await;
        for (scope, request) in requests {
            let key = scope.key().as_str();
            let answer = resolve(&request, context, raw.get(key), derived.get(key)).await;
            self.entries.insert(scope, answer.into());
        }
    }

    /// Look up each ticket's checked outcome and consume hits. Only misses
    /// retain the unique completion right needed by inference admission.
    pub(super) async fn deliver<'unit>(
        &mut self,
        replies: Vec<ReplyTicket<'unit>>,
        context: FaPreparationContext<'_>,
    ) -> Result<Vec<ReplyTicket<'unit>>, ServerError> {
        self.populate(replies.iter().map(|reply| reply.unit().scoped()), context)
            .await;
        let mut misses = Vec::new();
        for ticket in replies {
            match self.entries.get(ticket.unit().scope()) {
                Some(CandidateReceipt::Admitted(answer)) => {
                    ReplyTicket::cached(MatchedCacheReply {
                        ticket,
                        answer: answer.clone(),
                    })?;
                }
                Some(CandidateReceipt::Miss) | None => misses.push(ticket),
            }
        }
        Ok(misses)
    }
}

pub(in crate::fa) async fn collect_candidate_cache<'g>(
    groups: impl IntoIterator<Item = &'g FaGroup>,
    context: FaPreparationContext<'_>,
) -> CandidateCacheReceipts {
    let mut receipts = CandidateCacheReceipts {
        entries: HashMap::new(),
    };
    if context.params.cache_policy != crate::params::CachePolicy::SkipCache {
        // Proposal evidence grants neither inference nor a delivery capability.
        let candidates = DispatchPlan::build(groups, super::RequestKeying::of(&context));
        receipts
            .populate(candidates.units().map(DispatchUnit::scoped), context)
            .await;
    }
    receipts
}

async fn resolve(
    request: &ScopedFaRequest<'_>,
    context: FaPreparationContext<'_>,
    raw: Option<&serde_json::Value>,
    derived: Option<&serde_json::Value>,
) -> Option<AdmittedCacheAnswer> {
    let key = request.scope().key().as_str();
    if context.services.attention_capture_dir.is_some()
        && context.params.engine == crate::types::engines::FaEngineName::Whisper
        && !crate::fa::attention_capture::cached_available(raw, key).await
    {
        return None;
    }
    let resolution = FaCacheUnitAdmission::new(
        request.clone(),
        context.params.engine,
        context.services.cache_namespace,
    )
    .resolve(raw, derived);
    for refusal in resolution.refusals {
        warn!(error = %refusal.error, cache_layer = refusal.layer, key, "Cached FA evidence was refused");
    }
    resolution.admitted
}
