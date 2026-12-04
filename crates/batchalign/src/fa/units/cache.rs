//! Cache admission binds timings to request geometry before preparation is skipped.

use std::collections::HashMap;
use std::sync::Arc;

use super::resolution::{ReplyRefusal, bind_timings};
use super::*;
use crate::fa::cache_storage::read_values;
use crate::fa::{FaServices, StoredUnder};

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
        self.populate(std::iter::once(request.clone()), context)
            .await;
        match self.entries.get(request.scope()) {
            Some(CandidateReceipt::Admitted(answer)) => Some(answer.clone()),
            Some(CandidateReceipt::Miss) | None => None,
        }
    }

    /// Load only unexamined scopes, in one store batch per identity. Aliases
    /// share the admitted projection or the same miss.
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
        self.entries
            .extend(admit(requests.into_values().collect(), context).await);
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

/// Read and admit distinct requests: one store batch for every current key,
/// then one for the earlier-identity key of each request with no row under
/// its current key in either layer. A request with any current row is decided
/// by it, admitted or refused, and never falls back: a refused current row is
/// a fact about this request, not an absence.
async fn admit<'g>(
    requests: Vec<ScopedFaRequest<'g>>,
    context: FaPreparationContext<'_>,
) -> Vec<(RequestScope, CandidateReceipt)> {
    let (derived, raw) = read_distinct(
        requests.iter().map(|request| request.scope().key()),
        context.services,
    )
    .await;
    let mut receipts = Vec::with_capacity(requests.len());
    let mut uncached = Vec::new();
    for request in requests {
        let key = request.scope().key().as_str();
        match (raw.get(key), derived.get(key)) {
            (None, None) => uncached.push(request),
            (raw, derived) => {
                let answer = resolve(&request, context, raw, derived, StoredUnder::Current).await;
                receipts.push((request.into_scope(), answer.into()));
            }
        }
    }
    let (derived, raw) = read_distinct(
        uncached
            .iter()
            .filter_map(|request| request.scope().carried())
            .map(|carried| carried.stored()),
        context.services,
    )
    .await;
    for request in uncached {
        // No row under the current key: the earlier identity's row, if the
        // recording has one, decides; otherwise this is a miss.
        let answer = match request.scope().carried() {
            Some(carried) => {
                let stored = carried.stored().as_str();
                resolve(
                    &request,
                    context,
                    raw.get(stored),
                    derived.get(stored),
                    StoredUnder::Carried(carried),
                )
                .await
            }
            None => None,
        };
        receipts.push((request.into_scope(), answer.into()));
    }
    receipts
}

/// One store batch for the distinct keys among `keys`.
async fn read_distinct<'k>(
    keys: impl Iterator<Item = &'k crate::chat_ops::CacheKey>,
    services: FaServices<'_>,
) -> (
    HashMap<String, serde_json::Value>,
    HashMap<String, serde_json::Value>,
) {
    let mut keys: Vec<_> = keys.map(|key| key.as_str().to_owned()).collect();
    keys.sort_unstable();
    keys.dedup();
    read_values(&keys, services).await
}

async fn resolve(
    request: &ScopedFaRequest<'_>,
    context: FaPreparationContext<'_>,
    raw: Option<&serde_json::Value>,
    derived: Option<&serde_json::Value>,
    under: StoredUnder<'_>,
) -> Option<AdmittedCacheAnswer> {
    let key = request.scope().key().as_str();
    if context.services.attention_capture_dir.is_some()
        && context.params.engine == crate::types::engines::FaEngineName::Whisper
    {
        // A capture is filed under the key it was made for, so a carried row
        // cannot supply one for the current key: infer afresh instead.
        let captured = match under {
            StoredUnder::Current => crate::fa::attention_capture::cached_available(raw, key).await,
            StoredUnder::Carried(_) => false,
        };
        if !captured {
            return None;
        }
    }
    let resolution = FaCacheUnitAdmission::new(
        request.clone(),
        context.params.engine,
        context.services.cache_namespace,
    )
    .resolve(raw, derived, under);
    for refusal in resolution.refusals {
        warn!(error = %refusal.error, cache_layer = refusal.layer, key, "Cached FA evidence was refused");
    }
    if let Some(carried) = resolution.carried_forward {
        info!(
            key,
            "FA evidence carried forward from the recording's metadata identity"
        );
        carried.store(context.services.recording_cache).await;
    }
    resolution.admitted
}
