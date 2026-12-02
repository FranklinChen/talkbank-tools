//! One preparation owner per immutable input scope in a planning epoch.
//!
//! A published reference is reusable evidence, never an execution permit.
//! The registry alone owns materialized inputs, then consumes them at freeze.

use std::collections::HashMap;
use std::future::Future;

use super::{FaResourceConstraintV2, RequestScope, ResourceProbeOutcome};

/// Only an unclaimed scope can issue the capability to perform preparation.
/// No clone or public constructor exists.
pub(in crate::fa) struct PreparationWorkPermit {
    attempt: uuid::Uuid,
}

impl PreparationWorkPermit {
    pub(super) const fn attempt(&self) -> uuid::Uuid {
        self.attempt
    }
}

/// Issued only after this scope has a reusable preparation outcome.
/// Actual dispatch authority comes from the ledger's primary scopes.
pub(super) struct PreparationAdmitted(());

enum PreparationRecord<P> {
    Claimed { attempt: uuid::Uuid },
    Ready(P),
    Refused(FaResourceConstraintV2),
}

pub(super) struct PreparationRegistry<P> {
    entries: HashMap<RequestScope, PreparationRecord<P>>,
}

#[derive(Debug)]
pub(super) enum PreparationRegistryError<E> {
    Operation(E),
    UnsettledClaim { attempt: uuid::Uuid },
}

type FrozenPreparations<S, P> = (HashMap<RequestScope, P>, ResidualPreparations<S, P>);

impl<P> PreparationRegistry<P> {
    pub(super) fn new() -> Self {
        Self {
            entries: HashMap::new(),
        }
    }

    pub(super) async fn prepare<E, F: Future<Output = Result<ResourceProbeOutcome<P>, E>>>(
        &mut self,
        scope: RequestScope,
        work: impl FnOnce(PreparationWorkPermit) -> F,
    ) -> Result<ResourceProbeOutcome<PreparationAdmitted>, PreparationRegistryError<E>> {
        use std::collections::hash_map::Entry;
        match self.entries.entry(scope) {
            Entry::Occupied(entry) => match entry.get() {
                PreparationRecord::Ready(_) => {
                    Ok(ResourceProbeOutcome::Prepared(PreparationAdmitted(())))
                }
                PreparationRecord::Refused(cause) => {
                    Ok(ResourceProbeOutcome::Limited(cause.clone()))
                }
                // An interrupted operation does not silently recover the right
                // to run again. The planning epoch must be abandoned explicitly.
                PreparationRecord::Claimed { attempt } => {
                    Err(PreparationRegistryError::UnsettledClaim { attempt: *attempt })
                }
            },
            Entry::Vacant(entry) => {
                let attempt = uuid::Uuid::new_v4();
                let slot = entry.insert(PreparationRecord::Claimed { attempt });
                let outcome = work(PreparationWorkPermit { attempt })
                    .await
                    .map_err(PreparationRegistryError::Operation)?;
                match outcome {
                    ResourceProbeOutcome::Prepared(prepared) => {
                        *slot = PreparationRecord::Ready(prepared);
                        Ok(ResourceProbeOutcome::Prepared(PreparationAdmitted(())))
                    }
                    ResourceProbeOutcome::Limited(cause) => {
                        *slot = PreparationRecord::Refused(cause.clone());
                        Ok(ResourceProbeOutcome::Limited(cause))
                    }
                }
            }
        }
    }

    #[cfg(test)]
    pub(super) fn freeze(
        self,
        is_primary: impl Fn(&RequestScope) -> bool,
    ) -> HashMap<RequestScope, P> {
        self.freeze_retaining(HashMap::<_, ()>::new(), is_primary).0
    }

    #[cfg(test)]
    pub(super) fn ready_values(&self) -> impl Iterator<Item = &P> {
        self.entries.values().filter_map(|entry| match entry {
            PreparationRecord::Ready(prepared) => Some(prepared),
            PreparationRecord::Claimed { .. } | PreparationRecord::Refused(_) => None,
        })
    }

    /// Transfer request owners to primary execution and retain only explicitly
    /// admitted source scopes for the optional terminal retry. The ledger's
    /// actual request scopes determine which owners are used. Other
    /// completed preparations can still serve their own optional retry.
    pub(super) fn freeze_retaining<S>(
        self,
        sources: HashMap<RequestScope, S>,
        is_primary: impl Fn(&RequestScope) -> bool,
    ) -> FrozenPreparations<S, P> {
        let mut inputs = HashMap::new();
        let mut residual: HashMap<_, _> = sources
            .into_iter()
            .map(|(scope, source)| {
                let state = if is_primary(&scope) {
                    ResidualRecord::Settled
                } else {
                    ResidualRecord::Unexamined
                };
                (scope, ScopedPreparation { source, state })
            })
            .collect();
        for (scope, state) in self.entries {
            let primary = is_primary(&scope);
            let retained = if primary {
                None
            } else {
                residual.get_mut(&scope)
            };
            match state {
                PreparationRecord::Ready(prepared) => {
                    if primary {
                        inputs.insert(scope, prepared);
                    } else if let Some(retained) = retained {
                        retained.state = ResidualRecord::Ready(prepared);
                    }
                }
                PreparationRecord::Refused(cause) => {
                    if let Some(retained) = retained {
                        retained.state = ResidualRecord::Refused(cause);
                    }
                }
                PreparationRecord::Claimed { .. } => {
                    if let Some(retained) = retained {
                        retained.state = ResidualRecord::Settled;
                    }
                }
            }
        }
        (inputs, ResidualPreparations { entries: residual })
    }
}

/// The source and its sole preparation/execution capability move together.
/// Neither the source nor a settled record can be looked up and claimed again.
pub(in crate::fa) enum RetainedPreparation<P> {
    Ready(P),
    Refused(FaResourceConstraintV2),
    Settled,
    Fresh(PreparationWorkPermit),
}

struct ScopedPreparation<S, P> {
    source: S,
    state: ResidualRecord<P>,
}

pub(in crate::fa) struct ResidualPreparations<S, P> {
    entries: HashMap<RequestScope, ScopedPreparation<S, P>>,
}

enum ResidualRecord<P> {
    Unexamined,
    Ready(P),
    Refused(FaResourceConstraintV2),
    Settled,
}

impl<S, P> ResidualPreparations<S, P> {
    /// Consuming iteration is the only retry admission route. There is no
    /// claim-by-key operation and no constructor for an unadmitted scope.
    pub(in crate::fa) fn into_scoped(self) -> impl Iterator<Item = (S, RetainedPreparation<P>)> {
        self.entries
            .into_values()
            .map(|ScopedPreparation { source, state }| {
                let capability = match state {
                    ResidualRecord::Unexamined => {
                        RetainedPreparation::Fresh(PreparationWorkPermit {
                            attempt: uuid::Uuid::new_v4(),
                        })
                    }
                    ResidualRecord::Ready(prepared) => RetainedPreparation::Ready(prepared),
                    ResidualRecord::Refused(cause) => RetainedPreparation::Refused(cause),
                    ResidualRecord::Settled => RetainedPreparation::Settled,
                };
                (source, capability)
            })
    }
}

#[cfg(test)]
mod tests;
