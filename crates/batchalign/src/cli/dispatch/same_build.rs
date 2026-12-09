//! Admission of an explicit server: the one way to a [`SameBuildServer`].
//!
//! Its own module so that its fields are private to this file: no other
//! dispatch code can assemble one from a health response and a limit and so
//! skip the build check.

use crate::cli::error::CliError;

/// A server a job may be submitted to: its `/health` names this CLI's build,
/// so it reports everything this build reports. Minted only by
/// [`SameBuildServer::admit`], the check every submission and plan of an
/// explicit server passes through.
///
/// Why the build check: a server left running across an upgrade produces
/// results with the older build's engines and fixes, and the CLI writes them
/// as if the current build ran. That used to be a warning printed above
/// output that was produced anyway. A server that reports no build identity
/// is refused too: nothing then shows it is this build. The remedy is in the
/// error: restart the server with this build.
///
/// What it carries beyond the response: the request body limit, which
/// `/health` sends as optional (an older server omits it and must still
/// parse) and which this build always sends, so admission is where it
/// becomes a plain value.
#[derive(Debug)]
pub(super) struct SameBuildServer {
    health: crate::api::HealthResponse,
    body_limit: crate::api::RequestBodyLimitMb,
}

impl SameBuildServer {
    /// Admit `health` from `server_url`, or refuse it before any job is
    /// submitted and so before any compute runs.
    pub(in crate::cli::dispatch) fn admit(
        server_url: &str,
        health: crate::api::HealthResponse,
    ) -> Result<Self, CliError> {
        let client_build = crate::build_hash();
        let server_build = match health.build_hash.as_str() {
            "" => Some(crate::cli::error::ServerBuild::Unreported),
            reported if reported == client_build => None,
            reported => Some(crate::cli::error::ServerBuild::Reported(
                reported.to_owned(),
            )),
        };
        if let Some(server_build) = server_build {
            return Err(CliError::ServerBuildMismatch {
                // The full URL, not the short label: the operator has to find
                // and restart exactly this server.
                server: server_url.to_owned(),
                server_build,
                client_build: client_build.to_owned(),
            });
        }
        let Some(body_limit) = health.max_request_body_mb else {
            return Err(CliError::ServerHealthIncomplete {
                server: server_url.to_owned(),
            });
        };
        Ok(Self { health, body_limit })
    }

    /// The admitted `/health` response.
    pub(in crate::cli::dispatch) const fn health(&self) -> &crate::api::HealthResponse {
        &self.health
    }

    /// The largest request body this server accepts.
    pub(in crate::cli::dispatch) const fn body_limit(&self) -> crate::api::RequestBodyLimitMb {
        self.body_limit
    }
}

#[cfg(test)]
mod tests {
    /// Guards: `SameBuildServer::admit`, the one way to a server a job may go
    /// to. A server of another build, or one reporting no build, is refused
    /// with a typed error naming both builds, the restart remedy and exit 5;
    /// this build's own server is admitted with its body limit; one naming
    /// this build without the limit this build always sends is refused.
    /// Kind: policy
    /// Not a type: the build identity and the limit arrive as JSON from
    /// another process; the type is what admission returns, and this tests
    /// the admission itself.
    /// State: `HealthResponse` values parsed from in-memory JSON; no server
    /// is contacted.
    /// Concurrency: none; each admission is a synchronous call on one thread.
    #[test]
    fn a_server_of_another_build_is_refused_before_submission() {
        use crate::cli::error::{CliError, ServerBuild};

        use super::SameBuildServer;

        let health = |build: &str| {
            serde_json::from_value::<crate::api::HealthResponse>(serde_json::json!({
                "status": "ok",
                "version": "test-server",
                "node_id": "test-node",
                "capabilities": ["morphotag"],
                "workers_available": 1,
                "job_slots_available": 1,
                "build_hash": build,
                "max_request_body_mb": 64,
            }))
            .expect("health fixture")
        };
        let url = "http://127.0.0.1:8001";

        let admitted = SameBuildServer::admit(url, health(crate::build_hash()))
            .expect("this build's server is accepted");
        assert_eq!(admitted.body_limit().mebibytes(), 64);

        let mut without_limit = health(crate::build_hash());
        without_limit.max_request_body_mb = None;
        let error = SameBuildServer::admit(url, without_limit).expect_err("limit is required");
        assert!(
            matches!(&error, CliError::ServerHealthIncomplete { .. }),
            "{error:?}"
        );

        for (reported, expected) in [
            (
                "0.0.1-other-1",
                ServerBuild::Reported("0.0.1-other-1".to_owned()),
            ),
            ("", ServerBuild::Unreported),
        ] {
            let error = SameBuildServer::admit(url, health(reported))
                .expect_err("another build is refused");
            let message = error.to_string();
            assert!(
                matches!(
                    &error,
                    CliError::ServerBuildMismatch { server_build, client_build, .. }
                        if *server_build == expected && client_build == crate::build_hash()
                ),
                "{error:?}"
            );
            assert_eq!(error.exit_code(), CliError::EXIT_SERVER);
            assert!(message.contains("serve stop"), "{message}");
        }
    }
}
