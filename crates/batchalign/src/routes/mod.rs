//! HTTP route handlers: composing all sub-routers with middleware.

pub mod dashboard;
pub mod health;
pub mod jobs;
pub mod media_list;
pub mod traces;

use std::sync::Arc;
use std::time::Duration;

use axum::Router;
use axum::http::StatusCode;
use tower_http::catch_panic::CatchPanicLayer;
use tower_http::compression::CompressionLayer;
use tower_http::cors::CorsLayer;
use tower_http::limit::RequestBodyLimitLayer;
use tower_http::timeout::TimeoutLayer;
use tower_http::trace::TraceLayer;

use crate::AppState;

const REQUEST_TIMEOUT: Duration = Duration::from_secs(300); // 5 minutes

/// Build the main router with all routes and middleware.
///
/// Layer order (bottom-up execution, outermost runs first):
/// 1. CORS: outermost, runs first on every request
/// 2. Body limit: reject oversized requests early (from config `max_body_bytes_mb`)
/// 3. Catch panic: convert panics to 500 instead of connection reset
/// 4. Timeout: 5-minute request timeout
/// 5. Trace: structured request/response logging with latency
/// 6. Compression: gzip/brotli response compression (innermost)
pub fn router(state: Arc<AppState>) -> Router {
    let body_limit = body_limit_layer(state.environment.config.max_body_bytes_mb);

    Router::new()
        .merge(health::router())
        .merge(jobs::router())
        .merge(media_list::router())
        .merge(dashboard::router_with_dashboard_dir(
            state.environment.paths.dashboard_dir.clone(),
        ))
        .merge(traces::router())
        .merge(crate::ws_route(state.clone()))
        .layer(CompressionLayer::new())
        .layer(TraceLayer::new_for_http())
        .layer(TimeoutLayer::with_status_code(
            StatusCode::REQUEST_TIMEOUT,
            REQUEST_TIMEOUT,
        ))
        .layer(CatchPanicLayer::new())
        .layer(body_limit)
        .layer(CorsLayer::permissive())
        .with_state(state)
}

/// The layer refusing a request body over `limit`, counted in exactly the
/// bytes `RequestBodyLimitMb::bytes` gives: the unit `/health` reports and a
/// content client measures its parts in, so a part measured as fitting is
/// a part this server accepts.
fn body_limit_layer(limit: crate::api::RequestBodyLimitMb) -> RequestBodyLimitLayer {
    // A limit past what this platform can address is no limit at all.
    RequestBodyLimitLayer::new(usize::try_from(limit.bytes()).unwrap_or(usize::MAX))
}

#[cfg(test)]
mod tests {
    use super::body_limit_layer;
    use crate::api::RequestBodyLimitMb;
    use axum::{
        Router,
        body::{Body, Bytes},
        http::{Request, StatusCode, header::CONTENT_LENGTH},
        routing::post,
    };
    use tower::ServiceExt;

    /// Guards: the server enforces its limit in the same unit the client
    /// measures in, to the byte: a body of exactly `limit.bytes()` is
    /// accepted and one byte more is refused with 413. A content client
    /// splits so each body is at most `limit.bytes()`; a unit mismatch
    /// (megabytes here, mebibytes there) would make every full part fail.
    /// Kind: contract
    /// Not a type: the comparison happens inside tower-http's layer, a
    /// library this crate configures but does not type.
    /// State: an in-memory router; each request is driven with `oneshot`,
    /// no socket or server state.
    /// Concurrency: none; the two requests run one after the other.
    #[tokio::test]
    async fn the_enforced_limit_is_the_reported_limit_to_the_byte() {
        let limit = RequestBodyLimitMb::literal::<1>();
        let app = Router::new()
            .route(
                "/jobs",
                post(|body: Bytes| async move { body.len().to_string() }),
            )
            .layer(body_limit_layer(limit));
        for (length, status) in [
            (limit.bytes(), StatusCode::OK),
            (limit.bytes() + 1, StatusCode::PAYLOAD_TOO_LARGE),
        ] {
            let request = Request::post("/jobs")
                .header(CONTENT_LENGTH, length)
                .body(Body::from(vec![b'x'; usize::try_from(length).unwrap()]))
                .unwrap();
            let response = app.clone().oneshot(request).await.unwrap();
            assert_eq!(response.status(), status, "a {length}-byte body");
        }
    }
}
