//! HTTP client for communicating with batchalign servers.
//!
//! Wraps `reqwest::Client` with retry logic matching the Python implementation.

use std::time::Duration;

use crate::api::{
    CancellationRecord, CancellationRequest, DisplayPath, FileResult, HealthResponse, JobId,
    JobInfo, JobListItem, JobResultResponse,
};
use reqwest::Client;
use tracing::debug;

use crate::cli::error::CliError;

// ---------------------------------------------------------------------------
// Constants (matching Python `dispatch_server.py`)
// ---------------------------------------------------------------------------

/// Minimum poll interval (seconds).
pub const POLL_MIN: f64 = 0.5;
/// Maximum poll interval (seconds).
pub const POLL_MAX: f64 = 5.0;
/// Poll interval step increase per idle poll.
pub const POLL_STEP: f64 = 0.5;
/// Maximum retry attempts for transient errors.
pub const RETRY_ATTEMPTS: u32 = 3;
/// Initial retry backoff (seconds), doubles each attempt.
pub const RETRY_BACKOFF: f64 = 2.0;
/// Consecutive poll failures before giving up.
pub const MAX_POLL_FAILURES: u32 = 10;

// ---------------------------------------------------------------------------
// Client
// ---------------------------------------------------------------------------

/// A JSON request body, serialized once. A retry sends the same bytes (the
/// clone shares them), and a body measured against a server's limit is sent
/// exactly as measured.
#[derive(Debug, Clone)]
pub struct JsonBody(bytes::Bytes);

impl JsonBody {
    /// Serialize `value` as compact JSON, the form sent on the wire.
    pub fn encode(value: &impl serde::Serialize) -> Result<Self, CliError> {
        Ok(Self(bytes::Bytes::from(serde_json::to_vec(value)?)))
    }

    /// Serialize `value` into a buffer of `expected` bytes, its measured
    /// size: one allocation, with no spare capacity kept for the life of the
    /// body.
    pub(crate) fn encode_sized(
        value: &impl serde::Serialize,
        expected: u64,
    ) -> Result<Self, CliError> {
        let mut buffer = Vec::with_capacity(usize::try_from(expected).unwrap_or(0));
        serde_json::to_writer(&mut buffer, value)?;
        Ok(Self(bytes::Bytes::from(buffer)))
    }

    /// The bytes as sent.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.0
    }

    /// The body's length in bytes: what a server's body limit counts.
    #[must_use]
    pub fn byte_len(&self) -> u64 {
        self.0.len() as u64
    }
}

/// HTTP client for a batchalign server.
#[derive(Clone)]
pub struct BatchalignClient {
    http: Client,
    /// For requests that carry this account's same-user key: no proxy and no
    /// redirects, so the key reaches the loopback server it was presented
    /// for and nothing else.
    keyed: Client,
}

impl BatchalignClient {
    /// Create a new client with default timeout settings.
    pub fn new() -> Result<Self, CliError> {
        let http = Client::builder()
            .timeout(Duration::from_secs(120))
            .connect_timeout(Duration::from_secs(10))
            .build()?;
        let keyed = Client::builder()
            .timeout(Duration::from_secs(120))
            .connect_timeout(Duration::from_secs(10))
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .build()?;
        Ok(Self { http, keyed })
    }

    /// `GET /health`: check server health and capabilities.
    pub async fn health_check(&self, url: &str) -> Result<HealthResponse, CliError> {
        let resp = self
            .request_with_retry(
                reqwest::Method::GET,
                &format!("{url}/health"),
                None,
                Duration::from_secs(30),
            )
            .await?;
        let health: HealthResponse = resp.json().await?;
        Ok(health)
    }

    /// `POST /jobs` with a paths-mode submission: the inputs are named by
    /// path for the server to read, so the body carries no content.
    pub async fn submit_paths(
        &self,
        url: &str,
        sub: &crate::cli::dispatch::PathsSubmission,
    ) -> Result<JobInfo, CliError> {
        self.post_job(url, JsonBody::encode(sub.as_submission())?)
            .await
    }

    /// `POST /jobs` with one part of a content submission: the exact bytes
    /// sealed within the server's body limit when the part was made. Content
    /// reaches a server only this way.
    pub async fn submit_content_part(
        &self,
        url: &str,
        part: crate::cli::dispatch::ContentPart,
    ) -> Result<JobInfo, CliError> {
        self.post_job(url, part.into_body()).await
    }

    /// `POST /jobs` with `body`.
    ///
    /// Retries transient connect/timeout errors via `request_with_retry`.
    /// Does not retry 4xx/5xx HTTP rejections: the server's refusal is
    /// deterministic and re-sending the same payload will not fix it.
    async fn post_job(&self, url: &str, body: JsonBody) -> Result<JobInfo, CliError> {
        // 120s per attempt preserves the original single-attempt budget; the
        // retry wrapper multiplies total wallclock by up to RETRY_ATTEMPTS.
        let resp = self
            .request_with_retry(
                reqwest::Method::POST,
                &format!("{url}/jobs"),
                Some(body),
                Duration::from_secs(120),
            )
            .await?;
        let info: JobInfo = resp.json().await?;
        Ok(info)
    }

    /// `POST /jobs` with a paths-mode submission to this account's own
    /// server, proved as this account (see [`crate::same_user_key`]): the
    /// job may use any path the account can. Sent only to the server's own
    /// address from its handshake, never to a URL the caller supplies, so
    /// the proof cannot reach another listener. The key itself is never
    /// sent.
    pub async fn submit_paths_as_own(
        &self,
        own: &crate::same_user_key::OwnServer,
        sub: &crate::cli::dispatch::PathsSubmission,
    ) -> Result<JobInfo, CliError> {
        let resp = self
            .signed_request_with_retry(
                own,
                reqwest::Method::POST,
                "/jobs",
                JsonBody::encode(sub.as_submission())?,
                Duration::from_secs(120),
            )
            .await?;
        let info: JobInfo = resp.json().await?;
        Ok(info)
    }

    /// The `HEADER` value proving one request to `own`: a fresh nonce from
    /// it, signed over the method, path and body.
    pub async fn sign_for_own(
        &self,
        own: &crate::same_user_key::OwnServer,
        method: &str,
        path: &str,
        body: &[u8],
    ) -> Result<String, CliError> {
        let resp = self
            .keyed
            .post(format!("{}/same-user/nonce", own.url()))
            .timeout(Duration::from_secs(10))
            .send()
            .await?;
        if !resp.status().is_success() {
            let status = resp.status().as_u16();
            let detail = read_http_error_detail(resp).await;
            return Err(CliError::ServerHttp { status, detail });
        }
        #[derive(serde::Deserialize)]
        struct Nonce {
            nonce: String,
        }
        let Nonce { nonce } = resp.json().await?;
        Ok(own.sign(
            &nonce,
            &crate::same_user_key::RequestBinding { method, path, body },
        ))
    }

    /// [`Self::request_with_retry`] for a request proved as this account:
    /// each attempt takes its own nonce (a nonce is good once), and the
    /// client uses no proxy and follows no redirects.
    async fn signed_request_with_retry(
        &self,
        own: &crate::same_user_key::OwnServer,
        method: reqwest::Method,
        path: &str,
        body: JsonBody,
        per_attempt_timeout: Duration,
    ) -> Result<reqwest::Response, CliError> {
        let mut delay = RETRY_BACKOFF;
        let mut last_err: Option<reqwest::Error> = None;
        for attempt in 0..RETRY_ATTEMPTS {
            let proof = self
                .sign_for_own(own, method.as_str(), path, body.as_bytes())
                .await;
            let sent = match proof {
                Ok(proof) => {
                    self.keyed
                        .request(method.clone(), format!("{}{path}", own.url()))
                        .header(crate::same_user_key::HEADER, proof)
                        .header(reqwest::header::CONTENT_TYPE, "application/json")
                        .body(body.0.clone())
                        .timeout(per_attempt_timeout)
                        .send()
                        .await
                }
                Err(CliError::Http(error)) => Err(error),
                Err(other) => return Err(other),
            };
            match sent {
                Ok(resp) if resp.status().is_success() => return Ok(resp),
                Ok(resp) => {
                    let status = resp.status().as_u16();
                    let detail = read_http_error_detail(resp).await;
                    return Err(CliError::ServerHttp { status, detail });
                }
                Err(error)
                    if (error.is_connect() || error.is_timeout())
                        && attempt < RETRY_ATTEMPTS - 1 =>
                {
                    let jitter = 0.5 + rand::random::<f64>() * 0.5;
                    tokio::time::sleep(Duration::from_secs_f64(delay * jitter)).await;
                    delay *= 2.0;
                    last_err = Some(error);
                }
                Err(error) => return Err(error.into()),
            }
        }
        // The loop sets `last_err` before every retry.
        #[allow(clippy::expect_used)]
        Err(last_err
            .expect("retry loop exhausted without setting last_err")
            .into())
    }

    /// `GET /jobs/{id}`: get job status.
    pub async fn get_job(&self, url: &str, job_id: &JobId) -> Result<JobInfo, CliError> {
        let resp = self
            .http
            .get(format!("{url}/jobs/{job_id}"))
            .timeout(Duration::from_secs(10))
            .send()
            .await?;

        if resp.status().as_u16() == 404 {
            return Err(CliError::JobLost {
                job_id: job_id.clone(),
            });
        }
        if !resp.status().is_success() {
            let status = resp.status().as_u16();
            let detail = read_http_error_detail(resp).await;
            return Err(CliError::ServerHttp { status, detail });
        }

        let info: JobInfo = resp.json().await?;
        Ok(info)
    }

    /// `GET /jobs/{id}/results/{*filename}`: fetch a single file result.
    ///
    /// The filename is embedded directly in the URL path (slashes included).
    /// The server route uses axum's `{*filename}` wildcard to capture the full
    /// remaining path, so slashes in `DisplayPath` values (e.g.
    /// `corpus/subdir/file.cha`) are safe.
    pub async fn get_file_result(
        &self,
        url: &str,
        job_id: &JobId,
        filename: &DisplayPath,
    ) -> Result<FileResult, CliError> {
        let resp = self
            .request_with_retry(
                reqwest::Method::GET,
                &result_endpoint_url(url, job_id, filename, "results")?,
                None,
                Duration::from_secs(30),
            )
            .await?;
        let result: FileResult = resp.json().await?;
        Ok(result)
    }

    /// Fetch binary bytes only after result metadata and destination admission.
    /// Streaming verification owns publication; this method grants none.
    pub async fn get_binary_result(
        &self,
        url: &str,
        job_id: &JobId,
        filename: &DisplayPath,
    ) -> Result<reqwest::Response, CliError> {
        self.request_with_retry(
            reqwest::Method::GET,
            &result_endpoint_url(url, job_id, filename, "artifacts")?,
            None,
            Duration::from_secs(3600),
        )
        .await
    }

    /// `GET /jobs/{id}/results`: fetch all results for a job.
    pub async fn get_all_results(
        &self,
        url: &str,
        job_id: &JobId,
    ) -> Result<JobResultResponse, CliError> {
        let resp = self
            .request_with_retry(
                reqwest::Method::GET,
                &format!("{url}/jobs/{job_id}/results"),
                None,
                Duration::from_secs(30),
            )
            .await?;
        let results: JobResultResponse = resp.json().await?;
        Ok(results)
    }

    /// `GET /jobs`: list all jobs.
    pub async fn list_jobs(&self, url: &str) -> Result<Vec<JobListItem>, CliError> {
        let resp = self
            .http
            .get(format!("{url}/jobs"))
            .timeout(Duration::from_secs(10))
            .send()
            .await?;
        if !resp.status().is_success() {
            let status = resp.status().as_u16();
            let detail = read_http_error_detail(resp).await;
            return Err(CliError::ServerHttp { status, detail });
        }
        let jobs: Vec<JobListItem> = resp.json().await?;
        Ok(jobs)
    }

    /// `POST /jobs/{id}/cancel`: request cancellation of a running or
    /// queued job, recording caller provenance in the server's audit table.
    ///
    /// Bug history: an earlier revision of this method called
    /// `DELETE /jobs/{id}` (the *delete* endpoint, which returns 409 for
    /// running jobs): TUI cancels appeared to silently do nothing because
    /// the error was swallowed at the call site. Fixed 2026-04-26 alongside
    /// the cancel-provenance work; see the cancellation-hygiene plan in
    /// the workspace for the full incident.
    /// `GET /jobs/{id}/cancellations`: fetch the audit history of
    /// every cancel attempt against a job. Used by the
    /// `batchalign3 cancellations` subcommand and by tests that
    /// assert provenance was recorded.
    pub async fn list_cancellations(
        &self,
        url: &str,
        job_id: &JobId,
    ) -> Result<Vec<CancellationRecord>, CliError> {
        let resp = self
            .request_with_retry(
                reqwest::Method::GET,
                &format!("{url}/jobs/{job_id}/cancellations"),
                None,
                Duration::from_secs(10),
            )
            .await?;
        if !resp.status().is_success() {
            let status = resp.status().as_u16();
            let detail = read_http_error_detail(resp).await;
            return Err(CliError::ServerHttp { status, detail });
        }
        let records: Vec<CancellationRecord> = resp.json().await?;
        Ok(records)
    }

    /// `POST /jobs/{id}/cancel` with provenance body. See the
    /// docstring above on `list_cancellations` for the audit-trail
    /// shape; this method is the writer side.
    pub async fn cancel_job(
        &self,
        url: &str,
        job_id: &JobId,
        provenance: CancellationRequest,
    ) -> Result<(), CliError> {
        // Route through `request_with_retry` so transient network errors
        // don't silently drop the cancel, the 2026-04-25 incident pattern
        // (user re-presses cancel because nothing happened) is exactly
        // what the retry wrapper exists to prevent.
        let resp = self
            .request_with_retry(
                reqwest::Method::POST,
                &format!("{url}/jobs/{job_id}/cancel"),
                Some(JsonBody::encode(&provenance)?),
                Duration::from_secs(10),
            )
            .await?;
        if !resp.status().is_success() {
            let status = resp.status().as_u16();
            let detail = read_http_error_detail(resp).await;
            return Err(CliError::ServerHttp { status, detail });
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Retry logic
    // -----------------------------------------------------------------------

    /// HTTP request with exponential-backoff retry for transient errors.
    ///
    /// Retries on `ConnectionError`/`Timeout`, NOT on 4xx/5xx HTTP errors.
    /// Per-attempt timeout is configurable so callers with large request
    /// bodies (e.g. `POST /jobs`) can allot more than the default 30s.
    async fn request_with_retry(
        &self,
        method: reqwest::Method,
        url: &str,
        body: Option<JsonBody>,
        per_attempt_timeout: Duration,
    ) -> Result<reqwest::Response, CliError> {
        let mut delay = RETRY_BACKOFF;
        let mut last_err: Option<reqwest::Error> = None;

        for attempt in 0..RETRY_ATTEMPTS {
            let mut builder = self.http.request(method.clone(), url);
            if let Some(JsonBody(bytes)) = &body {
                builder = builder
                    .header(reqwest::header::CONTENT_TYPE, "application/json")
                    .body(bytes.clone());
            }
            builder = builder.timeout(per_attempt_timeout);

            match builder.send().await {
                Ok(resp) => {
                    if !resp.status().is_success() {
                        let status = resp.status().as_u16();
                        let detail = read_http_error_detail(resp).await;
                        return Err(CliError::ServerHttp { status, detail });
                    }
                    return Ok(resp);
                }
                Err(e) => {
                    let is_transient = e.is_connect() || e.is_timeout();
                    if is_transient && attempt < RETRY_ATTEMPTS - 1 {
                        debug!(
                            attempt = attempt + 1,
                            max = RETRY_ATTEMPTS,
                            url,
                            error = %e,
                            "Retrying transient error"
                        );
                        let jitter = 0.5 + rand::random::<f64>() * 0.5;
                        tokio::time::sleep(Duration::from_secs_f64(delay * jitter)).await;
                        delay *= 2.0;
                        last_err = Some(e);
                        continue;
                    }
                    return Err(e.into());
                }
            }
        }

        // SAFETY: the retry loop always sets last_err before `continue`.
        #[allow(clippy::expect_used)]
        Err(last_err
            .expect("retry loop exhausted without setting last_err")
            .into())
    }
}

/// Preserve directory identity while percent-encoding each filename segment;
/// `?`, `#`, `%` and non-ASCII filenames must not become URL syntax.
fn result_endpoint_url(
    base: &str,
    job_id: &JobId,
    filename: &DisplayPath,
    endpoint: &str,
) -> Result<String, CliError> {
    let mut url = reqwest::Url::parse(base).map_err(|error| {
        CliError::InvalidArgument(format!("invalid result server URL: {error}"))
    })?;
    {
        let mut segments = url.path_segments_mut().map_err(|_| {
            CliError::InvalidArgument("result server URL cannot hold path segments".into())
        })?;
        segments
            .pop_if_empty()
            .extend(["jobs", job_id.as_ref(), endpoint]);
        segments.extend(filename.as_ref().split('/'));
    }
    Ok(url.into())
}

async fn read_http_error_detail(resp: reqwest::Response) -> String {
    let status = resp.status();
    let status_text = status.canonical_reason().unwrap_or("").to_string();
    match resp.text().await {
        Ok(body) => summarize_http_error_body(&status_text, &body),
        Err(error) if status_text.is_empty() => format!("failed to read error body: {error}"),
        Err(error) => format!("{status_text} (failed to read error body: {error})"),
    }
}

fn summarize_http_error_body(status_text: &str, body: &str) -> String {
    let trimmed = body.trim();
    if trimmed.is_empty() {
        return status_text.to_string();
    }

    if let Ok(value) = serde_json::from_str::<serde_json::Value>(trimmed)
        && let Some(detail) = value.get("detail").and_then(|d| d.as_str())
        && !detail.trim().is_empty()
    {
        return detail.to_string();
    }

    trimmed.to_string()
}

/// Extract a short hostname label from a server URL (e.g. "myhost").
#[must_use]
pub fn server_label(url: &str) -> String {
    let without_scheme = url
        .strip_prefix("https://")
        .or_else(|| url.strip_prefix("http://"))
        .unwrap_or(url);
    let host = without_scheme
        .split(':')
        .next()
        .unwrap_or(without_scheme)
        .split('/')
        .next()
        .unwrap_or(without_scheme);
    host.split('.').next().unwrap_or(host).to_string()
}

/// Parse comma-separated server URLs, strip whitespace and trailing slashes.
#[must_use]
pub fn parse_servers(raw: &str) -> Vec<String> {
    raw.split(',')
        .map(|s| s.trim().trim_end_matches('/').to_string())
        .filter(|s| !s.is_empty())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn result_urls_encode_names_without_losing_nested_identity() {
        let url = result_endpoint_url(
            "http://127.0.0.1:8001/api/",
            &JobId::from("job?1"),
            &DisplayPath::from("group/naïve%?#.wav"),
            "artifacts",
        )
        .unwrap();
        let parsed = reqwest::Url::parse(&url).unwrap();
        assert!(parsed.query().is_none());
        assert!(parsed.fragment().is_none());
        assert_eq!(
            parsed.path(),
            "/api/jobs/job%3F1/artifacts/group/na%C3%AFve%25%3F%23.wav"
        );
    }

    #[test]
    fn parse_servers_basic() {
        let urls = parse_servers("http://a:8000, http://b:8000/ ,");
        assert_eq!(urls, vec!["http://a:8000", "http://b:8000"]);
    }

    #[test]
    fn server_label_extracts_hostname() {
        assert_eq!(server_label("http://server.local:8000"), "server");
        assert_eq!(server_label("https://192.168.1.1:8000/path"), "192");
        assert_eq!(server_label("http://myhost:9000"), "myhost");
    }

    #[test]
    fn job_status_is_terminal() {
        use crate::api::JobStatus;
        assert!(JobStatus::Completed.is_terminal());
        assert!(JobStatus::Failed.is_terminal());
        assert!(JobStatus::Cancelled.is_terminal());
        assert!(JobStatus::Interrupted.is_terminal());
        assert!(!JobStatus::Running.is_terminal());
        assert!(!JobStatus::Queued.is_terminal());
    }

    #[test]
    fn parse_servers_empty() {
        let urls = parse_servers("");
        assert!(urls.is_empty());
    }

    #[test]
    fn parse_servers_single() {
        let urls = parse_servers("http://a:8000");
        assert_eq!(urls, vec!["http://a:8000"]);
    }

    #[test]
    fn parse_servers_trailing_slashes() {
        let urls = parse_servers("http://a:8000///");
        assert_eq!(urls, vec!["http://a:8000"]);
    }

    #[test]
    fn summarize_http_error_body_prefers_json_detail() {
        let detail = summarize_http_error_body("Bad Request", r#"{"detail":"bad config"}"#);
        assert_eq!(detail, "bad config");
    }

    #[test]
    fn summarize_http_error_body_falls_back_to_raw_body() {
        let detail = summarize_http_error_body("Bad Request", "plain server failure");
        assert_eq!(detail, "plain server failure");
    }

    #[test]
    fn summarize_http_error_body_falls_back_to_status_text_when_empty() {
        let detail = summarize_http_error_body("Bad Request", "   ");
        assert_eq!(detail, "Bad Request");
    }

    #[test]
    fn server_label_no_scheme() {
        assert_eq!(server_label("myhost:9000"), "myhost");
        assert_eq!(server_label("bare-hostname"), "bare-hostname");
    }

    // -----------------------------------------------------------------------
    // Regression tests for silent submission-failure bug.
    //
    // During a large corpus run, `submit_job` bypassed the existing
    // `request_with_retry` helper. A transient connection-refused from the
    // daemon (e.g. while it finalized a previous job) surfaced to the caller
    // as an immediate error and the caller's script silently skipped the
    // chunk, losing work.  The tests below pin the invariant that
    // `post_job` retries transient connect errors and does NOT retry 4xx
    // HTTP rejections.
    // -----------------------------------------------------------------------

    /// A one-request content part for HTTP-level tests: server-side
    /// validation is beside the point here, only that the request reaches
    /// whatever endpoint the test points at.
    fn minimal_part() -> crate::cli::dispatch::ContentPart {
        use crate::cli::dispatch::{ContentParts, ContentSubmission};
        let parts = ContentSubmission::try_from(minimal_submission())
            .expect("a content submission")
            .split(crate::api::RequestBodyLimitMb::literal::<1>())
            .expect("a minimal submission fits");
        let ContentParts::One(part) = parts else {
            panic!("a minimal submission is one request");
        };
        part
    }

    fn minimal_submission() -> crate::api::JobSubmission {
        use crate::api::{
            JobSubmission, LanguageCode3, LanguageSpec, NumSpeakers, ReleasedCommand,
        };
        use crate::options::{CommandOptions, CommonOptions, MorphotagOptions};
        JobSubmission {
            command: ReleasedCommand::Morphotag,
            lang: LanguageSpec::Resolved(LanguageCode3::eng()),
            num_speakers: NumSpeakers(1),
            files: Vec::new(),
            media_files: Vec::new(),
            media_mapping: Default::default(),
            media_subdir: Default::default(),
            source_dir: Default::default(),
            options: CommandOptions::Morphotag(MorphotagOptions {
                common: CommonOptions::default(),

                ..Default::default()
            }),
            paths_mode: false,
            source_paths: Vec::new(),
            output_paths: Vec::new(),
            display_names: Vec::new(),
            debug_traces: false,
            before_paths: Vec::new(),
        }
    }

    /// `post_job` must retry transient connect errors. Port 1 is reserved
    /// and the OS consistently rejects connects with ECONNREFUSED, which is
    /// the exact `reqwest::Error::is_connect()` class we want the retry
    /// wrapper to handle.
    ///
    /// Before the fix: job submission never retries, returns an error in
    /// well under one second.
    ///
    /// After the fix: `post_job` retries `RETRY_ATTEMPTS=3` times with
    /// exponential backoff starting at `RETRY_BACKOFF=2.0s`, so the total
    /// elapsed time must be at least one backoff interval's worth of
    /// sleep (subject to jitter `0.5-1.5x`). We assert a lower bound of
    /// `RETRY_BACKOFF * 0.5` seconds, which is the smallest delay jitter
    /// can produce after exactly one retry.
    ///
    /// Guards: a job submission that cannot connect is retried with backoff
    /// before the error is returned.
    /// Kind: policy
    /// Not a type: which transport errors count as transient is a judgment
    /// on what the network returns at run time.
    /// State: a connection to the reserved port 1 on loopback, refused by
    /// the OS; nothing listens.
    /// Concurrency: one request, retried in sequence; the multi-thread
    /// runtime only hosts the sleeps.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn submit_job_retries_transient_connect_errors() {
        let client = BatchalignClient::new().expect("HTTP client build should not fail in tests");
        let start = std::time::Instant::now();
        let result = client
            .submit_content_part("http://127.0.0.1:1", minimal_part())
            .await;
        let elapsed = start.elapsed();
        assert!(result.is_err(), "expected submission to port 1 to fail");
        let min_elapsed = Duration::from_secs_f64(RETRY_BACKOFF * 0.5);
        assert!(
            elapsed >= min_elapsed,
            "job submission must retry on transient connect errors; elapsed {:?}, \
             expected at least {:?} (one retry × backoff × min-jitter)",
            elapsed,
            min_elapsed
        );
    }

    /// `post_job` must NOT retry HTTP 4xx responses (e.g. 413 payload
    /// too large). Those are rejections the server deliberately issued; a
    /// retry wastes work and cannot succeed. This test spins a minimal
    /// TCP mock that answers one 413 per connection and counts the total
    /// connections accepted.
    ///
    /// Guards: a job submission the server refuses with 413 is returned as
    /// `ServerHttp` after one attempt, never retried.
    /// Kind: policy
    /// Not a type: the status is what a server answers at run time.
    /// State: a TCP listener on an ephemeral loopback port, owned by the
    /// test, counting connections in an atomic.
    /// Concurrency: the listener runs as a spawned task; the count is an
    /// atomic read after a short settle.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn submit_job_does_not_retry_413_length_limit_exceeded() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let connection_count = Arc::new(AtomicUsize::new(0));
        let count_clone = connection_count.clone();
        tokio::spawn(async move {
            for _ in 0..5 {
                let Ok((mut stream, _)) = listener.accept().await else {
                    return;
                };
                count_clone.fetch_add(1, Ordering::SeqCst);
                // Drain the incoming request bytes until we see the end of
                // the headers. hyper won't start parsing the response until
                // it's finished sending its request, so for a small payload
                // we can just read once and respond.
                let mut buf = [0u8; 4096];
                let _ = stream.read(&mut buf).await;
                let body = b"{\"detail\":\"length limit exceeded\"}";
                let response = format!(
                    "HTTP/1.1 413 Payload Too Large\r\n\
                     Content-Type: application/json\r\n\
                     Content-Length: {}\r\n\
                     Connection: close\r\n\
                     \r\n",
                    body.len()
                );
                let _ = stream.write_all(response.as_bytes()).await;
                let _ = stream.write_all(body).await;
                let _ = stream.flush().await;
                let _ = stream.shutdown().await;
            }
        });

        let client = BatchalignClient::new().expect("HTTP client build should not fail in tests");
        let result = client
            .submit_content_part(&format!("http://127.0.0.1:{port}"), minimal_part())
            .await;
        assert!(result.is_err(), "expected 413 to surface as an error");
        match result.unwrap_err() {
            CliError::ServerHttp { status, .. } => assert_eq!(status, 413),
            other => panic!("expected ServerHttp(413), got {other:?}"),
        }
        // Give the listener a moment to record any trailing retry attempts.
        tokio::time::sleep(Duration::from_millis(100)).await;
        let attempts = connection_count.load(Ordering::SeqCst);
        assert_eq!(
            attempts, 1,
            "job submission must NOT retry 4xx HTTP rejections; got {attempts} attempts"
        );
    }
}
