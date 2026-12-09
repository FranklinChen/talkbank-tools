# HTTP Request Body Limits

**Status:** Current
**Last updated:** 2026-12-08

## The Problem

The batchalign3 server has **two independent body-size limits** that gate
incoming HTTP requests.  Before this was understood and fixed, large batch
submissions (e.g. 50+ CHAT files in a single `POST /jobs`) silently hit the
inner limit and returned `413 Payload Too Large` even though the configurable
outer limit was generous.

## Two Layers of Limits

### Layer 1: `RequestBodyLimitLayer` (outer, configurable)

Defined in `crates/batchalign/src/routes/mod.rs` as the outermost
body-aware middleware:

```rust,ignore
let max_body_bytes = state.environment.config.max_body_bytes_mb.0 as usize * 1024 * 1024;
// ...
.layer(RequestBodyLimitLayer::new(max_body_bytes))
```

This is the **intended** body-size guard.  It is configured via
`max_body_bytes_mb` in `server.yaml` and defaults to **512 MB**
(`default_max_body_bytes_mb()` in `types/config/server.rs`).

### Layer 2: axum `Json` extractor (inner, was 2 MB)

Axum's `Json<T>` extractor enforces its own body limit **independently** of any
`RequestBodyLimitLayer`.  The default is **2 MB**: a safe-out-of-the-box
value for generic web applications, but far too low for batchalign's use case.

The `POST /jobs` handler uses `Json<JobSubmission>` to deserialize the request.
A `JobSubmission` contains the full text content of every submitted CHAT file
(as `Vec<FilePayload>`, where each `FilePayload.content` is the raw CHAT
string).  Even a modest batch of 20 CHAT files can exceed 2 MB.

This inner limit fires **before** the outer `RequestBodyLimitLayer` gets a
chance to evaluate the request, producing an identical `413` status code.  The
error message (`"Failed to buffer the request body: length limit exceeded"`)
gives no indication which limit was hit.

### The Fix

The job router in `crates/batchalign/src/routes/jobs/mod.rs` applies
`DefaultBodyLimit::disable()` to all job routes:

```rust,ignore
pub fn router() -> Router<Arc<AppState>> {
    Router::new()
        .route("/jobs", post(submit_job))
        // ... other routes ...
        .layer(axum::extract::DefaultBodyLimit::disable())
}
```

This removes the 2 MB `Json` extractor limit entirely.  The outer
`RequestBodyLimitLayer` remains as the sole body-size guard, governed by the
`max_body_bytes_mb` config value.

## The Client Splits to Fit

The limit is a `RequestBodyLimitMb` (whole mebibytes, never zero), not a
`MemoryMb`: a configured `0` is refused when `server.yaml` is read. The
server reports it on `/health` as `max_request_body_mb`.

A content submission (an explicit `--server` on another host, where the
body carries every transcript's text) is split by
`crates/batchalign/src/cli/dispatch/content_parts.rs` into parts whose
bodies each fit, submitted one after another as separate jobs:

```mermaid
flowchart LR
    health[/health/] --> admit[SameBuildServer::admit]
    prep[prepare_content_submission] --> sub[ContentSubmission]
    admit -->|body_limit| layout{ContentSubmission::layout}
    sub --> layout
    layout -->|one input over the limit alone| refuse[refused, nothing sent]
    layout -->|--dry-run| count[job count in the plan]
    layout -->|run| split[ContentSubmission::split]
    split --> parts[ContentParts: bodies sealed within the limit]
    parts --> post[POST /jobs per part, in order]
```

The types make the split the only way content reaches a server:
`prepare_content_submission` mints a `ContentSubmission` and
`prepare_paths_submission` a `PathsSubmission`; the client's routes are
`submit_paths(&PathsSubmission)` and `submit_content_part(ContentPart)`, and
a `ContentPart` comes only from `ContentSubmission::split`. There is no
route that posts an arbitrary `JobSubmission`.

- **Where the limit becomes required.** `/health` carries it as optional,
  because an older server omits it and its response must still parse (the
  stale-daemon probe reads it). The CLI submits only to a server of its own
  build, and `SameBuildServer::admit` is that check, so admission is where
  the optional field becomes a plain value. A response naming this build
  without the limit is refused as `ServerHealthIncomplete`.
- **Measured, not estimated.** Compact JSON is deterministic, so a part's
  size is the envelope (the submission with both input lists empty) plus
  each element's size plus one comma between neighbours. The grouping is
  decided with that arithmetic, by one function (`layout`) that the dry
  run and the run share. Each size is taken by serializing into a byte
  counter, so measuring allocates nothing; the envelope is the whole
  submission's size less its elements and commas. Each part is then
  serialized once into a buffer of its predicted size and sealed only if
  those bytes are within the limit: the proof rests on the bytes sent.
  They are a `JsonBody`; a retry clones the handle, not the body.
- **Order and failure.** Parts are contiguous runs of the inputs in
  submitted order, each as full as fits. Each job runs to its end as one
  job would: failed or diagnosed files in one do not stop the next. A job
  that does not run to its end (cancelled by the user, interrupted by the
  server) or a part that cannot be sent stops the run, which names how many
  files were not sent. The jobs with failed files (`FailedParts`, exit 5)
  or diagnosed files (`DiagnosedParts`, exit 7) are reported once at the
  end. The dashboard opens for the first job only.
- **Not done here.** The jobs are independent on the server: the dashboard
  and `batchalign3 jobs` show each on its own, and a cancel in the TUI
  cancels the current job. An upload step (files sent to a draft job, then
  one commit) would remove the ceiling and keep one job, at the cost of a
  new server API; the split needs none.

## Practical Sizing

CHAT files average ~120 KB.  JSON serialization adds minimal overhead (CHAT
text is mostly ASCII, so JSON string escaping is negligible).  Rough payload
sizes for batch submissions:

| Files | Approximate payload |
|------:|--------------------:|
|    10 |              ~1 MB  |
|    50 |              ~6 MB  |
|   200 |             ~25 MB  |
|   500 |             ~62 MB  |
| 1,000 |            ~120 MB  |
| 4,000 |            ~480 MB  |

The default 512 MB limit comfortably handles the largest batches the CLI
ships today (CHILDES-eng-uk, CHILDES-other), where 500-file chunks plus
headroom were the empirical ceiling that motivated the raise from the
historical 100 MB. A batch over the limit is no longer refused: the client
splits it (above). Raising `max_body_bytes_mb` only matters for a single
transcript larger than the limit, or to send fewer, larger jobs.

## Operational Knobs

### Global default

`server.yaml` `max_body_bytes_mb` overrides the compile-time 512 MB default.
Setting it to a smaller value tightens the global cap for every route;
setting it larger raises the ceiling for unusually large submissions.

### Per-route limits

If a future route needs a tighter limit than the global cap (for example,
a small-payload endpoint where 512 MB is wasteful and a tight cap would
detect abuse early), the route's `Router` can wrap a per-route
`RequestBodyLimitLayer` *inside* the global one:

```rust,ignore
pub fn router() -> Router<Arc<AppState>> {
    Router::new()
        .route("/some-tight-endpoint", post(handler))
        .layer(RequestBodyLimitLayer::new(5 * 1024 * 1024)) // 5 MB
}
```

Tower-http's `RequestBodyLimitLayer` is composable: the innermost
non-zero limit on the request path wins, so per-route limits are
strictly narrower than the global one. We have not wired this for any
specific route today because every body-accepting endpoint
(`POST /jobs`, the cancel/restart variants) wants the global cap.
When a new route lands that needs a different limit, the right move
is a per-route layer, not a new top-level config knob.

### Inner-vs-outer rejection diagnosis

When a body limit fires, axum's default 413 message
(`"Failed to buffer the request body: length limit exceeded"`) does not
indicate which layer rejected the request. This was the original
debugging headache that motivated the fix above. A typed
`PayloadTooLarge { limit_layer: Inner | Outer, configured_bytes: u64 }`
error shape is planned as part of the PyO3 typed-error contract work
(see `crates/batchalign/src/error.rs`); when that lands, the same
error type will surface inner-vs-outer at the rejection site through
`tracing::warn!`. Today, the outer `RequestBodyLimitLayer` is the only
configured body limit on `/jobs`, so any 413 from that route is the
outer layer firing.

## Related Files

| File | Role |
|------|------|
| `crates/batchalign/src/routes/mod.rs` | Outer `RequestBodyLimitLayer` |
| `crates/batchalign/src/routes/jobs/mod.rs` | Inner limit disabled via `DefaultBodyLimit::disable()` |
| `crates/batchalign/src/types/config/server.rs` | `max_body_bytes_mb` field and 512 MiB default |
| `crates/batchalign-types/src/domain.rs` | `RequestBodyLimitMb` |
| `crates/batchalign/src/cli/dispatch/content_parts.rs` | Client-side split into parts that fit |
| `crates/batchalign/src/cli/dispatch/same_build.rs` | `SameBuildServer`: build check, and the limit made required |
| `crates/batchalign/src/cli/dispatch/single.rs` | `follow_parts`: the jobs of a split, in order, and their outcome |
| `crates/batchalign/src/types/request.rs` | `JobSubmission` and `FilePayload` structs |
