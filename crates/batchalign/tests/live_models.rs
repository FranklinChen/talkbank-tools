//! Tests that load real model weights. See `cli_live.rs` for why they are a
//! target of their own, run by the local pre-push gate and by no CI job.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::todo,
    clippy::unimplemented
)]

mod cli_common;
mod common;
mod live_deadline;
mod prerequisite;

#[path = "cli_live.rs"]
mod cli_live;
