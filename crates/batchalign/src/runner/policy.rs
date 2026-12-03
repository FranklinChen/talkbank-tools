//! Command-routing policy helpers for the job runner.
//!
//! Keep these small and declarative. `runner/mod.rs` should read as job
//! lifecycle orchestration, not as a mixed bag of routing tables and filename
//! conventions.

use crate::api::ReleasedCommand;
use crate::command_model::{CommandIoProfile, command_spec};

/// Return `true` when the released command must use a Rust-owned CHAT-backed
/// infer dispatch path instead of a pure content relay.
///
/// This is narrower than "uses infer somewhere in the runtime". Audio-first
/// commands like `opensmile` and `avqi` also dispatch to workers, but they do
/// not require `all_chat=true` and therefore must not go through the generic
/// CHAT-infer admission gate in `routing.rs`.
///
/// Read off the catalog's input profile, the one declaration of what a
/// command takes in: a command whose input is CHAT (with or without a
/// recording resolved beside it) needs every input to be a transcript.
/// `speaker-identify` used to answer this in its own plan arm, and then a
/// hand-kept table of dispatch kinds did, each a second spelling of the
/// same fact.
pub fn command_requires_chat_infer(command: ReleasedCommand) -> bool {
    match command_spec(command).io_profile {
        CommandIoProfile::Text | CommandIoProfile::ResolvedAudio => true,
        CommandIoProfile::MediaInput => false,
    }
}
