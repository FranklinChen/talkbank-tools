//! Whose fault a refused CHAT admission is: the transcript's, or the tool's.
//!
//! Every BA3 surface that reports a refused admission (the server's message
//! and HTTP status, the job's failure category, the CLI's exit code, the
//! offline comparison's pair outcome) reads one verdict, decided here once per
//! Chatter refusal type by an exhaustive match. None re-derives it.
//!
//! The verdict is Chatter's own. A validation refusal is classified by
//! [`ValidationFailure::verdict`], the classification Chatter's `validate`,
//! `to-json` and desktop surfaces read, so BA3 cannot call a file invalid
//! that Chatter calls undetermined. The case that matters: a model whose
//! parse provenance was incomplete but which shows no Error-severity finding
//! is *undetermined*, a tool problem, and is never reported to its author as
//! "not valid CHAT".
//!
//! The parse refusals are matched variant by variant for the same reason: a
//! parser that kept recovered content without reporting an error
//! ([`ParseRefusal::UnreportedRecovery`]) is a defect of the parser, never of
//! the transcript.

use talkbank_model::ParseRefusal;
use talkbank_model::validation::{FailureVerdict, ValidationFailure};
use talkbank_parser::ReplacementFailure;
use talkbank_transform::ValidatedParseError;

/// Whose problem a refused CHAT admission is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RefusalFault {
    /// The submitted transcript is not valid CHAT; its author must correct it.
    InvalidInput,
    /// A tool failure prevented any verdict on the transcript.
    ToolFailure,
}

/// A Chatter admission refusal that knows whose fault it is.
pub trait AdmissionFault {
    /// Whose fault the refusal is.
    fn fault(&self) -> RefusalFault;
}

impl AdmissionFault for ParseRefusal {
    fn fault(&self) -> RefusalFault {
        match self {
            // The tool failed, or a parser kept recovered content without
            // reporting it: neither says anything about the transcript.
            Self::Internal(_) | Self::UnreportedRecovery(_) => RefusalFault::ToolFailure,
            Self::ParseErrors(_) => RefusalFault::InvalidInput,
        }
    }
}

impl AdmissionFault for ValidationFailure {
    fn fault(&self) -> RefusalFault {
        match self.verdict() {
            FailureVerdict::Invalid { .. } => RefusalFault::InvalidInput,
            // An internal failure, or incomplete provenance with no error to
            // show for it: Chatter determined nothing about the transcript.
            FailureVerdict::Undetermined => RefusalFault::ToolFailure,
        }
    }
}

impl AdmissionFault for ValidatedParseError {
    fn fault(&self) -> RefusalFault {
        match self {
            Self::Refused(refusal) => refusal.fault(),
            Self::Validation(failure) => failure.fault(),
        }
    }
}

impl AdmissionFault for ReplacementFailure {
    fn fault(&self) -> RefusalFault {
        match self {
            // Chatter: "producer diagnostics, retained without asserting CHAT
            // invalidity". Not the transcript's fault.
            Self::Internal(_) | Self::SourceUnavailable { .. } => RefusalFault::ToolFailure,
            Self::Validation(failure) => failure.fault(),
            // A completed edit that kept recovered content: its source held
            // content that did not parse.
            Self::RetainedParse { .. } | Self::Edit(_) => RefusalFault::InvalidInput,
        }
    }
}
