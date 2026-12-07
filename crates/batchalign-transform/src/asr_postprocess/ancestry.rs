//! Addresses within the prepared ASR population before speaker projection.

use serde::Serialize;

use super::ResponseTokenOrdinal;

/// Zero-based chunk and token coordinates in one prepared ASR population.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
pub struct PreparedTokenAddress {
    chunk: usize,
    word: usize,
}

impl PreparedTokenAddress {
    /// Address a token in the original prepared chunks.
    #[must_use]
    pub const fn new(chunk: usize, word: usize) -> Self {
        Self { chunk, word }
    }

    /// Prepared chunk ordinal.
    #[must_use]
    pub const fn chunk(self) -> usize {
        self.chunk
    }

    /// Prepared token ordinal within the chunk.
    #[must_use]
    pub const fn word(self) -> usize {
        self.word
    }
}

/// Zero-based address in the shared normalized input before lexical splitting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(transparent)]
pub struct CapturePieceAddress(pub usize);

/// Ordered ancestry carried by a token through projection and rewriting.
/// An incomplete join has no complete correspondence.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PreparedTokenAncestry(Ancestry);

#[derive(Debug, Clone, Default, PartialEq, Eq)]
enum Ancestry {
    #[default]
    Unobserved,
    Single(PreparedTokenAddress),
    Joined(Box<[PreparedTokenAddress]>),
    Captured(CapturePieceAddress),
    CapturedJoin(Box<[CapturePieceAddress]>),
    Response(Box<[ResponseTokenOrdinal]>),
}

impl PreparedTokenAncestry {
    /// Admit the original prepared address before changing the token layout.
    #[must_use]
    pub const fn original(address: PreparedTokenAddress) -> Self {
        Self(Ancestry::Single(address))
    }

    /// Complete contributors, in the order they entered this token.
    #[must_use]
    pub fn sources(&self) -> &[PreparedTokenAddress] {
        match &self.0 {
            Ancestry::Unobserved
            | Ancestry::Captured(_)
            | Ancestry::CapturedJoin(_)
            | Ancestry::Response(_) => &[],
            Ancestry::Single(address) => std::slice::from_ref(address),
            Ancestry::Joined(addresses) => addresses,
        }
    }

    pub(super) const fn captured(address: CapturePieceAddress) -> Self {
        Self(Ancestry::Captured(address))
    }

    /// Input pieces traced through preparation from a captured response.
    #[must_use]
    pub fn capture_pieces(&self) -> &[CapturePieceAddress] {
        match &self.0 {
            Ancestry::Captured(only) => std::slice::from_ref(only),
            Ancestry::CapturedJoin(pieces) => pieces,
            Ancestry::Unobserved
            | Ancestry::Single(_)
            | Ancestry::Joined(_)
            | Ancestry::Response(_) => &[],
        }
    }

    pub(super) fn from_response_tokens(tokens: Box<[ResponseTokenOrdinal]>) -> Self {
        if tokens.is_empty() {
            Self::default()
        } else {
            Self(Ancestry::Response(tokens))
        }
    }

    /// Move the sparse response tokens out when the chunk gets its prepared
    /// address. The response and prepared coordinate systems stay distinct.
    #[must_use]
    pub fn into_response_tokens(self) -> Box<[ResponseTokenOrdinal]> {
        match self.0 {
            Ancestry::Response(tokens) => tokens,
            _ => Box::default(),
        }
    }

    pub(super) fn append_response_tokens(&mut self, next: &Self) {
        let Ancestry::Response(next) = &next.0 else {
            return;
        };
        let mut tokens = match std::mem::take(&mut self.0) {
            Ancestry::Response(tokens) => tokens.into_vec(),
            _ => Vec::new(),
        };
        tokens.extend_from_slice(next);
        tokens.sort_unstable();
        tokens.dedup();
        self.0 = Ancestry::Response(tokens.into_boxed_slice());
    }

    pub(super) fn append_lexical_source(&mut self, next: &Self) {
        self.append_response_tokens(next);
        match (
            self.capture_pieces().is_empty(),
            next.capture_pieces().is_empty(),
        ) {
            (true, true) => return,
            (true, false) | (false, true) => {
                self.0 = Ancestry::Unobserved;
                return;
            }
            (false, false) => {}
        }
        let mut pieces = self.capture_pieces().to_vec();
        for &piece in next.capture_pieces() {
            if pieces.last() != Some(&piece) {
                pieces.push(piece);
            }
        }
        self.0 = match pieces.as_slice() {
            [only] => Ancestry::Captured(*only),
            _ => Ancestry::CapturedJoin(pieces.into_boxed_slice()),
        };
    }

    pub(super) fn join<'a>(inputs: impl IntoIterator<Item = &'a Self>) -> Self {
        let mut sources = Vec::new();
        for input in inputs {
            if input.sources().is_empty() {
                return Self::default();
            }
            sources.extend_from_slice(input.sources());
        }
        match sources.as_slice() {
            [] => Self::default(),
            [only] => Self::original(*only),
            [_, _, ..] => Self(Ancestry::Joined(sources.into_boxed_slice())),
        }
    }
}
