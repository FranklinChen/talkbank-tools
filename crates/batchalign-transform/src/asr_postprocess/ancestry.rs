//! Addresses within the prepared ASR population before speaker projection.

use serde::Serialize;

/// Zero-based chunk and token coordinates in one prepared ASR population.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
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
            Ancestry::Unobserved => &[],
            Ancestry::Single(address) => std::slice::from_ref(address),
            Ancestry::Joined(addresses) => addresses,
        }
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
