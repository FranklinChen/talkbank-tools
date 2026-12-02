//! A newtype for every count, measure and rate the pairing check carries,
//! so no two meanings share a bare `usize` or `f64`.
//!
//! Constructors are private to the `pairing` module tree: every value outside it was
//! measured by the scorer or is a constant of [`super::QUALIFIED_RULE`].

/// Declares a count newtype over `usize`.
macro_rules! count {
    ($(#[$doc:meta])* $name:ident) => {
        $(#[$doc])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub struct $name(usize);

        impl $name {
            pub(in crate::pairing) const fn new(count: usize) -> Self {
                Self(count)
            }

            /// The count.
            #[must_use]
            pub const fn get(self) -> usize {
                self.0
            }
        }
    };
}

count! {
    /// Lexical units in a sequence, or in a phrase.
    UnitCount
}
count! {
    /// Distinct recordings of the job whose recognition contains a phrase.
    RecordingCount
}
count! {
    /// Phrases that occur once in the transcript and are distinctive in the
    /// job: what a recording could possibly confirm.
    TestablePhrases
}
count! {
    /// Distinctive phrases that occur once in the transcript and once in the
    /// recognition, in any order.
    SharedAnchors
}
count! {
    /// The longest chain of shared anchors in the same order on both sides.
    OrderedAnchors
}
count! {
    /// Tenths of the transcript in which an anchor of the ordered chain
    /// starts (0 to 10).
    TranscriptDeciles
}
count! {
    /// Raw exposure: every recognized unit.
    RawExposure
}
count! {
    /// Distinctive exposure: recognition phrases that occur once in the
    /// recognition and are distinctive in the job.
    DistinctiveExposure
}
count! {
    /// Repeat-discounted exposure: distinctive recognition phrases none of
    /// whose units lies in a later, disjoint repetition of an exact
    /// `repeat_width` phrase.
    DiscountedExposure
}
count! {
    /// Supported pairs in one job.
    SupportedCount
}

/// Ordered anchors a correct pairing would be expected to show.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct ExpectedAnchors(f64);

impl ExpectedAnchors {
    pub(in crate::pairing) const fn new(anchors: f64) -> Self {
        Self(anchors)
    }

    /// The expectation.
    #[must_use]
    pub const fn get(self) -> f64 {
        self.0
    }

    /// The smaller of two expectations.
    pub(in crate::pairing) fn min(self, other: Self) -> Self {
        Self(self.0.min(other.0))
    }
}

/// Standard score of an ordered chain against chains of the same number of
/// anchors in random order.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct OrderZ(f64);

impl OrderZ {
    pub(in crate::pairing) const fn new(z: f64) -> Self {
        Self(z)
    }

    /// The score.
    #[must_use]
    pub const fn get(self) -> f64 {
        self.0
    }
}

/// Declares a rate of ordered anchors beyond chance per unit of one kind of
/// opportunity, and the expectation it gives for a count of that kind.
macro_rules! rate {
    ($(#[$doc:meta])* $name:ident per $count:ident) => {
        $(#[$doc])*
        #[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
        pub struct $name(f64);

        impl $name {
            pub(in crate::pairing) const fn new(rate: f64) -> Self {
                Self(rate)
            }

            /// The rate.
            #[must_use]
            pub const fn get(self) -> f64 {
                self.0
            }

            /// Ordered anchors beyond chance this rate expects from `count`.
            #[must_use]
            pub fn expect(self, count: $count) -> ExpectedAnchors {
                ExpectedAnchors(self.0 * count.get() as f64)
            }
        }
    };
}

rate! {
    /// Ordered anchors beyond chance per testable transcript phrase.
    AnchorsPerTestablePhrase per TestablePhrases
}
rate! {
    /// Ordered anchors beyond chance per recognized unit.
    AnchorsPerRawUnit per RawExposure
}
rate! {
    /// Ordered anchors beyond chance per repeat-discounted recognition phrase.
    AnchorsPerDiscountedUnit per DiscountedExposure
}
