//! Which recording an FA or UTR cache row belongs to.
//!
//! Every forced-alignment and utterance-timing-recovery cache key starts from
//! an [`AudioIdentity`]. Since 2026-12-04 that identity is a digest of every
//! byte of the source recording (for a converted container, its conversion
//! fingerprint, the same digest under the recipe's name; the converted WAV is
//! not hashed, since ffmpeg writes its version into the header), so a copy, a
//! move, a rename or a re-saved file with the same bytes finds the rows an
//! earlier run stored, and a file whose bytes changed finds none.
//!
//! Before then the identity was the resolved path, modification time and size,
//! so the same bytes at another path, or touched in place, missed every row,
//! and for a paid recognizer was paid for again. Those rows are still in
//! users' caches and still worth what they cost, so a recording also reads its
//! old metadata identity, and every lookup that misses under the content
//! identity tries the same request under the metadata one. A row found there
//! is admitted against the key it was stored under and written forward under
//! the content key, so it is carried once and found directly from then on.
//!
//! ```mermaid
//! flowchart LR
//!     S[source recording] -->|BLAKE3 of every byte| C[content identity]
//!     P[prepared audio] -->|path, mtime, size, unchanged across the hash| M[metadata identity]
//!     C --> K["RecordingIdentity::keys(formula)"]
//!     M --> K
//!     K --> R["RecordingKey { current, carried }"]
//!     R -->|read current| H{row?}
//!     H -->|yes| U[use it]
//!     H -->|no| CK[read carried]
//!     CK -->|row| W[admit against carried, write under current, use it]
//! ```
//!
//! The one key formula is applied to both identities by
//! [`RecordingIdentity::keys`], which is the only way to make a
//! [`RecordingKey`], so a carried key is always the same request as its
//! current key; no caller can pair a row with a different request.

use std::path::Path;
use std::sync::Arc;

use crate::chat_ops::CacheKey;
use crate::ensure_wav::ContentDigest;

/// The recording part of a cache key, as a key formula sees it.
///
/// A borrowed view, made only by [`RecordingIdentity::keys`] (and tests), so
/// a formula can be applied to a recording only through that one route, which
/// is what pairs a carried key with its current key. Its spelling, which every
/// formula hashes, is one of:
///
/// - content ([`ContentDigest`]): what keys are built from;
/// - metadata ([`MetadataIdentity`]): `{resolved_path}|{mtime_secs}|{size}`,
///   the identity of rows written before 2026-12-04, read only to carry them;
/// - run-local ([`RunLocalIdentity`]): an unreadable recording's, unique to
///   one reading.
#[derive(Debug, Clone, Copy)]
pub struct AudioIdentity<'a>(IdentityForm<'a>);

#[derive(Debug, Clone, Copy)]
enum IdentityForm<'a> {
    Content(&'a ContentDigest),
    Metadata(&'a MetadataIdentity),
    RunLocal(&'a RunLocalIdentity),
}

impl std::fmt::Display for AudioIdentity<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.0 {
            IdentityForm::Content(content) => content.fmt(f),
            IdentityForm::Metadata(metadata) => metadata.fmt(f),
            IdentityForm::RunLocal(run_local) => run_local.fmt(f),
        }
    }
}

/// The identity rows were keyed by before 2026-12-04: the resolved path (so
/// a symlink or another spelling of the path shares one identity), the
/// modification time in whole seconds, and the size.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct MetadataIdentity {
    resolved: String,
    mtime_secs: u64,
    size: u64,
}

impl MetadataIdentity {
    /// A metadata identity spelled as an earlier build spelled it, for a test
    /// that a carried key reproduces the key that build stored a row under.
    #[cfg(test)]
    pub(crate) fn for_tests(resolved: &str, mtime_secs: u64, size: u64) -> Self {
        Self {
            resolved: resolved.to_owned(),
            mtime_secs,
            size,
        }
    }

    /// This identity as a key formula sees it, for a test of a formula.
    #[cfg(test)]
    pub(crate) const fn audio(&self) -> AudioIdentity<'_> {
        AudioIdentity(IdentityForm::Metadata(self))
    }

    /// Read the metadata identity of `path`.
    async fn read(path: &Path) -> Result<Self, AudioIdentityError> {
        let shown = || path.display().to_string();
        let unreadable = |source| AudioIdentityError::Unreadable {
            path: shown(),
            source,
        };
        let resolved = tokio::fs::canonicalize(path).await.map_err(unreadable)?;
        let metadata = tokio::fs::metadata(&resolved).await.map_err(unreadable)?;
        let mtime_secs = metadata
            .modified()
            .map_err(unreadable)?
            .duration_since(std::time::UNIX_EPOCH)
            .map_err(|_| AudioIdentityError::BeforeEpoch(shown()))?
            .as_secs();
        let resolved = resolved
            .into_os_string()
            .into_string()
            .map_err(|_| AudioIdentityError::NonUtf8Path(shown()))?;
        Ok(Self {
            resolved,
            mtime_secs,
            size: metadata.len(),
        })
    }
}

impl std::fmt::Display for MetadataIdentity {
    /// The one spelling: keys stored before 2026-12-04 hash it byte for byte,
    /// so it must never change.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}|{}|{}", self.resolved, self.mtime_secs, self.size)
    }
}

/// An unreadable recording's identity: unique to one reading, so it keys only
/// requests within this run and can match no stored row.
#[derive(Debug, Clone)]
struct RunLocalIdentity {
    shown: String,
    reading: uuid::Uuid,
}

impl std::fmt::Display for RunLocalIdentity {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}|unidentified|{}", self.shown, self.reading)
    }
}

/// Why a recording's identity could not be read.
#[derive(Debug, thiserror::Error)]
pub enum AudioIdentityError {
    /// The file could not be read, or its path or metadata resolved.
    #[error("could not read {path}: {source}")]
    Unreadable {
        /// The path as given.
        path: String,
        /// The filesystem's account.
        source: std::io::Error,
    },
    /// The recording could not be identified as preparation would identify
    /// it (inspection only).
    #[error("could not identify {path}: {source}")]
    Unidentifiable {
        /// The path as given.
        path: String,
        /// Preparation's account.
        source: crate::ensure_wav::EnsureWavError,
    },
    /// The modification time is earlier than 1970.
    #[error("the modification time of {0} is before 1970")]
    BeforeEpoch(String),
    /// The resolved path is not UTF-8, so it cannot be part of a key.
    #[error("the resolved path of {0} is not UTF-8")]
    NonUtf8Path(String),
}

/// A recording's identity for counting recordings (two transcripts of one
/// recording count it once). No key formula takes one, so it cannot key a
/// cache row around [`RecordingIdentity::keys`].
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct RecordingId(String);

impl std::fmt::Display for RecordingId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

/// What the runner could establish about a prepared recording, decided once
/// when its media is resolved.
///
/// A recording whose bytes cannot be read is still aligned, but reads and
/// writes no cache row: a key built from its path alone would match every
/// earlier version of the file and replay its results.
///
/// The state is private and [`Self::read`] (or, for inspection,
/// [`Self::inspect`]) is the only constructor outside tests, so a stable
/// identity exists only for a recording whose content was actually hashed;
/// the cache handle ([`crate::fa::RecordingCache`]) opens only for one.
#[derive(Debug, Clone)]
pub struct RecordingIdentity(IdentityState);

#[derive(Debug, Clone)]
enum IdentityState {
    Stable {
        /// What every key is built from.
        content: ContentDigest,
        /// The pre-2026-12-04 identity, when it was read and did not change
        /// while the content was hashed; rows stored under it are carried
        /// forward on a miss.
        carried: Option<MetadataIdentity>,
    },
    Unidentified {
        run_local: RunLocalIdentity,
        why: Arc<AudioIdentityError>,
    },
}

/// A borrowed view of a [`RecordingIdentity`]'s state. It cannot be turned
/// back into an identity, so matching on it grants nothing.
#[derive(Debug, Clone, Copy)]
pub enum RecordingIdentityView<'a> {
    /// The recording's content was hashed into this digest.
    Stable(&'a ContentDigest),
    /// The recording could not be read, for this reason.
    Unidentified(&'a AudioIdentityError),
}

impl RecordingIdentity {
    /// Identify a prepared recording for a run.
    ///
    /// The metadata identity is read before and after the content is hashed
    /// and carried only if both readings agree: a file rewritten during the
    /// hash may have rows under either version's metadata, and carrying the
    /// wrong one would replay another version's results under this digest.
    pub async fn read(media: &crate::ensure_wav::MeasuredAudio) -> Self {
        let path = media.path();
        let content = async {
            media
                .content_digest()
                .await
                .map_err(|source| AudioIdentityError::Unreadable {
                    path: path.display().to_string(),
                    source,
                })
        };
        Self::settle(path, content).await
    }

    /// Identify `source` as a run's preparation would, without converting
    /// it: for `cache inspect-utr`, which must read what a run keys by and
    /// write nothing.
    pub(crate) async fn inspect(source: &Path) -> Self {
        match crate::ensure_wav::identify_unprepared(source).await {
            Ok(found) => {
                Self::settle(&found.prepared_path, std::future::ready(Ok(found.content))).await
            }
            Err(error) => {
                let why = AudioIdentityError::Unidentifiable {
                    path: source.display().to_string(),
                    source: error,
                };
                Self::settle(source, std::future::ready(Err(why))).await
            }
        }
    }

    /// The one place a stable identity is made: `content` hashed, and the
    /// metadata of `path` (where an earlier build would have read it) carried
    /// when it held still across the hash.
    async fn settle(
        path: &Path,
        content: impl std::future::Future<Output = Result<ContentDigest, AudioIdentityError>>,
    ) -> Self {
        let before = MetadataIdentity::read(path).await;
        let content = match content.await {
            Ok(content) => content,
            Err(why) => {
                return Self(IdentityState::Unidentified {
                    run_local: RunLocalIdentity {
                        shown: path.display().to_string(),
                        reading: uuid::Uuid::new_v4(),
                    },
                    why: Arc::new(why),
                });
            }
        };
        let carried = match (before, MetadataIdentity::read(path).await) {
            (Ok(before), Ok(after)) if before == after => Some(before),
            (Ok(_), Ok(_)) => {
                tracing::debug!(path = %path.display(),
                    "recording changed while it was hashed; earlier cache rows are not carried");
                None
            }
            (Err(why), _) | (_, Err(why)) => {
                tracing::debug!(path = %path.display(), %why,
                    "metadata identity unreadable; earlier cache rows are not carried");
                None
            }
        };
        Self(IdentityState::Stable { content, carried })
    }

    /// A stable identity for a test that needs the cache opened. It carries
    /// nothing, as a recording first read after 2026-12-04 does.
    #[cfg(test)]
    pub(crate) fn stable_for_tests() -> Self {
        Self(IdentityState::Stable {
            content: ContentDigest::for_tests("stable"),
            carried: None,
        })
    }

    /// A stable identity whose recording also has rows under an earlier
    /// identity, for a test of carrying them forward.
    #[cfg(test)]
    pub(crate) fn carrying_for_tests(content: &str, carried_path: &str) -> Self {
        Self(IdentityState::Stable {
            content: ContentDigest::for_tests(content),
            carried: Some(MetadataIdentity::for_tests(carried_path, 1, 2)),
        })
    }

    /// The identity an earlier build keyed the recording of
    /// [`Self::carrying_for_tests`] by: its metadata spelling as the whole
    /// identity, for a test that stores a row as that build did.
    #[cfg(test)]
    pub(crate) fn earlier_build_for_tests(carried_path: &str) -> Self {
        Self(IdentityState::Stable {
            content: ContentDigest::spelled_for_tests(
                MetadataIdentity::for_tests(carried_path, 1, 2).to_string(),
            ),
            carried: None,
        })
    }

    /// Which state this identity is in.
    #[must_use]
    pub fn view(&self) -> RecordingIdentityView<'_> {
        match &self.0 {
            IdentityState::Stable { content, .. } => RecordingIdentityView::Stable(content),
            IdentityState::Unidentified { why, .. } => RecordingIdentityView::Unidentified(why),
        }
    }

    /// This recording, for counting recordings and for display.
    #[must_use]
    pub fn recording_id(&self) -> RecordingId {
        RecordingId(match &self.0 {
            IdentityState::Stable { content, .. } => content.to_string(),
            IdentityState::Unidentified { run_local, .. } => run_local.to_string(),
        })
    }

    /// The key of timing recovery's whole-recording request. The one builder
    /// the pass, the paid-work count and `cache inspect-utr` share, so the
    /// three cannot spell the key differently.
    #[must_use]
    pub fn utr_whole_key(&self, engine: &crate::options::UtrEngine, lang: &str) -> RecordingKey {
        self.keys(|audio| crate::chat_ops::fa::utr_asr_cache_key(audio, engine, lang))
    }

    /// The key of timing recovery's request for one untimed window, shared as
    /// [`Self::utr_whole_key`] is.
    #[must_use]
    pub fn utr_window_key(
        &self,
        engine: &crate::options::UtrEngine,
        window: &crate::chat_ops::fa::coordinates::FaWindow,
        lang: &str,
    ) -> RecordingKey {
        self.keys(|audio| {
            crate::chat_ops::fa::utr_asr_segment_cache_key(
                audio,
                engine,
                window.audio_start().get(),
                window.end().get(),
                lang,
            )
        })
    }

    /// One request's key under this recording's identity, and the same
    /// request's key under the earlier metadata identity when there is one.
    ///
    /// `formula` is the request's key formula with everything but the
    /// recording already bound; applying the one formula to both identities
    /// is what makes the carried key the same request.
    #[must_use]
    pub fn keys(&self, formula: impl Fn(AudioIdentity<'_>) -> CacheKey) -> RecordingKey {
        match &self.0 {
            IdentityState::Stable { content, carried } => RecordingKey {
                current: formula(AudioIdentity(IdentityForm::Content(content))),
                carried: carried
                    .as_ref()
                    .map(|metadata| formula(AudioIdentity(IdentityForm::Metadata(metadata)))),
            },
            IdentityState::Unidentified { run_local, .. } => RecordingKey {
                current: formula(AudioIdentity(IdentityForm::RunLocal(run_local))),
                carried: None,
            },
        }
    }
}

/// One request's cache key, and the key the same request had under the
/// recording's earlier metadata identity.
///
/// Made only by [`RecordingIdentity::keys`]. Rows are read and written under
/// [`Self::current`]; [`Self::carried`] is read only when the current key has
/// no row, and what it finds is written forward under the current key.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct RecordingKey {
    current: CacheKey,
    carried: Option<CacheKey>,
}

impl RecordingKey {
    /// The key rows are read and written under.
    #[must_use]
    pub const fn current(&self) -> &CacheKey {
        &self.current
    }

    /// The same request under the earlier identity, paired with the current
    /// key it is carried to; `None` when there is no earlier identity.
    #[must_use]
    pub fn carried(&self) -> Option<CarriedKey<'_>> {
        self.carried.as_ref().map(|stored| CarriedKey {
            stored,
            current: &self.current,
        })
    }

    /// The key rows are read and written under, owned.
    #[must_use]
    pub fn into_current(self) -> CacheKey {
        self.current
    }
}

/// A row's key under the earlier identity and the key it is carried to: one
/// request under two identities. Only [`RecordingKey::carried`] makes one, so
/// a decoder given one can admit a row against [`Self::stored`] and re-file it
/// under [`Self::current`] without being able to pair two unrelated requests.
#[derive(Debug, Clone, Copy)]
pub struct CarriedKey<'a> {
    stored: &'a CacheKey,
    current: &'a CacheKey,
}

impl<'a> CarriedKey<'a> {
    /// The key the row was stored under.
    #[must_use]
    pub const fn stored(&self) -> &'a CacheKey {
        self.stored
    }

    /// The key the row is carried to.
    #[must_use]
    pub const fn current(&self) -> &'a CacheKey {
        self.current
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Identify the native recording at `path` as a run would.
    async fn identify(path: &Path) -> RecordingIdentity {
        RecordingIdentity::read(&crate::ensure_wav::MeasuredAudio::unmeasurable_fixture(
            path,
        ))
        .await
    }

    /// Guards: A copy of a recording at another path shares its identity, a
    /// recording whose bytes change does not, and the metadata identity a
    /// row stored before 2026-12-04 was keyed by is carried alongside.
    /// Kind: boundary
    /// Not a type: Whether two files hold the same bytes, and what a
    /// filesystem reports for a path, are facts about the filesystem.
    /// State: A private temporary directory holding a recording, its copy and
    /// an edited copy.
    /// Concurrency: Each of the three files is hashed by its own awaited
    /// read, in sequence, inside a directory no other test can name.
    #[tokio::test]
    async fn copies_share_an_identity_and_edits_do_not() {
        let directory = tempfile::tempdir().expect("temporary media directory");
        let original = directory.path().join("audio.wav");
        let copy = directory.path().join("moved").join("audio.wav");
        let edited = directory.path().join("edited.wav");
        std::fs::write(&original, b"recording bytes").expect("write recording");
        std::fs::create_dir(directory.path().join("moved")).expect("copy directory");
        std::fs::copy(&original, &copy).expect("copy recording");
        std::fs::write(&edited, b"recording bytez").expect("write edited recording");

        let original = identify(&original).await;
        let copy = identify(&copy).await;
        let edited = identify(&edited).await;

        assert_eq!(
            original.recording_id(),
            copy.recording_id(),
            "a copy is the same recording"
        );
        assert_ne!(
            original.recording_id(),
            edited.recording_id(),
            "edited bytes are a new recording"
        );
        let IdentityState::Stable {
            carried: Some(metadata),
            ..
        } = &original.0
        else {
            panic!("a readable recording carries its metadata identity: {original:?}");
        };
        assert!(
            metadata
                .to_string()
                .ends_with(&format!("|{}", b"recording bytes".len())),
            "the carried identity is the pre-2026-12-04 path|mtime|size form: {metadata}"
        );
    }

    /// Guards: A recording that cannot be read gets a run-local identity,
    /// carries nothing, and two readings of it never share a key.
    /// Kind: boundary
    /// Not a type: Whether a path can be read is a filesystem fact.
    /// State: A private temporary directory with no file at the path.
    /// Concurrency: Two sequential awaited readings of one absent path; each
    /// draws its own random run-local identity.
    #[tokio::test]
    async fn an_unreadable_recording_keys_only_its_own_run() {
        let directory = tempfile::tempdir().expect("temporary media directory");
        let absent = directory.path().join("absent.wav");
        let first = identify(&absent).await;
        let second = identify(&absent).await;
        assert!(matches!(
            first.view(),
            RecordingIdentityView::Unidentified(_)
        ));
        let formula = |identity: AudioIdentity<'_>| CacheKey::from_content(&identity.to_string());
        let first = first.keys(formula);
        assert!(first.carried().is_none());
        assert_ne!(first.current(), second.keys(formula).current());
    }
}
