//! The paid-work pre-pass: before any file of a paid job starts, count what
//! the job will send to hosted services and publish it as the job's
//! [`PaidWorkNotice`].
//!
//! Each count reads the job's dispatch plan, never its raw options, so the
//! service it names is the one the run uses:
//!
//! - Timing recovery (`align`, `check-pairing`): the dispatch hands the
//!   pre-pass its per-file preparation ([`UtrFilePrepass`]): the function the
//!   file's task calls itself on a free job (`prepare_align_file`,
//!   `prepare_pairing_file`). Every pending file is prepared (admitted, its
//!   recording found, converted, identified and measured, its timing need
//!   decided). For align, the count reads the same admitted window plan
//!   the initial pass consumes. Each planned key is looked up read only ([`crate::revai::peek_utr_response`],
//!   shared with `cache inspect-utr`). The preparations are handed to the
//!   tasks as [`FileStart::Prepared`], so a task never prepares a paid file
//!   again and cannot send work the count did not see.
//! - Recordings (`transcribe`, `benchmark`, `diarize`): each recording is
//!   counted and its length read from its header.
//! - Translation: each transcript is admitted and routed as the run admits it
//!   ([`crate::execution::text_io::admit_translation`]) and its rendered
//!   characters counted.
//!
//! The pre-pass never writes a cache row, takes no inference lease and makes
//! no provider request. A count it cannot establish is said to be unchecked
//! ([`RecordingBilling::SavedNotChecked`]) rather than reported as zero.

use std::collections::HashMap;
use std::future::Future;

use futures::StreamExt;
use futures::stream::FuturesUnordered;
use tracing::warn;

use crate::api::{
    AudioLength, AudioService, CountingProgress, DurationMs, LanguageCode3, PaidStageNote,
    PaidStageNotes, PaidWorkNotice, RecordingBilling, RecordingsNote, TencentPack, TextNote,
    TranslationService,
};
use crate::cache::{StoredRows, UtrAsrCacheEligibility, UtteranceCache};
use crate::chat_ops::fa::{RecordingIdentityView, RecordingKey};
use crate::model_manifest::TencentEngineSetting;
use crate::options::UtrEngine;
use crate::params::{CachePolicy, UtrCachePolicies};
use crate::runner::DispatchHostContext;
use crate::runner::util::RunnerEventSink;
use crate::spend::{HostedAsr, HostedSpeaker, HostedUtr, Placement};
use crate::store::{PendingJobFile, RunnerJobSnapshot};

use super::fa_pipeline::{AlignPrepared, AlignRecording, AlignRecordingRefusal, ResolvedMedia};
use super::pairing_check::{PairingFile, PairingRefusal};
use super::transcript_input::PrepareWatcher;
use super::utr::{UtrRequestGeometry, UtrSpendRule, utr_cache_eligibility_for};

// ---------------------------------------------------------------------------
// Services: which hosted service a stage names
// ---------------------------------------------------------------------------

/// The Tencent resource pack a job's requests draw on: the account's engine.
/// Whether that engine recognizes a file's language is a separate, per-file
/// question ([`LanguageTerms`]).
fn tencent_pack(setting: &TencentEngineSetting) -> TencentPack {
    match setting {
        TencentEngineSetting::Chosen(engine) => TencentPack::Engine { engine: *engine },
        // Every Tencent request of the job is refused before it is sent.
        TencentEngineSetting::Unset | TencentEngineSetting::Unusable(_) => {
            TencentPack::NotConfigured
        }
    }
}

fn asr_service(asr: HostedAsr, tencent: &TencentEngineSetting) -> AudioService {
    match asr {
        HostedAsr::RevAi => AudioService::RevAi,
        HostedAsr::Tencent => AudioService::Tencent {
            pack: tencent_pack(tencent),
        },
        HostedAsr::Aliyun => AudioService::Aliyun,
    }
}

// ---------------------------------------------------------------------------
// Bounded concurrency and progress
// ---------------------------------------------------------------------------

/// Files examined at once by every pre-pass. Each examination is file I/O
/// (a read, a parse, a media conversion or an `ffprobe` of a header), not
/// model work, so the bound is its own and not the job's worker count.
const EXAMINED_AT_ONCE: usize = 8;

/// One future per item of `items`, started by `start`, at most `limit` in
/// flight, yielded as each completes. The one bounded loop of the
/// pre-passes.
///
/// The items' lifetime `'f` is a parameter of the type, not of `start`: a
/// closure taking `&'f T` for this one `'f` keeps the job's future `Send`,
/// where the same closure inferred over any lifetime (as `.map(..)` over an
/// iterator would infer it) makes the runner's spawned future fail `Send`.
struct Bounded<'f, T, F, Fut> {
    waiting: std::iter::Enumerate<std::slice::Iter<'f, T>>,
    start: F,
    in_flight: FuturesUnordered<Fut>,
    limit: usize,
}

impl<'f, T, F, Fut> Bounded<'f, T, F, Fut>
where
    F: FnMut(usize, &'f T) -> Fut,
    Fut: Future,
{
    fn new(items: &'f [T], limit: usize, start: F) -> Self {
        Self {
            waiting: items.iter().enumerate(),
            start,
            in_flight: FuturesUnordered::new(),
            limit: limit.max(1),
        }
    }

    /// The next completed output; `None` once every future has completed.
    async fn next(&mut self) -> Option<Fut::Output> {
        while self.in_flight.len() < self.limit {
            match self.waiting.next() {
                Some((position, item)) => self.in_flight.push((self.start)(position, item)),
                None => break,
            }
        }
        self.in_flight.next().await
    }
}

/// Counting progress, published through the job's status as
/// [`PaidWorkNotice::Counting`] so a long pre-pass is not silent. Owned by
/// the one loop that consumes examined files: no shared counter. Writes are
/// throttled, since each is a store update the clients poll.
struct CountingReporter<'a> {
    sink: &'a dyn RunnerEventSink,
    progress: CountingProgress,
    last_published: Option<tokio::time::Instant>,
}

impl<'a> CountingReporter<'a> {
    /// Shortest gap between two progress writes.
    const EVERY: std::time::Duration = std::time::Duration::from_millis(250);

    /// Announce the count, with nothing examined yet. A job with no pending
    /// file announces nothing until its notes: there is no progress to show.
    async fn start(sink: &'a dyn RunnerEventSink, files: &[PendingJobFile]) -> Self {
        let mut reporter = Self {
            sink,
            progress: CountingProgress {
                examined: 0,
                // A slice length always fits in 64 bits.
                files: files.len() as u64,
            },
            last_published: None,
        };
        match files.is_empty() {
            true => {}
            false => reporter.publish().await,
        }
        reporter
    }

    /// One more file examined; published when the last write is old enough.
    async fn examined_one(&mut self) {
        self.progress.examined = self.progress.examined.saturating_add(1);
        let due = match self.last_published {
            None => true,
            Some(at) => at.elapsed() >= Self::EVERY,
        };
        if due {
            self.publish().await;
        }
    }

    async fn publish(&mut self) {
        self.sink
            .record_paid_work(PaidWorkNotice::Counting(self.progress))
            .await;
        self.last_published = Some(tokio::time::Instant::now());
    }

    /// The counted notes replace the progress.
    async fn finish(self, notes: PaidStageNotes) {
        self.sink
            .record_paid_work(PaidWorkNotice::Counted { stages: notes })
            .await;
    }
}

// ---------------------------------------------------------------------------
// What each file's task starts from
// ---------------------------------------------------------------------------

/// What one file's task starts from.
pub(super) enum FileStart<P> {
    /// A free job: the task prepares the file itself.
    Unprepared,
    /// A paid job: prepared by the pre-pass that counted it. The task
    /// continues from here and prepares nothing again.
    Prepared(P),
    /// The paid pre-pass was cut short by cancellation: the task ends as
    /// cancelled and sends nothing the count did not see.
    Cancelled,
}

/// What every file of one job starts from.
pub(super) enum FileStarts<P> {
    /// A free job: every task prepares its own file.
    Free,
    /// A paid job: one preparation per pending file, in pending order. Built
    /// only by [`count_timing_recovery`], which prepares every file before it
    /// returns this.
    Prepared(Vec<P>),
    /// The paid pre-pass was cancelled before it prepared every file.
    Cancelled,
}

impl<P: Send> FileStarts<P> {
    /// Each pending file with what its task starts from.
    pub(super) fn with_files<'f>(
        self,
        files: &'f [PendingJobFile],
    ) -> Box<dyn Iterator<Item = (&'f PendingJobFile, FileStart<P>)> + Send + 'f>
    where
        P: 'f,
    {
        match self {
            Self::Free => Box::new(files.iter().map(|file| (file, FileStart::Unprepared))),
            Self::Prepared(prepared) => Box::new(
                files
                    .iter()
                    .zip(prepared.into_iter().map(FileStart::Prepared)),
            ),
            Self::Cancelled => Box::new(files.iter().map(|file| (file, FileStart::Cancelled))),
        }
    }
}

// ---------------------------------------------------------------------------
// Timing recovery: what one recording's pass would request
// ---------------------------------------------------------------------------

/// One recording's planned timing-recovery requests, before any saved row is
/// consulted.
pub(super) enum UtrRequests {
    /// The recording has no cache identity: the pass reads and stores
    /// nothing, so every request is sent. Its length is what is sent.
    Unkeyed { length: DurationMs, in_part: InPart },
    /// One whole-recording request under this key.
    Whole {
        key: RecordingKey,
        length: DurationMs,
    },
    /// One request per untimed window; never empty.
    Windows(Vec<PlannedWindow>),
}

/// Whether a recording is sent whole or only in its untimed stretches.
#[derive(Clone, Copy)]
pub(super) enum InPart {
    Whole,
    UntimedStretches,
}

/// One untimed window's key and length.
pub(super) struct PlannedWindow {
    key: RecordingKey,
    length: DurationMs,
}

/// What the pre-pass found for one file.
pub(super) enum UtrExamination {
    /// The file never reaches the stage: refused before it, every utterance
    /// already timed, or a route that reads no recording.
    NotReached,
    /// The file would reach the stage, but its recording cannot be sent: not
    /// found, not convertible, of unmeasurable length, or with no identity
    /// under a required cache. The file fails before any request.
    Unavailable,
    /// The stage will request these, in this language.
    Reaches {
        lang: LanguageCode3,
        requests: UtrRequests,
    },
}

/// The paid view of the prepared geometry, keyed against its recording.
fn examine_utr_requests(
    media: &ResolvedMedia,
    engine: &UtrEngine,
    lang: &LanguageCode3,
    geometry: UtrRequestGeometry<'_>,
) -> UtrExamination {
    let identity = media.identity();
    let window_length =
        |window: &crate::chat_ops::fa::coordinates::FaWindow| DurationMs(window.len().0);
    let requests = match (identity.view(), geometry) {
        (RecordingIdentityView::Unidentified(_), UtrRequestGeometry::Whole(recording)) => {
            UtrRequests::Unkeyed {
                length: DurationMs(recording.duration().get()),
                in_part: InPart::Whole,
            }
        }
        (RecordingIdentityView::Stable(_), UtrRequestGeometry::Whole(recording)) => {
            UtrRequests::Whole {
                key: identity.utr_whole_key(engine, lang),
                length: DurationMs(recording.duration().get()),
            }
        }
        (RecordingIdentityView::Unidentified(_), UtrRequestGeometry::Windows { first, rest }) => {
            UtrRequests::Unkeyed {
                length: DurationMs(
                    std::iter::once(&first)
                        .chain(rest)
                        .map(|window| window_length(window).0)
                        .sum(),
                ),
                in_part: InPart::UntimedStretches,
            }
        }
        (RecordingIdentityView::Stable(_), UtrRequestGeometry::Windows { first, rest }) => {
            UtrRequests::Windows(
                std::iter::once(&first)
                    .chain(rest)
                    .map(|window| PlannedWindow {
                        key: identity.utr_window_key(engine, window, lang),
                        length: window_length(window),
                    })
                    .collect(),
            )
        }
    };
    UtrExamination::Reaches {
        lang: lang.clone(),
        requests,
    }
}

fn examine_whole_recording(
    media: &ResolvedMedia,
    engine: &UtrEngine,
    lang: &LanguageCode3,
) -> UtrExamination {
    let Ok(recording) = media.context().recording() else {
        return UtrExamination::Unavailable;
    };
    examine_utr_requests(media, engine, lang, UtrRequestGeometry::Whole(recording))
}

// ---------------------------------------------------------------------------
// Timing recovery: the per-file preparations the count reads
// ---------------------------------------------------------------------------

/// One timing-recovery command's per-file preparation, and what the count
/// reads off it. `prepare` is the function the command's task calls on a
/// free job; the count only reads what it returned.
pub(super) trait UtrFilePrepass: Sync {
    /// One file's preparation, handed to its task.
    type Prepared: Send;
    /// Prepare one file.
    fn prepare(&self, file: &PendingJobFile) -> impl Future<Output = Self::Prepared> + Send;
    /// What the stage will request for one prepared file.
    fn examine(&self, prepared: &Self::Prepared) -> UtrExamination;
}

/// `align`'s preparation, as its task runs it.
pub(super) struct AlignPrepass<'a> {
    pub job: &'a RunnerJobSnapshot,
    pub host: &'a DispatchHostContext,
    pub fa_params: crate::params::FaParams,
    /// The engine `--main-bullets` admitted.
    pub engine: &'a UtrEngine,
    pub media_dir: Option<&'a crate::options::AbsoluteMediaRoot>,
}

impl UtrFilePrepass for AlignPrepass<'_> {
    type Prepared = AlignPrepared;

    async fn prepare(&self, file: &PendingJobFile) -> AlignPrepared {
        super::fa_pipeline::prepare_align_file(
            self.job,
            self.host,
            file,
            self.fa_params,
            Some(self.engine),
            self.media_dir,
            PrepareWatcher::Prepass,
        )
        .await
    }

    fn examine(&self, prepared: &AlignPrepared) -> UtrExamination {
        let start = match prepared {
            AlignPrepared::Refused(_) | AlignPrepared::WithoutRecording { .. } => {
                return UtrExamination::NotReached;
            }
            AlignPrepared::NeedsAudio(start) => start,
        };
        match &start.recording {
            Err(AlignRecordingRefusal::Media(_) | AlignRecordingRefusal::Unidentified(_)) => {
                UtrExamination::Unavailable
            }
            Err(AlignRecordingRefusal::UtrLanguage(_)) => UtrExamination::NotReached,
            Ok(recording) => examine_align_recording(recording),
        }
    }
}

fn examine_align_recording(recording: &AlignRecording) -> UtrExamination {
    let Some((media, recovery)) = recording.recovery() else {
        return UtrExamination::NotReached;
    };
    let Some(plan) = recovery.plan() else {
        return UtrExamination::Unavailable;
    };
    examine_utr_requests(media, recovery.engine(), plan.language(), plan.geometry())
}

/// `check-pairing`'s preparation, as its task runs it.
pub(super) struct PairingPrepass<'a> {
    pub job: &'a RunnerJobSnapshot,
    pub host: &'a DispatchHostContext,
    pub engine: &'a UtrEngine,
    pub media_dir: Option<&'a crate::options::AbsoluteMediaRoot>,
}

impl UtrFilePrepass for PairingPrepass<'_> {
    type Prepared = Result<PairingFile, PairingRefusal>;

    async fn prepare(&self, file: &PendingJobFile) -> Self::Prepared {
        super::pairing_check::prepare_pairing_file(
            self.job,
            self.host,
            file,
            self.engine,
            self.media_dir,
            PrepareWatcher::Prepass,
        )
        .await
    }

    fn examine(&self, prepared: &Self::Prepared) -> UtrExamination {
        match prepared {
            Ok(ready) => examine_whole_recording(&ready.media, self.engine, &ready.language),
            Err(PairingRefusal::Transcript(_)) => UtrExamination::NotReached,
            Err(PairingRefusal::Media(_)) => UtrExamination::Unavailable,
        }
    }
}

// ---------------------------------------------------------------------------
// Timing recovery: looking saved rows up and tallying
// ---------------------------------------------------------------------------

/// Where saved timing rows are read from, read only. Its state at the end of
/// the count says whether the count could be checked.
enum SavedRows {
    /// An open read-only connection to the cache database.
    Readable(sqlx::SqliteConnection),
    /// This server stores nothing, or its database does not exist yet: no
    /// recording is saved.
    NothingStored,
    /// The database exists but could not be read: what is saved is unknown.
    Unreadable,
}

impl SavedRows {
    async fn open(cache: &UtteranceCache) -> Self {
        match cache.stored_rows() {
            StoredRows::NotStored => Self::NothingStored,
            StoredRows::Sqlite(path) => match tokio::fs::try_exists(&path).await {
                Ok(false) => Self::NothingStored,
                Ok(true) => match crate::revai::open_read_only_cache(&path).await {
                    Ok(connection) => Self::Readable(connection),
                    Err(error) => {
                        warn!(path = %path.display(), %error, "Paid-work count could not open the cache read only");
                        Self::Unreadable
                    }
                },
                Err(error) => {
                    warn!(path = %path.display(), %error, "Paid-work count could not see the cache");
                    Self::Unreadable
                }
            },
        }
    }

    /// Whether `key` holds a row the run would replay under `eligibility`.
    /// Once the database cannot be read, nothing more is known to be saved
    /// and the store stays [`Self::Unreadable`], which the note reports.
    async fn holds(&mut self, key: &RecordingKey, eligibility: &UtrAsrCacheEligibility) -> bool {
        let namespace = match eligibility {
            // A floating plan reads nothing: the request is sent.
            UtrAsrCacheEligibility::Floating => return false,
            UtrAsrCacheEligibility::Pinned(namespace) => namespace,
        };
        match self {
            Self::NothingStored | Self::Unreadable => false,
            Self::Readable(connection) => {
                match crate::revai::peek_utr_response(connection, key, namespace).await {
                    Ok((_, crate::revai::InspectedEvidence::DerivedReplayable)) => true,
                    // Missing, in another namespace, or unparseable: the run
                    // replays none of them.
                    Ok((
                        _,
                        crate::revai::InspectedEvidence::Missing
                        | crate::revai::InspectedEvidence::NamespaceMismatch { .. }
                        | crate::revai::InspectedEvidence::Refused { .. }
                        | crate::revai::InspectedEvidence::Replayable { .. },
                    )) => false,
                    Err(error) => {
                        warn!(%error, "Paid-work count could not read the cache; saved results are unchecked");
                        *self = Self::Unreadable;
                        false
                    }
                }
            }
        }
    }
}

/// How a timing-recovery stage is counted, from the run's spend rule
/// ([`UtrSpendRule`]). Each variant holds only the counts it can know.
enum UtrTally {
    /// Saved timing rows are looked up: each recording is sent or saved.
    Peeked {
        /// What a lookup settles.
        reach: PeekReach,
        rows: SavedRows,
        /// Recordings sent whole, and sent only in untimed stretches.
        whole: u32,
        in_part: u32,
        saved: u32,
        /// The audio that will be sent.
        sent_audio: AudioLength,
        /// The audio of every planned request, saved or not, reported if
        /// the store becomes unreadable.
        planned_audio: AudioLength,
    },
    /// Nothing is looked up.
    Unpeeked {
        why: Unpeeked,
        recordings: u32,
        audio: AudioLength,
    },
}

impl UtrTally {
    /// A tally that looks saved rows up, with the store opened first.
    async fn peeked(reach: PeekReach, cache: &UtteranceCache) -> Self {
        Self::Peeked {
            reach,
            rows: SavedRows::open(cache).await,
            whole: 0,
            in_part: 0,
            saved: 0,
            sent_audio: AudioLength::NONE,
            planned_audio: AudioLength::NONE,
        }
    }

    /// A tally that looks nothing up.
    const fn unpeeked(why: Unpeeked) -> Self {
        Self::Unpeeked {
            why,
            recordings: 0,
            audio: AudioLength::NONE,
        }
    }
}

/// What a lookup of the timing rows settles.
#[derive(Clone, Copy)]
enum PeekReach {
    /// A missing row is requested: the peek settles each recording.
    Complete,
    /// Rev.AI: a missing timing row may still be rebuilt from Rev.AI's stored
    /// transcript, which this pre-pass does not look up.
    TimingRowsOnly,
}

/// Why nothing is looked up.
#[derive(Clone, Copy)]
enum Unpeeked {
    /// The run refreshes every timing row: every recording is sent.
    Bypassed,
    /// Rev.AI with rows refreshed: a stored transcript, not looked up here,
    /// may still spare a request.
    TranscriptsNotChecked,
    /// The run replays saved results only: nothing is sent.
    ReplayOnly,
}

/// Whether one language's requests are sent, and under which namespace.
enum LanguageTerms {
    /// The account's Tencent engine does not recognize the language: every
    /// request is refused before it is sent ([`TencentEngineSetting::engine_for`],
    /// the run's own check when it pins the request).
    Refused,
    /// Sent, and looked up under this eligibility.
    Sent(UtrAsrCacheEligibility),
}

/// One timing-recovery stage's running count.
struct UtrStageCount<'a> {
    engine: &'a UtrEngine,
    service: HostedUtr,
    tencent: &'a TencentEngineSetting,
    /// Decided once per language, not per file.
    terms: HashMap<LanguageCode3, LanguageTerms>,
    unavailable: u32,
    tally: UtrTally,
}

impl<'a> UtrStageCount<'a> {
    /// Start a stage's count, opening the saved rows when the run's spend
    /// rule looks them up.
    async fn open(
        cache: &UtteranceCache,
        tencent: &'a TencentEngineSetting,
        policies: UtrCachePolicies,
        engine: &'a UtrEngine,
        service: HostedUtr,
    ) -> Self {
        let tally = match UtrSpendRule::of(policies, engine) {
            UtrSpendRule::RequestMissing => UtrTally::peeked(PeekReach::Complete, cache).await,
            UtrSpendRule::RequestMissingUnlessTranscriptStored => {
                UtrTally::peeked(PeekReach::TimingRowsOnly, cache).await
            }
            UtrSpendRule::RequestAll => UtrTally::unpeeked(Unpeeked::Bypassed),
            UtrSpendRule::RequestUnlessTranscriptStored => {
                UtrTally::unpeeked(Unpeeked::TranscriptsNotChecked)
            }
            UtrSpendRule::ReplayOnly => UtrTally::unpeeked(Unpeeked::ReplayOnly),
        };
        Self {
            engine,
            service,
            tencent,
            terms: HashMap::new(),
            unavailable: 0,
            tally,
        }
    }

    /// The terms of `lang`, decided on first sight. Takes the memo alone,
    /// so the tally stays free to borrow beside it.
    fn terms<'m>(
        memo: &'m mut HashMap<LanguageCode3, LanguageTerms>,
        engine: &UtrEngine,
        service: HostedUtr,
        tencent: &TencentEngineSetting,
        lang: &LanguageCode3,
    ) -> &'m LanguageTerms {
        memo.entry(lang.clone()).or_insert_with(|| {
            let refused = match service {
                HostedUtr::Tencent => tencent.engine_for(lang).is_err(),
                HostedUtr::RevAi => false,
            };
            match refused {
                true => LanguageTerms::Refused,
                false => LanguageTerms::Sent(utr_cache_eligibility_for(
                    engine,
                    lang,
                    tencent,
                    "paid-work count",
                )),
            }
        })
    }

    /// Count one examined file.
    async fn add(&mut self, examination: UtrExamination) {
        let (lang, requests) = match examination {
            UtrExamination::NotReached => return,
            UtrExamination::Unavailable => {
                self.unavailable = self.unavailable.saturating_add(1);
                return;
            }
            UtrExamination::Reaches { lang, requests } => (lang, requests),
        };
        let eligibility = match Self::terms(
            &mut self.terms,
            self.engine,
            self.service,
            self.tencent,
            &lang,
        ) {
            LanguageTerms::Refused => return,
            LanguageTerms::Sent(eligibility) => eligibility,
        };
        match &mut self.tally {
            UtrTally::Unpeeked {
                recordings, audio, ..
            } => {
                *recordings = recordings.saturating_add(1);
                audio.add_measured(requests.planned_length());
            }
            UtrTally::Peeked {
                rows,
                whole,
                in_part,
                saved,
                sent_audio,
                planned_audio,
                ..
            } => {
                planned_audio.add_measured(requests.planned_length());
                let (missing, part) = match requests {
                    UtrRequests::Unkeyed { length, in_part } => (length, in_part),
                    UtrRequests::Whole { key, length } => {
                        match rows.holds(&key, eligibility).await {
                            true => (DurationMs(0), InPart::Whole),
                            false => (length, InPart::Whole),
                        }
                    }
                    UtrRequests::Windows(windows) => {
                        let mut missing = 0_u64;
                        for window in &windows {
                            if !rows.holds(&window.key, eligibility).await {
                                missing = missing.saturating_add(window.length.0);
                            }
                        }
                        (DurationMs(missing), InPart::UntimedStretches)
                    }
                };
                // A recording costs nothing only if every request it makes
                // is saved; otherwise only its missing requests' audio is
                // sent.
                match (missing.0, part) {
                    (0, InPart::Whole | InPart::UntimedStretches) => {
                        *saved = saved.saturating_add(1);
                    }
                    (_, InPart::Whole) => {
                        *whole = whole.saturating_add(1);
                        sent_audio.add_measured(missing);
                    }
                    (_, InPart::UntimedStretches) => {
                        *in_part = in_part.saturating_add(1);
                        sent_audio.add_measured(missing);
                    }
                }
            }
        }
    }

    /// The note this count supports, and no more.
    fn into_note(self) -> RecordingsNote {
        let billing = match self.tally {
            UtrTally::Unpeeked {
                why: Unpeeked::ReplayOnly,
                recordings,
                ..
            } => RecordingBilling::ReplayOnly { recordings },
            UtrTally::Unpeeked {
                why: Unpeeked::Bypassed,
                recordings,
                audio,
            } => RecordingBilling::CacheBypassed { recordings, audio },
            UtrTally::Unpeeked {
                why: Unpeeked::TranscriptsNotChecked,
                recordings,
                audio,
            } => RecordingBilling::SavedNotChecked { recordings, audio },
            // A lookup failed: what is saved is unknown, so say so.
            UtrTally::Peeked {
                rows: SavedRows::Unreadable,
                whole,
                in_part,
                saved,
                planned_audio,
                ..
            } => RecordingBilling::SavedNotChecked {
                recordings: whole.saturating_add(in_part).saturating_add(saved),
                audio: planned_audio,
            },
            UtrTally::Peeked {
                reach: PeekReach::Complete,
                rows: SavedRows::Readable(_) | SavedRows::NothingStored,
                whole,
                in_part,
                saved,
                sent_audio,
                ..
            } => RecordingBilling::Checked {
                whole,
                in_part,
                saved,
                sent_audio,
            },
            UtrTally::Peeked {
                reach: PeekReach::TimingRowsOnly,
                rows: SavedRows::Readable(_) | SavedRows::NothingStored,
                whole,
                in_part,
                saved,
                sent_audio,
                ..
            } => RecordingBilling::TimingRowsChecked {
                up_to: whole.saturating_add(in_part),
                saved,
                audio: sent_audio,
            },
        };
        RecordingsNote {
            billing,
            unavailable: self.unavailable,
        }
    }
}

impl UtrRequests {
    /// The audio of every request the recording makes, saved or not.
    fn planned_length(&self) -> DurationMs {
        match self {
            Self::Unkeyed { length, .. } | Self::Whole { length, .. } => *length,
            Self::Windows(windows) => {
                DurationMs(windows.iter().map(|window| window.length.0).sum())
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Timing recovery: the align and pairing pre-pass
// ---------------------------------------------------------------------------

/// What a timing-recovery pre-pass needs from its dispatch: the engine its
/// plan admitted and the hosted service that engine is.
pub(super) struct UtrPrepass<'a> {
    pub job: &'a RunnerJobSnapshot,
    pub sink: &'a dyn RunnerEventSink,
    pub cache: &'a UtteranceCache,
    pub tencent: &'a TencentEngineSetting,
    pub policies: UtrCachePolicies,
    pub engine: &'a UtrEngine,
    pub service: HostedUtr,
}

/// Prepare every pending file with `command`, at most
/// [`EXAMINED_AT_ONCE`] at a time, count what the stage will send as each
/// completes, record the notice, and return the preparations for the tasks.
pub(super) async fn count_timing_recovery<C: UtrFilePrepass>(
    prepass: UtrPrepass<'_>,
    command: C,
) -> FileStarts<C::Prepared> {
    let job = prepass.job;
    let mut reporter = CountingReporter::start(prepass.sink, &job.pending_files).await;
    let mut stage = UtrStageCount::open(
        prepass.cache,
        prepass.tencent,
        prepass.policies,
        prepass.engine,
        prepass.service,
    )
    .await;
    let mut prepared = Vec::with_capacity(job.pending_files.len());
    let command = &command;
    let mut examined = Bounded::new(&job.pending_files, EXAMINED_AT_ONCE, |position, file| {
        prepare_at(command, position, file)
    });
    while let Some((position, file)) = examined.next().await {
        if job.cancel_token.is_cancelled() {
            // The run is ending: announce nothing, and start no file.
            return FileStarts::Cancelled;
        }
        stage.add(command.examine(&file)).await;
        prepared.push((position, file));
        reporter.examined_one().await;
    }
    drop(examined);
    reporter
        .finish(PaidStageNotes::one(PaidStageNote::Audio {
            service: asr_service(prepass.service.into(), prepass.tencent),
            recordings: stage.into_note(),
        }))
        .await;
    // Completed out of order; handed to the tasks in pending order.
    prepared.sort_by_key(|(position, _)| *position);
    FileStarts::Prepared(prepared.into_iter().map(|(_, file)| file).collect())
}

/// One file's preparation, tagged with its pending position.
async fn prepare_at<C: UtrFilePrepass>(
    command: &C,
    position: usize,
    file: &PendingJobFile,
) -> (usize, C::Prepared) {
    (position, command.prepare(file).await)
}

// ---------------------------------------------------------------------------
// The job-level entry
// ---------------------------------------------------------------------------

/// What a job-level command sends to paid services, read from its plan.
pub(crate) enum JobLevelPaidWork {
    /// Every engine the plan runs is local, or the command has no paid stage.
    Nothing,
    /// Recordings sent whole to hosted recognition, diarization or both.
    Recordings(RecordingStages),
    /// Utterance text sent to a hosted translator.
    Translation(TranslationService),
}

/// The paid stages of a recording job: at least one.
pub(crate) enum RecordingStages {
    Recognition(RecognitionStage),
    Speakers(SpeakerStage),
    Both(RecognitionStage, SpeakerStage),
}

/// A hosted recognizer, with the saved-result policy only Rev.AI has.
pub(crate) enum RecognitionStage {
    /// Rev.AI keeps its transcripts, under this policy.
    RevAi { saved: CachePolicy },
    /// Tencent recognition: results are not saved.
    Tencent,
    /// Aliyun recognition: results are not saved.
    Aliyun,
}

/// pyannoteAI diarization, whose results are saved under this policy.
pub(crate) struct SpeakerStage {
    saved: CachePolicy,
}

impl JobLevelPaidWork {
    /// A transcribe or benchmark plan: its admitted recognizer, and its
    /// dedicated diarizer when one runs.
    pub(crate) fn of_transcription(options: &crate::transcribe::TranscribeOptions) -> Self {
        let recognition = match HostedAsr::of_backend(options.plan.asr().backend()) {
            Placement::Local => None,
            Placement::Hosted(HostedAsr::RevAi) => Some(RecognitionStage::RevAi {
                saved: options.cache_policies.rev_asr,
            }),
            Placement::Hosted(HostedAsr::Tencent) => Some(RecognitionStage::Tencent),
            Placement::Hosted(HostedAsr::Aliyun) => Some(RecognitionStage::Aliyun),
        };
        let speakers = options
            .speakers
            .dedicated()
            .and_then(|backend| Self::speakers(backend, options.cache_policies.speaker));
        match (recognition, speakers) {
            (None, None) => Self::Nothing,
            (Some(asr), None) => Self::Recordings(RecordingStages::Recognition(asr)),
            (None, Some(speakers)) => Self::Recordings(RecordingStages::Speakers(speakers)),
            (Some(asr), Some(speakers)) => Self::Recordings(RecordingStages::Both(asr, speakers)),
        }
    }

    /// A diarize plan: its speaker backend and evidence policy.
    pub(crate) fn of_diarization(
        backend: crate::types::worker_v2::SpeakerBackendV2,
        saved: CachePolicy,
    ) -> Self {
        match Self::speakers(backend, saved) {
            Some(speakers) => Self::Recordings(RecordingStages::Speakers(speakers)),
            None => Self::Nothing,
        }
    }

    /// A translate job, read through the admission its run makes. A job that
    /// admission refuses is refused before any request: nothing is sent.
    pub(crate) fn of_translation(job: &RunnerJobSnapshot) -> Self {
        use crate::execution::text_io::{PreparationMode, TranslationText};
        match TranslationText::admit(job) {
            Ok(mode) => match crate::spend::translation_placement(
                mode.options().effective_translate_engine().worker_backend(),
            ) {
                Placement::Local => Self::Nothing,
                Placement::Hosted(service) => Self::Translation(service),
            },
            Err(_) => Self::Nothing,
        }
    }

    fn speakers(
        backend: crate::types::worker_v2::SpeakerBackendV2,
        saved: CachePolicy,
    ) -> Option<SpeakerStage> {
        match HostedSpeaker::placement(backend) {
            Placement::Local => None,
            Placement::Hosted(HostedSpeaker::PyannoteAi) => Some(SpeakerStage { saved }),
        }
    }
}

/// The pre-pass of a job-level command, run once its worker is ready and
/// before any file starts.
pub(crate) async fn count_job_level_paid_work(
    job: &RunnerJobSnapshot,
    sink: &dyn RunnerEventSink,
    paid: JobLevelPaidWork,
    tencent: &TencentEngineSetting,
) {
    match paid {
        JobLevelPaidWork::Nothing => {}
        JobLevelPaidWork::Recordings(stages) => count_recordings(job, sink, stages, tencent).await,
        JobLevelPaidWork::Translation(service) => count_translation(job, sink, service).await,
    }
}

// ---------------------------------------------------------------------------
// Recordings sent whole: transcribe, benchmark, diarize
// ---------------------------------------------------------------------------

/// What one pending file contributes to a recording count.
enum RecordingCount {
    /// Its length was read from its header.
    Measured(DurationMs),
    /// It will be sent, but its length could not be read here (a transcript
    /// whose recording the run finds, or a header that could not be read).
    Unmeasured,
    /// The file is not there: it fails before any request.
    Missing,
}

/// Count the recordings of a job sent whole, and record the notice.
async fn count_recordings(
    job: &RunnerJobSnapshot,
    sink: &dyn RunnerEventSink,
    stages: RecordingStages,
    tencent: &TencentEngineSetting,
) {
    let mut reporter = CountingReporter::start(sink, &job.pending_files).await;
    let mut audio = AudioLength::NONE;
    let mut recordings = 0_u32;
    let mut missing = 0_u32;
    let mut counted = Bounded::new(&job.pending_files, EXAMINED_AT_ONCE, |_, file| {
        count_one_recording(job, file)
    });
    while let Some(count) = counted.next().await {
        if job.cancel_token.is_cancelled() {
            return;
        }
        match count {
            RecordingCount::Measured(length) => {
                recordings = recordings.saturating_add(1);
                audio.add_measured(length);
            }
            RecordingCount::Unmeasured => {
                recordings = recordings.saturating_add(1);
                audio.add_unmeasured();
            }
            RecordingCount::Missing => missing = missing.saturating_add(1),
        }
        reporter.examined_one().await;
    }
    drop(counted);
    let note = |service: AudioService, billing: RecordingBilling| PaidStageNote::Audio {
        service,
        recordings: RecordingsNote {
            billing,
            unavailable: missing,
        },
    };
    let recognition = |stage: RecognitionStage| match stage {
        RecognitionStage::RevAi { saved } => {
            note(AudioService::RevAi, saved_billing(saved, recordings, audio))
        }
        RecognitionStage::Tencent => note(
            asr_service(HostedAsr::Tencent, tencent),
            RecordingBilling::Uncached { recordings, audio },
        ),
        RecognitionStage::Aliyun => note(
            AudioService::Aliyun,
            RecordingBilling::Uncached { recordings, audio },
        ),
    };
    let speakers = |stage: SpeakerStage| {
        note(
            AudioService::PyannoteAi,
            saved_billing(stage.saved, recordings, audio),
        )
    };
    let notes = match stages {
        RecordingStages::Recognition(asr) => PaidStageNotes::one(recognition(asr)),
        RecordingStages::Speakers(diarizer) => PaidStageNotes::one(speakers(diarizer)),
        RecordingStages::Both(asr, diarizer) => {
            PaidStageNotes::new(recognition(asr), [speakers(diarizer)])
        }
    };
    reporter.finish(notes).await;
}

async fn count_one_recording(job: &RunnerJobSnapshot, file: &PendingJobFile) -> RecordingCount {
    let path = file.input_path(&job.filesystem.staging_dir);
    match tokio::fs::metadata(path.as_path()).await {
        Ok(_) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return RecordingCount::Missing;
        }
        Err(_) => return RecordingCount::Unmeasured,
    }
    match file.kind() {
        // A transcript names its recording; the run finds it by the media
        // search, so its length is not read here.
        crate::store::InputKind::Chat => RecordingCount::Unmeasured,
        crate::store::InputKind::Media => {
            match crate::runner::util::probe_audio_duration(path.as_path()).await {
                Some(duration) => RecordingCount::Measured(duration.length()),
                None => RecordingCount::Unmeasured,
            }
        }
    }
}

/// How a service whose results are saved bills, when the saved results are
/// not looked up before the run (remaining work: a read-only peek of Rev.AI
/// and pyannoteAI evidence).
fn saved_billing(policy: CachePolicy, recordings: u32, audio: AudioLength) -> RecordingBilling {
    match policy {
        CachePolicy::UseCache => RecordingBilling::SavedNotChecked { recordings, audio },
        CachePolicy::SkipCache => RecordingBilling::CacheBypassed { recordings, audio },
        CachePolicy::RequireCache => RecordingBilling::ReplayOnly { recordings },
    }
}

// ---------------------------------------------------------------------------
// Translation
// ---------------------------------------------------------------------------

/// What one transcript contributes to a translation count.
enum TextCount {
    /// Admitted and routed: these characters are sent.
    Billed(u64),
    /// Not read, or refused by the run's admission: nothing is sent.
    Unreadable,
}

/// Count the characters a translate job sends, and record the notice.
async fn count_translation(
    job: &RunnerJobSnapshot,
    sink: &dyn RunnerEventSink,
    service: TranslationService,
) {
    use crate::execution::text_io::{PreparationMode, TranslationText};
    let Ok(mode) = TranslationText::admit(job) else {
        // The run refuses the job with this same admission: nothing is sent.
        return;
    };
    let mut reporter = CountingReporter::start(sink, &job.pending_files).await;
    let mut text = TextNote {
        files: 0,
        characters: 0,
        unreadable: 0,
    };
    let options = mode.options();
    let mut counted = Bounded::new(&job.pending_files, EXAMINED_AT_ONCE, |_, file| {
        count_one_text(job, file, options)
    });
    while let Some(count) = counted.next().await {
        if job.cancel_token.is_cancelled() {
            return;
        }
        match count {
            TextCount::Billed(characters) => {
                text.files = text.files.saturating_add(1);
                text.characters = text.characters.saturating_add(characters);
            }
            TextCount::Unreadable => text.unreadable = text.unreadable.saturating_add(1),
        }
        reporter.examined_one().await;
    }
    drop(counted);
    reporter
        .finish(PaidStageNotes::one(PaidStageNote::Text { service, text }))
        .await;
}

/// Read one transcript and count its characters through the run's own
/// admission and route.
async fn count_one_text(
    job: &RunnerJobSnapshot,
    file: &PendingJobFile,
    options: &crate::options::TranslateOptions,
) -> TextCount {
    let read_path = file.input_path(&job.filesystem.staging_dir);
    let Ok(source) = tokio::fs::read_to_string(&read_path).await else {
        return TextCount::Unreadable;
    };
    let input = crate::text_batch::TextBatchFileInput::new(file.filename().clone(), source);
    match crate::execution::text_io::admit_translation(&input, options).and_then(
        |(admitted, route)| crate::translate::billed_characters(admitted.document(), &route),
    ) {
        Ok(characters) => TextCount::Billed(characters),
        Err(_) => TextCount::Unreadable,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model_manifest::TencentEngine;
    use talkbank_model::model::TranscriptName;

    /// An authored align transcript: two timed utterances around one
    /// untimed one, so one untimed stretch lies between known times.
    const MOSTLY_TIMED: &str = "@UTF8\n@Begin\n@Languages:\teng\n\
        @Participants:\tCHI Target_Child\n\
        @ID:\teng|test|CHI|||||Target_Child|||\n\
        @Media:\tsample, audio\n\
        *CHI:\thello there . \u{15}1000_3000\u{15}\n\
        *CHI:\tthis one has no time .\n\
        *CHI:\tgoodbye now . \u{15}100000_102000\u{15}\n\
        @End\n";

    /// The same speech with every utterance timed.
    const ALL_TIMED: &str = "@UTF8\n@Begin\n@Languages:\teng\n\
        @Participants:\tCHI Target_Child\n\
        @ID:\teng|test|CHI|||||Target_Child|||\n\
        @Media:\tsample, audio\n\
        *CHI:\thello there . \u{15}1000_3000\u{15}\n\
        *CHI:\tthis one has a time . \u{15}50000_52000\u{15}\n\
        *CHI:\tgoodbye now . \u{15}100000_102000\u{15}\n\
        @End\n";

    fn english() -> LanguageCode3 {
        LanguageCode3::try_from("eng").expect("English")
    }

    fn read(text: &str) -> crate::fa::FaWorkingDocument {
        crate::fa::read_fa_source_named(
            text,
            TranscriptName::Named(
                talkbank_model::model::FileStem::from_path(std::path::Path::new("sample.cha"))
                    .expect("stem"),
            ),
            crate::chat_ops::fa::DEFAULT_MAIN_BULLET_POLICY,
        )
        .expect("authored transcript reads")
    }

    /// A measured, identified recording of `deciseconds`, written by the
    /// test into `dir`; `seed` gives each recording distinct content.
    async fn recording(dir: &std::path::Path, seed: u8, deciseconds: u32) -> ResolvedMedia {
        let path = dir.join(format!("sample-{seed}.wav"));
        crate::media::probe::fixtures::write_pcm_wav_deciseconds(&path, seed, deciseconds);
        ResolvedMedia::for_tests(path).await
    }

    /// The alignment task's preparation on authored CHAT and measured audio.
    fn prepare_align(
        text: &str,
        media: ResolvedMedia,
        lang: &LanguageCode3,
        engine: Option<&UtrEngine>,
    ) -> Result<AlignRecording, crate::types::request::ValidationError> {
        let crate::fa::AlignRoute::NeedsAudio(alignment) = crate::fa::AlignRoute::decide(
            read(text),
            crate::fa::RealignmentRequest::from(CachePolicy::UseCache),
        ) else {
            panic!("the authored transcript needs its recording");
        };
        AlignRecording::prepare(media, alignment, lang, engine)
    }

    fn examine(text: &str, media: ResolvedMedia, engine: &UtrEngine) -> UtrExamination {
        examine_align_recording(
            &prepare_align(text, media, &english(), Some(engine)).expect("English is recognized"),
        )
    }

    /// Guards: the align pre-pass reaches the decision the timing-recovery
    /// pass itself makes on an authored transcript: a fully timed file sends
    /// nothing; a mostly timed file over a minute long sends only its untimed
    /// stretch to a worker-hosted engine; Rev.AI always takes the whole
    /// recording. An authored bullet 1 ms past the measured recording end
    /// creates a tail request, while one ending exactly there stays eligible.
    /// Kind: policy
    /// Not a type: which utterances carry bullets, and how long the
    /// recording is, are facts of the input bytes. The window cut depends on
    /// both. Paid counting observes the exact plan the task can consume.
    /// State: one temporary directory holding a two-minute WAV written by
    /// the test; reads no cache and no network.
    /// Concurrency: the temporary directory is owned by this test alone.
    #[tokio::test]
    async fn the_align_prepass_counts_what_timing_recovery_would_send() {
        let dir = tempfile::tempdir().expect("temporary directory");
        let two_minutes = async || recording(dir.path(), 1, 1200).await;
        let tencent = UtrEngine::HkTencent;

        assert!(matches!(
            examine(ALL_TIMED, two_minutes().await, &tencent),
            UtrExamination::NotReached
        ));

        // The last turn starts inside the recording but its end is outside.
        // Its original span cannot be used to skip recognition or delimit it.
        let past_end = ALL_TIMED.replace("100000_102000", "100000_120001");
        let UtrExamination::Reaches {
            requests: UtrRequests::Windows(windows),
            ..
        } = examine(&past_end, two_minutes().await, &tencent)
        else {
            panic!("a bullet beyond the measured end requires recovery");
        };
        let [window] = windows.as_slice() else {
            panic!("one unsupported tail creates one window");
        };
        assert_eq!(window.length, DurationMs(120_000 - (52_000 - 500)));

        let exact_end = ALL_TIMED.replace("100000_102000", "100000_120000");
        assert!(matches!(
            examine(&exact_end, two_minutes().await, &tencent),
            UtrExamination::NotReached
        ));

        let UtrExamination::Reaches {
            requests: UtrRequests::Windows(windows),
            ..
        } = examine(MOSTLY_TIMED, two_minutes().await, &tencent)
        else {
            panic!("a mostly timed two-minute file sends only its untimed stretch");
        };
        let [window] = windows.as_slice() else {
            panic!("one untimed stretch is one window, got {}", windows.len());
        };
        // The stretch between the two known times, padded half a second on
        // each side: far less than the two-minute recording.
        assert_eq!(window.length, DurationMs((100_000 + 500) - (3_000 - 500)));

        let UtrExamination::Reaches {
            requests: UtrRequests::Whole { length, .. },
            ..
        } = examine(MOSTLY_TIMED, two_minutes().await, &UtrEngine::RevAi)
        else {
            panic!("Rev.AI recognizes the whole recording");
        };
        assert_eq!(length, DurationMs(120_000));

        let cantonese = LanguageCode3::yue();
        let timed_cantonese = ALL_TIMED.replace("eng", "yue");
        let untimed_cantonese = MOSTLY_TIMED.replace("eng", "yue");
        let already_timed = prepare_align(
            &timed_cantonese,
            two_minutes().await,
            &cantonese,
            Some(&UtrEngine::RevAi),
        )
        .expect("the unused engine is irrelevant");
        assert!(already_timed.recovery().is_none());

        let without_engine = prepare_align(MOSTLY_TIMED, two_minutes().await, &english(), None)
            .expect("untimed speech can continue to interpolation");
        assert!(without_engine.recovery().is_none());

        let Err(rejected) = prepare_align(
            &untimed_cantonese,
            two_minutes().await,
            &cantonese,
            Some(&UtrEngine::RevAi),
        ) else {
            panic!("Rev.AI cannot recover Cantonese");
        };
        assert!(
            rejected
                .to_string()
                .contains("requires utterance timing recovery")
        );

        let local = prepare_align(
            &untimed_cantonese,
            two_minutes().await,
            &cantonese,
            Some(&UtrEngine::Whisper),
        )
        .expect("Whisper admits Cantonese recovery");
        assert!(local.recovery().is_some());
    }

    /// Guards: the read-only peek counts a recording whose timing result is
    /// already saved as costing nothing, counts the other as sent with its
    /// own audio, counts an unavailable recording apart, and writes nothing
    /// to the cache it reads.
    /// Kind: contract
    /// Not a type: whether a row exists under a key and namespace is a fact
    /// of the database on disk, and that the peek opens it read only is a
    /// property of the connection, which only a real file can show.
    /// State: one temporary directory holding the SQLite cache and two WAVs
    /// written by the test; one row is seeded through the cache's own write
    /// path, as a run would have stored it.
    /// Concurrency: the temporary directory and its database are owned by
    /// this test alone.
    #[tokio::test]
    async fn the_peek_counts_saved_recordings_without_writing() {
        let dir = tempfile::tempdir().expect("temporary directory");
        let cache = UtteranceCache::sqlite(Some(dir.path().join("cache")))
            .await
            .expect("cache");
        let engine = UtrEngine::HkTencent;
        let tencent = TencentEngineSetting::Chosen(TencentEngine::ZhEn2_0);
        let lang = english();

        let saved = recording(dir.path(), 2, 300).await;
        let unsaved = recording(dir.path(), 3, 450).await;
        let plan = |media: &ResolvedMedia| examine_whole_recording(media, &engine, &lang);
        let saved_plan = plan(&saved);
        let UtrExamination::Reaches {
            requests: UtrRequests::Whole { key, .. },
            ..
        } = &saved_plan
        else {
            panic!("an identified recording is one whole-recording request");
        };
        let UtrAsrCacheEligibility::Pinned(namespace) =
            utr_cache_eligibility_for(&engine, &lang, &tencent, "sample.cha")
        else {
            panic!("a chosen Tencent engine pins its namespace");
        };
        cache
            .put(
                key.current().as_str(),
                crate::cache::tasks::UTR_ASR,
                &namespace,
                &serde_json::json!({"tokens": [], "lang": "eng"}),
            )
            .await
            .expect("seed the saved recording's row");
        let rows_before = cache.stats().await.expect("stats").total_entries;

        // The run's default cache policies: Tencent requests what is missing,
        // so every planned key is looked up.
        let mut stage = UtrStageCount::open(
            &cache,
            &tencent,
            UtrCachePolicies::from_overrides(&crate::params::CacheOverrides::None),
            &engine,
            HostedUtr::Tencent,
        )
        .await;
        for examination in [
            saved_plan,
            plan(&unsaved),
            UtrExamination::Unavailable,
            UtrExamination::NotReached,
        ] {
            stage.add(examination).await;
        }

        let mut sent_audio = AudioLength::NONE;
        sent_audio.add_measured(DurationMs(45_000));
        assert_eq!(
            stage.into_note(),
            RecordingsNote {
                billing: RecordingBilling::Checked {
                    whole: 1,
                    in_part: 0,
                    saved: 1,
                    sent_audio,
                },
                unavailable: 1,
            }
        );
        assert_eq!(
            cache.stats().await.expect("stats").total_entries,
            rows_before,
            "counting must not write to the cache"
        );
    }
}
