//! Per-file inference progress reporting for a morphotag job.
//!
//! One reporter per job owns the accounting and the publishing cadence; each
//! per-file task holds a cheap [`BackendProgressPort`] that stamps its own
//! provenance onto every report. Nothing here is shared mutable state: the
//! ledger lives in the drain task and reaches it only over a channel.
//!
//! ```text
//! dispatch_morphotag_job
//!   ├── BatchProgressReporter::spawn(sink) ── owns the ledger
//!   ├── per file: reporter.port(filename) ──▶ MorphosyntaxParams.progress
//!   │                                            └─▶ infer_batch ─▶ per chunk
//!   └── reporter.finish().await                    (drains, publishes, exits)
//! ```
//!
//! # History
//!
//! `15c88de2` (2026-04-28) had a working drain loop in the legacy batched-text
//! dispatch, and a 61-line `BatchProgressReporter` written to replace it that
//! nothing ever constructed. `e8235c13` (2026-05-03) deleted the working loop
//! and left the unused successor behind, so the feature died with a designed
//! replacement sitting dead on arrival: the "frozen mid-sentence" state the
//! rearchitecture charter describes. This is that successor, built for the
//! per-file-fanout architecture that replaced the pooled one, with the
//! aggregation defect fixed (see [`crate::runner::util::batch_progress`]).

use std::sync::Arc;
use std::time::{Duration, Instant};

use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::api::{DisplayPath, LanguageCode3, UtteranceCount};
use crate::runner::util::batch_progress::{
    BackendProgress, BatchChunkIndex, BatchGroup, BatchPass, BatchProgressLedger, ProgressReport,
    SourceProgress,
};
use crate::runner::util::{FileStage, RunnerEventSink};
use crate::types::worker_v2::ProgressEventV2;

/// How often a changed snapshot is published.
///
/// The Python backend already throttles to at most one event per second per
/// request, so this bounds the store writes when many files report at once
/// rather than the wire traffic.
const PUBLISH_INTERVAL: Duration = Duration::from_secs(2);

/// How long without any new report before the last snapshot is republished.
///
/// A republish is how an operator tells "stalled" from "finished": the numbers
/// stay put but keep arriving. This is the heartbeat the 2026-04 code called
/// its stall detector, kept at the same 120s.
const STALL_REPUBLISH_INTERVAL: Duration = Duration::from_secs(120);

/// Channel depth for backend reports.
///
/// Reports are throttled per request and a job's chunk count is bounded by the
/// worker pool, so this is generous; a full channel drops the least useful
/// event (see [`DeclaredChunkProgress::report`]) rather than blocking inference.
const REPORT_CHANNEL_DEPTH: usize = 256;

/// Owns one job's batch-progress accounting and publishing.
pub struct BatchProgressReporter {
    /// Kept so [`Self::port`] can hand out clones.
    tx: Option<mpsc::Sender<ProgressReport>>,
    /// Explicit shutdown signal for the drain task.
    ///
    /// Shutdown is NOT inferred from the channel closing. Every port holds a
    /// sender clone, so "the channel closed" means "no port survives anywhere",
    /// and a caller holding one port one line too long would make `finish()`
    /// wait forever. A hang is the worst failure mode available here, so the
    /// drain gets told to stop rather than left to deduce it. Caught by
    /// `finish_does_not_wait_for_outstanding_ports`.
    shutdown: CancellationToken,
    drain: tokio::task::JoinHandle<()>,
}

impl BatchProgressReporter {
    /// Start a reporter for one job.
    pub(crate) fn spawn(sink: Arc<dyn RunnerEventSink>) -> Self {
        let (tx, rx) = mpsc::channel::<ProgressReport>(REPORT_CHANNEL_DEPTH);
        let shutdown = CancellationToken::new();
        let drain = tokio::spawn(drain_reports(sink, rx, shutdown.clone()));
        Self {
            tx: Some(tx),
            shutdown,
            drain,
        }
    }

    /// A port for one input file, or `None` once [`Self::finish`] has run.
    pub(crate) fn port(&self, source_id: DisplayPath) -> Option<BackendProgressPort> {
        self.tx.as_ref().map(|tx| BackendProgressPort {
            source_id,
            pass: BatchPass::Analysis,
            tx: tx.clone(),
        })
    }

    /// Close the channel and wait for the drain task to publish what is left.
    ///
    /// Awaited rather than detached: the final snapshot is the one showing every
    /// group complete, and a dropped task would race the job's own completion so
    /// the last thing an operator saw could be a partial count.
    pub(crate) async fn finish(mut self) {
        drop(self.tx.take());
        self.shutdown.cancel();
        if let Err(error) = self.drain.await {
            tracing::warn!(error = %error, "batch progress drain task panicked");
        }
    }
}

/// One input file's handle for reporting backend progress.
///
/// Cloneable and cheap: this is what threads down through
/// `MorphosyntaxParams` to the chunk dispatch, so it deliberately knows only
/// its own file identity and nothing about jobs, stores or sinks.
#[derive(Clone)]
pub struct BackendProgressPort {
    source_id: DisplayPath,
    pass: BatchPass,
    tx: mpsc::Sender<ProgressReport>,
}

impl BackendProgressPort {
    /// Keep the division counts separate even when analysis later uses the
    /// same language and chunk index.
    pub(crate) fn for_division(&self) -> Self {
        Self {
            pass: BatchPass::Division,
            ..self.clone()
        }
    }

    /// Announce the batch's whole denominator before any of its chunks start.
    /// If the reporter cannot accept the declaration, withhold chunk reporting
    /// authority for the entire batch while allowing inference to continue.
    pub(crate) fn declare_batch<'a>(
        &self,
        groups: impl IntoIterator<Item = (&'a LanguageCode3, UtteranceCount)>,
    ) -> Option<DeclaredBatchProgress> {
        let groups: Arc<[(BatchGroup, UtteranceCount)]> = groups
            .into_iter()
            .map(|(language, total)| (BatchGroup::new(language, self.pass), total))
            .collect();
        if groups.is_empty() {
            return None;
        }
        self.send(ProgressReport::BatchTotals {
            source_id: self.source_id.clone(),
            groups: Arc::clone(&groups),
        })
        .ok()?;
        Some(DeclaredBatchProgress {
            port: self.clone(),
            groups,
        })
    }

    /// Queue one report without ever blocking inference.
    fn send(
        &self,
        report: ProgressReport,
    ) -> Result<(), mpsc::error::TrySendError<ProgressReport>> {
        self.tx.try_send(report).inspect_err(|error| match error {
            mpsc::error::TrySendError::Full(_) => tracing::debug!(
                source_id = %self.source_id,
                "dropped a batch progress report: channel full"
            ),
            mpsc::error::TrySendError::Closed(_) => tracing::debug!(
                source_id = %self.source_id,
                "dropped a batch progress report: reporter already finished"
            ),
        })
    }
}

/// The progress declaration that actually reached the reporter's queue.
pub(crate) struct DeclaredBatchProgress {
    port: BackendProgressPort,
    groups: Arc<[(BatchGroup, UtteranceCount)]>,
}

impl DeclaredBatchProgress {
    /// Bind reporting to one of this declaration's language groups.
    pub(crate) fn for_group(&self, language: &LanguageCode3) -> Option<DeclaredGroupProgress> {
        let (group, _) = self
            .groups
            .iter()
            .find(|(group, _)| group.language() == language)?;
        Some(DeclaredGroupProgress {
            port: self.port.clone(),
            group: group.clone(),
        })
    }
}

/// Progress authority scoped to one declared language and pass of a file.
pub(crate) struct DeclaredGroupProgress {
    port: BackendProgressPort,
    group: BatchGroup,
}

impl DeclaredGroupProgress {
    /// Bind progress to the index and population of the actual request chunk.
    pub(crate) fn for_chunk(
        &self,
        index: BatchChunkIndex,
        expected: UtteranceCount,
    ) -> DeclaredChunkProgress {
        DeclaredChunkProgress {
            port: self.port.clone(),
            group: self.group.clone(),
            index,
            expected,
        }
    }
}

/// The submitted chunk's identity and exact expected wire total.
pub(crate) struct DeclaredChunkProgress {
    port: BackendProgressPort,
    group: BatchGroup,
    index: BatchChunkIndex,
    expected: UtteranceCount,
}

impl DeclaredChunkProgress {
    /// Report one wire progress event for one chunk of one language group.
    ///
    /// Only a request-scoped event is utterance progress. A chunk's request
    /// can also carry a load's progress (a lazy load the request triggered: a
    /// download's growth or a phase boundary): that measures the load, not
    /// this file's utterances, so it is logged and never reaches the ledger,
    /// where a growth count in KiB would read as utterances done.
    ///
    /// Uses `try_send`: a progress report must never slow inference or, worse,
    /// deadlock it if the drain task is gone. A dropped report costs at most one
    /// stale second on a display, and the next report supersedes it, because the
    /// ledger stores the latest value per chunk rather than accumulating deltas.
    /// That is a property of the aggregation, not luck.
    pub(crate) fn report(&self, event: &ProgressEventV2) {
        match event {
            ProgressEventV2::Request(request) => {
                let units = request.progress();
                let Some(admitted) = BackendProgress::admit_units(
                    &self.port.source_id,
                    &self.group,
                    self.index,
                    self.expected,
                    units,
                ) else {
                    tracing::debug!(
                        source_id = %self.port.source_id,
                        chunk = self.index.0,
                        expected = self.expected.0,
                        reported = units.total(),
                        "ignoring changed total in batch progress event"
                    );
                    return;
                };
                let _ = self.port.send(ProgressReport::Chunk(admitted));
            }
            ProgressEventV2::Load(load) => {
                tracing::debug!(
                    source_id = %self.port.source_id,
                    stage = %load.stage,
                    measure = ?load.measure,
                    "model-load progress during a batch request: not utterance progress"
                );
            }
        }
    }
}

/// Accumulate reports and publish snapshots until the channel closes.
async fn drain_reports(
    sink: Arc<dyn RunnerEventSink>,
    mut rx: mpsc::Receiver<ProgressReport>,
    shutdown: CancellationToken,
) {
    let mut ledger = BatchProgressLedger::new();
    let mut unpublished_change = false;
    let mut last_publish = Instant::now();

    loop {
        let received = tokio::select! {
            // Bias toward draining queued reports, so a shutdown arriving with
            // reports still in the channel does not discard the newest numbers.
            biased;
            received = tokio::time::timeout(PUBLISH_INTERVAL, rx.recv()) => received,
            () = shutdown.cancelled() => {
                // Take whatever is already queued, then publish and stop.
                while let Ok(report) = rx.try_recv() {
                    unpublished_change |= ledger.record(report);
                }
                if unpublished_change {
                    publish(sink.as_ref(), &ledger).await;
                }
                return;
            }
        };

        match received {
            Ok(Some(report)) => {
                unpublished_change |= ledger.record(report);
            }
            Ok(None) => {
                // Every port is gone: publish the final state and stop.
                if unpublished_change {
                    publish(sink.as_ref(), &ledger).await;
                }
                return;
            }
            Err(_timed_out) => {}
        }

        if unpublished_change && last_publish.elapsed() >= PUBLISH_INTERVAL {
            publish(sink.as_ref(), &ledger).await;
            unpublished_change = false;
            last_publish = Instant::now();
        } else if !unpublished_change && last_publish.elapsed() >= STALL_REPUBLISH_INTERVAL {
            publish(sink.as_ref(), &ledger).await;
            last_publish = Instant::now();
        }
    }
}

/// Publish the ledger's per-file counts.
///
/// There was a second, job-level per-language projection here until
/// 2026-07-30; see `runner::util::batch_progress` for why an aggregate whose
/// denominator only covers the files currently in flight was retired rather
/// than kept.
async fn publish(sink: &dyn RunnerEventSink, ledger: &BatchProgressLedger) {
    for source in ledger.source_progress() {
        // Skip a file whose utterances are all accounted for. Its row is about
        // to go terminal (or already has), and the store refuses progress on a
        // terminal file anyway; not sending is clearer than being refused.
        if source.completed.0 >= source.total.0 {
            continue;
        }
        publish_source(sink, &source).await;
    }
}

/// Publish one file's utterance counts on the ordinary file-progress channel.
///
/// This is the projection that gives an operator watching one long file a
/// denominator, and it deliberately reuses `set_file_progress` rather than
/// inventing a second per-file surface: `FileStage::Analyzing` is already what
/// the CLI spinner, the TUI and the dashboard row render for this stage.
async fn publish_source(sink: &dyn RunnerEventSink, source: &SourceProgress) {
    sink.set_file_progress(
        source.source_id.as_ref(),
        FileStage::Analyzing,
        Some(i64::try_from(source.completed.0).unwrap_or(i64::MAX)),
        Some(i64::try_from(source.total.0).unwrap_or(i64::MAX)),
    )
    .await;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runner::util::batch_progress::BatchChunkIndex;
    use crate::runner::util::test_sink::RecordingSink;
    use batchalign_types::worker_v2::{
        LoadMeasureV2, LoadProgressV2, PhaseEdgeV2, RequestProgressV2, UnitProgressV2,
        WorkerRequestIdV2,
    };

    fn load(measure: LoadMeasureV2) -> ProgressEventV2 {
        ProgressEventV2::Load(LoadProgressV2 {
            stage: "downloading_stanza_eng".to_string(),
            measure,
        })
    }

    fn event(completed: u32, total: u32) -> ProgressEventV2 {
        ProgressEventV2::Request(
            RequestProgressV2::new(
                WorkerRequestIdV2::from("req"),
                "stanza_processing".to_string(),
                UnitProgressV2::new(completed, total).expect("a test count within its total"),
            )
            .expect("a named request"),
        )
    }

    fn lang(code: &str) -> LanguageCode3 {
        LanguageCode3::try_new(code).expect("valid test language")
    }

    fn group_port(port: &BackendProgressPort, code: &str, total: u64) -> DeclaredGroupProgress {
        let language = lang(code);
        port.declare_batch([(&language, UtteranceCount(total))])
            .expect("fixture queues its declarations")
            .for_group(&language)
            .expect("the requested language was declared")
    }

    /// Guards: A saturated queue admits neither a partial declaration nor
    ///   a progress port for a batch whose denominator was dropped.
    /// Kind: contract
    /// Not a type: A live channel's available capacity is observed only at
    ///   the send boundary, before a declared progress value can be issued.
    /// State: Two input files share a one-entry queue with no drain task.
    /// Concurrency: The first declaration fills the queue deterministically.
    #[test]
    fn saturated_progress_queue_withholds_the_next_batch() {
        let (tx, mut inbox) = mpsc::channel(1);
        let first = BackendProgressPort {
            source_id: DisplayPath::from("first.cha"),
            pass: BatchPass::Analysis,
            tx,
        };
        let second = BackendProgressPort {
            source_id: DisplayPath::from("second.cha"),
            ..first.clone()
        };
        let english = lang("eng");
        let welsh = lang("cym");
        let _first = group_port(&first, "eng", 4);
        let denied =
            second.declare_batch([(&english, UtteranceCount(2)), (&welsh, UtteranceCount(3))]);
        assert!(denied.is_none());
        let queued = inbox.try_recv().expect("the first declaration");
        assert!(matches!(
            queued,
            ProgressReport::BatchTotals { source_id, .. } if source_id.as_ref() == "first.cha"
        ));
        assert!(matches!(
            inbox.try_recv(),
            Err(mpsc::error::TryRecvError::Empty)
        ));
    }

    /// A file whose chunks are all finished must not get another per-file write.
    ///
    /// Its row is about to go terminal and the store refuses progress on a
    /// terminal file, so sending would be noise that only shows up as a refused
    /// write. The job-level snapshot still counts it.
    /// Guards: Complete chunk reports do not rewrite final file progress.
    /// Kind: contract
    /// Not a type: The reporter must act on real queued completion counts and its sink can observe an erroneous write.
    /// State: A private reporter task, typed chunk messages and recording sink exercise the drain.
    /// Concurrency: Finish joins the reporter before checking writes.
    #[tokio::test]
    async fn a_finished_file_gets_no_further_per_file_write() {
        let sink = Arc::new(RecordingSink::default());
        let reporter = BatchProgressReporter::spawn(sink.clone());

        let port = reporter
            .port(DisplayPath::from("done.cha"))
            .expect("port must exist");
        group_port(&port, "eng", 100)
            .for_chunk(BatchChunkIndex(0), UtteranceCount(100))
            .report(&event(100, 100));
        reporter.finish().await;

        assert!(
            sink.progress().is_empty(),
            "a complete file must not receive a per-file progress write"
        );
    }

    /// Guards: A file's division and analysis contribute independent counts even when language and chunk match.
    /// Kind: contract
    /// Not a type: Independently delivered worker counts must be added at publication; a key or type alone cannot test that projection.
    /// State: A private reporter receives synthetic request events for two passes and independent file/chunk populations, and publishes to a recording sink.
    /// Concurrency: Finish drains the messages before checking each final total.
    #[tokio::test]
    async fn reporter_sums_distinct_passes_and_chunks_per_file() {
        let sink = Arc::new(RecordingSink::default());
        let reporter = BatchProgressReporter::spawn(sink.clone());
        let division = reporter
            .port(DisplayPath::from("single.cha"))
            .unwrap()
            .for_division();
        group_port(&division, "eng", 80)
            .for_chunk(BatchChunkIndex(0), UtteranceCount(80))
            .report(&event(80, 80));
        for (name, total, chunks) in [
            ("single.cha", 100, &[(40, 100)][..]),
            ("multiple.cha", 548, &[(150, 274), (120, 274)][..]),
        ] {
            let port = reporter.port(DisplayPath::from(name)).unwrap();
            let group = group_port(&port, "eng", total);
            for (index, &(current, size)) in chunks.iter().enumerate() {
                group
                    .for_chunk(
                        BatchChunkIndex(index as u32),
                        UtteranceCount(u64::from(size)),
                    )
                    .report(&event(current, size));
            }
        }
        reporter.finish().await;
        let writes = sink.progress();
        for (name, total, current) in [("single.cha", 180, 120), ("multiple.cha", 548, 270)] {
            let write = writes.iter().rfind(|entry| entry.filename == name).unwrap();
            assert_eq!(write.total, Some(total));
            assert_eq!(write.current, Some(current));
            assert_eq!(write.stage, FileStage::Analyzing);
        }
    }

    /// `finish()` must not wait for outstanding ports.
    ///
    /// This is the test that caught the original design: `finish()` dropped its
    /// own sender and awaited the drain, but a live port holds a sender clone, so
    /// the channel never closed and `finish()` hung forever. Production happened
    /// to be safe (the fanout is joined before `finish`), which is the worst kind
    /// of safe.
    /// Guards: Reporter finish drains queued messages while extant ports become inert.
    /// Kind: contract
    /// Not a type: The real channel can remain open or accept post-shutdown sends even though the reporter owns its finish handle.
    /// State: A live reporter actor, one held port and a recording sink witness shutdown and late input.
    /// Concurrency: A bounded join observes publication before sending through the retired port.
    #[tokio::test]
    async fn finish_does_not_wait_for_outstanding_ports() {
        let sink = Arc::new(RecordingSink::default());
        let reporter = BatchProgressReporter::spawn(sink.clone());
        let port = reporter
            .port(DisplayPath::from("held.cha"))
            .expect("port must exist");
        let chunk = group_port(&port, "eng", 50).for_chunk(BatchChunkIndex(0), UtteranceCount(50));
        chunk.report(&event(5, 50));

        // The port is deliberately still alive here.
        tokio::time::timeout(Duration::from_secs(5), reporter.finish())
            .await
            .expect("finish must not wait on an outstanding port");

        assert_eq!(
            sink.progress().len(),
            1,
            "the queued reports must still be published on shutdown"
        );
        chunk.report(&event(20, 50));
        assert!(
            port.declare_batch([(&lang("eng"), UtteranceCount(50))])
                .is_none()
        );
        assert_eq!(sink.progress().len(), 1, "a retired port has no effect");
    }

    /// Guards: Model load events and counts for a different request total
    ///   leave the last admitted utterance count in place.
    /// Kind: wire
    /// Not a type: Worker event scope and whether its total agrees with the
    ///   submitted work must be observed at the reporting boundary.
    /// State: A private reporter receives one valid count, two typed worker
    ///   load events and a well-formed count with the wrong total.
    /// Concurrency: Finish drains all events before reading the sink.
    #[tokio::test]
    async fn only_counts_for_the_submitted_chunk_reach_file_progress() {
        let sink = Arc::new(RecordingSink::default());
        let reporter = BatchProgressReporter::spawn(sink.clone());
        let port = reporter
            .port(DisplayPath::from("a.cha"))
            .expect("port must exist");
        let chunk =
            group_port(&port, "eng", 100).for_chunk(BatchChunkIndex(0), UtteranceCount(100));
        chunk.report(&event(10, 100));
        chunk.report(&load(LoadMeasureV2::DownloadGrowth { grown_kib: 4_096 }));
        chunk.report(&load(LoadMeasureV2::Phase {
            edge: PhaseEdgeV2::Complete,
        }));
        chunk.report(&event(11, 12));
        reporter.finish().await;

        let writes = sink.progress();
        let write = writes.last().expect("a.cha must get a write");
        assert_eq!(write.current, Some(10));
        assert_eq!(write.total, Some(100));
    }
}
