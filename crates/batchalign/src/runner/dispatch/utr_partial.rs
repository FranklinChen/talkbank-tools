//! A partial recognizer request owns its window until its response is converted.

use super::*;
use crate::runner::util::{FileStage, ProgressSender, ProgressUpdate};

struct RecognizedWindows {
    first: ProjectedRecognitionWindow,
    remaining: Vec<ProjectedRecognitionWindow>,
}

impl RecognizedWindows {
    fn report_progress(&self, progress: Option<&ProgressSender>, total: i64) {
        if let Some(tx) = progress {
            let _ = tx.send(ProgressUpdate::new(
                FileStage::RecoveringUtteranceTiming,
                Some(1 + self.remaining.len() as i64),
                Some(total),
            ));
        }
    }

    fn into_iter(self) -> impl Iterator<Item = ProjectedRecognitionWindow> {
        std::iter::once(self.first).chain(self.remaining)
    }
}

/// One consuming attempt borrows its immutable nonempty schedule. Its
/// completed responses and progress belong only to this execution.
pub(super) struct PartialRecognitionAttempt<'run, 'input> {
    first: FaWindow,
    rest: &'run [FaWindow],
    run: &'run RecognitionRun<'input>,
    backend: NonRevAsrBackend,
}

pub(super) struct CompletedPartialRecognition<'a> {
    windows: Box<RecognizedWindows>,
    language: &'a LanguageCode3,
    engine: &'a UtrEngine,
    region_retry: Option<UtrRegionRetryEvidence>,
}

impl<'a> CompletedPartialRecognition<'a> {
    pub(super) fn into_parts(
        self,
    ) -> (
        ProjectedRecognitionWindow,
        Vec<ProjectedRecognitionWindow>,
        &'a LanguageCode3,
        &'a UtrEngine,
        Option<UtrRegionRetryEvidence>,
    ) {
        (
            self.windows.first,
            self.windows.remaining,
            self.language,
            self.engine,
            self.region_retry,
        )
    }
}

pub(super) enum PartialRecognitionOutcome<'a> {
    Completed(CompletedPartialRecognition<'a>),
    Abandoned(UtrFullRoute),
}

impl<'run, 'input> PartialRecognitionAttempt<'run, 'input> {
    pub(super) fn new(plan: &'run WindowedUtrPlan, run: &'run RecognitionRun<'input>) -> Self {
        let (backend, first, rest) = plan.requests();
        Self {
            first,
            rest,
            run,
            backend,
        }
    }

    pub(super) async fn run(
        self,
        progress: Option<&ProgressSender>,
    ) -> Result<PartialRecognitionOutcome<'input>, crate::error::ServerError> {
        let total = 1 + self.rest.len() as i64;
        info!(
            self.run.input.filename,
            windows = total,
            "Partial UTR: running ASR on untimed windows only"
        );
        let mut recognized = match self
            .request(self.first)
            .recognize(|first| {
                Box::new(RecognizedWindows {
                    first,
                    remaining: Vec::new(),
                })
            })
            .await?
        {
            WindowOutcome::Recognized(windows) => windows,
            WindowOutcome::Stopped(reason) => {
                return Ok(self.abandon(reason, std::iter::empty()));
            }
        };
        recognized.report_progress(progress, total);

        for &window in self.rest {
            match self
                .request(window)
                .recognize(|conversion| recognized.remaining.push(conversion))
                .await?
            {
                WindowOutcome::Recognized(()) => recognized.report_progress(progress, total),
                WindowOutcome::Stopped(reason) => {
                    return Ok(self.abandon(reason, (*recognized).into_iter()));
                }
            }
        }

        Ok(PartialRecognitionOutcome::Completed(
            CompletedPartialRecognition {
                windows: recognized,
                language: self.run.input.lang,
                engine: self.run.input.recognizer.engine(),
                region_retry: None,
            },
        ))
    }

    fn request(&self, window: FaWindow) -> PendingWindow<'run, 'input> {
        PendingWindow {
            window,
            run: self.run,
            backend: self.backend,
        }
    }

    fn abandon(
        self,
        reason: PartialExecutionStop,
        recognized: impl Iterator<Item = ProjectedRecognitionWindow>,
    ) -> PartialRecognitionOutcome<'input> {
        let completed_windows = recognized.collect();
        PartialRecognitionOutcome::Abandoned(UtrFullRoute::AfterPartial(std::sync::Arc::new(
            AbandonedPartialAttempt::ExecutionStopped {
                planned_windows: std::iter::once(self.first)
                    .chain(self.rest.iter().copied())
                    .map(UtrWindowBounds::from)
                    .collect(),
                reason,
                completed_windows,
            },
        )))
    }
}

/// One original local request may be replaced by a strictly wider, bounded
/// request. This state grants cache reads only and cannot run inference.
pub(super) struct RegionRetry {
    before: Vec<FaWindow>,
    expanded: FaWindow,
    after: Vec<FaWindow>,
    evidence: UtrRegionRetryEvidence,
}

impl RegionRetry {
    pub(super) fn plan(
        scheduled: &LocalUtrWindows,
        source: &crate::chat_ops::fa::SourceBoundUtrInput<'_>,
        prior: &RetainedUtrPass,
        recording: Recording,
    ) -> Option<Self> {
        use crate::chat_ops::fa::utr::{
            UtrAlignmentEvidence, UtrOrderModel, UtrUtteranceAlignmentEvidence,
        };
        use talkbank_model::UtteranceIdx;

        let observation = prior.observation();
        if !observation.belongs_to(source.identity()) {
            return None;
        }
        let UtrAlignmentEvidence::Global { plan } = observation.result().alignment() else {
            return None;
        };
        if plan.order_model() != UtrOrderModel::Monotonic {
            return None;
        }
        let (first, rest) = scheduled.bounds();
        let schedule = std::iter::once(first).chain(rest.iter().copied());
        if !prior.initial_windows()?.eq(schedule.clone()) {
            return None;
        }
        let mut windows: Vec<_> = schedule.collect();
        let mut candidates = plan.regions().iter().filter_map(|summary| {
            let region = summary.span();
            let indices = region.first_utterance().index()..=region.last_utterance().index();
            if !indices.into_iter().any(|index| {
                source.needs_recovery_at(UtteranceIdx::new(index))
                    && matches!(
                        plan.utterances().get(index),
                        Some(
                            UtrUtteranceAlignmentEvidence::InteriorOnly { .. }
                                | UtrUtteranceAlignmentEvidence::Unmatched { .. }
                        )
                    )
            }) {
                return None;
            }
            let scope = region.bounded_audio(&recording)?;
            let index =
                windows.partition_point(|window| window.audio_start() < scope.audio_start());
            let initial = *windows.get(index)?;
            let after = windows.get(index + 1);
            if initial.end() > scope.end()
                || after.is_some_and(|window| window.end() <= scope.end())
            {
                return None;
            }
            let start = index
                .checked_sub(1)
                .and_then(|previous| windows.get(previous))
                .map_or(scope.audio_start(), |before| {
                    scope.audio_start().max(before.end())
                });
            let end = after.map_or(scope.end(), |after| scope.end().min(after.audio_start()));
            let expanded = FaWindow::within(&recording, start, end).ok()?;
            if expanded.len() <= initial.len() || expanded == recording.whole_window() {
                return None;
            }
            Some((index, initial, expanded, region))
        });
        let (index, initial, expanded, region) = candidates.next()?;
        if candidates.next().is_some() {
            return None;
        }
        // Partition the admitted schedule at the exact response slot once.
        // Replay carries these positions even though the replacement has a
        // different audio extent.
        let after = windows.split_off(index + 1);
        windows.truncate(index);
        Some(Self {
            before: windows,
            expanded,
            after,
            evidence: UtrRegionRetryEvidence {
                region,
                replaced_response_index: index,
                initial_window: initial.into(),
                retry_window: expanded.into(),
            },
        })
    }

    pub(super) async fn replay<'input>(
        self,
        run: &RecognitionRun<'input>,
    ) -> Result<Option<CompletedPartialRecognition<'input>>, crate::error::ServerError> {
        let read = |window| run.replay_cached(window_key(run.input, window));
        let expanded = match read(self.expanded).await {
            Ok(Some(response)) => response,
            Ok(None) => return Ok(None),
            // This is an optional request. Decline its evidence and keep
            // the ordinary schedule's normal cache error handling.
            Err(crate::error::ServerError::Persistence(error)) => {
                warn!(run.input.filename, %error, "Wider UTR cache row could not be admitted");
                return Ok(None);
            }
            Err(other) => return Err(other),
        };
        let read_unchanged = |windows: Vec<FaWindow>| async move {
            let mut responses = Vec::with_capacity(windows.len());
            for window in windows {
                let Some(response) = read(window).await? else {
                    return Ok(None);
                };
                responses.push((window, response));
            }
            Ok::<_, crate::error::ServerError>(Some(responses))
        };
        let Some(before) = read_unchanged(self.before).await? else {
            return Ok(None);
        };
        let Some(after) = read_unchanged(self.after).await? else {
            return Ok(None);
        };
        let mut before = before.into_iter();
        let replacement = (self.expanded, expanded);
        let ((first_window, first_response), replacement_after_first) = match before.next() {
            Some(first) => (first, Some(replacement)),
            None => (replacement, None),
        };
        let remaining = before
            .chain(replacement_after_first)
            .chain(after)
            .map(|(window, response)| run.convert(response, window))
            .collect();
        info!(
            run.input.filename,
            replacement = self.evidence.replaced_response_index,
            "Replaying a wider cached UTR window for one unresolved region"
        );
        Ok(Some(CompletedPartialRecognition {
            windows: Box::new(RecognizedWindows {
                first: run.convert(first_response, first_window),
                remaining,
            }),
            language: run.input.lang,
            engine: run.input.recognizer.engine(),
            region_retry: Some(self.evidence),
        }))
    }
}

fn window_key(
    recognition: UtrRecognition<'_>,
    window: FaWindow,
) -> crate::chat_ops::fa::RecordingKey {
    recognition.audio.identity().utr_window_key(
        recognition.recognizer.engine(),
        &window,
        recognition.lang,
    )
}

/// A single window request owns the window used for both cache admission
/// and response conversion. It cannot advance the attempt.
struct PendingWindow<'run, 'input> {
    window: FaWindow,
    run: &'run RecognitionRun<'input>,
    backend: NonRevAsrBackend,
}

enum WindowOutcome<T> {
    Recognized(T),
    Stopped(PartialExecutionStop),
}

impl PendingWindow<'_, '_> {
    /// Transfer the converted response directly to the attempt's ledger.
    /// The request returns a small acknowledgement or the typed stop.
    async fn recognize<T>(
        self,
        record: impl FnOnce(ProjectedRecognitionWindow) -> T,
    ) -> Result<WindowOutcome<T>, crate::error::ServerError> {
        let recognition = self.run.input;
        let window = self.window;
        // The window's edges, for the log lines below.
        let (start_ms, end_ms) = (window.audio_start().get(), window.end().get());
        let key = window_key(recognition, window);
        let cached = self.run.lookup(key).await?;
        let response = match cached {
            UtrAsrCacheLookup::Hit(cached) => {
                info!(
                    recognition.filename,
                    start_ms, end_ms, "UTR segment cache hit"
                );
                *cached
            }
            // The full-recording route may still replay a whole-recording row.
            UtrAsrCacheLookup::Refused(missing) => {
                return Ok(WindowOutcome::Stopped(
                    PartialExecutionStop::RequiredCacheMiss {
                        window: window.into(),
                        missing,
                    },
                ));
            }
            UtrAsrCacheLookup::Miss(miss) => {
                let path = match crate::ensure_wav::extract_audio_segment(
                    recognition.audio.audio_path(),
                    window,
                )
                .await
                {
                    Ok(path) => path,
                    Err(error) => {
                        warn!(
                            recognition.filename, error = %error, start_ms, end_ms,
                            "Failed to extract audio segment, falling back to full UTR"
                        );
                        drop(miss);
                        return Ok(WindowOutcome::Stopped(
                            PartialExecutionStop::SegmentExtraction {
                                window: window.into(),
                                error: error.to_string(),
                            },
                        ));
                    }
                };
                let budget = Some(DecodeBudgetSeconds::for_duration_ms(window.len().0));
                match miss
                    .infer_segment(self.backend, &path, budget, self.run)
                    .await
                {
                    Ok(inferred) => inferred.commit(recognition.filename).await,
                    Err(error) => {
                        warn!(
                            recognition.filename, error = %error,
                            "UTR segment ASR failed, falling back to full-file recovery"
                        );
                        return Ok(WindowOutcome::Stopped(PartialExecutionStop::Recognition {
                            window: window.into(),
                            error: error.to_string(),
                        }));
                    }
                }
            }
        };
        let conversion = self.run.convert(response, window);
        Ok(WindowOutcome::Recognized(record(conversion)))
    }
}
