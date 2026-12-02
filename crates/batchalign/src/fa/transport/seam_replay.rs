//! Model-free comparison at the contextual reply's ownership boundary.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::num::NonZeroU64;
use std::rc::Rc;

use super::*;
use crate::api::{AudioPositionSeconds, DurationMs, NonNegativeSeconds};
use crate::chat_ops::fa::coordinates::{FaWindow, FileMs, Ms, Recording};
use crate::chat_ops::fa::resource_partition::test_support::{DeclaredModel, context_partition};
use crate::chat_ops::fa::{FaGroup, FaWord, TimeSpan};
use crate::engine_reports::FaCacheNamespace;
use crate::fa::units::{UnitLedger, test_support::plan_for};
use crate::types::engines::FaEngineName;
use crate::types::traces::FaEvidenceSourceTrace;
use crate::types::worker_v2::{
    ExecuteResponseV2, IndexedWordTimingResultV2, IndexedWordTimingV2, PreparedAudioEncodingV2,
    TaskResultV2, WhisperTokenTimingResultV2, WhisperTokenTimingV2, WorkerRequestIdV2,
};
use crate::worker::artifacts_v2::PreparedArtifactRuntimeV2;
use crate::worker::error::WorkerError;
use talkbank_model::{UtteranceIdx, WordIdx};

/// The authored source digest and the exact worker inputs produced from it.
struct FixtureRecording {
    digest: blake3::Hash,
    decoded: Vec<DecodedWindow>,
}

impl FixtureRecording {
    async fn authored(
        seed: u8,
        rate_hz: u32,
        deciseconds: u32,
        windows: impl IntoIterator<Item = FaWindow>,
    ) -> Self {
        let artifacts = PreparedArtifactRuntimeV2::new("seam-fixture").unwrap();
        let source = artifacts.root().join("authored.wav");
        crate::media::probe::fixtures::write_pcm_wav_at_rate(&source, seed, deciseconds, rate_hz);
        let digest = blake3::hash(&std::fs::read(&source).unwrap());
        let mut decoded = Vec::new();
        for (ordinal, window) in windows.into_iter().enumerate() {
            let audio = artifacts
                .store()
                .extract_prepared_audio_segment_f32le(
                    &format!("seam-{ordinal}").into(),
                    &source,
                    window,
                )
                .await
                .unwrap();
            assert_eq!(audio.encoding, PreparedAudioEncodingV2::PcmF32le);
            assert_eq!(audio.channels.0, 1);
            assert_eq!(audio.sample_rate_hz.0, 16_000);
            let samples = std::fs::read(&*audio.path).unwrap();
            assert_eq!(audio.byte_offset.0, 0);
            assert_eq!(samples.len() as u64, audio.byte_len.0);
            assert_eq!(audio.byte_len.0, audio.frame_count.0 * 4);
            decoded.push(DecodedWindow { window, samples });
        }
        Self { digest, decoded }
    }

    fn prepare<'pcm, 'unit>(
        &'pcm self,
        ticket: ReplyTicket<'unit>,
        recipe: DecoderRecipe,
    ) -> PreparedSeamRequest<'pcm, 'unit> {
        let request = ticket.unit().window();
        let decoded_window = match recipe {
            DecoderRecipe::IndependentCrop => request,
            DecoderRecipe::SharedDecode => request.recording().whole_window(),
        };
        let audio = self
            .decoded
            .iter()
            .find(|audio| audio.window == decoded_window)
            .expect("fixture decoded the selected window")
            .admit(request)
            .expect("the decode supplies a nonempty view for this request");
        PreparedSeamRequest {
            ticket,
            recording: PreparedRecording {
                digest: self.digest,
                recipe,
                audio,
            },
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum DecoderRecipe {
    IndependentCrop,
    SharedDecode,
}

struct DecodedWindow {
    window: FaWindow,
    samples: Vec<u8>,
}

impl DecodedWindow {
    fn admit(&self, request: FaWindow) -> Option<PreparedPcmView<'_>> {
        let origin = request.audio_start();
        let offsets = pcm_offsets(
            self.window.audio_start(),
            TimeSpan::new(origin.get(), request.end().get()),
        )?;
        let samples = self
            .samples
            .get(offsets.start..offsets.end.min(self.samples.len()))?;
        if samples.is_empty() {
            return None;
        }
        Some(PreparedPcmView { origin, samples })
    }
}

/// The available PCM within a request's nominal extent. A view can borrow a
/// standalone crop or a bounded slice of a shared decode.
#[derive(Clone, Copy)]
struct PreparedPcmView<'a> {
    origin: FileMs,
    samples: &'a [u8],
}

impl PreparedPcmView<'_> {
    /// Interpret a candidate on the declared recording clock, then inspect
    /// the bytes actually decoded at those frame positions.
    fn samples_for(&self, span: TimeSpan) -> Option<&[u8]> {
        self.samples.get(pcm_offsets(self.origin, span)?)
    }
}

fn pcm_offsets(origin: FileMs, span: TimeSpan) -> Option<std::ops::Range<usize>> {
    // Admission to DecodedWindow checked for 16 kHz mono float32.
    const BYTES_PER_MS: u64 = 16 * size_of::<f32>() as u64;
    let offset =
        |ms: u64| usize::try_from(ms.checked_sub(origin.get())?.checked_mul(BYTES_PER_MS)?).ok();
    Some(offset(span.start_ms)?..offset(span.end_ms)?)
}

#[derive(Clone, Copy)]
struct PreparedRecording<'pcm> {
    digest: blake3::Hash,
    recipe: DecoderRecipe,
    audio: PreparedPcmView<'pcm>,
}

#[must_use = "a prepared request owns the sole reply ticket"]
struct PreparedSeamRequest<'pcm, 'unit> {
    ticket: ReplyTicket<'unit>,
    recording: PreparedRecording<'pcm>,
}

struct SubmittedSeamRequest<'pcm> {
    id: WorkerRequestIdV2,
    recording: PreparedRecording<'pcm>,
}

struct CapturedProducer {
    original_request_id: WorkerRequestIdV2,
    raw: ReplayableFaRawEvidence,
}

impl CapturedProducer {
    fn same_model(&self, other: &Self) -> bool {
        self.raw.requested_engine() == other.raw.requested_engine()
            && self.raw.request_engine_version() == other.raw.request_engine_version()
    }
}

enum EvidenceRetention {
    Retain,
    Missing,
}

impl<'pcm, 'unit> PreparedSeamRequest<'pcm, 'unit> {
    /// Consume the one reply ticket with the prepared audio presented to the
    /// authored worker. Only the reply with this execution ID reaches admission.
    fn submit(
        self,
        engine: FaEngineName,
        namespace: &FaCacheNamespace,
        route: FaEvidenceRoute,
        retention: EvidenceRetention,
        worker: impl FnOnce(&SubmittedSeamRequest<'_>) -> ExecuteResponseV2,
    ) -> Result<SeamReply<'pcm, 'unit>, ServerError> {
        let request = SubmittedSeamRequest {
            id: uuid::Uuid::new_v4().to_string().into(),
            recording: self.recording,
        };
        let reply = worker(&request);
        if reply.request_id() != &request.id {
            return Err(
                WorkerError::Protocol("seam reply has a different request id".into()).into(),
            );
        }
        let evidence = FaUnitEvidenceAdmission {
            requested_engine: engine,
            cache_namespace: namespace,
            unit: self.ticket.unit(),
        }
        .admit(&reply, route)?;
        let producer = match retention {
            EvidenceRetention::Retain => evidence.raw_evidence.map(|raw| {
                Rc::new(CapturedProducer {
                    original_request_id: request.id,
                    raw,
                })
            }),
            EvidenceRetention::Missing => None,
        };
        SeamReply::complete(
            self.ticket,
            request.recording,
            evidence.timings,
            FaEvidenceSourceTrace::Inference,
            producer,
        )
    }

    /// A receiver-side cardinality failure has no versioned worker evidence.
    fn observe_short_population(self) -> Result<SeamReply<'pcm, 'unit>, ServerError> {
        SeamReply::complete(
            self.ticket,
            self.recording,
            Vec::new(),
            FaEvidenceSourceTrace::Inference,
            None,
        )
    }
}

struct SeamReply<'pcm, 'unit> {
    unit: &'unit DispatchUnit<'unit>,
    recording: PreparedRecording<'pcm>,
    timings: Vec<Option<TimeSpan>>,
    evidence: SeamEvidence,
}

enum SeamEvidence {
    Versioned(Rc<CapturedProducer>),
    MissingProducer,
    Refused,
}

impl<'pcm, 'unit> SeamReply<'pcm, 'unit> {
    fn complete(
        ticket: ReplyTicket<'unit>,
        recording: PreparedRecording<'pcm>,
        timings: Vec<Option<WordTiming>>,
        source: FaEvidenceSourceTrace,
        producer: Option<Rc<CapturedProducer>>,
    ) -> Result<Self, ServerError> {
        let unit = ticket.unit();
        let admitted = ticket.bind_observed(timings, source);
        let (timings, disposition) = admitted.observation();
        let captured = Self {
            unit,
            recording,
            timings: timings
                .iter()
                .map(|timing| {
                    timing
                        .as_ref()
                        .map(|timing| TimeSpan::new(timing.start_ms, timing.end_ms))
                })
                .collect(),
            evidence: match (disposition, producer) {
                (FaEvidenceSourceTrace::Refused | FaEvidenceSourceTrace::Unaligned, _) => {
                    SeamEvidence::Refused
                }
                (_, Some(producer)) => SeamEvidence::Versioned(producer),
                (_, None) => SeamEvidence::MissingProducer,
            },
        };
        admitted.deliver()?;
        Ok(captured)
    }

    fn replay_at(&self, ticket: ReplyTicket<'unit>) -> Result<Self, ServerError> {
        let SeamEvidence::Versioned(original) = &self.evidence else {
            return Err(
                WorkerError::Protocol("seam reply has no replayable evidence".into()).into(),
            );
        };
        let unit = ticket.unit();
        if unit.scope() != self.unit.scope() {
            return Err(
                WorkerError::Protocol("seam replay has a different request scope".into()).into(),
            );
        }
        let raw = ReplayableFaRawEvidence::decode(
            serde_json::to_value(&original.raw).unwrap(),
            original.raw.requested_engine(),
            original.raw.request_engine_version(),
            original.raw.expected_words(),
            unit.cache_key(),
        )
        .unwrap();
        // Reparse and keep the original PCM view. An alias cannot supply
        // a second decode or manufacture a new invocation identity.
        let timings = replay_input_evidence(raw, unit.input())?.into_timings();
        Self::complete(
            ticket,
            self.recording,
            timings,
            FaEvidenceSourceTrace::RawEvidenceReplay,
            Some(Rc::clone(original)),
        )
    }
}

#[derive(Debug, PartialEq, Eq)]
enum Unavailable {
    DifferentRecording,
    DifferentRecipe,
    SameRequest,
    MissingProducerEvidence,
    DifferentProducer,
    RefusedReply,
}

enum ReplyComparison<'pcm, 'unit> {
    Unavailable(Unavailable),
    Comparable(Box<ComparableReplies<'pcm, 'unit>>),
}

/// Owns both contextual answer views. Only verified matching recording and
/// producer evidence, with two distinct observations, can reach the join.
struct ComparableReplies<'pcm, 'unit>([SeamReply<'pcm, 'unit>; 2]);

impl<'pcm, 'unit> ReplyComparison<'pcm, 'unit> {
    fn admit(replies: [SeamReply<'pcm, 'unit>; 2]) -> Self {
        let [left, right] = &replies;
        if left.recording.digest != right.recording.digest {
            return Self::Unavailable(Unavailable::DifferentRecording);
        }
        if left.recording.recipe != right.recording.recipe {
            return Self::Unavailable(Unavailable::DifferentRecipe);
        }
        use SeamEvidence::{MissingProducer, Refused, Versioned};
        match (&left.evidence, &right.evidence) {
            (Refused, _) | (_, Refused) => Self::Unavailable(Unavailable::RefusedReply),
            (Versioned(left), Versioned(right))
                if left.original_request_id == right.original_request_id =>
            {
                Self::Unavailable(Unavailable::SameRequest)
            }
            (Versioned(left), Versioned(right)) if left.same_model(right) => {
                Self::Comparable(Box::new(ComparableReplies(replies)))
            }
            (Versioned(_), Versioned(_)) => Self::Unavailable(Unavailable::DifferentProducer),
            (MissingProducer, _) | (_, MissingProducer) => {
                Self::Unavailable(Unavailable::MissingProducerEvidence)
            }
        }
    }

    fn findings(self) -> Result<Vec<(String, Finding)>, Unavailable> {
        match self {
            Self::Unavailable(cause) => Err(cause),
            Self::Comparable(replies) => Ok(replies.compare()),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Finding {
    Exact,
    OverlappingConflict,
    DisjointConflict,
    OutsideCommonAudio,
    DifferentPreparedAudio,
    OwnerUntimed,
    ContextUntimed,
    BothUntimed,
}

/// Interval geometry can be compared only once both model inputs have
/// supplied identical samples for each reported candidate interval.
struct SampleMatchedTimings([Option<TimeSpan>; 2]);

impl SampleMatchedTimings {
    fn admit(
        audio: [&PreparedPcmView<'_>; 2],
        candidates: [Option<TimeSpan>; 2],
    ) -> Result<Self, Finding> {
        let ranges = match candidates {
            [Some(owner), Some(context)]
                if owner.start_ms <= context.end_ms && context.start_ms <= owner.end_ms =>
            {
                [
                    Some(TimeSpan::new(
                        owner.start_ms.min(context.start_ms),
                        owner.end_ms.max(context.end_ms),
                    )),
                    None,
                ]
            }
            distinct => distinct,
        };
        for span in ranges.into_iter().flatten() {
            let (Some(left), Some(right)) =
                (audio[0].samples_for(span), audio[1].samples_for(span))
            else {
                return Err(Finding::OutsideCommonAudio);
            };
            if left != right {
                return Err(Finding::DifferentPreparedAudio);
            }
        }
        Ok(Self(candidates))
    }

    fn compare(self) -> Finding {
        match self.0 {
            [Some(a), Some(b)] if a == b => Finding::Exact,
            [Some(a), Some(b)] if a.start_ms.max(b.start_ms) < a.end_ms.min(b.end_ms) => {
                Finding::OverlappingConflict
            }
            [Some(_), Some(_)] => Finding::DisjointConflict,
            [Some(_), None] => Finding::ContextUntimed,
            [None, Some(_)] => Finding::OwnerUntimed,
            [None, None] => Finding::BothUntimed,
        }
    }
}

impl ComparableReplies<'_, '_> {
    fn compare(&self) -> Vec<(String, Finding)> {
        self.0
            .iter()
            .enumerate()
            .flat_map(|(index, owner)| {
                let context = &self.0[1 - index];
                owner.unit.owned_range().filter_map(move |owned| {
                    let word = &owner.unit.words()[owned];
                    let borrowed = context
                        .unit
                        .words()
                        .iter()
                        .position(|candidate| candidate == word)?;
                    let result = match SampleMatchedTimings::admit(
                        [&owner.recording.audio, &context.recording.audio],
                        [owner.timings[owned], context.timings[borrowed]],
                    ) {
                        Ok(admitted) => admitted.compare(),
                        Err(reason) => reason,
                    };
                    Some((word.stable_id(), result))
                })
            })
            .collect()
    }
}

#[derive(Clone, Copy, Debug)]
enum Control {
    Agreement,
    SameOccurrenceDifferentBoundaries,
    RepeatedOccurrence,
    OutsideCommonAudio,
    FractionalResamplePhase,
    FractionalSharedDecode,
    ResampledEdgeDifference,
    ShortDecode,
    MissingOwner,
    MissingRaw,
    Refused,
    DifferentRecording,
    DifferentRecipe,
    DifferentProducer,
    UnversionedFallback,
    SameRequestReplay,
    ForeignReply,
}

enum ExpectedControl {
    Comparison(Result<[Finding; 2], Unavailable>),
    ForeignReplyRejected,
}

impl Control {
    fn windows(self, recording: &Recording) -> [FaWindow; 2] {
        let limits = match self {
            Self::SameRequestReplay => [(0, 1_000); 2],
            Self::ShortDecode => [(0, 1_000), (251, 1_000)],
            _ => [(0, 750), (251, 1_000)],
        };
        limits.map(|(start, end)| {
            FaWindow::within(recording, FileMs::new(start), FileMs::new(end)).unwrap()
        })
    }

    fn reply(
        request: &SubmittedSeamRequest<'_>,
        rows: [Option<(u64, u64)>; 2],
    ) -> ExecuteResponseV2 {
        let offset = request.recording.audio.origin.get();
        let indexed_timings = rows
            .map(|span| {
                span.map(|(start, end)| IndexedWordTimingV2 {
                    start_ms: DurationMs(start - offset),
                    end_ms: DurationMs(end - offset),
                    confidence: Some(0.8),
                })
            })
            .to_vec();
        ExecuteResponseV2::success(
            request.id.clone(),
            TaskResultV2::IndexedWordTimingResult(IndexedWordTimingResultV2 { indexed_timings }),
            NonNegativeSeconds::ZERO,
        )
    }

    fn fallback(request: &SubmittedSeamRequest<'_>) -> ExecuteResponseV2 {
        ExecuteResponseV2::success(
            request.id.clone(),
            TaskResultV2::WhisperTokenTimingResult(WhisperTokenTimingResultV2 {
                attention_capture: None,
                tokens: [0.15, 0.35]
                    .into_iter()
                    .map(|seconds| WhisperTokenTimingV2 {
                        text: "echo".to_owned(),
                        time_s: AudioPositionSeconds::try_from(seconds).unwrap(),
                    })
                    .collect(),
            }),
            NonNegativeSeconds::ZERO,
        )
    }
}

/// Guards: Bound contextual replies reveal seam conflicts and unavailable comparisons without changing an owned output slot. A worker reply with the wrong wire ID cannot complete a slot.
/// Kind: journey
/// Not a type: Independent decodes may disagree in overlapping frames or finish before the nominal window ends. Worker wire bytes can name a different invocation or report conflicting timing for equal samples.
/// State: Authored WAVs at 16, 44.1 and 48 kHz go through the actual prepared-audio store to compare independently decoded crops and views of one shared decode. Worker-shaped replies exercise transport admission and the receiver ledger.
/// Concurrency: Each fixture owns its inputs, reply tickets and output. No live worker or service is used.
#[tokio::test]
async fn contextual_fa_replay_compares_evidence_without_changing_owned_timings() {
    const EARLY: Option<(u64, u64)> = Some((400, 440));
    const LATE: Option<(u64, u64)> = Some((600, 640));
    const CROP_EDGE: Option<(u64, u64)> = Some((251, 280));
    let recording = Recording::of_duration(Ms(1_000)).unwrap();
    let distinct_windows = Control::Agreement.windows(&recording);
    let shared = Control::SameRequestReplay.windows(&recording)[0];
    let original =
        FixtureRecording::authored(1, 16_000, 10, distinct_windows.into_iter().chain([shared]))
            .await;
    let other = FixtureRecording::authored(2, 16_000, 10, [distinct_windows[1]]).await;
    let fractional =
        FixtureRecording::authored(1, 44_100, 10, distinct_windows.into_iter().chain([shared]))
            .await;
    let integer = FixtureRecording::authored(1, 48_000, 10, distinct_windows).await;
    let short =
        FixtureRecording::authored(1, 16_000, 9, Control::ShortDecode.windows(&recording)).await;
    let engine = FaEngineName::Wave2Vec;
    let namespace = FaCacheNamespace::for_test("fixture-producer-v1");
    let different_namespace = FaCacheNamespace::for_test("fixture-producer-v2");
    let source = FaGroup::test_fixture(
        TimeSpan::new(0, 1_000),
        (0..2)
            .map(|word| FaWord {
                utterance_index: UtteranceIdx::new(0),
                utterance_word_index: WordIdx::new(word),
                text: "echo".into(),
            })
            .collect(),
        vec![UtteranceIdx::new(0)],
    );
    let crate::chat_ops::fa::GroupSpan::Single(single) = source.span() else {
        panic!("one fixture source")
    };
    for (control, expected) in [
        (Control::Agreement, Ok([Finding::Exact, Finding::Exact])),
        (
            Control::SameOccurrenceDifferentBoundaries,
            Ok([Finding::OverlappingConflict, Finding::Exact]),
        ),
        (
            Control::RepeatedOccurrence,
            Ok([Finding::DisjointConflict, Finding::Exact]),
        ),
        (
            Control::OutsideCommonAudio,
            Ok([Finding::OutsideCommonAudio, Finding::Exact]),
        ),
        (
            Control::FractionalResamplePhase,
            Ok([Finding::DifferentPreparedAudio; 2]),
        ),
        (Control::FractionalSharedDecode, Ok([Finding::Exact; 2])),
        (
            Control::ResampledEdgeDifference,
            Ok([Finding::DifferentPreparedAudio, Finding::Exact]),
        ),
        (
            Control::ShortDecode,
            Ok([Finding::Exact, Finding::OutsideCommonAudio]),
        ),
        (
            Control::MissingOwner,
            Ok([Finding::OwnerUntimed, Finding::Exact]),
        ),
        (
            Control::MissingRaw,
            Err(Unavailable::MissingProducerEvidence),
        ),
        (Control::Refused, Err(Unavailable::RefusedReply)),
        (
            Control::DifferentRecording,
            Err(Unavailable::DifferentRecording),
        ),
        (Control::DifferentRecipe, Err(Unavailable::DifferentRecipe)),
        (
            Control::DifferentProducer,
            Err(Unavailable::DifferentProducer),
        ),
        (
            Control::UnversionedFallback,
            Err(Unavailable::MissingProducerEvidence),
        ),
        (Control::SameRequestReplay, Err(Unavailable::SameRequest)),
    ]
    .into_iter()
    .map(|(control, expected)| (control, ExpectedControl::Comparison(expected)))
    .chain([(Control::ForeignReply, ExpectedControl::ForeignReplyRejected)])
    {
        let mut probe = DeclaredModel::AudioSamples {
            maximum: NonZeroU64::new(16_000).unwrap(),
        };
        let windows = control.windows(&recording);
        let split = context_partition(single.request(), windows, &mut probe)
            .await
            .unwrap()
            .finish(|piece, prepared| prepared.verify_for(piece));
        let groups = [FaGroup::from_resource_split(split)];
        let plan = plan_for(&groups);
        let opened = UnitLedger::open(&plan);
        let [left, right] = opened
            .replies
            .try_into()
            .expect("adjacent contextual pieces");
        let rows = match control {
            Control::SameOccurrenceDifferentBoundaries => [Some((410, 450)), LATE],
            Control::RepeatedOccurrence => [LATE, LATE],
            Control::ResampledEdgeDifference => [CROP_EDGE, LATE],
            Control::ShortDecode => [EARLY, Some((930, 960))],
            _ => [EARLY, LATE],
        };
        let left_owned = match control {
            Control::MissingOwner => None,
            Control::OutsideCommonAudio => Some((100, 140)),
            Control::ResampledEdgeDifference => CROP_EDGE,
            _ => EARLY,
        };
        let (left_audio, recipe) = match control {
            Control::FractionalResamplePhase => (&fractional, DecoderRecipe::IndependentCrop),
            Control::FractionalSharedDecode => (&fractional, DecoderRecipe::SharedDecode),
            Control::ResampledEdgeDifference => (&integer, DecoderRecipe::IndependentCrop),
            Control::ShortDecode => (&short, DecoderRecipe::IndependentCrop),
            _ => (&original, DecoderRecipe::IndependentCrop),
        };
        let left_capture = left_audio
            .prepare(left, recipe)
            .submit(
                engine,
                &namespace,
                FaEvidenceRoute::Direct,
                EvidenceRetention::Retain,
                |request| Control::reply(request, [left_owned, rows[1]]),
            )
            .unwrap();
        let expected = match expected {
            ExpectedControl::Comparison(expected) => expected,
            ExpectedControl::ForeignReplyRejected => {
                let result = left_audio.prepare(right, recipe).submit(
                    engine,
                    &namespace,
                    FaEvidenceRoute::Direct,
                    EvidenceRetention::Retain,
                    |request| {
                        let mut wire = serde_json::to_value(Control::reply(request, rows)).unwrap();
                        wire["request_id"] = serde_json::json!("another-execution");
                        serde_json::from_value(wire).unwrap()
                    },
                );
                assert!(matches!(
                    result,
                    Err(ServerError::Worker(WorkerError::Protocol(message)))
                        if message.contains("different request id")
                ));
                assert!(matches!(
                    opened.ledger.assemble("foreign reply"),
                    Err(ServerError::Validation(message)) if message.ends_with("[1]")
                ));
                continue;
            }
        };
        let (right_capture, right_owned) = match control {
            Control::SameRequestReplay => (left_capture.replay_at(right).unwrap(), LATE),
            Control::Refused => (
                left_audio
                    .prepare(right, recipe)
                    .observe_short_population()
                    .unwrap(),
                None,
            ),
            Control::UnversionedFallback => {
                let capture = left_audio
                    .prepare(right, recipe)
                    .submit(
                        engine,
                        &namespace,
                        FaEvidenceRoute::Fallback {
                            constraint: FaEngineConstraint::CtcTargetsTooLong,
                        },
                        EvidenceRetention::Retain,
                        Control::fallback,
                    )
                    .unwrap();
                let observed = capture.timings[1].expect("the fallback times its owned word");
                (capture, Some((observed.start_ms, observed.end_ms)))
            }
            _ => {
                let (recording, recipe, namespace, retention) = match control {
                    Control::DifferentRecording => {
                        (&other, recipe, &namespace, EvidenceRetention::Retain)
                    }
                    Control::DifferentRecipe => (
                        left_audio,
                        DecoderRecipe::SharedDecode,
                        &namespace,
                        EvidenceRetention::Retain,
                    ),
                    Control::DifferentProducer => (
                        left_audio,
                        recipe,
                        &different_namespace,
                        EvidenceRetention::Retain,
                    ),
                    Control::MissingRaw => {
                        (left_audio, recipe, &namespace, EvidenceRetention::Missing)
                    }
                    _ => (left_audio, recipe, &namespace, EvidenceRetention::Retain),
                };
                let capture = recording
                    .prepare(right, recipe)
                    .submit(
                        engine,
                        namespace,
                        FaEvidenceRoute::Direct,
                        retention,
                        |request| Control::reply(request, rows),
                    )
                    .unwrap();
                (capture, rows[1])
            }
        };

        let resolved = opened.ledger.assemble("seam experiment").unwrap();
        let comparison = ReplyComparison::admit([left_capture, right_capture]);
        let findings = comparison.findings();
        eprintln!("{control:?}: {findings:?}");
        match expected {
            Ok(expected) => {
                let found = findings.unwrap();
                assert_eq!(
                    found,
                    Vec::from([
                        ("u0:w0".to_owned(), expected[0]),
                        ("u0:w1".to_owned(), expected[1])
                    ]),
                    "{control:?}"
                );
            }
            Err(cause) => assert_eq!(findings.unwrap_err(), cause, "{control:?}"),
        }
        let [group] = resolved.try_into().ok().unwrap();
        let (owned, _) = group.into_projection();
        let written: Vec<_> = owned
            .iter()
            .map(|timing| timing.as_ref().map(|span| (span.start_ms, span.end_ms)))
            .collect();
        assert_eq!(written, [left_owned, right_owned], "{control:?}");
    }
}
