use super::*;
use batchalign_transform::asr_postprocess::AsrWord;

fn word(text: &str, start_ms: Option<i64>, end_ms: Option<i64>) -> AsrWord {
    AsrWord::new(text, start_ms, end_ms)
}

#[test]
fn speaker_indices_use_the_same_lexical_label_coordinates_as_turn_artifacts() {
    let chunks = vec![PreparedMonologueChunk {
        speaker: SpeakerIndex(0),
        words: vec![
            word("first", Some(0), Some(500)),
            word("second", Some(500), Some(1_000)),
        ],
    }];
    let segments = vec![
        SpeakerSegment {
            interval: batchalign_types::interval::AdmittedInterval::admit_millis(0, 500)
                .expect("an ordered fixture span"),
            speaker: "SPEAKER_01".into(),
        },
        SpeakerSegment {
            interval: batchalign_types::interval::AdmittedInterval::admit_millis(500, 1_000)
                .expect("an ordered fixture span"),
            speaker: "SPEAKER_00".into(),
        },
    ];

    let observation = project_speakers_onto_chunks(chunks, &segments);
    let projected = observation.admit(SpeakerProjectionPolicy::BestEffortWithReviewEvidenceV1);

    assert_eq!(projected.chunks()[0].speaker, SpeakerIndex(1));
    assert_eq!(projected.chunks()[1].speaker, SpeakerIndex(0));
}

#[test]
fn uncovered_words_remain_in_the_dedicated_label_space() {
    let chunks = vec![PreparedMonologueChunk {
        speaker: SpeakerIndex(0),
        words: vec![
            word("hello", Some(0), Some(500)),
            word("later", Some(2_000), Some(2_500)),
        ],
    }];
    let segments = vec![SpeakerSegment {
        interval: batchalign_types::interval::AdmittedInterval::admit_millis(0, 500)
            .expect("an ordered fixture span"),
        speaker: "A".into(),
    }];

    let observation = project_speakers_onto_chunks(chunks, &segments);
    let stats = observation.stats();
    let projected = observation.admit(SpeakerProjectionPolicy::BestEffortWithReviewEvidenceV1);

    assert_eq!(projected.chunks().len(), 1);
    assert_eq!(projected.chunks()[0].speaker, SpeakerIndex(0));
    assert_eq!(stats.unattested_timed_words, 1);
}

#[test]
fn gaps_choose_the_nearest_dedicated_segment_without_phantom_speakers() {
    let chunks = vec![PreparedMonologueChunk {
        speaker: SpeakerIndex(7),
        words: vec![
            word("left", Some(0), Some(200)),
            word("near_right", Some(850), Some(950)),
            word("right", Some(1_000), Some(1_200)),
        ],
    }];
    let segments = vec![
        SpeakerSegment {
            interval: batchalign_types::interval::AdmittedInterval::admit_millis(0, 200)
                .expect("an ordered fixture span"),
            speaker: "A".into(),
        },
        SpeakerSegment {
            interval: batchalign_types::interval::AdmittedInterval::admit_millis(1_000, 1_200)
                .expect("an ordered fixture span"),
            speaker: "B".into(),
        },
    ];

    let observation = project_speakers_onto_chunks(chunks, &segments);
    let stats = observation.stats();
    let projected = observation.admit(SpeakerProjectionPolicy::BestEffortWithReviewEvidenceV1);

    assert_eq!(projected.chunks().len(), 2);
    assert_eq!(projected.chunks()[0].speaker, SpeakerIndex(0));
    assert_eq!(projected.chunks()[1].speaker, SpeakerIndex(1));
    assert_eq!(projected.chunks()[1].words[0].text, "near_right");
    assert_eq!(stats.unattested_timed_words, 1);
    assert!(
        projected
            .chunks()
            .iter()
            .all(|chunk| chunk.speaker.as_usize() < 2)
    );
}

#[test]
fn empty_segments_preserve_chunks_exactly() {
    let chunks = vec![PreparedMonologueChunk {
        speaker: SpeakerIndex(4),
        words: vec![word("hello", Some(0), Some(500))],
    }];

    let observation = project_speakers_onto_chunks(chunks.clone(), &[]);
    let stats = observation.stats();
    let projected = observation.admit(SpeakerProjectionPolicy::BestEffortWithReviewEvidenceV1);

    assert_eq!(projected.chunks(), chunks);
    assert_eq!(stats, SpeakerProjectionStats::default());
    assert!(projected.evidence().needs_review());
    assert_eq!(
        projected.evidence().observations().summary().retained_asr,
        1
    );
    assert_eq!(
        projected.evidence().observations().assignments()[0].coordinate(),
        SpeakerCoordinate::Asr(4)
    );
}

fn segment(start: i64, end: i64, label: &str) -> SpeakerSegment {
    SpeakerSegment {
        interval: batchalign_types::interval::AdmittedInterval::admit_millis(start, end)
            .expect("ordered fixture"),
        speaker: label.into(),
    }
}

/// Guards: Untimed or malformed leading and trailing tokens retain the correct
/// timed fallback witness directly, switch witnesses at the next timed word and
/// use the first lexical label only in an entirely unresolved chunk.
/// Kind: policy
/// Not a type: A neighbor's address and the first label depend on the projection's actual intervals and chunk order.
/// State: none
/// Concurrency: none
#[test]
fn speaker_evidence_retains_untimed_default_and_neighbor_witnesses() {
    let segments = [segment(0, 80, "B"), segment(500, 1000, "A")];
    let chunks = vec![
        PreparedMonologueChunk {
            speaker: SpeakerIndex(7),
            words: vec![
                word("leading", None, None),
                word("also leading", None, None),
                word("timed", Some(100), Some(400)),
                word(".", None, None),
                word("broken", Some(-1), Some(100)),
                word("direct", Some(600), Some(650)),
                word("following", None, None),
            ],
        },
        PreparedMonologueChunk {
            speaker: SpeakerIndex(8),
            words: vec![word("untimed", None, None)],
        },
    ];
    let admitted = project_speakers_onto_chunks(chunks, &segments)
        .admit(SpeakerProjectionPolicy::BestEffortWithReviewEvidenceV1);
    let evidence = admitted.evidence().observations();
    let entries = evidence.assignments();
    let anchor = SourceWordAddress::new(0, 2);
    for leading in &entries[..2] {
        assert_eq!(
            leading.basis(),
            AssignmentBasis::FollowingWord { witness: anchor }
        );
    }
    assert_eq!(entries[2].basis(), AssignmentBasis::NearestSegment);
    assert_eq!(
        entries[2].timing(),
        TimingSupport::Gap {
            segment: SourceSegmentOrdinal(0),
            distance_ms: 20
        }
    );
    for trailing in &entries[3..5] {
        assert_eq!(
            trailing.basis(),
            AssignmentBasis::PreviousWord { witness: anchor }
        );
    }
    assert_eq!(entries[4].timing(), TimingSupport::InvalidInterval);
    assert_eq!(
        entries[6].basis(),
        AssignmentBasis::PreviousWord {
            witness: SourceWordAddress::new(0, 5)
        },
    );
    assert_eq!(entries[6].coordinate(), SpeakerCoordinate::Diarization(0));
    assert_eq!(entries[7].basis(), AssignmentBasis::FirstLabelDefault);
    assert_eq!(entries[7].coordinate(), SpeakerCoordinate::Diarization(0));
    let [preceding_run, following_run, default_run] = admitted.chunks() else {
        panic!("a speaker change splits the first chunk and preserves the second chunk");
    };
    assert_eq!(preceding_run.speaker, SpeakerIndex(1));
    assert_eq!(following_run.speaker, SpeakerIndex(0));
    assert_eq!(default_run.speaker, SpeakerIndex(0));
    let texts = |run: &PreparedMonologueChunk| {
        run.words
            .iter()
            .map(|word| word.text.as_str().to_owned())
            .collect::<Vec<_>>()
    };
    assert_eq!(
        texts(preceding_run),
        ["leading", "also leading", "timed", ".", "broken"]
    );
    assert_eq!(texts(following_run), ["direct", "following"]);
    assert_eq!(texts(default_run), ["untimed"]);
    assert_eq!(
        evidence.summary(),
        SpeakerAssignmentSummary {
            words: 8,
            directly_supported: 1,
            contested: 0,
            inferred: 6,
            defaulted: 1,
            retained_asr: 0,
        }
    );
    assert_eq!(
        evidence.stats(),
        SpeakerProjectionStats {
            unattested_timed_words: 2,
            speaker_boundaries: 1,
            ..SpeakerProjectionStats::default()
        }
    );
    assert!(
        admitted
            .evidence()
            .review_warning()
            .expect("review warning")
            .contains("defaulted=1")
    );
}

/// Guards: Equal overlaps choose the lower label coordinate, while an equal gap chooses the earlier original segment, with both overlap contributions retained.
/// Kind: policy
/// Not a type: Both tie policies and the inverse ordinal-to-label relationship depend on actual measured input segments.
/// State: none
/// Concurrency: none
#[test]
fn speaker_evidence_distinguishes_contested_ties_and_nearest_gap_fallback() {
    let chunks = vec![PreparedMonologueChunk {
        speaker: SpeakerIndex(9),
        words: vec![
            word("tie", Some(0), Some(100)),
            word("gap", Some(200), Some(300)),
        ],
    }];
    // Reversing labels keeps lexical overlap ties but the gap's original-order tie.
    let segments = [segment(0, 100, "B"), segment(0, 100, "A")];
    let admitted = project_speakers_onto_chunks(chunks, &segments)
        .admit(SpeakerProjectionPolicy::BestEffortWithReviewEvidenceV1);
    let entries = admitted.evidence().observations().assignments();
    assert_eq!(entries[0].coordinate(), SpeakerCoordinate::Diarization(0));
    assert_eq!(
        serde_json::to_value(entries[0].timing()).expect("serialize the overlap"),
        serde_json::json!({
            "kind": "overlap", "speakers": 2, "tied_winners": 2, "winning_overlap_ms": 100,
            "labels": [
                {"diarization_index": 0, "total_overlap_ms": 100, "segments": [
                    {"segment": 1, "start_ms": 0, "overlap_ms": 100}
                ]},
                {"diarization_index": 1, "total_overlap_ms": 100, "segments": [
                    {"segment": 0, "start_ms": 0, "overlap_ms": 100}
                ]}
            ],
        })
    );
    assert_eq!(entries[1].coordinate(), SpeakerCoordinate::Diarization(1));
    assert_eq!(
        entries[1].timing(),
        TimingSupport::Gap {
            segment: SourceSegmentOrdinal(0),
            distance_ms: 100
        }
    );
    assert_eq!(entries[1].basis(), AssignmentBasis::NearestSegment);
    assert_eq!(
        admitted.evidence().observations().stats(),
        SpeakerProjectionStats {
            contested_timed_words: 1,
            unattested_timed_words: 1,
            speaker_boundaries: 1,
        }
    );
    assert!(admitted.evidence().needs_review());
}

/// Guards: The standalone projection wire reports a direct single-label assignment without a review warning.
/// Kind: wire
/// Not a type: The selected policy is explicit, but observed support and its serialized summary still depend on the input intersections.
/// State: none
/// Concurrency: none
#[test]
fn speaker_evidence_wire_summary_is_derived_and_has_an_explicit_policy() {
    let chunks = vec![PreparedMonologueChunk {
        speaker: SpeakerIndex(3),
        words: vec![word("direct", Some(0), Some(100))],
    }];
    let admitted = project_speakers_onto_chunks(chunks, &[segment(0, 100, "A")])
        .admit(SpeakerProjectionPolicy::BestEffortWithReviewEvidenceV1);
    let wire = serde_json::to_value(admitted.evidence()).expect("speaker evidence wire");
    assert_eq!(wire["schema_version"], 2);
    assert_eq!(wire["policy"], "best_effort_with_review_evidence_v1");
    assert_eq!(wire["needs_review"], false);
    assert_eq!(wire["summary"]["words"], 1);
    assert_eq!(wire["summary"]["directly_supported"], 1);
    assert_eq!(
        wire["evidence"]["assignments"][0]["source"],
        serde_json::json!({"chunk":0,"word":0})
    );
    assert_eq!(
        wire["evidence"]["assignments"][0]["coordinate"],
        serde_json::json!({"space":"diarization","index":0})
    );
    assert!(admitted.evidence().review_warning().is_none());
}

#[test]
fn speaker_evidence_fingerprints_bind_exact_prepared_source_and_ordered_segments() {
    let chunks = vec![PreparedMonologueChunk {
        speaker: SpeakerIndex(3),
        words: vec![word("direct", Some(0), Some(100))],
    }];
    let segments = vec![segment(0, 100, "A"), segment(100, 200, "B")];
    let hash = |chunks: Vec<PreparedMonologueChunk>, segments: &[SpeakerSegment]| {
        serde_json::to_value(project_speakers_onto_chunks(chunks, segments).observations())
            .expect("source fingerprints")
    };
    let original = hash(chunks.clone(), &segments);
    assert_eq!(original, hash(chunks.clone(), &segments));
    for change in 0..5 {
        let mut changed = chunks.clone();
        match change {
            0 => changed[0].speaker = SpeakerIndex(4),
            1 => {
                changed[0].words[0].text =
                    batchalign_transform::asr_postprocess::AsrNormalizedText::new("different")
            }
            2 => changed[0].words[0].start_ms = None,
            3 => changed[0].words[0].end_ms = Some(99),
            _ => {
                changed[0].words[0].kind = batchalign_transform::asr_postprocess::WordKind::Retrace
            }
        }
        assert_ne!(
            original["input_chunks_blake3"],
            hash(changed, &segments)["input_chunks_blake3"]
        );
    }
    let mut reordered = segments.clone();
    reordered.reverse();
    assert_ne!(
        original["segments_blake3"],
        hash(chunks.clone(), &reordered)["segments_blake3"]
    );
    let mut relabeled = segments.clone();
    relabeled[0].speaker = "C".into();
    assert_ne!(
        original["segments_blake3"],
        hash(chunks.clone(), &relabeled)["segments_blake3"]
    );
    let mut retimed = segments.clone();
    retimed[0] = segment(0, 99, "A");
    assert_ne!(
        original["segments_blake3"],
        hash(chunks, &retimed)["segments_blake3"]
    );
}
