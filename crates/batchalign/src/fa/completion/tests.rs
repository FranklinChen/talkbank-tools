use super::*;
use crate::chat_ops::fa::WordGapHealing;
use crate::engine_reports::FaCacheNamespace;
use crate::fa::{FaInputDocument, input::FaAdmission};
use talkbank_model::Location;
use talkbank_model::alignment::WorSlotMembershipPolicy;
use talkbank_model::alignment::helpers::{WordItemMut, walk_words_mut};
use talkbank_model::model::{Bullet, FileStem, TranscriptName};

fn attempt(words: &str) -> (talkbank_model::ChatFileEdit, FaAdmission) {
    attempt_with_options(words, "")
}

fn attempt_with_options(words: &str, options: &str) -> (talkbank_model::ChatFileEdit, FaAdmission) {
    attempt_text(&source_text(words, options))
}

fn source_text(words: &str, options: &str) -> String {
    format!(
        "@UTF8\n@Begin\n@Languages:\teng\n@Participants:\tPAR Participant\n{options}@ID:\teng|test|PAR|||||Participant|||\n@Media:\tinput, audio, unlinked\n*PAR:\t{words} .\n@End\n"
    )
}

fn attempt_text(source: &str) -> (talkbank_model::ChatFileEdit, FaAdmission) {
    let read = crate::fa::read_fa_source_named(
        source,
        TranscriptName::Named(
            FileStem::from_path(std::path::Path::new("input.cha")).expect("name"),
        ),
        crate::chat_ops::fa::DEFAULT_MAIN_BULLET_POLICY,
    )
    .expect("complete named source admission");
    match read.attempt() {
        FaInputDocument::Active(active) => (active.chat_file.into_document(), active.admission),
        FaInputDocument::Preserved => panic!("ordinary source must align"),
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FixtureTiming {
    EachWord,
    LastWord,
}

fn time_words(file: &mut talkbank_model::ChatFile, timing: FixtureTiming) {
    for line in file.lines_mut() {
        let Line::Utterance(utterance) = line else {
            continue;
        };
        let words = crate::chat_ops::fa::count_alignable_main_words(utterance);
        let mut ordinal = 0;
        walk_words_mut(
            utterance.edit_tiers().main.content.content.as_mut_slice(),
            None,
            &mut |leaf| {
                let word = match leaf {
                    WordItemMut::Word(word) => word,
                    WordItemMut::ReplacedWord(replaced) => &mut replaced.word,
                    WordItemMut::Separator(_) => return,
                };
                if WorSlotMembershipPolicy::FilteredLexicalV1.admits(word) {
                    if timing == FixtureTiming::EachWord || ordinal + 1 == words {
                        word.inline_bullet = Some(if timing == FixtureTiming::LastWord {
                            Bullet::new(Location::Unlocated, 19_980, 20_000)
                        } else {
                            Bullet::new(
                                Location::Unlocated,
                                100 + ordinal as u64 * 100,
                                180 + ordinal as u64 * 100,
                            )
                        });
                    }
                    ordinal += 1;
                }
            },
        );
        utterance.edit_tiers().main.content.bullet =
            Some(Bullet::new(Location::Unlocated, 0, 20_000).into());
        crate::chat_ops::fa::add_wor_tier(utterance);
        return;
    }
    panic!("fixture must have an utterance");
}

fn result(file: talkbank_model::ChatFileEdit) -> FaResult<talkbank_model::ChatFileEdit> {
    FaResult::from_execution(
        file,
        WordGapHealing::PreserveMeasured,
        "test_engine",
        crate::types::results::FaExecutionEvidence::recording_without_groups(
            &FaCacheNamespace::for_test("test-build"),
            crate::provenance::UtrContribution::NotRun,
        ),
    )
}

/// One timed word out of nine is a partial result: written, with the
/// account of the eight untimed words as the file's shortfall, never a
/// refusal and never a clean success.
///
/// RED FIRST for the cause: this result carries no grouping decision and no
/// request, so nothing the run recorded explains the eight words. The cause
/// was `no_usable_timing`, a claim about an aligner that was never asked; it
/// is now `unrecorded`.
/// Guards: A partial file with no recorded cause preserves its exact counts and unrecorded cause through JSON and CLI rendering.
/// Kind: policy
/// Not a type: A valid partial result still needs to report what was observed, and both renderers can omit or misstate it.
/// State: The authored CHAT has one durable interval and no group or decision evidence. Only in-memory renderings are compared.
/// Concurrency: The source, evidence and results are local to the test.
#[test]
fn eight_missing_timings_are_written_with_their_account() {
    let (mut file, admission) = attempt("one two three four five six seven eight nine");
    time_words(&mut file, FixtureTiming::LastWord);
    let admitted = admission
        .finish(result(file))
        .expect("partial timing is written, not refused");
    let shortfalls = admitted.into_document().shortfalls;
    insta::assert_json_snapshot!(shortfalls, @r#"
    [
      {
        "kind": "timing_incomplete",
        "required_words": 9,
        "untimed_words": 8,
        "untimed_utterances": 1,
        "first_untimed": [
          {
            "utterance": 1,
            "main_tier": "*PAR:\tone two three four five six seven eight nine .",
            "words": 9,
            "untimed_words": 8,
            "cause": {
              "kind": "unrecorded"
            }
          }
        ]
      }
    ]
    "#);
    insta::assert_snapshot!(shortfalls[0].to_string(), @"timing incomplete: 8 of 9 words in 1 utterance(s) have no timing and were written without it");
    // The utterance is named under it, as written, where a reader can find it.
    insta::assert_snapshot!(shortfalls[0].detail_lines().join("\n"), @"*PAR:	one two three four five six seven eight nine .   (8 of 9 words untimed: no cause recorded)");
}

/// A request that covered the utterance is what explains its untimed words,
/// and the account counts what the requests yielded instead of naming a
/// cause: here one answered request and one left unaligned.
/// Guards: The file shortfall counts both the answered and unaligned requests for the same utterance.
/// Kind: policy
/// Not a type: A run with missing intervals can combine multiple observed causes, and its per-utterance counts can aggregate the wrong sources.
/// State: One admitted source, a partial written tier and authored inference and unaligned outcomes exercise the rendered shortfall.
/// Concurrency: The fixture and renderings are local, with no workers or cache.
#[test]
fn requested_untimed_words_count_what_their_requests_yielded() {
    use crate::types::results::{
        FaExecutionEvidence, FaGroupContents, FaGroupEvidence, FaRecordingEvidence,
    };
    use crate::types::traces::{FaEvidenceSourceTrace, FaGroupSpanTrace};
    let (mut file, admission) = attempt("one two three");
    time_words(&mut file, FixtureTiming::LastWord);
    let group_evidence = [
        FaEvidenceSourceTrace::Inference,
        FaEvidenceSourceTrace::Unaligned,
    ]
    .into_iter()
    .map(|source| FaGroupEvidence {
        group: FaGroupContents {
            audio_start_ms: crate::api::DurationMs(0),
            audio_end_ms: crate::api::DurationMs(20_000),
            utterances: vec![talkbank_model::UtteranceIdx::new(0)],
            words: Vec::new(),
            word_ids: Vec::new(),
            source_windows: None,
            span: FaGroupSpanTrace::Single {
                source,
                cache_key: "key".to_owned(),
            },
        },
        pre_injection_timings: Vec::new(),
    })
    .collect();
    let output = FaResult::from_execution(
        file,
        WordGapHealing::PreserveMeasured,
        "test_engine",
        FaExecutionEvidence::WithRecording(FaRecordingEvidence {
            group_evidence,
            ..FaRecordingEvidence::without_groups(
                &FaCacheNamespace::for_test("test-build"),
                crate::provenance::UtrContribution::NotRun,
            )
        }),
    );
    let shortfalls = admission
        .finish(output)
        .expect("partial timing is written")
        .into_document()
        .shortfalls;
    insta::assert_json_snapshot!(shortfalls, @r#"
    [
      {
        "kind": "timing_incomplete",
        "required_words": 3,
        "untimed_words": 2,
        "untimed_utterances": 1,
        "first_untimed": [
          {
            "utterance": 1,
            "main_tier": "*PAR:\tone two three .",
            "words": 3,
            "untimed_words": 2,
            "cause": {
              "kind": "requested",
              "answered": 1,
              "unaligned": 1,
              "refused": 0,
              "unrequested": 0
            }
          }
        ]
      }
    ]
    "#);
}

/// Guards: With no durable word tier, every required word is reported untimed even when the working main tier has timings.
/// Kind: transcript
/// Not a type: Output admission holds the actual written bytes. The writer can still project a different timing population than the completion census observes.
/// State: Authored ordinary and Conversation Analysis CHAT with working timings reaches the real writer and is read back in memory.
/// Concurrency: Each control owns its transcript and has no shared effects.
#[test]
fn unprinted_main_word_timings_cannot_certify_written_completion() {
    // This describes existing omitted-tier output, not a policy endorsement.
    for options in ["", "@Options:\tCA\n"] {
        let (mut file, admission) = attempt_with_options("hello world", options);
        time_words(&mut file, FixtureTiming::EachWord);
        for line in file.lines_mut() {
            if let Line::Utterance(utterance) = line {
                utterance.edit_tiers().dependent_tiers.retain(|entry| {
                    !matches!(entry.tier, talkbank_model::model::DependentTier::Wor(_))
                });
            }
        }
        let output = admission
            .finish(result(file))
            .expect("partial output")
            .into_document();
        let reread = talkbank_parser_tests::test_error::ParseProductTestExt::expect_error_free(
            crate::chat_parser().parse_chat_file(output.document.as_str()),
        )
        .into_document();
        let utterance = reread.utterances().next().expect("utterance");
        assert!(utterance.wor_tier().is_none());
        assert!(!has_existing_fa_word_timing(utterance));
        assert!(
            matches!(
                output.shortfalls.as_slice(),
                [crate::api::OutputShortfallRecord::TimingIncomplete {
                    required_words: 2,
                    untimed_words: 2,
                    ..
                }]
            ),
            "diagnostics must describe the written CHAT: {:?}",
            output.shortfalls
        );
    }
}

#[derive(Debug, PartialEq, serde::Serialize)]
struct WrittenWord {
    text: String,
    interval: Option<talkbank_model::WrittenTiming>,
}

fn written_words(file: &talkbank_model::ChatFile) -> Vec<WrittenWord> {
    file.utterances()
        .flat_map(|utterance| {
            utterance
                .wor_tier()
                .into_iter()
                .flat_map(|tier| tier.words())
        })
        .map(|word| WrittenWord {
            text: word.cleaned_text().to_owned(),
            interval: word.inline_bullet.as_ref().map(|bullet| bullet.timing),
        })
        .collect()
}

/// Guards: Main-tier trims and drops link to the written `%wor` slots. Completion attributes an untimed written slot to the drop only when it can corroborate the link.
/// Kind: wire
/// Not a type: The authored stretches between lexical words add main-tier
/// leaves. Serialized intervals and diagnostics must link the resulting
/// distinct main-tier and word-tier coordinates after the actual clamp.
/// State: The authored CHAT and a fixed FA span exercise the production finalization and exact-output receipt.
/// Concurrency: Each fixture owns its CHAT and touches no worker or shared state.
#[test]
fn kept_fit_edits_use_the_written_word_tier_coordinates() {
    use crate::chat_ops::fa::{
        BulletRepairPolicy, EndOverlapPolicy, ExistingWorBoundaryPolicy, FaDecisions, FaGroup,
        FaProjection, FaProjectionPolicy, FaWord, MainBulletAuthority, MainBulletPolicy, TimeSpan,
        WordEndPolicy, WordTiming, apply_fa_results_with_projection_policy,
        retain_decision_evidence,
    };

    let source = source_text("xxx yes xxx no", "")
        .replace(", unlinked", "")
        .replace(" .\n", " . \u{15}1000_1300\u{15}\n");
    for policy in [
        crate::params::WorTierPolicy::Include,
        crate::params::WorTierPolicy::Omit,
    ] {
        let input = crate::fa::read_fa_source_named(
            &source,
            TranscriptName::Anonymous,
            MainBulletPolicy::KeepGiven,
        )
        .unwrap();
        let FaInputDocument::Active(active) = input.attempt() else {
            panic!("an alignable source");
        };
        let mut file = active.chat_file.into_document();
        let projection = FaProjection::new(
            FaProjectionPolicy::new(
                WordEndPolicy::measured(WordGapHealing::PreserveMeasured),
                ExistingWorBoundaryPolicy::Preserve,
                EndOverlapPolicy::PreserveCrossSpeaker,
            ),
            MainBulletAuthority::bind(MainBulletPolicy::KeepGiven, &file).unwrap(),
        );
        let ordinal = UtteranceIdx::new(0);
        let groups = [FaGroup::test_fixture(
            TimeSpan::new(0, 2500),
            ["yes", "no"]
                .into_iter()
                .enumerate()
                .map(|(word, text)| FaWord {
                    utterance_index: ordinal,
                    utterance_word_index: WordIdx::new(word),
                    text: text.into(),
                })
                .collect(),
            vec![ordinal],
        )];
        let finalized = apply_fa_results_with_projection_policy(
            &mut file,
            &groups,
            &[vec![
                WordTiming::fixture(800, 1800),
                WordTiming::fixture(1900, 2200),
            ]],
            projection,
            policy.should_write(),
        )
        .unwrap()
        .then_finalize(&mut file, BulletRepairPolicy::Disabled)
        .unwrap();
        let decisions = retain_decision_evidence(
            &mut file,
            FaDecisions {
                rescue: vec![],
                grouping: vec![],
                finalized,
            },
        );
        let stamped = active
            .admission
            .finish(result(file).with_written_decisions(decisions))
            .unwrap()
            .stamp(&crate::api::LanguageCode3::eng())
            .unwrap();
        let retained = stamped.retain_evidence();
        let evidence = serde_json::to_value(retained.written_evidence()).unwrap();
        let rendered = retained.chat_text().to_owned();
        assert_eq!(
            evidence["written_timing"]["chat_blake3"],
            blake3::hash(retained.chat_text().as_bytes())
                .to_hex()
                .as_str()
        );
        let trim = &evidence["kept_word_edits"]["utterances"][0]["trimmed"][0];
        assert_eq!(trim["word_index"], 1, "main-tier leaf index includes xxx");
        let written = &evidence["written_timing"]["utterances"][0]["wor"];
        let (published, _) = retained.into_parts();
        let shortfalls = serde_json::to_value(published.shortfalls).unwrap();
        let cause = &shortfalls[0]["first_untimed"][0]["cause"];
        match policy {
            crate::params::WorTierPolicy::Include => {
                assert_eq!(written[0]["text"], "yes");
                assert_eq!(trim["review"]["written_wor_word_index"], 0, "{rendered}");
                assert_eq!(written[1]["text"], "no");
                assert!(written[1]["interval"].is_null());
                assert_eq!(cause["kind"], "removed", "{cause}");
                let measured = &cause["removals"][0]["measured"];
                assert_eq!(measured.as_array().unwrap().len(), 1);
                assert_eq!(measured[0]["word_index"], 3, "{measured}");
            }
            crate::params::WorTierPolicy::Omit => {
                assert!(written.is_null());
                assert_ne!(cause["kind"], "removed");
                assert_eq!(
                    trim["review"].get("written_wor_word_index"),
                    Some(&serde_json::Value::Null)
                );
            }
        }
    }
}

/// Guards: Exact-output evidence distinguishes accepted retry timing and edits of one boundary by kept fit, repair or ordering.
/// Kind: journey
/// Not a type: Actual intervals decide which boundaries survive each stage and which final word slots serialize them.
/// State: Authored CHAT and fixed model replies go through the real retry, repair, ordering and stamped receipt paths.
/// Concurrency: Each projection owns its transcript and retry answers. No worker or external service is involved.
#[test]
fn written_slots_carry_boundary_origins_through_retry_and_repair() {
    use crate::chat_ops::fa::coordinates::{Ms, Recording};
    use crate::chat_ops::fa::origin::{EngineId, Origin};
    use crate::chat_ops::fa::supplied_retry::{
        SuppliedRetryAnswer, SuppliedRetrySession, SuppliedRetryStep,
    };
    use crate::chat_ops::fa::{
        BulletRepairPolicy, EndOverlapPolicy, ExistingWorBoundaryPolicy, FaDecisions, FaGroup,
        FaProjection, FaProjectionPolicy, FaWord, MainBulletAuthority, MainBulletPolicy, TimeSpan,
        WordEndPolicy, WordTiming, apply_fa_results_with_projection_policy,
        retain_decision_evidence,
    };

    let source = source_text("one two", "")
        .replace(", unlinked", "")
        .replace(
            "one two .\n",
            "one two . \u{15}100_300\u{15}\n*PAR:\tlate .\n*PAR:\tnow again .\n",
        );
    let measured = |start, end, engine| {
        WordTiming::new(
            start,
            end,
            Origin::EngineMeasured {
                engine: EngineId::new(engine),
            },
            Origin::DerivedFromNextOnset,
        )
    };
    for (policy, stage) in [
        (BulletRepairPolicy::Enabled, "bullet_repair"),
        (BulletRepairPolicy::Disabled, "ordering"),
    ] {
        let input = crate::fa::read_fa_source_named(
            &source,
            TranscriptName::Anonymous,
            MainBulletPolicy::KeepGiven,
        )
        .unwrap();
        let FaInputDocument::Active(active) = input.attempt() else {
            panic!("an alignable source");
        };
        let mut file = active.chat_file.into_document();
        let authority = MainBulletAuthority::bind(MainBulletPolicy::KeepGiven, &file).unwrap();
        let recording = Recording::of_duration(Ms(1000)).unwrap();
        let sources = authority.supplied_retry_sources(&file, &recording).unwrap();
        let projection = FaProjection::new(
            FaProjectionPolicy::new(
                WordEndPolicy::measured(WordGapHealing::PreserveMeasured),
                ExistingWorBoundaryPolicy::Preserve,
                EndOverlapPolicy::PreserveCrossSpeaker,
            ),
            authority,
        );
        let groups = [FaGroup::test_fixture(
            TimeSpan::new(0, 1000),
            [
                (0, 0, "one"),
                (0, 1, "two"),
                (1, 0, "late"),
                (2, 0, "now"),
                (2, 1, "again"),
            ]
            .into_iter()
            .map(|(utterance, word, text)| FaWord {
                utterance_index: UtteranceIdx::new(utterance),
                utterance_word_index: WordIdx::new(word),
                text: text.into(),
            })
            .collect(),
            (0..3).map(UtteranceIdx::new).collect(),
        )];
        let applied = apply_fa_results_with_projection_policy(
            &mut file,
            &groups,
            &[vec![
                measured(80, 155, "initial"),
                measured(320, 360, "initial"),
                measured(400, 680, "initial"),
                measured(600, 800, "initial"),
                None,
            ]],
            projection,
            true,
        )
        .unwrap();
        let imposed = applied.then_impose(&mut file).unwrap();
        let session = SuppliedRetrySession::new(
            imposed,
            &mut file,
            sources
                .into_sources()
                .into_iter()
                .map(|source| (source, ())),
        )
        .unwrap();
        let SuppliedRetryStep::Pending(pending) = session.next() else {
            panic!("one kept slot needs retry");
        };
        let (awaiting, ()) = pending.start();
        let session = awaiting.complete(SuppliedRetryAnswer::Timings {
            timings: vec![measured(100, 150, "retry"), measured(175, 230, "retry")],
            source: "fixture answer".into(),
        });
        let SuppliedRetryStep::Complete(completed) = session.next() else {
            panic!("one terminal answer");
        };
        let finalized = completed.then_finalize(policy).unwrap();
        let decisions = retain_decision_evidence(
            &mut file,
            FaDecisions {
                rescue: vec![],
                grouping: vec![],
                finalized,
            },
        );
        let retained = active
            .admission
            .finish(result(file).with_written_decisions(decisions))
            .unwrap()
            .stamp(&crate::api::LanguageCode3::eng())
            .unwrap()
            .retain_evidence();
        let evidence = serde_json::to_value(retained.written_evidence()).unwrap();
        let slots = &evidence["written_boundary_origins"]["utterances"];
        assert_eq!(slots[0][0]["start"]["stage"], "kept_bullet_fit");
        assert_eq!(slots[0][0]["start"]["original_ms"], 80);
        assert_eq!(slots[0][0]["start"]["was"]["origin"]["engine"], "initial");
        assert_eq!(
            slots[0][0]["end"]["origin"]["kind"],
            "derived_from_next_onset"
        );
        assert_eq!(
            slots[0][1]["retry"],
            serde_json::json!({"start_ms":100,"end_ms":300,"answer_source":"fixture answer"})
        );
        assert_eq!(slots[0][1]["start"]["origin"]["engine"], "retry");
        assert_eq!(
            slots[0][1]["end"]["origin"]["kind"],
            "derived_from_next_onset"
        );
        assert_eq!(slots[1][0]["start"]["origin"]["engine"], "initial");
        assert_eq!(slots[1][0]["end"]["stage"], stage);
        assert_eq!(slots[1][0]["end"]["original_ms"], 680);
        assert_eq!(
            slots[1][0]["end"]["was"]["origin"]["kind"],
            "derived_from_next_onset"
        );
        assert_eq!(
            evidence["written_timing"]["utterances"][1]["wor"][0]["interval"]["end_ms"],
            600
        );
        assert_eq!(slots[2][1]["kind"], "untimed");
        let dropped = &evidence["kept_word_edits"]["utterances"][0]["dropped"][0];
        assert_eq!(dropped["word_index"], 1);
        assert_eq!(dropped["start_ms"], 320);
        let (published, _) = retained.into_parts();
        let shortfalls = serde_json::to_value(published.shortfalls).unwrap();
        let untimed = shortfalls[0]["first_untimed"].as_array().unwrap();
        assert_eq!(
            untimed.len(),
            1,
            "the retried word no longer counts: {untimed:?}"
        );
        assert_eq!(untimed[0]["utterance"], 3);
    }
}

/// Guards: Finalized alignment derives the utterance hull and writes exact word slots for a replacement and split filler, with matching companion and receipt digests.
/// Kind: wire
/// Not a type: The finalization state owns the timing, but the actual word boundaries must survive injection, `%wor` generation and both serializers. A real obstructed path exercises the filesystem refusal.
/// State: A local admitted CHAT file and an obstructed companion path exercise the actual serializers and writer.
/// Concurrency: The fixture and output directory belong to this test alone.
#[test]
fn real_injection_retains_exact_word_intervals_through_written_chat() {
    use crate::chat_ops::fa::{
        BulletRepairPolicy, FaDecisions, FaGroup, FaWord, TimeSpan, WordEndPolicy, WordTiming,
        apply_fa_results, collect_fa_words, retain_decision_evidence,
    };
    let source = source_text("hello [: hi] &-uh_huh", "");
    let (mut file, admission) = attempt_text(&source);
    let ordinal = UtteranceIdx::new(0);
    let mut labels = Vec::new();
    collect_fa_words(
        &file.utterances().next().unwrap().main.content.content,
        &mut labels,
    );
    let groups = [FaGroup::test_fixture(
        TimeSpan::new(0, 1000),
        labels
            .into_iter()
            .enumerate()
            .map(|(index, text)| FaWord {
                utterance_index: ordinal,
                utterance_word_index: WordIdx::new(index),
                text,
            })
            .collect(),
        vec![ordinal],
    )];
    use crate::chat_ops::fa::origin::{EngineId, Origin};
    let timings = [vec![
        WordTiming::new(
            100,
            180,
            Origin::EngineMeasured {
                engine: EngineId::new("fixture"),
            },
            Origin::DerivedFromNextOnset,
        ),
        WordTiming::fixture(200, 280),
        WordTiming::fixture(300, 380),
    ]];
    let finalized = apply_fa_results(
        &mut file,
        &groups,
        &timings,
        WordEndPolicy::measured(WordGapHealing::PreserveMeasured),
        true,
    )
    .then_finalize(&mut file, BulletRepairPolicy::Disabled)
    .expect("finalized alignment");
    let decisions = retain_decision_evidence(
        &mut file,
        FaDecisions {
            rescue: Vec::new(),
            grouping: Vec::new(),
            finalized,
        },
    );
    let expected = written_words(&file);
    let retained = admission
        .finish(result(file).with_written_decisions(decisions))
        .expect("complete written timing")
        .stamp(&crate::api::LanguageCode3::eng())
        .expect("provenance preserves the timing census")
        .retain_evidence();
    let directory = tempfile::tempdir().unwrap();
    let dumper = crate::runner::debug_dumper::DebugDumper::new(Some(directory.path()));
    let companion = directory.path().join("sample_fa_output.cha");
    let evidence_path = directory.path().join("sample_fa_evidence.json");
    std::fs::create_dir(&companion).unwrap();
    let refused = dumper.dump_retained_fa_evidence("sample.cha", &retained);
    assert!(matches!(
        refused,
        Err(crate::runner::debug_dumper::FaEvidenceDumpError::Write { path, .. })
            if path == companion
    ));
    assert!(!evidence_path.exists());
    std::fs::remove_dir(&companion).unwrap();
    dumper
        .dump_retained_fa_evidence("sample.cha", &retained)
        .unwrap();
    let sidecar: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&evidence_path).unwrap()).unwrap();
    let (output, _) = retained.into_parts();
    assert!(output.shortfalls.is_empty());
    let document = output.document;
    assert!(document.as_str().contains("[fc-ba3 align"));
    assert_eq!(
        std::fs::read_to_string(companion).unwrap(),
        document.as_str(),
    );
    assert_eq!(
        sidecar["written_timing"]["chat_blake3"],
        blake3::hash(document.as_str().as_bytes()).to_hex().as_str(),
    );
    assert_eq!(sidecar["written_timing"]["schema_version"], 2);
    assert_eq!(
        sidecar["written_boundary_origins"]["utterances"][0][0]["start"]["origin"]["kind"],
        "engine_measured"
    );
    assert_eq!(
        sidecar["written_boundary_origins"]["utterances"][0][0]["end"]["origin"]["kind"],
        "derived_from_next_onset"
    );
    assert_eq!(
        sidecar["written_timing"]["input_chat_blake3"],
        blake3::hash(source.as_bytes()).to_hex().as_str(),
    );
    assert_eq!(
        sidecar["written_timing"].get("compared_prior_chat_blake3"),
        Some(&serde_json::Value::Null),
    );
    assert_eq!(
        sidecar["written_timing"]["writer_build"],
        crate::build_hash()
    );
    let reread = talkbank_parser_tests::test_error::ParseProductTestExt::expect_error_free(
        crate::chat_parser().parse_chat_file(document.as_str()),
    )
    .into_document();
    let bullet = reread
        .utterances()
        .next()
        .unwrap()
        .main
        .content
        .bullet
        .as_ref()
        .and_then(talkbank_model::BulletState::as_parsed)
        .expect("the finalizer derived a main bullet");
    assert_eq!((bullet.timing.start_ms, bullet.timing.end_ms), (100, 380));
    assert_eq!(written_words(&reread), expected);
    assert_eq!(
        sidecar["written_timing"]["utterances"][0]["wor"],
        serde_json::to_value(written_words(&reread)).unwrap(),
    );
    insta::assert_json_snapshot!(expected, @r#"
    [
      {
        "text": "hello",
        "interval": {
          "start_ms": 100,
          "end_ms": 180
        }
      },
      {
        "text": "uh_huh",
        "interval": {
          "start_ms": 200,
          "end_ms": 380
        }
      }
    ]
    "#);
}

/// Guards: A missing written interval is reported despite a timed working word. An untranscribed turn next to it adds no obligations.
/// Kind: transcript
/// Not a type: The completion state shares the admitted document, but an output projection can still select the wrong tier.
/// State: Authored CHAT with different working and written timing and an adjacent untranscribed turn reaches the stamped output and receipt.
/// Concurrency: No shared state or worker.
#[test]
fn durable_partial_tier_is_authoritative_over_working_word_timings() {
    let (mut file, admission) = attempt_lines(&["*PAR:\thello world .", "*PAR:\txxx ."]);
    time_words(&mut file, FixtureTiming::LastWord);
    for line in file.lines_mut() {
        if let Line::Utterance(utterance) = line {
            // Add working timing AFTER the partial durable tier was generated.
            walk_words_mut(
                utterance.edit_tiers().main.content.content.as_mut_slice(),
                None,
                &mut |leaf| {
                    if let WordItemMut::Word(word) = leaf
                        && word.inline_bullet.is_none()
                    {
                        word.inline_bullet = Some(Bullet::new(Location::Unlocated, 100, 180));
                    }
                },
            );
        }
    }
    let retained = admission
        .finish(result(file))
        .expect("partial output")
        .stamp(&crate::api::LanguageCode3::eng())
        .unwrap()
        .retain_evidence();
    let evidence = serde_json::to_value(retained.written_evidence()).unwrap();
    let (output, _) = retained.into_parts();
    let reread = talkbank_parser_tests::test_error::ParseProductTestExt::expect_error_free(
        crate::chat_parser().parse_chat_file(output.document.as_str()),
    )
    .into_document();
    assert_eq!(
        evidence["written_timing"]["utterances"][1]["wor"],
        serde_json::Value::Null
    );
    assert_eq!(
        evidence["written_timing"]["utterances"][0]["wor"],
        serde_json::to_value(written_words(&reread)).unwrap(),
    );
    assert_eq!(
        written_words(&reread)
            .iter()
            .filter(|word| word.interval.is_none())
            .count(),
        1
    );
    assert!(matches!(
        output.shortfalls.as_slice(),
        [crate::api::OutputShortfallRecord::TimingIncomplete {
            required_words: 2,
            untimed_words: 1,
            ..
        }]
    ));
}

/// Guards: Valid replacement CHAT cannot discharge the input's timing
/// obligations after a word, speaker or recording designation changes.
/// Kind: transcript
/// Not a type: Construction proves each CHAT file valid. Maintaining timing
/// authority after edits also needs a correspondence check against the source.
/// State: Each authored output reaches construction and source correspondence checking.
/// Concurrency: The admitted source and altered controls are local to this test.
#[test]
fn a_different_valid_output_cannot_discharge_source_obligations() {
    let source = source_text("hello world", "");
    let (_, admission) = attempt_text(&source);
    for (change, edited) in [
        ("fewer words", source_text("hello", "")),
        ("different words", source_text("hello there", "")),
        ("more words", source_text("hello world now", "")),
        (
            "different speaker",
            source
                .replace("PAR Participant", "CHI Target_Child")
                .replace("|PAR|||||Participant|", "|CHI|||||Target_Child|")
                .replace("*PAR:", "*CHI:"),
        ),
        (
            "different recording status",
            source.replace("world .\n", "world . [+ diary]\n"),
        ),
    ] {
        let (mut file, _) = attempt_text(&edited);
        time_words(&mut file, FixtureTiming::EachWord);
        let Err(error) = admission.clone().finish(result(file)) else {
            panic!("source drift: {change}");
        };
        assert!(
            matches!(
                error,
                ServerError::AlignmentCompletion(AlignmentCompletionFailure::SourceChanged { .. })
            ),
            "{change}: {error}"
        );
        assert_eq!(
            crate::runner::util::classify_server_error(&error),
            crate::scheduling::FailureCategory::System
        );
    }
}

/// Admit a two-utterance source: spoken words with a bullet, then a
/// `[+ diary]` note, with the bullet `diary_bullet` if given.
fn attempt_with_diary(
    diary_bullet: &str,
    policy: crate::chat_ops::fa::MainBulletPolicy,
) -> (talkbank_model::ChatFileEdit, FaAdmission) {
    let source = format!(
        "@UTF8\n@Begin\n@Languages:\teng\n@Participants:\tMOT Mother\n@ID:\teng|test|MOT|||||Mother|||\n@Media:\tinput, audio\n*MOT:\tgo there now . \u{15}0_20000\u{15}\n*MOT:\twent to the park . [+ diary]{diary_bullet}\n@End\n"
    );
    let read = crate::fa::read_fa_source_named(
        &source,
        TranscriptName::Named(
            FileStem::from_path(std::path::Path::new("input.cha")).expect("name"),
        ),
        policy,
    )
    .expect("a diary note is admitted");
    match read.attempt() {
        FaInputDocument::Active(active) => (active.chat_file.into_document(), active.admission),
        FaInputDocument::Preserved => panic!("ordinary source must align"),
    }
}

fn diary_utterance(file: &mut talkbank_model::ChatFile) -> &mut Utterance {
    file.lines_mut()
        .as_mut_slice()
        .iter_mut()
        .filter_map(|line| match line {
            Line::Utterance(utterance) => Some(utterance.as_mut()),
            _ => None,
        })
        .nth(1)
        .expect("the diary note is the second utterance")
}

/// A `[+ diary]` note is written untimed and listed as an exclusion,
/// never as a shortfall (ruling of 2026-10-07: an intentional exclusion
/// must not count against a file). With all speech timed, the file is
/// clean: no shortfall, and the note in the separate exclusion channel.
/// Guards: A diary note beside timed speech is published as an exclusion without changing the file to diagnosed.
/// Kind: transcript
/// Not a type: The result types distinguish shortfalls and exclusions, but a real CHAT postcode still has to select the correct policy and appear in the report.
/// State: Authored, parsed CHAT with one timed turn and an untimed diary note passes source and output admission.
/// Concurrency: One local transcript and its diagnostics, with no shared effects.
#[test]
fn a_diary_note_is_an_exclusion_and_does_not_diagnose_the_file() {
    let (mut file, admission) =
        attempt_with_diary("", crate::chat_ops::fa::DEFAULT_MAIN_BULLET_POLICY);
    time_words(&mut file, FixtureTiming::EachWord);
    let crate::fa::AlignedOutput {
        document,
        shortfalls,
        exclusions,
    } = admission
        .finish(result(file))
        .expect("the note is written untimed")
        .into_document();
    assert!(shortfalls.is_empty(), "{shortfalls:?}");
    assert_eq!(
        crate::pipeline::post_validate::OutputReport::of(&document.into(), &shortfalls),
        crate::pipeline::post_validate::OutputReport::Clean,
        "a file whose only untimed utterance is a note is clean"
    );
    insta::assert_json_snapshot!(exclusions, @r#"
    [
      {
        "kind": "not_in_recording",
        "excluded_utterances": 1,
        "excluded_words": 4,
        "first_excluded": [
          {
            "utterance": 2,
            "main_tier": "*MOT:\twent to the park . [+ diary]",
            "words": 4,
            "postcode": "diary"
          }
        ]
      }
    ]
    "#);
    insta::assert_snapshot!(exclusions[0].to_string(), @"left out of alignment by design: 1 utterance(s) (4 words) marked as not in the recording were not looked for in it");
    // The utterance is named under it, as written.
    insta::assert_snapshot!(exclusions[0].detail_lines().join("\n"), @"*MOT:	went to the park . [+ diary]   ([+ diary])");
}

/// Untimed speech beside a note: the speech is the shortfall, counted
/// over the words owed timing only, and the note is still an exclusion,
/// not a cause in the untimed account.
#[test]
fn untimed_speech_beside_a_note_is_a_shortfall_that_does_not_count_the_note() {
    let (file, admission) = attempt_with_diary("", crate::chat_ops::fa::DEFAULT_MAIN_BULLET_POLICY);
    let crate::fa::AlignedOutput {
        shortfalls,
        exclusions,
        ..
    } = admission
        .finish(result(file))
        .expect("untimed speech is written with its account")
        .into_document();
    let [
        crate::api::OutputShortfallRecord::TimingIncomplete {
            required_words: 3,
            untimed_words: 3,
            untimed_utterances: 1,
            first_untimed,
        },
    ] = shortfalls.as_slice()
    else {
        panic!("expected the speech's shortfall alone, got {shortfalls:?}");
    };
    assert_eq!(first_untimed[0].location.utterance(), 1);
    assert!(matches!(
        exclusions.as_slice(),
        [crate::api::OutputExclusionRecord::NotInRecording {
            excluded_utterances: 1,
            ..
        }]
    ));
}

/// The input's bullet on a diary note: admission removes it from the
/// working model under every policy, so no stage reads it as evidence.
/// Under `derive` the output may not carry one; under `keep` it may carry
/// exactly the given one (which imposition restores) and nothing else.
/// Guards: A supplied diary bullet is excluded from alignment inputs. Output admission accepts only the exact supplied interval when the policy permits it.
/// Kind: policy
/// Not a type: Both draft routes can still change the actual endpoints before output checks.
/// State: The same authored note is admitted under derive and keep, then restored or altered in the draft to exercise the policy.
/// Concurrency: Each control has its own document and admission.
#[test]
fn a_diary_notes_given_bullet_is_kept_only_where_the_policy_keeps_given_bullets() {
    use crate::chat_ops::fa::MainBulletPolicy;
    let given = " \u{15}20000_21000\u{15}";
    for policy in [
        MainBulletPolicy::DeriveFromWords,
        MainBulletPolicy::KeepGiven,
    ] {
        let (mut file, _) = attempt_with_diary(given, policy);
        assert!(
            diary_utterance(&mut file).main.content.bullet.is_none(),
            "{policy:?}: the working model never holds it"
        );
    }

    let (mut file, admission) = attempt_with_diary(given, MainBulletPolicy::KeepGiven);
    time_words(&mut file, FixtureTiming::EachWord);
    diary_utterance(&mut file).edit_tiers().main.content.bullet =
        Some(Bullet::new(Location::Unlocated, 20_000, 21_000).into());
    assert!(
        admission.finish(result(file)).is_ok(),
        "keep: the given bullet, restored, is the input's own"
    );

    for (policy, bullet) in [
        (
            MainBulletPolicy::DeriveFromWords,
            Bullet::new(Location::Unlocated, 20_000, 21_000),
        ),
        (
            MainBulletPolicy::KeepGiven,
            Bullet::new(Location::Unlocated, 20_000, 22_000),
        ),
    ] {
        let (mut file, admission) = attempt_with_diary(given, policy);
        time_words(&mut file, FixtureTiming::EachWord);
        diary_utterance(&mut file).edit_tiers().main.content.bullet = Some(bullet.into());
        let Err(error) = admission.finish(result(file)) else {
            panic!("{policy:?}: a bullet the policy does not keep is invented timing");
        };
        assert!(matches!(
            error,
            ServerError::AlignmentCompletion(
                AlignmentCompletionFailure::OffRecordUtteranceTimed { .. }
            )
        ));
    }
}

/// Under `keep`, a diary note's given bullet is restored exactly but
/// orders nothing, so timing aligned around it can conflict with it (here
/// the same speaker's aligned utterance overlaps it). The output cannot
/// be valid; the refusal names the note and the remedy, as the input and
/// policy conflict it is, not an internal fault.
/// Guards: A kept same-speaker note overlapping aligned speech is reported as a validation conflict naming the actual utterance.
/// Kind: transcript
/// Not a type: Classification requires testing whether the exact output fails only because the given note overlaps it.
/// State: Authored same-speaker CHAT reaches both the real gate and the comparison gate with the note's bullet removed.
/// Concurrency: The source and failure evidence are local to the test.
#[test]
fn a_kept_diary_bullet_that_conflicts_with_aligned_timing_is_named() {
    let source = "@UTF8\n@Begin\n@Languages:\teng\n@Participants:\tMOT Mother\n@ID:\teng|test|MOT|||||Mother|||\n@Media:\tinput, audio\n*MOT:\tgo there now .\n*MOT:\twent to the park . [+ diary] \u{15}1000_2000\u{15}\n@End\n";
    let read = crate::fa::read_fa_source_named(
        source,
        TranscriptName::Named(
            FileStem::from_path(std::path::Path::new("input.cha")).expect("name"),
        ),
        crate::chat_ops::fa::MainBulletPolicy::KeepGiven,
    )
    .expect("the note's bullet is the input's only timing, and admitted");
    let FaInputDocument::Active(active) = read.attempt() else {
        panic!("ordinary source must align");
    };
    let (mut file, admission) = (active.chat_file.into_document(), active.admission);
    // The spoken utterance aligned across the note's given extent.
    time_words(&mut file, FixtureTiming::EachWord);
    diary_utterance(&mut file).edit_tiers().main.content.bullet =
        Some(Bullet::new(Location::Unlocated, 1_000, 2_000).into());
    let Err(error) = admission.finish(result(file)) else {
        panic!("an overlapping same-speaker bullet cannot be written");
    };
    assert!(
        matches!(
            &error,
            ServerError::KeptOffRecordBulletConflict { utterances } if utterances == &[2]
        ),
        "{error}"
    );
    assert_eq!(
        crate::runner::util::classify_server_error(&error),
        crate::scheduling::FailureCategory::Validation
    );
}

/// A timed word on a diary note is a placement nothing in the recording
/// supports: an internal fault, never output.
/// Guards: A diary note's hidden working word timing still triggers a producer fault.
/// Kind: transcript
/// Not a type: A valid checked document may retain a working word field that the writer ignores, while alignment still owes the exclusion policy.
/// State: A parsed note receives a working-only interval and is checked by the completion gate.
/// Concurrency: No shared document, worker or persistence.
#[test]
fn a_timed_word_on_a_diary_note_is_a_producer_fault() {
    let (mut file, admission) =
        attempt_with_diary("", crate::chat_ops::fa::DEFAULT_MAIN_BULLET_POLICY);
    time_words(&mut file, FixtureTiming::EachWord);
    let mut first = true;
    walk_words_mut(
        diary_utterance(&mut file)
            .edit_tiers()
            .main
            .content
            .content
            .as_mut_slice(),
        None,
        &mut |leaf| {
            if let WordItemMut::Word(word) = leaf
                && std::mem::take(&mut first)
            {
                word.inline_bullet = Some(Bullet::new(Location::Unlocated, 20_100, 20_400));
            }
        },
    );
    let Err(error) = admission.finish(result(file)) else {
        panic!("a timed diary word must not be written");
    };
    assert!(matches!(
        error,
        ServerError::AlignmentCompletion(
            AlignmentCompletionFailure::OffRecordUtteranceTimed { .. }
        )
    ));
    assert_eq!(
        crate::runner::util::classify_server_error(&error),
        crate::scheduling::FailureCategory::System
    );
}

/// Admit a source of several utterances, each given as its whole main
/// tier line (`*SPK:\twords .`), with the speakers it names declared.
fn attempt_lines(lines: &[&str]) -> (talkbank_model::ChatFileEdit, FaAdmission) {
    let mut speakers: Vec<&str> = Vec::new();
    for line in lines {
        let code = line
            .strip_prefix('*')
            .and_then(|rest| rest.split(':').next())
            .expect("a main tier line names its speaker");
        if !speakers.contains(&code) {
            speakers.push(code);
        }
    }
    let participants = speakers
        .iter()
        .map(|code| format!("{code} Speaker"))
        .collect::<Vec<_>>()
        .join(", ");
    let ids = speakers
        .iter()
        .map(|code| format!("@ID:\teng|test|{code}|||||Speaker|||\n"))
        .collect::<String>();
    let body = lines
        .iter()
        .map(|line| format!("{line}\n"))
        .collect::<String>();
    let source = format!(
        "@UTF8\n@Begin\n@Languages:\teng\n@Participants:\t{participants}\n{ids}@Media:\tinput, audio, unlinked\n{body}@End\n"
    );
    let read = crate::fa::read_fa_source_named(
        &source,
        TranscriptName::Named(
            FileStem::from_path(std::path::Path::new("input.cha")).expect("name"),
        ),
        crate::chat_ops::fa::DEFAULT_MAIN_BULLET_POLICY,
    )
    .expect("complete named source admission");
    match read.attempt() {
        FaInputDocument::Active(active) => (active.chat_file.into_document(), active.admission),
        FaInputDocument::Preserved => panic!("ordinary source must align"),
    }
}

/// Give utterance `index` the timing an aligner's answer leaves on it before
/// finalization: one measured interval per lexical word, in order, and the
/// bullet over `bullet`. No `%wor` yet: the write phase adds it after timing
/// order is enforced, as in a run.
fn time_utterance(
    file: &mut talkbank_model::ChatFile,
    index: usize,
    bullet: (u64, u64),
    word_spans: &[(u64, u64)],
) {
    let utterance = file
        .lines_mut()
        .as_mut_slice()
        .iter_mut()
        .filter_map(|line| match line {
            Line::Utterance(utterance) => Some(utterance.as_mut()),
            _ => None,
        })
        .nth(index)
        .expect("the fixture has this utterance");
    let mut spans = word_spans.iter();
    walk_words_mut(
        utterance.edit_tiers().main.content.content.as_mut_slice(),
        None,
        &mut |leaf| {
            let word = match leaf {
                WordItemMut::Word(word) => word,
                WordItemMut::ReplacedWord(replaced) => &mut replaced.word,
                WordItemMut::Separator(_) => return,
            };
            if WorSlotMembershipPolicy::FilteredLexicalV1.admits(word) {
                let (start_ms, end_ms) = spans.next().expect("one span per lexical word");
                word.inline_bullet = Some(Bullet::new(Location::Unlocated, *start_ms, *end_ms));
            }
        },
    );
    assert!(spans.next().is_none(), "every span names a word");
    utterance.edit_tiers().main.content.bullet =
        Some(Bullet::new(Location::Unlocated, bullet.0, bullet.1).into());
}

/// Finalize `file` the way a run with no fresh injection does: impose
/// bullets, enforce timing order, rewrite `%wor` where a word changed, and
/// retain the decisions, so the result carries the timing effects the run
/// produced exactly as production carries them. Every adjacent end overlap
/// is clamped, whatever the speakers, so a fixture can exercise the clamp
/// without a same-speaker pair.
fn finalized(file: talkbank_model::ChatFileEdit) -> FaResult<talkbank_model::ChatFileEdit> {
    finalized_under(
        file,
        crate::chat_ops::fa::EndOverlapPolicy::ClampAllAdjacent,
    )
}

/// [`finalized`] under a chosen end-overlap policy: the default
/// (`PreserveCrossSpeaker`) leaves two speakers' overlapping turns alone, which
/// a fixture about a transcribed overlap needs.
fn finalized_under(
    mut file: talkbank_model::ChatFileEdit,
    end_overlap_policy: crate::chat_ops::fa::EndOverlapPolicy,
) -> FaResult<talkbank_model::ChatFileEdit> {
    use crate::chat_ops::fa::{
        BulletRepairPolicy, ExistingWorBoundaryPolicy, FaDecisions, FaProjection,
        FaProjectionPolicy, MainBulletAuthority, WordEndPolicy,
        projection_without_injection_with_touched, retain_decision_evidence,
    };
    let projection = FaProjection::new(
        FaProjectionPolicy::new(
            WordEndPolicy::measured(WordGapHealing::PreserveMeasured),
            ExistingWorBoundaryPolicy::Preserve,
            end_overlap_policy,
        ),
        MainBulletAuthority::DeriveFromWords,
    );
    let touched: Vec<UtteranceIdx> = (0..file.utterances().count())
        .map(UtteranceIdx::new)
        .collect();
    let finalized = projection_without_injection_with_touched(projection, true, touched)
        .then_finalize(&mut file, BulletRepairPolicy::Disabled)
        .expect("finalization under the default policy holds");
    let written = retain_decision_evidence(
        &mut file,
        FaDecisions::without_injection(Vec::new(), Vec::new(), finalized),
    );
    result(file).with_written_decisions(written)
}

/// RED FIRST: the aligner answered every word of the second utterance, and
/// Pass 1 stripped the whole utterance because its measured start precedes
/// the first utterance's. The account used to say "no positive interval"
/// for words the run itself untimed; it now names the removal, with each
/// measured interval the strip took away.
#[test]
fn words_stripped_for_a_start_regression_are_reported_as_removed_with_their_measured_spans() {
    let (mut file, admission) = attempt_lines(&["*INV:\thello world .", "*CHI:\tyes please ."]);
    time_utterance(
        &mut file,
        0,
        (5_000, 6_800),
        &[(5_000, 5_800), (6_000, 6_800)],
    );
    // Measured, answered, and starting before the preceding utterance.
    time_utterance(
        &mut file,
        1,
        (2_000, 3_300),
        &[(2_000, 2_500), (2_700, 3_300)],
    );
    let shortfalls = admission
        .finish(finalized(file))
        .expect("partial timing is written")
        .into_document()
        .shortfalls;
    insta::assert_json_snapshot!(shortfalls, @r#"
    [
      {
        "kind": "timing_incomplete",
        "required_words": 4,
        "untimed_words": 2,
        "untimed_utterances": 1,
        "first_untimed": [
          {
            "utterance": 2,
            "main_tier": "*CHI:\tyes please .",
            "words": 2,
            "untimed_words": 2,
            "cause": {
              "kind": "removed",
              "removals": [
                {
                  "effect": {
                    "kind": "start_regression_stripped",
                    "utterance_start_ms": 2000,
                    "preceding_start_ms": 5000,
                    "preceding_line_idx": 7,
                    "preceding_speaker": "INV"
                  },
                  "measured": [
                    {
                      "word_index": 0,
                      "tier": "main_tier",
                      "start_ms": 2000,
                      "end_ms": 2500
                    },
                    {
                      "word_index": 1,
                      "tier": "main_tier",
                      "start_ms": 2700,
                      "end_ms": 3300
                    }
                  ]
                }
              ]
            }
          }
        ]
      }
    ]
    "#);
    insta::assert_snapshot!(shortfalls[0].detail_lines().join("\n"), @"*CHI:	yes please .   (2 of 2 words untimed: measured 2 intervals 2000-3300 removed, utterance stripped: its start 2000 precedes the INV start 5000 (line index 7))");
}

/// RED FIRST: the same speaker's next utterance starts inside the measured
/// last word of this one, so the end clamp dropped that word's interval.
/// The account names the drop, the bound, and the interval that was lost,
/// instead of counting the answered request as if it had yielded nothing.
#[test]
fn a_word_dropped_at_a_same_speaker_bound_is_reported_as_removed_with_its_measured_span() {
    let (mut file, admission) = attempt_lines(&["*PAR:\thello world .", "*PAR:\tagain ."]);
    time_utterance(
        &mut file,
        0,
        (1_000, 4_200),
        &[(1_000, 1_800), (3_500, 4_200)],
    );
    time_utterance(&mut file, 1, (3_000, 3_300), &[(3_000, 3_300)]);
    let shortfalls = admission
        .finish(finalized(file))
        .expect("partial timing is written")
        .into_document()
        .shortfalls;
    insta::assert_json_snapshot!(shortfalls, @r#"
    [
      {
        "kind": "timing_incomplete",
        "required_words": 3,
        "untimed_words": 1,
        "untimed_utterances": 1,
        "first_untimed": [
          {
            "utterance": 1,
            "main_tier": "*PAR:\thello world .",
            "words": 2,
            "untimed_words": 1,
            "cause": {
              "kind": "removed",
              "removals": [
                {
                  "effect": {
                    "kind": "end_clamped_interleaved_words",
                    "bound_ms": 3000,
                    "next_line_idx": 7
                  },
                  "measured": [
                    {
                      "word_index": 1,
                      "tier": "main_tier",
                      "start_ms": 3500,
                      "end_ms": 4200
                    }
                  ]
                }
              ]
            }
          }
        ]
      }
    ]
    "#);
    insta::assert_snapshot!(shortfalls[0].detail_lines().join("\n"), @"*PAR:	hello world .   (1 of 2 words untimed: measured 3500-4200 dropped at the same-speaker bound 3000 (line index 7))");
}

/// The fixture behind the three start-regression tests below: a child turn
/// timed first, then an adult turn whose measured start precedes the
/// child's. `adult_main_tier` is the adult's whole main tier line, with or
/// without the `+<` overlap marker; `adult_words` are its measured word
/// intervals, in order, and its bullet is their hull. Finalized under the
/// default end-overlap policy, which leaves cross-speaker overlap alone, so
/// what the tests observe is Pass 1's start-order decision and nothing else.
fn start_regression_fixture(
    adult_main_tier: &str,
    adult_words: &[(u64, u64)],
) -> crate::fa::AlignedOutput {
    let (mut file, admission) = attempt_lines(&["*CHI:\tthe cat jumped .", adult_main_tier]);
    time_utterance(
        &mut file,
        0,
        (27_333, 28_000),
        &[(27_333, 27_500), (27_550, 27_800), (27_850, 28_000)],
    );
    let hull = (
        adult_words.first().expect("a timed adult turn").0,
        adult_words.last().expect("a timed adult turn").1,
    );
    time_utterance(&mut file, 1, hull, adult_words);
    admission
        .finish(finalized_under(
            file,
            crate::chat_ops::fa::DEFAULT_END_OVERLAP_POLICY,
        ))
        .expect("partial timing is written")
        .into_document()
}

/// RED FIRST: the adult's turn is marked `+<` (it overlaps the child's), and
/// its measured start precedes the child's start. CHAT cannot write the
/// earlier start on the later line, but the transcriber said the turns
/// overlap, so the start is raised to the child's start and every word with
/// extent after it is kept: the first word, wholly before that start, loses
/// its interval; the second, straddling it, is trimmed to it; the rest keep
/// their measured times. The account names the one removed interval with the
/// raise that removed it, the written CHAT carries the raised bullet and the
/// trimmed word, and Chatter accepts the file.
#[test]
fn an_overlap_marked_start_regression_is_raised_to_the_preceding_start_and_keeps_its_later_words() {
    let document = start_regression_fixture(
        "*INV:\t+< you can keep going .",
        &[
            (26_774, 27_174),
            (27_200, 27_600),
            (27_700, 28_300),
            (28_400, 28_900),
        ],
    );
    let text = document.document.as_str();
    assert!(
        text.contains("*INV:\t+< you can keep going . \u{15}27333_28900\u{15}\n"),
        "{text}"
    );
    assert!(
        text.contains(
            "%wor:\tyou can \u{15}27333_27600\u{15} keep \u{15}27700_28300\u{15} going \
             \u{15}28400_28900\u{15} .\n"
        ),
        "{text}"
    );
    batchalign_transform::parse_and_validate(
        text,
        talkbank_model::ParseValidateOptions::default().with_validation(),
    )
    .expect("the raised start is valid CHAT: start order holds across the two lines");
    let shortfalls = document.shortfalls;
    insta::assert_json_snapshot!(shortfalls, @r#"
    [
      {
        "kind": "timing_incomplete",
        "required_words": 7,
        "untimed_words": 1,
        "untimed_utterances": 1,
        "first_untimed": [
          {
            "utterance": 2,
            "main_tier": "*INV:\t+< you can keep going .",
            "words": 4,
            "untimed_words": 1,
            "cause": {
              "kind": "removed",
              "removals": [
                {
                  "effect": {
                    "kind": "start_regression_raised",
                    "utterance_start_ms": 26774,
                    "preceding_start_ms": 27333,
                    "preceding_line_idx": 7,
                    "preceding_speaker": "CHI",
                    "words_trimmed": [
                      {
                        "word_index": 1,
                        "tier": "main_tier",
                        "measured_start_ms": 27200,
                        "measured_end_ms": 27600,
                        "start_ms": 27333,
                        "end_ms": 27600
                      }
                    ]
                  },
                  "measured": [
                    {
                      "word_index": 0,
                      "tier": "main_tier",
                      "start_ms": 26774,
                      "end_ms": 27174
                    }
                  ]
                }
              ]
            }
          }
        ]
      }
    ]
    "#);
    insta::assert_snapshot!(shortfalls[0].detail_lines().join("\n"), @"*INV:	+< you can keep going .   (1 of 4 words untimed: measured 26774-27174 dropped before the CHI start 27333 (line index 7), to which the utterance's start was raised from 26774 (+< overlap); first kept word trimmed 133 ms)");
}

/// The same turn without the `+<` marker: the transcriber did not say the
/// lines overlap, so an earlier measured start is more likely a misplaced
/// request than real speech, and the utterance is stripped as before.
#[test]
fn an_unmarked_start_regression_is_still_stripped() {
    let document = start_regression_fixture(
        "*INV:\tyou can keep going .",
        &[
            (26_774, 27_174),
            (27_200, 27_600),
            (27_700, 28_300),
            (28_400, 28_900),
        ],
    );
    let text = document.document.as_str();
    assert!(text.contains("*INV:\tyou can keep going .\n"), "{text}");
    assert!(!text.contains("%wor:\tyou"), "{text}");
    let shortfalls = document.shortfalls;
    assert_eq!(shortfalls.len(), 1);
    insta::assert_snapshot!(shortfalls[0].detail_lines().join("\n"), @"*INV:	you can keep going .   (4 of 4 words untimed: measured 4 intervals 26774-28900 removed, utterance stripped: its start 26774 precedes the CHI start 27333 (line index 7))");
}

/// A `+<` turn whose every measured word ends before the preceding start has
/// nothing a raise could keep: raising would leave a bullet with no timed
/// word inside it. It is stripped, and reported as a strip, not a raise.
#[test]
fn an_overlap_marked_start_regression_with_nothing_after_the_preceding_start_is_stripped() {
    let document =
        start_regression_fixture("*INV:\t+< you can .", &[(26_000, 26_400), (26_500, 27_000)]);
    let text = document.document.as_str();
    assert!(text.contains("*INV:\t+< you can .\n"), "{text}");
    let shortfalls = document.shortfalls;
    assert_eq!(shortfalls.len(), 1);
    insta::assert_snapshot!(shortfalls[0].detail_lines().join("\n"), @"*INV:	+< you can .   (2 of 2 words untimed: measured 2 intervals 26000-27000 removed, utterance stripped: its start 26000 precedes the CHI start 27333 (line index 7))");
}
