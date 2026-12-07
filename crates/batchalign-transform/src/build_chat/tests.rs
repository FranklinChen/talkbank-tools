use super::*;
use crate::asr_postprocess;
use crate::parse::TreeSitterParser;
use talkbank_model::model::TranscriptName;

/// Fixture utterances as post-processing admits them: nonempty.
fn admitted(
    utterances: &[asr_postprocess::Utterance],
) -> talkbank_model::model::NonEmptyVec<asr_postprocess::Utterance> {
    talkbank_model::model::NonEmptyVec::try_from(utterances.to_vec())
        .expect("fixture has utterances")
}

/// A fixture's nonempty list, written like `vec!`.
macro_rules! nonempty {
    ($first:expr $(, $rest:expr)* $(,)?) => {
        talkbank_model::model::NonEmptyVec::new($first, [$($rest),*])
    };
}

/// Helper: create a regular `WordDesc` with validated text and explicit kind.
fn wd(text: &str, start_ms: Option<u64>, end_ms: Option<u64>) -> WordDesc {
    WordDesc {
        text: asr_postprocess::ChatWordText::try_from(text)
            .expect("test: word text must be CHAT-legal"),
        timing: described(start_ms, end_ms),
        kind: asr_postprocess::WordKind::Regular,
        ancestry: Default::default(),
    }
}

/// Helper: a word-level description's words.
fn words_of(utterance: &UtteranceDesc) -> &[WordDesc] {
    match &utterance.body {
        UtteranceBody::Words { words, .. } => words,
        UtteranceBody::Text { .. } => panic!("test: a word-level utterance"),
    }
}

/// Helper: an utterance end the recognizer observed, by its CHAT text.
fn observed(terminator: &str) -> asr_postprocess::UtteranceEnd {
    asr_postprocess::UtteranceEnd::Observed(
        talkbank_model::model::Terminator::try_from_chat_str(
            talkbank_model::Location::Unlocated,
            terminator,
        )
        .expect("test: a CHAT terminator"),
    )
}

/// Helper: an English-only transcript's languages.
fn eng() -> TranscriptLanguages {
    TranscriptLanguages::parse(&["eng".to_string()]).expect("test: eng is a language code")
}

/// Helper: admit test bounds exactly as the ASR bridge does.
fn described(start_ms: Option<u64>, end_ms: Option<u64>) -> DescribedTiming {
    let signed = |bound: Option<u64>| bound.map(|ms| i64::try_from(ms).expect("test bound"));
    DescribedTiming::admit_millis(signed(start_ms), signed(end_ms))
}

/// A word-level utterance's end is a field of its description, so there is
/// no "missing terminator" to refuse: a synthesized end is written as a
/// period and reported with its position among the written utterances, and
/// an observed one is not reported.
/// Guards: The reported synthesized-ending coordinate counts surviving main tiers and matches the period the writer actually emits.
/// Kind: transcript
/// Not a type: The typed end carries the choice, but the report still depends on which utterances survive assembly.
/// State: none
/// Concurrency: none
#[test]
fn a_synthesized_end_is_written_as_a_period_and_reported() {
    let utterance = |end| UtteranceDesc {
        speaker: "PAR".into(),
        body: UtteranceBody::Words {
            words: vec![wd("hello", None, None), wd("world", None, None)],
            end,
        },
        lang: None,
        dropped_tokens: Vec::new(),
        seam_ambiguities: Vec::new(),
    };
    let desc = TranscriptDescription {
        langs: eng(),
        participants: nonempty![ParticipantDesc {
            id: "PAR".to_string(),
            name: None,
            role: talkbank_model::model::StandardRole::Participant,
        }],
        media: None,
        utterances: nonempty![
            utterance(observed("?")),
            // Reduces to nothing, so it is not a written utterance and does
            // not count in the positions below.
            UtteranceDesc {
                speaker: "PAR".into(),
                body: UtteranceBody::Words {
                    words: vec![],
                    end: asr_postprocess::UtteranceEnd::Synthesized(
                        asr_postprocess::SynthesisCause::NoMark,
                    ),
                },
                lang: None,
                dropped_tokens: Vec::new(),
                seam_ambiguities: Vec::new(),
            },
            utterance(asr_postprocess::UtteranceEnd::Synthesized(
                asr_postprocess::SynthesisCause::NoMark,
            )),
        ],
        write_wor: false,
    };
    let built = build_chat(desc).expect("both utterances have content");
    assert_eq!(
        built.synthesized_ends,
        vec![SynthesizedEnd {
            utterance: 2,
            speaker: "PAR".to_string(),
        }]
    );
    let output = built
        .into_file()
        .unvalidated_text()
        .into_unvalidated_string();
    assert!(output.contains("*PAR:\thello world ?"), "{output}");
    assert!(output.contains("*PAR:\thello world ."), "{output}");
}

/// A synthesized end names its cause on the wire too, and an uncaused one
/// is refused where it is read rather than given a cause nobody stated.
#[test]
fn a_serialized_synthesized_end_carries_its_cause() {
    let ellipsis = asr_postprocess::UtteranceEnd::Synthesized(
        asr_postprocess::SynthesisCause::UnwritableMark(
            asr_postprocess::UnwritableEndMark::Ellipsis,
        ),
    );
    let wire = serde_json::to_value(&ellipsis).expect("serializes");
    assert_eq!(
        wire,
        serde_json::json!({"synthesized": {"unwritable_mark": "ellipsis"}})
    );
    assert_eq!(
        serde_json::from_value::<asr_postprocess::UtteranceEnd>(wire).expect("round trip"),
        ellipsis
    );
    assert!(
        serde_json::from_value::<asr_postprocess::UtteranceEnd>(serde_json::json!("synthesized"))
            .is_err()
    );
}

/// A malformed token cannot reach assembly: `ChatWordText` refuses it where
/// it is admitted, keeping the parser's evidence. The JSON route that let one
/// skip that admission (and made assembly parse every word again) is gone.
#[test]
fn a_malformed_token_is_refused_where_it_is_admitted() {
    for token in ["cookies@", "be(cause", "hello world"] {
        let diagnostics = asr_postprocess::ChatWordText::try_from(token)
            .expect_err("a malformed token is no word");
        assert!(
            !diagnostics.is_empty(),
            "retain parser evidence for {token:?}"
        );
    }
}

/// Guards: The generated media header and word timing tier survive serialization and parse together.
/// Kind: transcript
/// Not a type: The typed interval and media name cannot guarantee Chatter accepts the serialized document.
/// State: none
/// Concurrency: none
#[test]
fn test_build_chat_with_timing() {
    let parser = TreeSitterParser::new().unwrap();
    let desc = TranscriptDescription {
        langs: eng(),
        participants: nonempty![ParticipantDesc {
            id: "PAR".to_string(),
            name: None,
            role: talkbank_model::model::StandardRole::Participant,
        }],
        media: Some(TranscriptMedia {
            name: talkbank_model::model::MediaFilename::parse("test").expect("fixture media name"),
            media_type: talkbank_model::model::KnownMediaType::Audio,
        }),
        utterances: nonempty![UtteranceDesc {
            speaker: "PAR".into(),
            body: UtteranceBody::Words {
                words: vec![
                    wd("hello", Some(0), Some(500)),
                    wd("world", Some(500), Some(1000)),
                ],
                end: observed("."),
            },
            lang: None,
            dropped_tokens: Vec::new(),
            seam_ambiguities: Vec::new(),
        }],
        write_wor: true,
    };

    let chat_file = build_chat(desc).unwrap().into_file();
    let output = chat_file.unvalidated_text().into_unvalidated_string();
    assert!(output.contains("@Media:\ttest, audio"), "got: {output}");
    assert!(output.contains("%wor:"));
    talkbank_parser_tests::test_error::ParseProductTestExt::expect_error_free(
        parser.parse_chat_file(&output),
    );
}

/// Regression for the archived 3039 replay: a segmented utterance had timed
/// `%wor` words but no main-tier bullet, while the next main-tier bullet kept
/// an enclosing pre-segmentation start. Word-mode CHAT construction owns both
/// tiers, so each main bullet must be the hull of that utterance's own words.
/// Guards: Consecutive utterance bullets cover their own admitted words, including the internal gap in the second utterance.
/// Kind: transcript
/// Not a type: Positive intervals constrain individual word timings but cannot prove the writer selected the correct hull.
/// State: none
/// Concurrency: none
#[test]
fn word_utterance_main_bullets_are_derived_from_own_word_hulls() {
    let desc = TranscriptDescription {
        langs: eng(),
        participants: nonempty![ParticipantDesc {
            id: "PAR".to_string(),
            name: None,
            role: talkbank_model::model::StandardRole::Participant,
        }],
        media: Some(TranscriptMedia {
            name: talkbank_model::model::MediaFilename::parse("3039").expect("fixture media name"),
            media_type: talkbank_model::model::KnownMediaType::Audio,
        }),
        utterances: nonempty![
            UtteranceDesc {
                speaker: "PAR".into(),
                body: UtteranceBody::Words {
                    words: vec![
                        wd("Department", Some(24_275), Some(24_945)),
                        wd("store", Some(24_945), Some(25_265)),
                    ],
                    end: observed("."),
                },
                lang: None,
                dropped_tokens: Vec::new(),
                seam_ambiguities: Vec::new(),
            },
            UtteranceDesc {
                speaker: "PAR".into(),
                body: UtteranceBody::Words {
                    words: vec![
                        wd("almost", Some(25_265), Some(25_585)),
                        wd("anniversary", Some(27_455), Some(28_145)),
                    ],
                    end: observed("."),
                },
                lang: None,
                dropped_tokens: Vec::new(),
                seam_ambiguities: Vec::new(),
            },
        ],
        write_wor: true,
    };

    let output = (build_chat(desc)
        .expect("word-timed CHAT should build")
        .into_file())
    .unvalidated_text()
    .into_unvalidated_string();

    assert!(
        output.contains("*PAR:\tDepartment store . \u{15}24275_25265\u{15}"),
        "first main-tier hull must come from its own words: {output}"
    );
    assert!(
        output.contains("*PAR:\talmost anniversary . \u{15}25265_28145\u{15}"),
        "second main-tier hull must not retain an enclosing start: {output}"
    );
}

/// Guards: The alternate text-body assembly path carries the stated utterance interval into the rendered main tier.
/// Kind: transcript
/// Not a type: A described interval cannot guarantee the text-body parse attaches the bullet to the main tier.
/// State: none
/// Concurrency: none
#[test]
fn test_build_chat_text_utterance() {
    let desc = TranscriptDescription {
        langs: eng(),
        participants: nonempty![ParticipantDesc {
            id: "PAR".to_string(),
            name: None,
            role: talkbank_model::model::StandardRole::Participant,
        }],
        media: None,
        utterances: nonempty![UtteranceDesc {
            speaker: "PAR".into(),
            body: UtteranceBody::Text {
                text: "hello world .".to_string(),
                timing: described(Some(0), Some(1000)),
            },
            lang: None,
            dropped_tokens: Vec::new(),
            seam_ambiguities: Vec::new(),
        }],
        write_wor: false,
    };

    let chat_file = build_chat(desc).unwrap().into_file();
    let output = chat_file.unvalidated_text().into_unvalidated_string();
    assert!(output.contains("*PAR:\thello world . \u{15}0_1000\u{15}"));
}

/// Guards: Suppressing the dependent word tier still writes the utterance-level interval computed from timings.
/// Kind: transcript
/// Not a type: Even with an explicit tier policy, a typed interval does not prove where the serializer emits it.
/// State: none
/// Concurrency: none
#[test]
fn test_write_wor_false_suppresses_wor_tier() {
    let desc = TranscriptDescription {
        langs: eng(),
        participants: nonempty![ParticipantDesc {
            id: "PAR".to_string(),
            name: None,
            role: talkbank_model::model::StandardRole::Participant,
        }],
        media: Some(TranscriptMedia {
            name: talkbank_model::model::MediaFilename::parse("test").expect("fixture media name"),
            media_type: talkbank_model::model::KnownMediaType::Audio,
        }),
        utterances: nonempty![UtteranceDesc {
            speaker: "PAR".into(),
            body: UtteranceBody::Words {
                words: vec![
                    wd("hello", Some(0), Some(500)),
                    wd("world", Some(500), Some(1000)),
                ],
                end: observed("."),
            },
            lang: None,
            dropped_tokens: Vec::new(),
            seam_ambiguities: Vec::new(),
        }],
        write_wor: false,
    };

    let chat_file = build_chat(desc).unwrap().into_file();
    let output = chat_file.unvalidated_text().into_unvalidated_string();
    assert!(
        !output.contains("%wor:"),
        "write_wor=false should suppress %wor tier, got: {output}"
    );
    // The main tier still has the utterance-level hull.
    assert!(
        output.contains("\u{15}0_1000\u{15}"),
        "the main-tier bullet still spans both words"
    );
}

/// Guards: A sparse maximum speaker index produces one written naming choice, and an explicit naming request without that index is refused.
/// Kind: policy
/// Not a type: The input index is typed, but only the supplied name population determines whether an explicit name exists.
/// State: none
/// Concurrency: none
#[test]
fn test_numbered_asr_names_require_no_dense_speaker_population() {
    let utterances = vec![asr_postprocess::Utterance {
        speaker: asr_postprocess::SpeakerIndex(usize::MAX),
        words: vec![asr_postprocess::AsrWord::new("hello", None, None)],
        end: asr_postprocess::UtteranceEnd::Synthesized(asr_postprocess::SynthesisCause::NoMark),
        lang: None,
        dropped_tokens: Vec::new(),
        seam_ambiguities: Vec::new(),
    }];

    assert!(matches!(
        transcript_from_asr_utterances(
            &admitted(&utterances),
            &[],
            &["eng".to_string()],
            None,
            false
        ),
        Err(TranscriptBuildError::MissingParticipantCode(_))
    ));
    let desc = NamedAsrUtterances::numbered(&admitted(&utterances))
        .into_transcript(&["eng".to_string()], None, false)
        .expect("test: transcript_from_asr_utterances should succeed")
        .description;
    assert_eq!(desc.participants.len(), 1);
    assert_eq!(desc.participants[0].id, format!("PAR{}", usize::MAX));
    assert_eq!(desc.utterances[0].speaker.as_str(), desc.participants[0].id);
}

// ── ASR-to-CHAT validation gap regression tests ──────────────────────
//
// Two ASR token classes used to tank the entire transcribe job at the
// `transcript_from_asr_utterances` gate:
//
//   1. Boundary quote marks (e.g. `"My`), Whisper transcribes quoted
//      speech verbatim, leaving stray `"` characters glued to the next
//      word. Tree-sitter rejects the `"` and the file aborts.
//   2. Digit-bearing alphanumeric tokens (e.g. `C-3PO` under English)
//      structurally legal CHAT, but `Word::validate` fires E220
//      ("numeric digits not allowed") in languages outside the
//      digit-permitting set.
//
// Design: maximize information preservation, but never abuse the
// reserved `xxx` / `yyy` / `www` markers (those mean specific things
// about transcriber experience: see `untranscribed-markers.md` in
// the talkbank-tools book).
//
//   • Boundary quotes get a silent orthographic strip (Stage 2c)
//     no information is lost when `"` becomes a no-op character.
//   • Validation-only failures (digit policy etc.) fall back to the
//     structural-only `ChatWordText::try_from` path, shipping the
//     token verbatim. The downstream full-file validator and CHECK
//     fire the same E220 and the file ends up in the human review
//     queue. The transcriber listens, decides what was actually
//     said, fixes the transcript. ASR doesn't pretend to know.
//   • Genuine structural (parse) failures still fail loud, emitting
//     malformed CHAT silently would corrupt the file beyond CHECK's
//     ability to flag it.

/// Guards: A boundary quote glued to an ASR token is stripped, so the word reaches the description as `My` and the transcript is not refused.
/// Kind: policy
/// Not a type: Quote marks arrive inside external recognizer text; which characters normalization strips rather than refuses is a policy over runtime strings.
/// State: none
/// Concurrency: none
#[test]
fn quote_mark_in_asr_token_is_silently_stripped() {
    // `"My` arrives at the pipeline; Stage 2c boundary-quote strip
    // (`cleanup::strip_boundary_quotes`) removes the leading `"`
    // before validation. The whole pipeline succeeds and the first
    // content word is `My`, not `"My`.
    let result = run_transcribe_to_description(
        &[("\"My", 0.0, 0.5), ("cake", 0.5, 1.0), (".", 1.0, 1.0)],
        "eng",
    )
    .expect("Stage 2c should silently strip the leading quote and pass validation");

    let first_word = words_of(result.description.utterances.first())
        .first()
        .expect("first utterance has at least one word");
    assert_eq!(
        first_word.text.as_str(),
        "My",
        "boundary quote should be stripped",
    );
}

#[test]
fn alphanumeric_token_under_eng_is_emitted_verbatim_for_review() {
    // Whisper transcribes proper nouns like `C-3PO` verbatim. Under
    // eng, digits are illegal (E220). The ASR pipeline does NOT
    // invent semantics for digit-bearing alphanumerics (digit-by-
    // digit? cardinal? ordinal?: unknowable from surface form).
    // The gate falls back to the structural-only `try_from` path,
    // shipping `C-3PO` verbatim. Tree-sitter accepts the token,
    // the file builds, and the downstream validator + CHECK fire
    // E220 for the human reviewer to listen and decide.
    //
    // Substituting `xxx` is BANNED; it would corrupt that marker's
    // "transcriber listened and could not make it out" meaning
    // across the whole corpus.
    let result = run_transcribe_to_description(
        &[
            ("the", 0.0, 0.1),
            ("C-3PO", 0.1, 0.8),
            ("droid", 0.8, 1.2),
            (".", 1.2, 1.2),
        ],
        "eng",
    )
    .expect(
        "gate should fall back to structural-only path so `C-3PO` ships \
         verbatim for downstream validator + CHECK to flag",
    );

    let words: Vec<String> = result
        .description
        .utterances
        .iter()
        .flat_map(words_of)
        .map(|w| w.text.as_str().to_owned())
        .collect();
    assert!(
        words.iter().any(|w| w == "C-3PO"),
        "expected `C-3PO` preserved verbatim in {words:?}",
    );
    assert!(
        !words.iter().any(|w| w == "xxx"),
        "must not substitute `xxx`; it has the reserved meaning \
         \"transcriber listened and could not make it out\". Found: {words:?}",
    );
}

/// Guards: A letter-digit token passes word admission under `zho`, where digits are legal, so the digit rule is language-specific.
/// Kind: policy
/// Not a type: Digit legality depends on the runtime language code under Chatter's per-language word rules.
/// State: none
/// Concurrency: none
#[test]
fn alphanumeric_token_passes_zho_validation_gate() {
    // Counterpart to the eng test: numeric digits ARE legal in some
    // languages, so the same `C-3PO` token must pass the gate under
    // those languages. Confirms the rule is language-specific and
    // bounds the scope of any fix, the normalizer must consult the
    // utterance's language before deciding whether to act.
    //
    // NOTE on the language code: the talkbank-tools word validator's
    // current digit-allow set is `{zho, cym, vie, tha, nan, yue, min,
    // hak}`. `cmn` (Mandarin, spoken) is NOT in that set even though
    // it's the more linguistically precise code; `zho` (Chinese, the
    // macrolanguage / written) is. That asymmetry is a separate
    // talkbank-tools concern, not this crate's bug, but documenting
    // it here so a future ASR-output-with-cmn test failure traces to
    // the right place.
    let utterances = vec![asr_postprocess::Utterance {
        speaker: asr_postprocess::SpeakerIndex(0),
        words: vec![asr_postprocess::AsrWord::new("C-3PO", Some(0), Some(500))],
        end: asr_postprocess::UtteranceEnd::observed(".").expect("a terminator"),
        lang: None,
        dropped_tokens: Vec::new(),
        seam_ambiguities: Vec::new(),
    }];
    let result = transcript_from_asr_utterances(
        &admitted(&utterances),
        &["PAR".to_string()],
        &["zho".to_string()],
        None,
        false,
    );
    assert!(
        result.is_ok(),
        "zho should accept digit-containing tokens; got {result:?}"
    );
}

#[test]
fn test_tag_marker_separator() {
    assert!(tag_marker_separator(",").is_some());
    assert!(tag_marker_separator("\u{201E}").is_some());
    assert!(tag_marker_separator("\u{2021}").is_some());
    assert!(tag_marker_separator("hello").is_none());
}

// -- Retrace AST construction tests --

/// Helper: create a retrace `WordDesc`.
fn wd_retrace(text: &str, start_ms: Option<u64>, end_ms: Option<u64>) -> WordDesc {
    WordDesc {
        text: asr_postprocess::ChatWordText::try_from(text)
            .expect("test: word text must be CHAT-legal"),
        timing: described(start_ms, end_ms),
        kind: asr_postprocess::WordKind::Retrace,
        ancestry: Default::default(),
    }
}

/// Helper: build a single-utterance CHAT file and return serialized output.
fn build_single_utterance(words: Vec<WordDesc>) -> String {
    let desc = TranscriptDescription {
        langs: eng(),
        participants: nonempty![ParticipantDesc {
            id: "PAR".to_string(),
            name: None,
            role: talkbank_model::model::StandardRole::Participant,
        }],
        media: None,
        utterances: nonempty![UtteranceDesc {
            speaker: "PAR".into(),
            body: UtteranceBody::Words {
                words,
                end: observed("."),
            },
            lang: None,
            dropped_tokens: Vec::new(),
            seam_ambiguities: Vec::new(),
        }],
        write_wor: false,
    };
    let chat = build_chat(desc).unwrap().into_file();
    chat.unvalidated_text().into_unvalidated_string()
}

#[test]
fn single_word_retrace_produces_annotated_word() {
    // "I [/] I went ." → AnnotatedWord with PartialRetracing
    let output = build_single_utterance(vec![
        wd_retrace("I", None, None),
        wd("I", None, None),
        wd("went", None, None),
    ]);
    assert!(
        output.contains("I [/] I went ."),
        "expected single-word retrace: {output}"
    );
}

#[test]
fn multi_word_retrace_produces_annotated_group() {
    // "<I want> [/] I want cookie ."
    let output = build_single_utterance(vec![
        wd_retrace("I", None, None),
        wd_retrace("want", None, None),
        wd("I", None, None),
        wd("want", None, None),
        wd("cookie", None, None),
    ]);
    assert!(
        output.contains("<I want> [/] I want cookie ."),
        "expected multi-word retrace: {output}"
    );
}

#[test]
fn retrace_preserves_per_word_timing() {
    let output = build_single_utterance(vec![
        wd_retrace("go", Some(0), Some(200)),
        wd("go", Some(200), Some(400)),
        wd("home", Some(400), Some(600)),
    ]);
    // The retrace word should have an inline bullet.
    assert!(
        output.contains("\u{15}"),
        "retrace word should preserve timing bullets: {output}"
    );
    assert!(output.contains("[/]"), "expected retrace marker: {output}");
}

/// Guards: Raw ASR "um um I I went" leaves the pipeline with the fillers written as `&-um` and no retrace marker, the repeated word marked `[/]`, and the serialized CHAT re-admitted by the strict parser.
/// Kind: journey
/// Not a type: Filler and retrace detection run on raw recognizer text before any CHAT type exists, and which repetitions become `[/]` is a policy choice; only driving process_raw_asr through build_chat and reparsing the output shows the two stages compose.
/// State: none
/// Concurrency: none
#[test]
fn disfluency_and_retrace_end_to_end() {
    let parser = TreeSitterParser::new().unwrap();
    // Full pipeline: raw ASR → process_raw_asr (includes disfluency + retrace)
    // → transcript_from_asr_utterances → build_chat.
    //
    // Input "um um I I went" exercises BOTH pipeline stages:
    //   - disfluency: "um um" → "&-um &-um" (filled pauses stay as fillers,
    //     BA2 parity: fillers do NOT emit [/])
    //   - retrace: "I I" → "<I> [/] I" (genuine word repetition still marks)
    let output = asr_postprocess::AsrOutput {
        monologues: vec![asr_postprocess::AsrMonologue {
            speaker: asr_postprocess::SpeakerIndex(0),
            elements: vec![
                asr_postprocess::AsrElement {
                    value: asr_postprocess::AsrRawText::new("um"),
                    ts: asr_postprocess::observed(0.0),
                    end_ts: asr_postprocess::observed(0.2),
                    kind: asr_postprocess::AsrElementKind::Text,
                },
                asr_postprocess::AsrElement {
                    value: asr_postprocess::AsrRawText::new("um"),
                    ts: asr_postprocess::observed(0.2),
                    end_ts: asr_postprocess::observed(0.4),
                    kind: asr_postprocess::AsrElementKind::Text,
                },
                asr_postprocess::AsrElement {
                    value: asr_postprocess::AsrRawText::new("I"),
                    ts: asr_postprocess::observed(0.4),
                    end_ts: asr_postprocess::observed(0.5),
                    kind: asr_postprocess::AsrElementKind::Text,
                },
                asr_postprocess::AsrElement {
                    value: asr_postprocess::AsrRawText::new("I"),
                    ts: asr_postprocess::observed(0.5),
                    end_ts: asr_postprocess::observed(0.6),
                    kind: asr_postprocess::AsrElementKind::Text,
                },
                asr_postprocess::AsrElement {
                    value: asr_postprocess::AsrRawText::new("went"),
                    ts: asr_postprocess::observed(0.6),
                    end_ts: asr_postprocess::observed(0.8),
                    kind: asr_postprocess::AsrElementKind::Text,
                },
            ],
        }],
    };
    let utts = asr_postprocess::process_raw_asr(&output, "eng")
        .expect("test: ASR post-processing must not refuse this input");

    let desc = transcript_from_asr_utterances(
        &admitted(&utts),
        &["PAR".to_string()],
        &["eng".to_string()],
        None,
        false,
    )
    .expect("test: transcript_from_asr_utterances should succeed")
    .description;
    let chat = build_chat(desc).unwrap().into_file();
    let serialized = chat.unvalidated_text().into_unvalidated_string();

    // Should contain filled pause marker and retrace
    assert!(
        serialized.contains("&-um"),
        "expected filled pause: {serialized}"
    );
    assert!(
        serialized.contains("[/]"),
        "expected retrace marker: {serialized}"
    );

    let errors =
        talkbank_parser_tests::test_error::strict_parse(parser.parse_chat_file(&serialized))
            .err()
            .map_or_else(Vec::new, |refused| refused.errors);
    assert!(
        errors.is_empty(),
        "disfluency+retrace should reparse cleanly: {errors:?}\noutput: {serialized}"
    );
}

// ── End-to-end transcribe-pipeline invariants ────────────────────────────
//
// These tests drive the full pipeline (`process_raw_asr` →
// `transcript_from_asr_utterances` → `build_chat` → `to_chat_string`)
// and pin user-visible casing and retrace-shape invariants in the
// serialized CHAT output: the boundary that no earlier unit test
// reaches.

/// Build a single-speaker `AsrOutput` from `(text, start_secs, end_secs)`
/// tuples, treating `.`/`?`/`!` as punctuation elements.
fn single_speaker_asr_output(tokens: &[(&str, f64, f64)]) -> asr_postprocess::AsrOutput {
    let elements: Vec<asr_postprocess::AsrElement> = tokens
        .iter()
        .map(|(text, start, end)| {
            let kind = if matches!(*text, "." | "?" | "!") {
                asr_postprocess::AsrElementKind::Punctuation
            } else {
                asr_postprocess::AsrElementKind::Text
            };
            asr_postprocess::AsrElement {
                value: asr_postprocess::AsrRawText::new(*text),
                ts: asr_postprocess::observed(*start),
                end_ts: asr_postprocess::observed(*end),
                kind,
            }
        })
        .collect();
    asr_postprocess::AsrOutput {
        monologues: vec![asr_postprocess::AsrMonologue {
            speaker: asr_postprocess::SpeakerIndex(0),
            elements,
        }],
    }
}

/// Drive the full ASR → CHAT pipeline for a single-speaker input and
/// return the typed `TranscriptDescription` (pre-serialization).
fn run_transcribe_to_description(
    tokens: &[(&str, f64, f64)],
    lang: &str,
) -> Result<AsrTranscript, TranscriptBuildError> {
    let output = single_speaker_asr_output(tokens);
    let utts = asr_postprocess::process_raw_asr(&output, lang)
        .expect("test: ASR post-processing must not refuse this input");
    transcript_from_asr_utterances(
        &admitted(&utts),
        &["PAR1".to_string()],
        &[lang.to_string()],
        None,
        false,
    )
}

/// Drive the full ASR → CHAT pipeline for a single-speaker input and
/// return the serialized CHAT output.
fn run_transcribe_pipeline(tokens: &[(&str, f64, f64)], lang: &str) -> String {
    let desc = run_transcribe_to_description(tokens, lang)
        .expect("test: transcript_from_asr_utterances should succeed")
        .description;
    let chat = build_chat(desc).unwrap().into_file();
    chat.unvalidated_text().into_unvalidated_string()
}

/// Guards: A recognizer ellipsis closes an utterance without consuming lexical
/// timing or becoming illegal word text. Explicit trailing off stays observed.
/// Kind: transcript
/// Not a type: The scanner decides the role of raw Unicode or ASCII
/// punctuation, and the writer determines which utterances and ends survive.
/// State: Authored time-bearing tokens through the production ASR-to-CHAT path.
/// Concurrency: Each case owns its in-memory inputs.
#[test]
fn recognizer_ellipses_preserve_timed_words_and_explicit_trailing_off() {
    let build = |attached, embedded, standalone| {
        let output = single_speaker_asr_output(&[
            (attached, 0.0, 0.4),
            (embedded, 0.5, 1.3),
            (".", 1.3, 1.3),
            ("later", 1.4, 1.8),
            (standalone, 1.8, 1.9),
            ("goodbye", 2.0, 2.4),
            ("+...", 2.4, 2.4),
        ]);
        let utts = asr_postprocess::process_raw_asr(&output, "eng").expect("prepare words");
        let transcript = transcript_from_asr_utterances(
            &admitted(&utts),
            &["PAR".to_string()],
            &["eng".to_string()],
            Some(talkbank_model::model::MediaFilename::parse("sample").expect("media name")),
            true,
        )
        .expect("admit prepared words");
        assert!(
            transcript.language_invalid.is_empty(),
            "{:?}",
            transcript.language_invalid
        );
        let built = build_chat(transcript.description).expect("write prepared words and ends");
        assert_eq!(built.synthesized_ends.len(), 3);
        let ellipsis_end = asr_postprocess::UtteranceEnd::Synthesized(
            asr_postprocess::SynthesisCause::UnwritableMark(
                asr_postprocess::UnwritableEndMark::Ellipsis,
            ),
        );
        assert_eq!(
            utts.iter().map(|utt| utt.end.clone()).collect::<Vec<_>>(),
            [
                ellipsis_end.clone(),
                ellipsis_end.clone(),
                observed("."),
                ellipsis_end,
                observed("+...")
            ],
        );
        let rows: Vec<_> = utts
            .iter()
            .flat_map(|utt| &utt.words)
            .map(|word| (word.text.as_str(), word.start_ms, word.end_ms))
            .collect();
        assert_eq!(
            rows,
            [
                ("Wait", Some(0), Some(400)),
                ("Here", Some(500), Some(900)),
                ("Then", Some(900), Some(1300)),
                ("Later", Some(1400), Some(1800)),
                ("Goodbye", Some(2000), Some(2400)),
            ]
        );
        let transcript = built.file.unvalidated_text().into_unvalidated_string();
        assert!(
            transcript
                .lines()
                .any(|line| line.starts_with("*PAR:") && line.contains("Goodbye +...")),
            "{transcript}"
        );
        transcript
    };

    let unicode = build("wait…", "here…then", "…");
    assert_eq!(unicode, build("wait...", "here...then", "..."));
}

/// Guards: A recognizer's suffix-shaped token can join an adjacent lexical
/// word. Utterance boundaries and timing gaps preserve a separate fragment.
/// Kind: transcript
/// Not a type: Raw recognizer strings, positions and punctuation must be
/// interpreted before a lexical join is available, and CHAT validates the render.
/// State: Authored timed tokens through the actual ASR preparation and writer.
/// Concurrency: Each run owns its immutable input.
#[test]
fn hyphenated_recognizer_fragments_keep_lexical_and_sentence_boundaries() {
    use asr_postprocess::{AsrPreparationRevision, AsrTextLanguage};

    let input = single_speaker_asr_output(&[
        ("team", 0.0, 0.2),
        ("-work.", 0.2, 0.4),
        ("-maybe.", 0.4, 0.55),
        ("back", 0.6, 0.8),
        (".", 0.8, 0.8),
        ("-there.", 0.8, 1.0),
        ("leave", 1.1, 1.25),
        ("-later.", 1.5, 1.65),
    ]);
    for revision in [
        AsrPreparationRevision::BeforeUnicodeEllipsis,
        AsrPreparationRevision::TypedEllipsisV1,
    ] {
        let historical = asr_postprocess::prepare_monologue_words_with_revision(
            &input,
            AsrTextLanguage::One("eng"),
            None,
            revision,
        )
        .expect("historical preparation remains available");
        let words: Vec<_> = historical
            .iter()
            .flat_map(|monologue| monologue.words())
            .map(|word| word.text.as_str())
            .collect();
        assert_eq!(
            words,
            ["team-work.-maybe.", "back", ".-there.", "leave-later."]
        );
    }

    let utts = asr_postprocess::process_raw_asr(&input, "eng").expect("prepare tokens");
    let transcript = transcript_from_asr_utterances(
        &admitted(&utts),
        &["PAR".to_string()],
        &["eng".to_string()],
        Some(talkbank_model::model::MediaFilename::parse("sample").expect("media name")),
        true,
    )
    .expect("describe transcript");
    assert!(
        transcript.language_invalid.is_empty(),
        "{:?}",
        transcript.language_invalid
    );
    let built = build_chat(transcript.description).expect("assemble CHAT");
    let actual: Vec<_> = utts
        .iter()
        .map(|utt| {
            utt.words
                .iter()
                .map(|word| {
                    (
                        word.text.as_str().to_lowercase(),
                        word.start_ms,
                        word.end_ms,
                    )
                })
                .collect::<Vec<_>>()
        })
        .collect();
    let expected = [
        vec![("team-work", Some(0), Some(400))],
        vec![("&+maybe", Some(400), Some(550))],
        vec![("back", Some(600), Some(800))],
        vec![("&+there", Some(800), Some(1000))],
        vec![
            ("leave", Some(1100), Some(1250)),
            ("&+later", Some(1500), Some(1650)),
        ],
    ]
    .map(|utt| {
        utt.into_iter()
            .map(|(text, start, end)| (text.to_owned(), start, end))
            .collect::<Vec<_>>()
    });
    assert_eq!(actual, expected);

    let serialized = built.file.unvalidated_text().into_unvalidated_string();
    for fragment in ["&+maybe", "&+there", "&+later"] {
        assert!(serialized.contains(fragment), "{serialized}");
    }
    let parser = TreeSitterParser::new().expect("grammar loads");
    let parsed =
        talkbank_parser_tests::test_error::strict_parse(parser.parse_chat_file(&serialized))
            .expect("written CHAT parses")
            .into_document();
    let errors = talkbank_model::ErrorCollector::new();
    let _ = parsed.validate_construction(
        talkbank_model::RuleSelection::new(),
        &errors,
        TranscriptName::Anonymous,
    );
    let findings = errors.into_vec();
    assert!(findings.is_empty(), "{findings:?}\n{serialized}");
}

/// Guards: Question boundaries keep following hyphen fragments separate, and
/// a trailing quote after an observed sentence end contributes no word or time.
/// Kind: transcript
/// Not a type: The exact positions and punctuation in recognizer elements
/// determine their lexical pieces and how those pieces are written as CHAT.
/// State: Authored time-bearing ASR elements reach the production CHAT writer
/// under historical and fresh preparation.
/// Concurrency: Each rendition owns its prepared chunks and output.
#[test]
fn recognizer_sentence_endings_preserve_timed_fragments_and_lexical_apostrophes() {
    use asr_postprocess::{AsrPreparationRevision, AsrTextLanguage};

    let output = single_speaker_asr_output(&[
        ("really?", 0.0, 0.2),
        ("-quite", 0.2, 0.35),
        ("-late.", 0.35, 0.5),
        ("ready?", 0.6, 0.8),
        ("-perhaps?", 0.8, 1.0),
        ("Q.'", 1.1, 1.4),
        ("don't", 1.5, 1.7),
        ("'tis", 1.7, 1.9),
        ("writers'.", 1.9, 2.2),
    ]);
    let build = |revision| {
        let words = asr_postprocess::prepare_monologue_words_with_revision(
            &output,
            AsrTextLanguage::One("eng"),
            None,
            revision,
        )
        .expect("prepare authored recognition");
        let chunks = asr_postprocess::chunk_monologues(words, "eng");
        let mut utterances = asr_postprocess::utterances_from_prepared_chunks(chunks);
        asr_postprocess::finalize_utterances(&mut utterances, "eng");
        let transcript = transcript_from_asr_utterances(
            &admitted(&utterances),
            &["PAR".to_owned()],
            &["eng".to_owned()],
            Some(talkbank_model::model::MediaFilename::parse("sample").expect("fixture media")),
            true,
        )
        .expect("describe prepared recognition");
        (utterances, transcript)
    };

    for revision in [
        AsrPreparationRevision::LexicalHyphensV2,
        AsrPreparationRevision::NumericObservationsV3,
    ] {
        let (_, previous) = build(revision);
        let diagnosed: Vec<_> = previous
            .language_invalid
            .iter()
            .map(|word| word.text.as_str())
            .collect();
        assert_eq!(diagnosed, ["'"]);
        assert_eq!(language_invalid_codes(&previous, "'"), ["E245"]);
    }

    let (utterances, transcript) = build(AsrPreparationRevision::CURRENT);
    assert!(
        transcript.language_invalid.is_empty(),
        "{:?}",
        transcript.language_invalid
    );
    let words: Vec<_> = utterances
        .iter()
        .flat_map(|utterance| &utterance.words)
        .map(|word| {
            (
                word.text.as_str().to_ascii_lowercase(),
                word.start_ms,
                word.end_ms,
            )
        })
        .collect();
    assert_eq!(
        words,
        [
            ("really", 0, 200),
            ("&+quite", 200, 350),
            ("&+late", 350, 500),
            ("ready", 600, 800),
            ("&+perhaps", 800, 1000),
            ("q", 1100, 1400),
            ("don't", 1500, 1700),
            ("'tis", 1700, 1900),
            ("writers'", 1900, 2200),
        ]
        .map(|(text, start, end)| (text.to_owned(), Some(start), Some(end)))
    );
    let endings: Vec<_> = utterances
        .iter()
        .map(|utterance| utterance.end.clone())
        .collect();
    assert_eq!(endings, ["?", ".", "?", "?", ".", "."].map(observed));

    let built = build_chat(transcript.description).expect("write authored CHAT");
    let serialized = built.file.unvalidated_text().into_unvalidated_string();
    let parser = TreeSitterParser::new().expect("grammar loads");
    let parsed =
        talkbank_parser_tests::test_error::strict_parse(parser.parse_chat_file(&serialized))
            .expect("written CHAT parses")
            .into_document();
    let errors = talkbank_model::ErrorCollector::new();
    let _ = parsed.validate_construction(
        talkbank_model::RuleSelection::new(),
        &errors,
        TranscriptName::Anonymous,
    );
    assert!(errors.into_vec().is_empty(), "{serialized}");
}

/// The English pronoun "I" and its contractions ("I'm", "I'd") must be
/// preserved uppercase in the serialized output.
#[test]
fn user_report_english_pronoun_i_preserved_from_rev_ai() {
    let output = run_transcribe_pipeline(
        &[
            ("this", 0.0, 0.2),
            ("is", 0.2, 0.4),
            ("not", 0.4, 0.6),
            ("where", 0.6, 0.8),
            ("I", 0.8, 0.9),
            ("grew", 0.9, 1.1),
            ("up", 1.1, 1.3),
            (".", 1.3, 1.4),
            ("I'm", 1.5, 1.7),
            ("sure", 1.7, 1.9),
            ("I'd", 1.9, 2.1),
            ("know", 2.1, 2.3),
            (".", 2.3, 2.4),
        ],
        "eng",
    );
    assert!(
        output.contains(" I "),
        "standalone English pronoun 'I' must be preserved uppercase: {output}"
    );
    assert!(
        output.contains("I'm"),
        "English contraction 'I'm' must be preserved uppercase: {output}"
    );
    assert!(
        output.contains("I'd"),
        "English contraction 'I'd' must be preserved uppercase: {output}"
    );
    assert!(
        !output.contains(" i "),
        "lowercase standalone 'i' must NOT appear in English CHAT output: {output}"
    );
}

/// Three adjacent identical unigrams serialize as `w [/] w [/] w`,
/// not as the phrase form `<w w> [/] w`.
///
/// The utterance-initial-cap rule (2026-04-23) uppercases the
/// first non-retrace word in an English utterance, so the
/// emitted form is `a [/] a [/] A`, retrace copies preserve the
/// speaker's original lowercase `a`s, and the final "real"
/// word gets the sentence-initial capitalization.
#[test]
fn user_report_single_word_triple_repetition_emits_separate_retraces() {
    let output = run_transcribe_pipeline(
        &[
            ("a", 0.0, 0.2),
            ("a", 0.2, 0.4),
            ("a", 0.4, 0.6),
            (".", 0.6, 0.7),
        ],
        "eng",
    );
    assert!(
        output.contains("a [/] a [/] A"),
        "triple single-word repetition must emit 'a [/] a [/] A': {output}"
    );
    assert!(
        !output.contains("<a a>"),
        "must NOT emit the multi-word group form '<a a>' for a unigram repetition: {output}"
    );
}

/// Proper nouns supplied uppercase by the ASR provider are preserved
/// through the pipeline. (Promoting sentence-initial function words
/// like "well"/"and"/"of" is out of scope, handled elsewhere.)
#[test]
fn user_report_proper_nouns_preserved_from_rev_ai() {
    let output = run_transcribe_pipeline(
        &[
            ("well", 0.0, 0.2),
            ("I", 0.2, 0.3),
            ("hate", 0.3, 0.5),
            ("to", 0.5, 0.6),
            ("give", 0.6, 0.8),
            ("away", 0.8, 1.0),
            ("my", 1.0, 1.1),
            ("age", 1.1, 1.3),
            ("Sarah", 1.3, 1.6),
            (".", 1.6, 1.7),
            ("I", 1.8, 1.9),
            ("live", 1.9, 2.1),
            ("in", 2.1, 2.2),
            ("Cincinnati", 2.2, 2.6),
            (".", 2.6, 2.7),
        ],
        "eng",
    );
    assert!(
        output.contains("Sarah"),
        "proper noun 'Sarah' must be preserved uppercase: {output}"
    );
    assert!(
        output.contains("Cincinnati"),
        "proper noun 'Cincinnati' must be preserved uppercase: {output}"
    );
    assert!(
        !output.contains("sarah"),
        "lowercase 'sarah' must NOT appear (proper noun): {output}"
    );
    assert!(
        !output.contains("cincinnati"),
        "lowercase 'cincinnati' must NOT appear (proper noun): {output}"
    );
}

// -------------------------------------------------------------------
// RED: Fundamental B witness + the reporter end-to-end canary
//
// Fundamental A (enforce validation at `ChatWordText` construction)
// is expressed in `asr_postprocess/asr_types.rs::tests`. Once A
// goes green, most symptom-level tests that constructed
// Rev.AI-shaped `AsrOutput`s containing `%` and expected parse-clean
// CHAT become redundant: `ChatWordText::try_from` will refuse
// them before `build_chat` is even reached.
//
// Two tests remain at this layer because they exercise properties
// A alone does not cover:
//
//   * `red_fund_b_digit_hyphenated_eng_emits_no_bare_digits`: the
//     end-to-end witness that `process_raw_asr` (Fundamental B)
//     respects the language-aware variant of the `ChatWordText`
//     invariant. The digit-hyphenated token `17-year-old` is
//     structurally legal (tree-sitter accepts it) but fails E220
//     for eng. This is the cleanest forcing function for the
//     language-aware construction policy and acts as B's witness.
//
//   * `red_reporter_c465e6e8_97c_repro_fixture`: the
//     "The reporter's bug stays fixed" regression canary. Three authentic
//     Rev.AI tokens with real timestamps; any future regression in
//     either A (structural) or B (pipeline postcondition) will
//     reopen this test.
//
// Four `%`-only symptom tests that previously lived here were
// deleted in the 2026-04-22 RED-suite sharpening pass; they
// duplicated the invariant Fundamental A expresses cleanly. See
// §4 for the triage rationale.
// -------------------------------------------------------------------

/// Build a one-speaker `AsrOutput` from (value, `start_s`, `end_s`) triples.
/// Small helper kept for the user canary; re-used if additional
/// end-to-end B-witnesses are added later.
fn asr_single_speaker(elements: &[(&str, f64, f64)]) -> asr_postprocess::AsrOutput {
    asr_postprocess::AsrOutput {
        monologues: vec![asr_postprocess::AsrMonologue {
            speaker: asr_postprocess::SpeakerIndex(0),
            elements: elements
                .iter()
                .map(|(v, ts, end_ts)| asr_postprocess::AsrElement {
                    value: asr_postprocess::AsrRawText::new(*v),
                    ts: asr_postprocess::observed(*ts),
                    end_ts: asr_postprocess::observed(*end_ts),
                    kind: asr_postprocess::AsrElementKind::Text,
                })
                .collect(),
        }],
    }
}

/// Run the full Rev.AI-facing chain: `process_raw_asr` → transcript builder
/// → `build_chat` → serialize → re-parse. Returns the serialized CHAT and
/// the parse errors the lenient parser emits on the re-parse.
fn asr_to_chat_roundtrip(
    output: &asr_postprocess::AsrOutput,
    lang: &str,
) -> (String, Vec<talkbank_model::ParseError>) {
    let utts = asr_postprocess::process_raw_asr(output, lang)
        .expect("test: ASR post-processing must not refuse this input");
    let desc = transcript_from_asr_utterances(
        &admitted(&utts),
        &["PAR".to_string()],
        &[lang.to_string()],
        None,
        false,
    )
    .expect("test: transcript_from_asr_utterances should succeed")
    .description;
    let chat = build_chat(desc)
        .expect("build_chat should not fail on normalized input")
        .into_file();
    let serialized = chat.unvalidated_text().into_unvalidated_string();
    let parser = TreeSitterParser::new().expect("grammar loads");
    let errors =
        talkbank_parser_tests::test_error::strict_parse(parser.parse_chat_file(&serialized))
            .err()
            .map_or_else(Vec::new, |refused| refused.errors);
    (serialized, errors)
}

/// Guards: A recognizer token like `17-year-old` in an English transcript leaves build_chat as words the full validator accepts without E220, so a transcribe job does not emit digits English CHAT forbids.
/// Kind: policy
/// Not a type: The digit rule is language-dependent and lives in the model's validator, while the token arrives as raw provider text; how a digit-bearing token is normalized (spelled out or split) is a policy only the real validator over the written file can judge.
/// State: none
/// Concurrency: none
#[test]
fn red_fund_b_digit_hyphenated_eng_emits_no_bare_digits() {
    // Reproduces c465e6e8-97c line 669:
    //   *PAR1: And my 17-year-old he wants to go to Harvard .
    // tree-sitter accepts `17-year-old` as a single hyphenated word, so
    // this does NOT fail L0 parse. It fails E220 at talkbank-model
    // validation ("numeric digits not allowed" for eng). The
    // sanitization contract here is: digit-bearing tokens must be
    // normalized (spelled out or segmented) before emission to CHAT
    // for languages where E220 applies.
    let output = asr_single_speaker(&[
        ("my", 0.0, 0.2),
        ("17-year-old", 1341.565, 1342.245),
        ("son", 0.5, 0.7),
        (".", 0.7, 0.7),
    ]);
    let (serialized, parse_errors) = asr_to_chat_roundtrip(&output, "eng");
    assert!(
        parse_errors.is_empty(),
        "re-parse must produce no structural errors; got:\n{parse_errors:#?}\n\
         serialized:\n{serialized}"
    );

    // Re-parse and run the full validator under an eng context. This is
    // the true E220 check, it reads the ChatFile's word AST, applies
    // language-aware digit rules per word, and collects any violations.
    // Using the real machinery instead of string-matching digits makes
    // the test robust against surface-level artifacts such as utterance
    // timing suffixes (`0_700`) that are part of the CHAT line but not
    // part of word content.
    let parser = TreeSitterParser::new().expect("grammar loads");
    let chat = talkbank_parser_tests::test_error::strict_parse(parser.parse_chat_file(&serialized))
        .expect("fixture parses without errors")
        .into_document();
    let validation_errors = talkbank_model::ErrorCollector::new();
    // Construction validation reports every finding into the sink whether
    // or not it admits the model; only the E220 findings are read here.
    let _ = chat.validate_construction(
        talkbank_model::RuleSelection::new(),
        &validation_errors,
        TranscriptName::Anonymous,
    );
    let validation_errs = validation_errors.into_vec();
    let e220s: Vec<_> = validation_errs
        .iter()
        .filter(|e| e.code.as_str() == "E220")
        .collect();
    assert!(
        e220s.is_empty(),
        "emitted CHAT must not fire E220 (numeric digits not allowed in eng) \
         on any word. Found {} E220 error(s):\n{e220s:#?}\nserialized:\n{serialized}",
        e220s.len()
    );
}

/// Guards: The three provider tokens from a reported failing transcribe job (`17-year-old`, `80%`, `20%`, with their original timings) produce CHAT that reparses cleanly and carries no bare `%`.
/// Kind: transcript
/// Not a type: The offending bytes are the provider's wire text, admitted as raw strings; whether percent signs and digits are rewritten before they reach a CHAT word is decided by post-processing rules no type at that seam can carry.
/// State: none
/// Concurrency: none
#[test]
fn red_reporter_c465e6e8_97c_end_to_end_canary() {
    // Full regression fixture: the exact three offending Rev.AI tokens
    // from a reporter's failing job c465e6e8-97c (file 545.mp4), run through
    // the same Rev.AI-facing chain that `transcribe` uses. Timings are
    // the authentic Rev.AI values captured at
    //   the private bug-repro fixture
    //     offending_asr_tokens.json
    // Context tokens surrounding each offender are synthesized so each
    // utterance has a terminator; only the three problematic tokens are
    // from the Rev.AI wire response.
    let output = asr_postprocess::AsrOutput {
        monologues: vec![
            asr_postprocess::AsrMonologue {
                // Speaker 1: "And my 17-year-old son ."
                speaker: asr_postprocess::SpeakerIndex(1),
                elements: [
                    ("and", 1340.4, 1340.6),
                    ("my", 1340.6, 1340.8),
                    ("17-year-old", 1341.565, 1342.245),
                    ("son", 1342.3, 1342.5),
                    (".", 1343.685, 1343.685),
                ]
                .iter()
                .map(|(v, ts, end_ts)| asr_postprocess::AsrElement {
                    value: asr_postprocess::AsrRawText::new(*v),
                    ts: asr_postprocess::observed(*ts),
                    end_ts: asr_postprocess::observed(*end_ts),
                    kind: asr_postprocess::AsrElementKind::Text,
                })
                .collect(),
            },
            asr_postprocess::AsrMonologue {
                // Speaker 0: "remember 80% of it ."
                speaker: asr_postprocess::SpeakerIndex(0),
                elements: [
                    ("remember", 1774.1, 1774.5),
                    ("80%", 1774.765, 1775.405),
                    ("of", 1775.405, 1775.5),
                    ("it", 1775.5, 1775.645),
                    (".", 1775.645, 1775.645),
                ]
                .iter()
                .map(|(v, ts, end_ts)| asr_postprocess::AsrElement {
                    value: asr_postprocess::AsrRawText::new(*v),
                    ts: asr_postprocess::observed(*ts),
                    end_ts: asr_postprocess::observed(*end_ts),
                    kind: asr_postprocess::AsrElementKind::Text,
                })
                .collect(),
            },
            asr_postprocess::AsrMonologue {
                // Speaker 0: "that other 20% ."
                speaker: asr_postprocess::SpeakerIndex(0),
                elements: [
                    ("that", 1775.9, 1776.3),
                    ("other", 1776.3, 1776.8),
                    ("20%", 1776.825, 1777.685),
                    (".", 1777.685, 1777.685),
                ]
                .iter()
                .map(|(v, ts, end_ts)| asr_postprocess::AsrElement {
                    value: asr_postprocess::AsrRawText::new(*v),
                    ts: asr_postprocess::observed(*ts),
                    end_ts: asr_postprocess::observed(*end_ts),
                    kind: asr_postprocess::AsrElementKind::Text,
                })
                .collect(),
            },
        ],
    };

    let utts = asr_postprocess::process_raw_asr(&output, "eng")
        .expect("test: ASR post-processing must not refuse this input");
    let desc = transcript_from_asr_utterances(
        &admitted(&utts),
        &["PAR0".to_string(), "PAR1".to_string()],
        &["eng".to_string()],
        Some(talkbank_model::model::MediaFilename::parse("545").expect("fixture media name")),
        false,
    )
    .expect("test: transcript_from_asr_utterances should succeed")
    .description;
    let chat = build_chat(desc)
        .expect("build_chat should not fail")
        .into_file();
    let serialized = chat.unvalidated_text().into_unvalidated_string();
    let parser = TreeSitterParser::new().expect("grammar loads");
    let errors =
        talkbank_parser_tests::test_error::strict_parse(parser.parse_chat_file(&serialized))
            .err()
            .map_or_else(Vec::new, |refused| refused.errors);
    assert!(
        errors.is_empty(),
        "c465e6e8-97c fixture must reparse with zero parse errors \
         (currently fails with E316 on `80%`/`20%`); got {} error(s):\n{:#?}\n\
         serialized:\n{serialized}",
        errors.len(),
        errors
    );
    assert!(
        !serialized.contains('%'),
        "a reporter fixture: emitted CHAT must not contain bare `%`; \
         serialized:\n{serialized}"
    );
}

// ── 2026-04-23 transcribe-pipeline corrections end-to-end ──

/// All three 2026-04-23 English transcribe rules fire in the
/// full in-process transcribe pipeline (`process_raw_asr` →
/// `build_chat`): bare `i` uppercases, `Dr.` loses its period,
/// utterance-initial words get capitalized. Evidence that the
/// rules are wired into `finalize_utterances` and not just
/// unit-tested in isolation.
#[test]
fn english_transcribe_rules_fire_end_to_end() {
    let output = run_transcribe_pipeline(
        &[
            ("hello", 0.0, 0.3),
            (".", 0.3, 0.4),
            ("i", 0.5, 0.6),
            ("said", 0.6, 0.9),
            ("Dr.", 0.9, 1.2),
            ("Smith", 1.2, 1.5),
            ("arrived", 1.5, 1.9),
            (".", 1.9, 2.0),
            ("i'll", 2.1, 2.4),
            ("see", 2.4, 2.6),
            ("him", 2.6, 2.8),
            (".", 2.8, 2.9),
        ],
        "eng",
    );
    // Utterance 1: `Hello .` (utterance-initial cap).
    assert!(
        output.contains("Hello ."),
        "first utterance must be capitalized `Hello .`: {output}"
    );
    // Utterance 2: `I said Dr Smith arrived .` (I-cap on `i`,
    // period-strip on `Dr.`). `I` is already capitalized by
    // I-cap, so utterance-initial cap is a no-op there.
    assert!(
        output.contains("I said Dr Smith arrived ."),
        "second utterance must show I-cap + period-strip: {output}"
    );
    // Utterance 3: `I'll see him .` (I-cap on contraction).
    assert!(
        output.contains("I'll see him ."),
        "third utterance must show I-cap on contraction: {output}"
    );
    // Negative assertions: the rules must NOT have fired on
    // unrelated material.
    assert!(
        !output.contains(" i "),
        "bare `i` must have been uppercased: {output}"
    );
    assert!(
        !output.contains("Dr."),
        "title `Dr.` must have lost its period: {output}"
    );
}

// ASR-emitted CHAT-illegal characters must be sanitized at the
// ASR-postprocess layer rather than tanking the transcript at the
// build gate. Drill-down tests for the sanitization helper live in
// `asr_postprocess/tests.rs`.

#[test]
fn whisper_colon_token_survives_pipeline_via_sanitization() {
    // Whisper occasionally emits a bare `:` post-segment leak.
    let result = run_transcribe_to_description(
        &[
            ("hello", 0.0, 0.3),
            (":", 0.3, 0.4),
            ("world", 0.4, 0.7),
            (".", 0.7, 0.8),
        ],
        "eng",
    );
    assert!(
        result.is_ok(),
        "bare `:` ASR token must be sanitized at ASR-postprocess, \
         not error the whole transcribe run. got: {result:?}"
    );
}

#[test]
fn tencent_tilde_token_survives_pipeline_via_sanitization() {
    // Tencent occasionally emits bare `~` (a CHAT structural
    // separator).
    let result = run_transcribe_to_description(
        &[
            ("好", 0.0, 0.3),
            ("~", 0.3, 0.35),
            ("耐", 0.35, 0.7),
            ("。", 0.7, 0.8),
        ],
        "yue",
    );
    assert!(
        result.is_ok(),
        "bare `~` ASR token must be sanitized at ASR-postprocess, \
         not error the whole transcribe run. got: {result:?}"
    );
}

#[test]
fn exotic_unicode_glued_to_word_survives_pipeline_via_sanitization() {
    // Whisper occasionally glues exotic Unicode (Tibetan + Greek +
    // math) to real word content; the rest of the utterance should
    // survive even when the bad chars are stripped (or the token
    // dropped if it becomes empty).
    let result = run_transcribe_to_description(
        &[
            ("hello", 0.0, 0.3),
            ("ཌྷᾱ≡ᾱworld", 0.3, 0.6),
            (".", 0.6, 0.7),
        ],
        "eng",
    );
    assert!(
        result.is_ok(),
        "ASR token with embedded CHAT-illegal Unicode must be \
         sanitized at ASR-postprocess, not error the whole \
         transcribe run. got: {result:?}"
    );
}

/// Non-English input is untouched by the 2026-04-23 English
/// rules. Language gate is the sole guard.
#[test]
fn english_transcribe_rules_skip_other_languages() {
    let output = run_transcribe_pipeline(
        &[
            ("ho", 0.0, 0.2),
            ("visto", 0.2, 0.5),
            ("i", 0.5, 0.6),
            ("bambini", 0.6, 1.0),
            (".", 1.0, 1.1),
        ],
        "ita",
    );
    // Italian `ho` must NOT be capitalized; Italian `i` (plural
    // masculine article) must NOT be uppercased.
    assert!(
        output.contains("ho visto i bambini ."),
        "Italian output must be untouched by English rules: {output}"
    );
    assert!(
        !output.contains(" I "),
        "Italian `i` must not be uppercased: {output}"
    );
}

/// A transcript's languages are parsed once, where they enter: none at all,
/// and a code that is not a CHAT language code, are refused there, so
/// assembly never invents a default or re-parses one.
#[test]
fn transcript_languages_are_refused_where_they_enter() {
    assert!(matches!(
        TranscriptLanguages::parse(&[]),
        Err(TranscriptBuildError::MissingPrimaryLanguage)
    ));
    assert!(matches!(
        TranscriptLanguages::parse(&[String::new()]),
        Err(TranscriptBuildError::InvalidLanguageCode { .. })
    ));
    let languages =
        TranscriptLanguages::parse(&["spa".to_string(), "eng".to_string()]).expect("two codes");
    assert_eq!(languages.primary().as_str(), "spa");
    assert_eq!(
        languages
            .all()
            .iter()
            .map(|code| code.as_str().to_owned())
            .collect::<Vec<_>>(),
        ["spa", "eng"]
    );
}

/// Programmatically assembled CHAT must carry the same typed participant
/// metadata as parsed CHAT: `ChatFile::new` deliberately leaves the
/// derived participant map empty (parser-intermediate semantics), so
/// `build_chat` must populate it itself. Downstream consumers that
/// consult `chat_file.participants` instead of re-parsing header lines
/// would otherwise see an empty roster on ASR-built files.
/// Guards: A built file's typed participant roster matches its `@Participants` header rather than staying empty.
/// Kind: contract
/// Not a type: `ChatFile::new` leaves the derived roster empty by Chatter's design, so the builder must run the population step itself.
/// State: none
/// Concurrency: none
#[test]
fn built_chat_file_exposes_participants_from_headers() {
    let utterances = vec![
        asr_postprocess::Utterance {
            speaker: asr_postprocess::SpeakerIndex(0),
            words: vec![asr_postprocess::AsrWord::new("hello", Some(100), Some(400))],
            end: asr_postprocess::UtteranceEnd::observed(".").expect("a terminator"),
            lang: None,
            dropped_tokens: Vec::new(),
            seam_ambiguities: Vec::new(),
        },
        asr_postprocess::Utterance {
            speaker: asr_postprocess::SpeakerIndex(1),
            words: vec![asr_postprocess::AsrWord::new("hi", Some(500), Some(800))],
            end: asr_postprocess::UtteranceEnd::observed(".").expect("a terminator"),
            lang: None,
            dropped_tokens: Vec::new(),
            seam_ambiguities: Vec::new(),
        },
    ];
    let ids = vec!["PAR".to_string(), "INV".to_string()];
    let desc = transcript_from_asr_utterances(
        &admitted(&utterances),
        &ids,
        &["eng".to_string()],
        Some(talkbank_model::model::MediaFilename::parse("test").expect("fixture media name")),
        false,
    )
    .expect("test: transcript_from_asr_utterances should succeed")
    .description;

    let chat_file = build_chat(desc).unwrap().into_file();

    assert_eq!(
        chat_file.all_participants().len(),
        2,
        "built ChatFile must populate its typed participant map"
    );
    let par = chat_file
        .all_participants()
        .into_iter()
        .find(|p| p.code().as_str() == "PAR")
        .expect("PAR participant present");
    assert_eq!(par.role().expect("declared role").as_str(), "Participant");
    assert!(
        chat_file
            .all_participants()
            .into_iter()
            .any(|p| p.code().as_str() == "INV"),
        "INV participant present"
    );
}

// ---------------------------------------------------------------------------
// A word the language gate refuses is REPORTED, never only logged
// ---------------------------------------------------------------------------
//
// The verbatim-for-review policy above holds for every token whose CHAT form
// the surface does not determine: an ASR surface is the provider's
// observation, and the pipeline does not invent what a human is meant to
// adjudicate. Tokens whose form the CHAT manual DOES determine are written in
// that form before they get here (`asr_postprocess::write_word_forms`): a
// single digit inside a letter-led token (`b2` to `b_two`, after the manual's
// R_two_D_two) and a reserved-marker spelling (`Www` to `www@k`, a string of
// letters). What was missing first was reporting: the gate knew a token was
// language-invalid, said so to `tracing::warn!`, and returned a value
// indistinguishable from one that had PASSED, so 2026-09-03 shipped `Www`
// (E241) and `b2` (E220) into a corpus with no record anywhere that the
// pipeline had spotted them.

/// Collect the codes reported for one token's admission failure.
fn language_invalid_codes(result: &AsrTranscript, text: &str) -> Vec<String> {
    result
        .language_invalid
        .iter()
        .filter(|word| word.text == text)
        .flat_map(|word| word.parse_errors.iter())
        .map(|error| error.code.as_str().to_owned())
        .collect()
}

/// Rev.AI returned the surface `Www`, whose case-folded form is the reserved
/// untranscribed marker. It is something spoken, a string of letters, and is
/// written as one (`www@k`), which the gate admits: neither CHAT's
/// untranscribed marker nor a mis-cased one (E241).
#[test]
fn a_reserved_marker_spelling_is_written_as_a_letter_string() {
    let result = run_transcribe_to_description(&[("Www", 0.0, 0.5), (".", 0.5, 0.5)], "eng")
        .expect("test: the file builds");

    let words: Vec<&str> = result
        .description
        .utterances
        .iter()
        .flat_map(words_of)
        .map(|w| w.text.as_str())
        .collect();
    assert_eq!(
        words,
        ["www@k"],
        "one word, as recognized, marked as letters"
    );
    assert!(
        result.language_invalid.is_empty(),
        "{:?}",
        result.language_invalid
    );
}

/// E220. Rev.AI returned `abc123`: English words may not contain digits, and
/// a run of several digits has no reading the surface gives, so the token is
/// kept for review and reported.
#[test]
fn a_digit_bearing_token_is_reported_by_the_gate() {
    let result = run_transcribe_to_description(
        &[
            ("we", 0.0, 0.2),
            ("took", 0.2, 0.4),
            ("abc123", 0.4, 0.7),
            (".", 0.7, 0.7),
        ],
        "eng",
    )
    .expect("test: the token is structurally legal, so the file still builds");

    assert_eq!(
        language_invalid_codes(&result, "abc123"),
        vec!["E220"],
        "the gate must hand back what it refused: {:?}",
        result.language_invalid,
    );
}

/// A clean transcript reports nothing, so a non-empty report always means
/// something really did fail the language gate.
#[test]
fn a_clean_transcript_reports_no_language_invalid_words() {
    let result = run_transcribe_to_description(
        &[("the", 0.0, 0.2), ("dog", 0.2, 0.4), (".", 0.4, 0.4)],
        "eng",
    )
    .expect("test: a clean transcript builds");
    assert!(
        result.language_invalid.is_empty(),
        "unexpected report: {:?}",
        result.language_invalid,
    );
}

/// Every generated bullet comes from a positive interval. A zero-width or
/// inverted pair keeps its word but writes no word bullet and does not widen
/// the utterance bullet, which covers exactly the positive words (in any
/// order).
/// Guards: A word timing refusal cannot widen the written hull, even when admitted words arrive out of chronological order.
/// Kind: transcript
/// Not a type: Admission prevents bad interval values but cannot prove hull reduction and rendered bullet placement.
/// State: none
/// Concurrency: none
#[test]
fn generated_bullets_come_only_from_positive_intervals() {
    let desc = TranscriptDescription {
        langs: eng(),
        participants: nonempty![ParticipantDesc {
            id: "PAR".to_string(),
            name: None,
            role: talkbank_model::model::StandardRole::Participant,
        }],
        media: Some(TranscriptMedia {
            name: talkbank_model::model::MediaFilename::parse("sample")
                .expect("fixture media name"),
            media_type: talkbank_model::model::KnownMediaType::Audio,
        }),
        utterances: nonempty![UtteranceDesc {
            speaker: "PAR".into(),
            body: UtteranceBody::Words {
                words: vec![
                    wd("zero", Some(100), Some(100)),
                    wd("later", Some(900), Some(1200)),
                    wd("earlier", Some(300), Some(600)),
                    wd("backwards", Some(2000), Some(1500)),
                    wd("untimed", None, None),
                ],
                end: observed("."),
            },
            lang: None,
            dropped_tokens: Vec::new(),
            seam_ambiguities: Vec::new(),
        }],
        write_wor: true,
    };
    let output = (build_chat(desc).expect("build").into_file())
        .unvalidated_text()
        .into_unvalidated_string();
    assert!(
        output.contains("\u{15}300_1200\u{15}"),
        "utterance bullet is the hull of its positive words: {output}"
    );
    assert!(
        !output.contains("100_100") && !output.contains("2000_1500"),
        "no bullet from a zero-width or inverted pair: {output}"
    );
    let parser = TreeSitterParser::new().expect("parser");
    talkbank_parser_tests::test_error::ParseProductTestExt::expect_error_free(
        parser.parse_chat_file(&output),
    );
}

/// A transcript whose every word lacks usable timing has no bullet at all.
/// The assembled transcript of these utterances, after the cleanup passes
/// (so the sanitizer has run), as CHAT text.
fn finalized_chat(mut utterances: Vec<asr_postprocess::Utterance>) -> String {
    asr_postprocess::finalize_utterances(&mut utterances, "eng");
    let desc = NamedAsrUtterances::numbered(&admitted(&utterances))
        .into_transcript(
            &["eng".to_owned()],
            Some(
                talkbank_model::model::MediaFilename::parse("recording")
                    .expect("fixture media name"),
            ),
            false,
        )
        .expect("test: transcript")
        .description;
    (build_chat(desc).expect("test: CHAT builds").into_file())
        .unvalidated_text()
        .into_unvalidated_string()
}

/// Chatter's full validation of a document this builder wrote.
fn assert_valid_chat(text: &str) {
    crate::parse_and_validate(
        text,
        talkbank_model::ParseValidateOptions::default().with_validation(),
    )
    .unwrap_or_else(|error| panic!("the transcript must validate: {error}\n{text}"));
}

fn spoken(speaker: usize, words: &[(&str, i64, i64)]) -> asr_postprocess::Utterance {
    asr_postprocess::Utterance {
        speaker: asr_postprocess::SpeakerIndex(speaker),
        words: words
            .iter()
            .map(|(text, start, end)| {
                asr_postprocess::AsrWord::new(*text, Some(*start), Some(*end))
            })
            .collect(),
        end: asr_postprocess::UtteranceEnd::observed(".").expect("a terminator"),
        lang: None,
        dropped_tokens: Vec::new(),
        seam_ambiguities: Vec::new(),
    }
}

/// A recognizer token CHAT cannot hold (Whisper's bare `:`) is dropped from
/// the words and named, with its time, in a `%com` on the utterance that lost
/// it; the file still validates. The reader learns from the file what the
/// log said.
#[test]
fn a_dropped_recognizer_token_is_named_in_a_comment_on_its_utterance() {
    let text = finalized_chat(vec![spoken(
        0,
        &[("hello", 0, 300), (":", 300, 400), ("world", 400, 700)],
    )]);
    // English post-processing capitalizes the utterance's first word.
    assert!(
        text.contains("*PAR0:\tHello world . \u{15}0_700\u{15}\n"),
        "{text}"
    );
    assert!(
        text.contains(
            "%com:\tbatchalign dropped recognizer token ':' at 300-400 ms: not representable in CHAT\n"
        ),
        "{text}"
    );
    assert_valid_chat(&text);
}

/// An utterance whose every token is dropped has no main tier to write; the
/// record stands where it would have been, as an `@Comment` naming the
/// speaker, between the utterances that survived. Still valid CHAT.
#[test]
fn an_utterance_that_loses_every_token_leaves_a_comment_in_its_place() {
    let text = finalized_chat(vec![
        spoken(0, &[("hello", 0, 300)]),
        spoken(1, &[(":", 300, 400)]),
        spoken(0, &[("world", 400, 700)]),
    ]);
    let hello = text.find("*PAR0:\tHello").expect("first utterance");
    let comment = text
        .find(
            "@Comment:\tPAR1: batchalign dropped recognizer token ':' at 300-400 ms: not \
             representable in CHAT\n",
        )
        .expect("the comment stands in for the lost utterance");
    let world = text.find("*PAR0:\tWorld").expect("last utterance");
    assert!(hello < comment && comment < world, "{text}");
    assert!(!text.contains("*PAR1:"), "{text}");
    assert_valid_chat(&text);
}

/// The one renderer writes a control character, whitespace or the bullet
/// delimiter as its code point, so the comment line cannot be broken or
/// restructured by the token it reports; the time is written as the
/// recognizer gave it, or its absence said.
#[test]
fn a_dropped_token_comment_escapes_what_would_break_the_line() {
    let mut utterances = vec![spoken(0, &[("hello", 0, 300), ("\u{15}:\t", 300, 400)])];
    asr_postprocess::finalize_utterances(&mut utterances, "eng");
    let [utterance] = utterances.as_slice() else {
        panic!("one utterance");
    };
    let [token] = utterance.dropped_tokens.as_slice() else {
        panic!("one dropped token, got {:?}", utterance.dropped_tokens);
    };
    assert_eq!(
        token.comment_text(),
        "batchalign dropped recognizer token 'U+0015:U+0009' at 300-400 ms: not representable in CHAT"
    );
    let text = finalized_chat(utterances);
    assert_valid_chat(&text);

    let mut untimed = vec![asr_postprocess::Utterance {
        speaker: asr_postprocess::SpeakerIndex(0),
        words: vec![
            asr_postprocess::AsrWord::new("hello", None, None),
            asr_postprocess::AsrWord::new(":", None, None),
        ],
        end: asr_postprocess::UtteranceEnd::observed(".").expect("a terminator"),
        lang: None,
        dropped_tokens: Vec::new(),
        seam_ambiguities: Vec::new(),
    }];
    asr_postprocess::finalize_utterances(&mut untimed, "eng");
    assert_eq!(
        untimed[0].dropped_tokens[0].comment_text(),
        "batchalign dropped recognizer token ':' with no timing: not representable in CHAT"
    );
}

/// Guards: A request for a word tier with no usable timing emits lexical content without fabricated timing or an empty word tier.
/// Kind: transcript
/// Not a type: The untimed variant cannot guarantee the writer omits bullet syntax and the optional tier.
/// State: none
/// Concurrency: none
#[test]
fn an_utterance_with_no_positive_word_has_no_bullet() {
    let desc = TranscriptDescription {
        langs: eng(),
        participants: nonempty![ParticipantDesc {
            id: "PAR".to_string(),
            name: None,
            role: talkbank_model::model::StandardRole::Participant,
        }],
        media: None,
        utterances: nonempty![UtteranceDesc {
            speaker: "PAR".into(),
            body: UtteranceBody::Words {
                words: vec![wd("zero", Some(500), Some(500)), wd("none", None, None)],
                end: observed("."),
            },
            lang: None,
            dropped_tokens: Vec::new(),
            seam_ambiguities: Vec::new(),
        }],
        write_wor: true,
    };
    let chat_file = build_chat(desc).expect("build").into_file();
    let output = chat_file.unvalidated_text().into_unvalidated_string();
    assert!(!output.contains('\u{15}'), "no bullet anywhere: {output}");
    assert!(
        !output.contains("%wor:"),
        "no timed word, no %wor: {output}"
    );
}

/// Helper: a one-speaker description of word-level utterances, each tagged
/// with the given language (or none), under the given declaration.
fn tagged_utterances(langs: &[&str], tags: &[Option<&str>]) -> TranscriptDescription {
    let code = |raw: &str| talkbank_model::model::LanguageCode::new(raw).expect("test: a code");
    TranscriptDescription {
        langs: TranscriptLanguages::parse(
            &langs.iter().map(ToString::to_string).collect::<Vec<_>>(),
        )
        .expect("test: declared codes"),
        participants: nonempty![ParticipantDesc {
            id: "PAR".to_string(),
            name: None,
            role: talkbank_model::model::StandardRole::Participant,
        }],
        media: None,
        utterances: tags
            .iter()
            .map(|tag| UtteranceDesc {
                speaker: "PAR".into(),
                body: UtteranceBody::Words {
                    words: vec![wd("hola", None, None)],
                    end: observed("."),
                },
                lang: tag.map(code),
                dropped_tokens: Vec::new(),
                seam_ambiguities: Vec::new(),
            })
            .collect::<Vec<_>>()
            .try_into()
            .expect("test: at least one tag"),
        write_wor: false,
    }
}

/// Guards: an utterance's language reaches CHAT only through Chatter's
///   membership proof: a declared secondary language is written as its
///   `[- code]` precode, the primary as no precode (CHAT refuses a precode
///   naming it, E780), and a language `@Languages` does not declare is
///   refused with the utterance and code named, never written as an
///   undeclared precode (E755).
/// Kind: boundary
/// Not a type: `UtteranceDesc::lang` is a parsed code from the recognizer's
///   per-utterance detection; it cannot carry Chatter's borrowed membership
///   proof, so membership is decided where the declaration is in scope, at
///   build, and this pins that the build consults it and writes through it.
/// State: none; descriptions built in memory.
/// Concurrency: none.
#[test]
fn utterance_languages_are_written_only_through_the_declaration() {
    let chat = build_chat(tagged_utterances(
        &["eng", "spa"],
        &[Some("spa"), Some("eng"), None],
    ))
    .expect("test: every tag is declared")
    .into_file()
    .unvalidated_text()
    .into_unvalidated_string();
    let mains: Vec<&str> = chat
        .lines()
        .filter(|line| line.starts_with("*PAR:"))
        .collect();
    assert_eq!(mains.len(), 3, "{chat}");
    assert!(mains[0].contains("[- spa]"), "{chat}");
    assert!(!mains[1].contains("[-"), "{chat}");
    assert!(!mains[2].contains("[-"), "{chat}");

    let refused = build_chat(tagged_utterances(&["eng", "spa"], &[None, Some("fra")]))
        .expect_err("test: fra is not declared");
    assert!(
        matches!(
            &refused,
            BuildChatError::UndeclaredUtteranceLanguage { utterance: 2, code, .. }
                if code.as_str() == "fra"
        ),
        "{refused}"
    );
}
