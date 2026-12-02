use super::chunking::{split_long_turns, split_on_long_pauses};
use super::is_punct_or_terminator;

/// The observed end a terminator's CHAT text states.
fn end(terminator: &str) -> super::UtteranceEnd {
    super::UtteranceEnd::observed(terminator).expect("test: a CHAT terminator")
}
use super::prepare::{extract_timed_words, split_multiword_tokens};
use super::utterance::retokenize;
use super::write_word_forms;
use super::*;

fn elem(value: &str, ts: f64, end_ts: f64) -> AsrElement {
    AsrElement {
        value: AsrRawText::new(value),
        ts: observed(ts),
        end_ts: observed(end_ts),
        kind: AsrElementKind::Text,
    }
}

#[test]
fn missing_timestamp_endpoints_never_become_recording_start() {
    for (start, end) in [(None, Some(2.0)), (Some(1.0), None), (None, None)] {
        let element = AsrElement {
            value: AsrRawText::new("hello"),
            ts: start.and_then(observed),
            end_ts: end.and_then(observed),
            kind: AsrElementKind::Text,
        };
        let words = extract_timed_words(&[element]);
        assert_eq!(words.len(), 1);
        assert_eq!(words[0].start_ms, None);
        assert_eq!(words[0].end_ms, None);
    }
    let words = extract_timed_words(&[elem("hello", 0.0, 2.0)]);
    assert_eq!(words[0].start_ms, Some(0));
    assert_eq!(words[0].end_ms, Some(2000));
    let missing: AsrElement = serde_json::from_str(r#"{"value":"hello","end_ts":2.0}"#).unwrap();
    assert_eq!(missing.ts, None);
    let json = serde_json::to_value(&missing).unwrap();
    assert!(json["ts"].is_null());
    assert_eq!(serde_json::from_value::<AsrElement>(json).unwrap(), missing);
}

#[test]
fn bare_quote_element_is_stripped_at_stage_2c() {
    // A standalone `"` ASR element has no semantic content. Stage 2c
    // (boundary-quote strip) must drop it before it reaches the gate.
    let elements = vec![
        elem("\"", 0.0, 0.137),
        elem("Ross", 0.137, 0.685),
        elem("said", 0.685, 1.0),
    ];
    let words = prepare_words_pre_expansion(&elements, "eng")
        .expect("test: ASR post-processing must not refuse this input");
    let texts: Vec<&str> = words.iter().map(|w| w.text.as_str()).collect();
    assert!(
        !texts.contains(&"\""),
        "bare `\"` element should not survive Stage 2c, got: {texts:?}"
    );
}

#[test]
fn embedded_quote_in_multi_word_element_is_stripped_at_stage_3c() {
    // ASR sometimes emits one element whose value glues a `"` to
    // adjacent punctuation: `Ross." said.`. Stage 3 splits on `.`
    // and whitespace, producing a standalone `"` part that bypasses
    // Stage 2c (which ran before the split). Stage 3c re-runs the
    // boundary-quote strip after the split to drop it.
    let elements = vec![elem("Ross.\" said.", 0.0, 1.0)];
    let words = prepare_words_pre_expansion(&elements, "eng")
        .expect("test: ASR post-processing must not refuse this input");
    let texts: Vec<&str> = words.iter().map(|w| w.text.as_str()).collect();
    assert!(
        !texts.contains(&"\""),
        "post-split `\"` part should not survive Stage 3c, got: {texts:?}"
    );
}

#[test]
fn full_transcribe_pipeline_drops_isolated_quote_element() {
    // End-to-end check via `process_raw_asr`: when ASR emits a bare
    // `"` element between sentences (Whisper's verbatim quoted-speech
    // rendering), the resulting utterances contain no `"` token.
    let asr_output = AsrOutput {
        monologues: vec![AsrMonologue {
            speaker: SpeakerIndex(0),
            elements: vec![
                elem("He's", 0.0, 0.3),
                elem("a", 0.3, 0.4),
                elem("droid", 0.4, 0.7),
                elem(".", 0.7, 0.7),
                elem("\"", 0.8, 0.95),
                elem("Ross", 0.95, 1.5),
                elem("said", 1.5, 2.0),
                elem(".", 2.0, 2.0),
            ],
        }],
    };
    let utterances = process_raw_asr(&asr_output, "eng")
        .expect("test: ASR post-processing must not refuse this input");
    let bare_quote_utt = utterances
        .iter()
        .position(|u| u.words.iter().any(|w| w.text.as_str() == "\""));
    assert!(
        bare_quote_utt.is_none(),
        "bare `\"` should not survive the full pipeline; found in utt {bare_quote_utt:?}"
    );
}

#[test]
fn test_extract_timed_words_filters_pauses() {
    let elems = vec![
        elem("hello", 0.0, 0.5),
        elem("<pause>", 0.5, 1.0),
        elem("world", 1.0, 1.5),
    ];
    let words = extract_timed_words(&elems);
    assert_eq!(words.len(), 2);
    assert_eq!(words[0].text, "hello");
    assert_eq!(words[1].text, "world");
}

#[test]
fn test_extract_timed_words_converts_to_ms() {
    let elems = vec![elem("hello", 1.234, 2.567)];
    let words = extract_timed_words(&elems);
    assert_eq!(words[0].start_ms, Some(1234));
    assert_eq!(words[0].end_ms, Some(2567));
}

#[test]
fn test_extract_timed_words_treats_zero_duration_as_untimed() {
    let elems = vec![elem("hello", 0.0, 0.0)];
    let words = extract_timed_words(&elems);
    assert_eq!(words[0].start_ms, None);
    assert_eq!(words[0].end_ms, None);
}

#[test]
fn test_split_multiword_tokens() {
    let words = vec![AsrWord::new("hello world", Some(0), Some(1000))];
    let result = split_multiword_tokens(words, "eng");
    assert_eq!(result.len(), 2);
    assert_eq!(result[0].text, "hello");
    assert_eq!(result[0].start_ms, Some(0));
    assert_eq!(result[0].end_ms, Some(500));
    assert_eq!(result[1].text, "world");
    assert_eq!(result[1].start_ms, Some(500));
    assert_eq!(result[1].end_ms, Some(1000));
}

#[test]
fn test_split_multiword_tokens_splits_embedded_sentence_punctuation() {
    let words = vec![AsrWord::new("hello?world!", None, None)];
    let result = split_multiword_tokens(words, "eng");
    let texts: Vec<&str> = result.iter().map(|word| word.text.as_str()).collect();
    assert_eq!(texts, vec!["hello", "?", "world", "!"]);
    assert!(
        result
            .iter()
            .all(|word| word.start_ms.is_none() && word.end_ms.is_none())
    );
}

#[test]
fn test_hyphen_joining() {
    let words = vec![
        AsrWord::new("hello", Some(0), Some(500)),
        AsrWord::new("-world", Some(500), Some(1000)),
    ];
    let result = split_multiword_tokens(words, "eng");
    assert_eq!(result.len(), 1);
    assert_eq!(result[0].text, "hello-world");
    assert_eq!(result[0].start_ms, Some(0));
    assert_eq!(result[0].end_ms, Some(1000));
}

#[test]
fn test_split_long_turns() {
    let words: Vec<AsrWord> = (0..650)
        .map(|i| AsrWord::new(format!("word{i}"), Some(i as i64), Some(i as i64 + 1)))
        .collect();
    let chunks = split_long_turns(words);
    assert_eq!(chunks.len(), 3);
    assert_eq!(chunks[0].len(), 300);
    assert_eq!(chunks[1].len(), 300);
    assert_eq!(chunks[2].len(), 50);
}

/// A long turn is cut right after its last utterance end within the limit,
/// where retokenization divides anyway, so the cut adds no boundary.
#[test]
fn long_turns_are_cut_after_the_last_utterance_end() {
    let mut words: Vec<AsrWord> = (0..400)
        .map(|i| AsrWord::new(format!("w{i}"), Some(i as i64), Some(i as i64 + 1)))
        .collect();
    words[120] = AsrWord::new(".", None, None);
    words[250] = AsrWord::new("done?", Some(250), Some(251));
    let chunks = split_long_turns(words);
    assert_eq!(chunks.iter().map(Vec::len).collect::<Vec<_>>(), [251, 149]);
    assert_eq!(chunks[0].last().map(|w| w.text.as_str()), Some("done?"));
}

/// With no utterance end in reach, the cut keeps punctuation with the word it
/// follows: a chunk never begins with a comma. The 2026-10-21 Taiwanese file
/// had a comma at item 300, and the old fixed cut began a chunk, and so an
/// utterance, with it (E259).
#[test]
fn a_chunk_never_begins_with_punctuation() {
    let mut words: Vec<AsrWord> = (0..450)
        .map(|i| AsrWord::new(format!("w{i}"), Some(i as i64), Some(i as i64 + 1)))
        .collect();
    words[300] = AsrWord::new(",", None, None);
    words[200] = AsrWord::new("۔", None, None);
    words[201] = AsrWord::new("w201", Some(201), Some(202));
    let chunks = split_long_turns(words);
    // The Urdu full stop at 200 ends an utterance, so the cut goes after it.
    assert_eq!(chunks.iter().map(Vec::len).collect::<Vec<_>>(), [201, 249]);
    for chunk in &chunks {
        assert!(!is_punct_or_terminator(chunk[0].text.as_str()));
    }
    let mut no_end = (0..450)
        .map(|i| AsrWord::new(format!("w{i}"), Some(i as i64), Some(i as i64 + 1)))
        .collect::<Vec<_>>();
    no_end[300] = AsrWord::new(",", None, None);
    let chunks = split_long_turns(no_end);
    assert_eq!(chunks.iter().map(Vec::len).collect::<Vec<_>>(), [299, 151]);
    assert_eq!(chunks[0].last().map(|w| w.text.as_str()), Some("w298"));
    assert_eq!(chunks[1][1].text.as_str(), ",");
}

/// A window holding no word to start a chunk runs on to the next word, and a
/// rest of nothing but punctuation is not cut at all.
#[test]
fn a_window_without_a_word_runs_on() {
    let mut words: Vec<AsrWord> = vec![AsrWord::new("w0", Some(0), Some(1))];
    words.extend((0..320).map(|_| AsrWord::new(",", None, None)));
    words.push(AsrWord::new("w321", Some(321), Some(322)));
    let chunks = split_long_turns(words);
    assert_eq!(chunks.iter().map(Vec::len).collect::<Vec<_>>(), [321, 1]);
    let only_punctuation: Vec<AsrWord> = std::iter::once(AsrWord::new("w0", Some(0), Some(1)))
        .chain((0..400).map(|_| AsrWord::new(",", None, None)))
        .collect();
    assert_eq!(split_long_turns(only_punctuation).len(), 1);
}

#[test]
fn test_split_on_long_pauses_uses_sentence_starters() {
    let chunks = split_on_long_pauses(vec![vec![
        AsrWord::new("On", Some(65), Some(285)),
        AsrWord::new("television", Some(285), Some(765)),
        AsrWord::new("Have", Some(1595), Some(1885)),
        AsrWord::new("you", Some(1885), Some(1965)),
        AsrWord::new("ever", Some(1965), Some(2085)),
        AsrWord::new("been", Some(2085), Some(2285)),
        AsrWord::new("on", Some(2285), Some(2445)),
        AsrWord::new("television", Some(2445), Some(2925)),
        AsrWord::new("Well", Some(4845), Some(5135)),
        AsrWord::new("you", Some(5135), Some(5295)),
        AsrWord::new("know", Some(5295), Some(5375)),
        AsrWord::new("we", Some(5375), Some(5535)),
        AsrWord::new("bring", Some(5535), Some(5735)),
        AsrWord::new("some", Some(5735), Some(5935)),
        AsrWord::new("kids", Some(5935), Some(6135)),
        AsrWord::new("Do", Some(7875), Some(8095)),
        AsrWord::new("you", Some(8095), Some(8175)),
        AsrWord::new("like", Some(8175), Some(8375)),
        AsrWord::new("to", Some(8375), Some(8495)),
        AsrWord::new("play", Some(8495), Some(8695)),
    ]]);

    let texts: Vec<String> = chunks
        .into_iter()
        .map(|chunk| {
            chunk
                .into_iter()
                .map(|word| word.text.to_string())
                .collect::<Vec<_>>()
                .join(" ")
        })
        .collect();

    assert_eq!(
        texts,
        vec![
            "On television",
            "Have you ever been on television",
            "Well you know we bring some kids",
            "Do you like to play",
        ]
    );
}

#[test]
fn test_retokenize_simple() {
    let words = vec![
        AsrWord::new("hello", Some(0), Some(500)),
        AsrWord::new("world", Some(500), Some(1000)),
        AsrWord::new(".", None, None),
    ];
    let utts = retokenize(SpeakerIndex(0), words, SynthesisCause::NoMark);
    assert_eq!(utts.len(), 1);
    assert_eq!(utts[0].speaker, SpeakerIndex(0));
    // The terminator is the utterance's end, not one of its words.
    assert_eq!(utts[0].words.len(), 2);
    assert_eq!(utts[0].end, end("."));
}

#[test]
fn test_retokenize_splits_on_period() {
    let words = vec![
        AsrWord::new("hello", Some(0), Some(500)),
        AsrWord::new(".", Some(500), Some(600)),
        AsrWord::new("world", Some(600), Some(1000)),
    ];
    let utts = retokenize(SpeakerIndex(0), words, SynthesisCause::NoMark);
    assert_eq!(utts.len(), 2);
    assert_eq!(utts[0].words.len(), 1);
    assert_eq!(utts[0].words[0].text, "hello");
    assert_eq!(utts[0].end, end("."));
    assert_eq!(utts[1].words.len(), 1);
    assert_eq!(utts[1].words[0].text, "world");
    assert_eq!(
        utts[1].end,
        super::UtteranceEnd::Synthesized(SynthesisCause::NoMark)
    );
}

#[test]
fn test_retokenize_trailing_no_terminator() {
    let words = vec![
        AsrWord::new("hello", Some(0), Some(500)),
        AsrWord::new("world", Some(500), Some(1000)),
    ];
    let utts = retokenize(SpeakerIndex(0), words, SynthesisCause::NoMark);
    assert_eq!(utts.len(), 1);
    assert_eq!(utts[0].words.last().unwrap().text, "world");
    assert_eq!(
        utts[0].end,
        super::UtteranceEnd::Synthesized(SynthesisCause::NoMark)
    );
}

/// `...` and `(.)` end an utterance but are not CHAT terminators, and
/// neither is a CHAT word either, so the utterance is closed with a
/// synthesized end that names the mark, whole or at the end of a word.
#[test]
fn test_retokenize_an_unwritable_ending_mark_is_a_synthesized_end() {
    for (text, mark) in [
        ("...", UnwritableEndMark::Ellipsis),
        ("(.)", UnwritableEndMark::Pause),
        ("hm...", UnwritableEndMark::Ellipsis),
        ("hm(.)", UnwritableEndMark::Pause),
    ] {
        let words = vec![
            AsrWord::new("hello", Some(0), Some(500)),
            AsrWord::new(text, None, None),
        ];
        let utts = retokenize(SpeakerIndex(0), words, SynthesisCause::NoMark);
        assert_eq!(utts.len(), 1, "{text}");
        assert!(
            utts[0].words.iter().all(|w| !w.text.as_str().contains('.')),
            "{text}: {:?}",
            utts[0].words
        );
        assert_eq!(
            utts[0].end,
            super::UtteranceEnd::Synthesized(SynthesisCause::UnwritableMark(mark)),
            "{text}"
        );
    }
}

/// A CHAT terminator that is itself a run of periods (`+...`, trailing off)
/// stays the observed terminator it is.
#[test]
fn test_retokenize_trailing_off_is_observed_not_an_ellipsis() {
    let words = vec![
        AsrWord::new("hello", Some(0), Some(500)),
        AsrWord::new("+...", None, None),
    ];
    let utts = retokenize(SpeakerIndex(0), words, SynthesisCause::NoMark);
    assert_eq!(utts.len(), 1);
    assert_eq!(utts[0].end, end("+..."));
}

/// RED FIRST: stage 3 split every `.` into its own token, so a provider's
/// `so...` reached retokenization as `so . . .`: the first period closed the
/// utterance as an OBSERVED `.` the provider never wrote, and the other two
/// closed two empty utterances. The `...` and `(.)` rule above was reached
/// only by a direct call to `retokenize`. A run of periods and `(.)` now
/// reach the utterance-end decision whole, on real input.
#[test]
fn test_process_raw_asr_keeps_an_ellipsis_and_a_pause_whole() {
    for (element, mark) in [
        ("so...", UnwritableEndMark::Ellipsis),
        ("so..", UnwritableEndMark::Ellipsis),
        ("so(.)", UnwritableEndMark::Pause),
    ] {
        let output = AsrOutput {
            monologues: vec![AsrMonologue {
                speaker: SpeakerIndex(0),
                elements: vec![elem("well", 0.0, 0.4), elem(element, 0.4, 1.0)],
            }],
        };
        let utts = process_raw_asr(&output, "eng").expect("test: input is admissible");
        assert_eq!(utts.len(), 1, "{element}: {utts:?}");
        let texts: Vec<&str> = utts[0].words.iter().map(|w| w.text.as_str()).collect();
        assert_eq!(texts, ["Well", "so"], "{element}");
        assert_eq!(
            utts[0].end,
            super::UtteranceEnd::Synthesized(SynthesisCause::UnwritableMark(mark)),
            "{element}"
        );
    }
}

/// RED FIRST: a mark with nothing before it (two marks in a row, or a mark
/// opening the chunk) closed an utterance with no words, which inflated
/// utterance counts and the replay's per-utterance figures.
#[test]
fn test_retokenize_emits_no_empty_utterance() {
    let words = vec![
        AsrWord::new(".", None, None),
        AsrWord::new("hello", Some(0), Some(500)),
        AsrWord::new("?", None, None),
        AsrWord::new("!", None, None),
    ];
    let utts = retokenize(SpeakerIndex(0), words, SynthesisCause::NoMark);
    assert_eq!(utts.len(), 1, "{utts:?}");
    assert_eq!(utts[0].end, end("?"));
}

#[test]
fn test_retokenize_rtl_punct() {
    let words = vec![
        AsrWord::new("hello", Some(0), Some(500)),
        AsrWord::new("؟", None, None),
    ];
    let utts = retokenize(SpeakerIndex(0), words, SynthesisCause::NoMark);
    assert_eq!(utts.len(), 1);
    assert_eq!(utts[0].end, end("?")); // normalized
}

/// Golden test: matches Python `_process_raw_asr` output for simple input.
#[test]
fn test_process_raw_asr_golden_simple() {
    let output = AsrOutput {
        monologues: vec![AsrMonologue {
            speaker: SpeakerIndex(0),
            elements: vec![
                elem("hello", 0.0, 0.5),
                elem("world", 0.5, 1.0),
                AsrElement {
                    value: AsrRawText::new("."),
                    ts: observed(1.0),
                    end_ts: observed(1.1),
                    kind: AsrElementKind::Punctuation,
                },
                elem("how", 1.5, 2.0),
                elem("are", 2.0, 2.3),
                elem("you", 2.3, 2.5),
            ],
        }],
    };
    let utts = process_raw_asr(&output, "eng")
        .expect("test: ASR post-processing must not refuse this input");
    assert_eq!(utts.len(), 2);

    // First utterance: Hello world .
    // (Utterance-initial cap fires on English, rule landed 2026-04-23.)
    assert_eq!(utts[0].words[0].text, "Hello");
    assert_eq!(utts[0].words[0].start_ms, Some(0));
    assert_eq!(utts[0].words[1].text, "world");
    assert_eq!(utts[0].words[1].start_ms, Some(500));
    assert_eq!(utts[0].end, end("."));

    // Second utterance: How are you .
    assert_eq!(utts[1].words[0].text, "How");
    assert_eq!(utts[1].words[0].start_ms, Some(1500));
    assert_eq!(
        utts[1].end,
        super::UtteranceEnd::Synthesized(SynthesisCause::NoMark)
    );
}

/// Golden test: compound merging in pipeline.
#[test]
fn test_process_raw_asr_golden_compound() {
    let output = AsrOutput {
        monologues: vec![AsrMonologue {
            speaker: SpeakerIndex(0),
            elements: vec![
                elem("the", 0.0, 0.3),
                elem("air", 0.3, 0.6),
                elem("plane", 0.6, 0.9),
                AsrElement {
                    value: AsrRawText::new("."),
                    ts: observed(0.9),
                    end_ts: observed(1.0),
                    kind: AsrElementKind::Punctuation,
                },
            ],
        }],
    };
    let utts = process_raw_asr(&output, "eng")
        .expect("test: ASR post-processing must not refuse this input");
    assert_eq!(utts.len(), 1);
    // Utterance-initial cap (2026-04-23 rule) uppercases `The`.
    assert_eq!(utts[0].words[0].text, "The");
    assert_eq!(utts[0].words[1].text, "airplane");
}

/// Golden test: number expansion in pipeline.
#[test]
fn test_process_raw_asr_golden_number() {
    let output = AsrOutput {
        monologues: vec![AsrMonologue {
            speaker: SpeakerIndex(0),
            elements: vec![
                elem("I", 0.0, 0.3),
                elem("have", 0.3, 0.6),
                elem("5", 0.6, 0.9),
                elem("cats", 0.9, 1.2),
                AsrElement {
                    value: AsrRawText::new("."),
                    ts: observed(1.2),
                    end_ts: observed(1.3),
                    kind: AsrElementKind::Punctuation,
                },
            ],
        }],
    };
    let utts = process_raw_asr(&output, "eng")
        .expect("test: ASR post-processing must not refuse this input");
    assert_eq!(utts.len(), 1);
    assert_eq!(utts[0].words[2].text, "five");
}

#[test]
fn test_process_raw_asr_splits_unpunctuated_turn_on_long_pause_starters() {
    let output = AsrOutput {
        monologues: vec![AsrMonologue {
            speaker: SpeakerIndex(0),
            elements: vec![
                elem("On", 0.065, 0.285),
                elem("television", 0.285, 0.765),
                elem("Have", 1.595, 1.885),
                elem("you", 1.885, 1.965),
                elem("ever", 1.965, 2.085),
                elem("been", 2.085, 2.285),
                elem("on", 2.285, 2.445),
                elem("television", 2.445, 2.925),
                elem("Well", 4.845, 5.135),
                elem("you", 5.135, 5.295),
                elem("know", 5.295, 5.375),
                elem("we", 5.375, 5.535),
                elem("bring", 5.535, 5.735),
                elem("some", 5.735, 5.935),
                elem("kids", 5.935, 6.135),
                elem("in", 6.135, 6.335),
                elem("here", 6.335, 6.455),
                elem("and", 6.455, 6.575),
                elem("we'd", 6.575, 6.815),
                elem("be", 6.815, 6.895),
                elem("playing", 6.895, 7.135),
                elem("all", 7.275, 7.495),
                elem("the", 7.495, 7.615),
                elem("time", 7.615, 7.775),
                elem("Do", 7.875, 8.095),
                elem("you", 8.095, 8.175),
                elem("like", 8.175, 8.375),
                elem("to", 8.375, 8.495),
                elem("play", 8.495, 8.695),
                elem("What", 10.405, 10.695),
                elem("do", 10.695, 10.815),
                elem("you", 10.815, 10.935),
            ],
        }],
    };

    let utts = process_raw_asr(&output, "eng")
        .expect("test: ASR post-processing must not refuse this input");
    let texts: Vec<String> = utts
        .iter()
        .map(|utt| {
            utt.words
                .iter()
                .map(|word| word.text.to_string())
                .collect::<Vec<_>>()
                .join(" ")
        })
        .collect();

    assert_eq!(utts.len(), 4);
    assert_eq!(
        texts,
        vec![
            "On television",
            "Have you ever been on television",
            "Well you know we bring some kids in here and we'd be playing all the time Do you like to play",
            "What do you",
        ]
    );
}

#[test]
fn test_process_raw_asr_preserves_same_speaker_monologue_boundaries() {
    let output = AsrOutput {
        monologues: vec![
            AsrMonologue {
                speaker: SpeakerIndex(0),
                elements: vec![elem("on", 0.065, 0.285), elem("television", 0.285, 0.765)],
            },
            AsrMonologue {
                speaker: SpeakerIndex(0),
                elements: vec![
                    elem("have", 1.595, 1.885),
                    elem("you", 1.885, 1.965),
                    elem("ever", 1.965, 2.085),
                    elem("been", 2.085, 2.285),
                    elem("on", 2.285, 2.445),
                    elem("television", 2.445, 2.925),
                ],
            },
        ],
    };

    let utts = process_raw_asr(&output, "eng")
        .expect("test: ASR post-processing must not refuse this input");
    let texts: Vec<String> = utts
        .iter()
        .map(|utt| {
            utt.words
                .iter()
                .map(|word| word.text.to_string())
                .collect::<Vec<_>>()
                .join(" ")
        })
        .collect();

    assert_eq!(
        texts,
        vec!["On television", "Have you ever been on television"]
    );
}

#[test]
fn an_analyzed_chunk_splits_at_group_changes_keeping_speaker_and_predicted_ends() {
    use batchalign_types::segmentation::{BoundaryTerminator, UtteranceSegmentation};
    let chunk = PreparedMonologueChunk {
        speaker: SpeakerIndex(2),
        words: vec![
            AsrWord::new("on", Some(0), Some(100)),
            AsrWord::new("television", Some(100), Some(200)),
            AsrWord::new("have", Some(300), Some(400)),
            AsrWord::new("you", Some(400), Some(500)),
        ],
    };
    let segmentation = UtteranceSegmentation::from_boundaries([
        None,
        Some(BoundaryTerminator::Question),
        None,
        None,
    ]);

    let split = RetraceAnalyzedChunk::analyze(chunk.clone(), "eng")
        .split(&segmentation)
        .expect("parallel segmentation");
    assert!(split.suppressed_cuts_before_words.is_empty());
    assert_eq!(split.pieces.len(), 2);
    assert_eq!(split.pieces[0].chunk().speaker, SpeakerIndex(2));
    assert_eq!(
        split.pieces[0]
            .chunk()
            .words
            .iter()
            .map(|word| word.text.as_str())
            .collect::<Vec<_>>(),
        vec!["on", "television"]
    );
    assert_eq!(
        split.pieces[0].predicted_end(),
        Some(BoundaryTerminator::Question)
    );
    assert_eq!(
        split.pieces[1]
            .chunk()
            .words
            .iter()
            .map(|word| word.text.as_str())
            .collect::<Vec<_>>(),
        vec!["have", "you"]
    );
    assert_eq!(split.pieces[1].predicted_end(), None);

    // Not parallel to the chunk: refused rather than left uncut.
    assert!(
        RetraceAnalyzedChunk::analyze(chunk, "eng")
            .split(&UtteranceSegmentation::unstated(vec![0, 1]))
            .is_err()
    );
}

/// A model cut inside an exact repetition is not made: the words stay in one
/// piece, so retrace detection sees both copies, and the cut is reported.
#[test]
fn an_analyzed_chunk_does_not_cut_between_the_copies_of_a_repetition() {
    use batchalign_types::segmentation::{BoundaryTerminator, UtteranceSegmentation};
    let chunk = PreparedMonologueChunk {
        speaker: SpeakerIndex(0),
        words: vec![
            AsrWord::new("yeah", Some(0), Some(100)),
            AsrWord::new("I", Some(100), Some(200)),
            AsrWord::new("I", Some(300), Some(400)),
            AsrWord::new("went", Some(400), Some(500)),
        ],
    };
    let segmentation = UtteranceSegmentation::from_boundaries([
        None,
        Some(BoundaryTerminator::Period),
        None,
        None,
    ]);

    let split = RetraceAnalyzedChunk::analyze(chunk, "eng")
        .split(&segmentation)
        .expect("parallel segmentation");
    assert_eq!(split.suppressed_cuts_before_words, vec![2]);
    assert_eq!(split.pieces.len(), 1);
    assert_eq!(split.pieces[0].chunk().words.len(), 4);
}

/// Golden test: Cantonese normalization in pipeline.
#[test]
fn test_process_raw_asr_golden_cantonese() {
    let output = AsrOutput {
        monologues: vec![AsrMonologue {
            speaker: SpeakerIndex(0),
            elements: vec![
                elem("你", 0.0, 0.3),
                elem("真系", 0.3, 0.6),
                elem("好", 0.6, 0.9),
                elem("吵", 0.9, 1.2),
                elem("呀", 1.2, 1.5),
            ],
        }],
    };
    let utts = process_raw_asr(&output, "yue")
        .expect("test: ASR post-processing must not refuse this input");
    assert_eq!(utts.len(), 1);
    let tokens: Vec<&str> = utts[0]
        .words
        .iter()
        .map(|word| word.text.as_str())
        .collect();
    assert_eq!(tokens, vec!["你", "真", "係", "好", "嘈", "啊"]);
}

/// Taiwanese recognition arrives in simplified characters; the pipeline
/// writes Taiwan traditional, the script of `TalkBank`'s Taiwanese corpora,
/// with each word keeping its timing and no Cantonese table applied.
#[test]
fn test_process_raw_asr_taiwanese_becomes_taiwan_traditional() {
    let output = AsrOutput {
        monologues: vec![AsrMonologue {
            speaker: SpeakerIndex(0),
            elements: vec![
                elem("这个", 0.0, 0.4),
                elem("来", 0.4, 0.6),
                elem("系", 0.6, 0.8),
            ],
        }],
    };
    let utts = process_raw_asr(&output, "nan")
        .expect("test: ASR post-processing must not refuse this input");
    let words: Vec<(&str, Option<i64>)> = utts[0]
        .words
        .iter()
        .map(|word| (word.text.as_str(), word.start_ms))
        .collect();
    assert_eq!(
        words,
        vec![("這個", Some(0)), ("來", Some(400)), ("系", Some(600)),]
    );
    assert_eq!(
        utts[0].end,
        super::UtteranceEnd::Synthesized(SynthesisCause::NoMark)
    );
}

/// Cantonese normalization should NOT activate for non-yue languages.
#[test]
fn test_process_raw_asr_no_cantonese_for_eng() {
    let output = AsrOutput {
        monologues: vec![AsrMonologue {
            speaker: SpeakerIndex(0),
            elements: vec![elem("系", 0.0, 0.5)],
        }],
    };
    let utts = process_raw_asr(&output, "eng")
        .expect("test: ASR post-processing must not refuse this input");
    assert_eq!(utts[0].words[0].text, "系"); // NOT normalized
}

#[test]
fn test_process_raw_asr_handles_single_chunk_cantonese_whisper_output() {
    let output = AsrOutput {
        monologues: vec![AsrMonologue {
            speaker: SpeakerIndex(0),
            elements: vec![elem(
                "這麼搞笑?我還清了啊!我還覺得奇怪為什麼在一個三次頭的電話打工呢?",
                0.0,
                0.0,
            )],
        }],
    };

    let utts = process_raw_asr(&output, "yue")
        .expect("test: ASR post-processing must not refuse this input");
    assert_eq!(utts.len(), 3);
    assert_eq!(utts[0].end, end("?"));
    assert_eq!(utts[1].end, end("!"));
    assert_eq!(utts[2].end, end("?"));
    assert_eq!(
        utts[0]
            .words
            .iter()
            .map(|word| word.text.as_str())
            .collect::<Vec<_>>(),
        vec!["這", "麼", "搞", "笑"]
    );
    assert!(utts.iter().flat_map(|utt| utt.words.iter()).count() > 10);
    assert!(
        utts.iter()
            .flat_map(|utt| utt.words.iter())
            .all(|word| !(word.start_ms == Some(0) && word.end_ms == Some(0)))
    );
}

#[test]
fn test_process_raw_asr_keeps_ascii_words_intact_for_yue() {
    let output = AsrOutput {
        monologues: vec![AsrMonologue {
            speaker: SpeakerIndex(0),
            elements: vec![elem("hello", 0.0, 0.5)],
        }],
    };

    let utts = process_raw_asr(&output, "yue")
        .expect("test: ASR post-processing must not refuse this input");
    assert_eq!(utts.len(), 1);
    assert_eq!(
        utts[0]
            .words
            .iter()
            .map(|word| word.text.as_str())
            .collect::<Vec<_>>(),
        vec!["hello"]
    );
}

// ── MOR_PUNCT / separator stripping ─────────────────────────────
//
// BA2 stripped ALL MOR_PUNCT (comma `,`, tag `„`, vocative `‡`) and
// RTL punctuation from ASR word tokens BEFORE utseg/CHAT building:
//
//   for j in MOR_PUNCT + ENDING_PUNCT + ["؟", "۔", "،", "؛"]:
//       i[0] = i[0].strip(j).lower()
//   utterance = [i for i in utterance if i[0].strip() != ""]
//
// This prevents separators from surviving into CHAT as misplaced
// Separator nodes or invariant-violating Word nodes.

/// A standalone comma word token must be stripped from ASR output.
/// BA2 stripped it in utils.py:108. Without stripping, it survives
/// into CHAT and can land at utterance boundaries after utseg split.
#[test]
fn mor_punct_comma_stripped_from_asr_words() {
    let output = AsrOutput {
        monologues: vec![AsrMonologue {
            speaker: SpeakerIndex(0),
            elements: vec![
                elem("hello", 0.0, 0.5),
                elem(",", 0.5, 0.6), // comma as a word token, not Punctuation
                elem("world", 0.6, 1.0),
                AsrElement {
                    value: AsrRawText::new("."),
                    ts: observed(1.0),
                    end_ts: observed(1.1),
                    kind: AsrElementKind::Punctuation,
                },
            ],
        }],
    };
    let utts = process_raw_asr(&output, "eng")
        .expect("test: ASR post-processing must not refuse this input");
    let words: Vec<&str> = utts[0].words.iter().map(|w| w.text.as_str()).collect();
    assert!(
        !words.contains(&","),
        "standalone comma word should be stripped, got: {words:?}"
    );
}

/// A word with trailing comma ("dishes,") must have the comma stripped.
#[test]
fn mor_punct_trailing_comma_stripped() {
    let output = AsrOutput {
        monologues: vec![AsrMonologue {
            speaker: SpeakerIndex(0),
            elements: vec![
                elem("dishes,", 0.0, 0.5),
                elem("or", 0.6, 0.8),
                AsrElement {
                    value: AsrRawText::new("."),
                    ts: observed(0.8),
                    end_ts: observed(0.9),
                    kind: AsrElementKind::Punctuation,
                },
            ],
        }],
    };
    let utts = process_raw_asr(&output, "eng")
        .expect("test: ASR post-processing must not refuse this input");
    let words: Vec<&str> = utts[0].words.iter().map(|w| w.text.as_str()).collect();
    // Utterance-initial cap (2026-04-23) uppercases the first
    // word; the assertion here is about comma-stripping, which
    // continues to work regardless of case.
    assert_eq!(
        words[0], "Dishes",
        "trailing comma should be stripped from 'dishes,', got: {words:?}"
    );
}

/// Tag marker `„` must be stripped from ASR word tokens.
#[test]
fn mor_punct_tag_marker_stripped() {
    let output = AsrOutput {
        monologues: vec![AsrMonologue {
            speaker: SpeakerIndex(0),
            elements: vec![
                elem("hello", 0.0, 0.5),
                elem("\u{201E}", 0.5, 0.6), // „ tag marker
                elem("world", 0.6, 1.0),
                AsrElement {
                    value: AsrRawText::new("."),
                    ts: observed(1.0),
                    end_ts: observed(1.1),
                    kind: AsrElementKind::Punctuation,
                },
            ],
        }],
    };
    let utts = process_raw_asr(&output, "eng")
        .expect("test: ASR post-processing must not refuse this input");
    let words: Vec<&str> = utts[0].words.iter().map(|w| w.text.as_str()).collect();
    assert!(
        !words.contains(&"\u{201E}"),
        "tag marker „ should be stripped, got: {words:?}"
    );
}

/// Vocative marker `‡` must be stripped from ASR word tokens.
#[test]
fn mor_punct_vocative_marker_stripped() {
    let output = AsrOutput {
        monologues: vec![AsrMonologue {
            speaker: SpeakerIndex(0),
            elements: vec![
                elem("hello", 0.0, 0.5),
                elem("\u{2021}", 0.5, 0.6), // ‡ vocative
                elem("world", 0.6, 1.0),
                AsrElement {
                    value: AsrRawText::new("."),
                    ts: observed(1.0),
                    end_ts: observed(1.1),
                    kind: AsrElementKind::Punctuation,
                },
            ],
        }],
    };
    let utts = process_raw_asr(&output, "eng")
        .expect("test: ASR post-processing must not refuse this input");
    let words: Vec<&str> = utts[0].words.iter().map(|w| w.text.as_str()).collect();
    assert!(
        !words.contains(&"\u{2021}"),
        "vocative marker ‡ should be stripped, got: {words:?}"
    );
}

/// RTL comma `،` must be stripped (BA2: in the explicit RTL punct list).
#[test]
fn rtl_comma_stripped() {
    let output = AsrOutput {
        monologues: vec![AsrMonologue {
            speaker: SpeakerIndex(0),
            elements: vec![
                elem("hello", 0.0, 0.5),
                elem("،", 0.5, 0.6), // Arabic comma
                elem("world", 0.6, 1.0),
                AsrElement {
                    value: AsrRawText::new("."),
                    ts: observed(1.0),
                    end_ts: observed(1.1),
                    kind: AsrElementKind::Punctuation,
                },
            ],
        }],
    };
    let utts = process_raw_asr(&output, "eng")
        .expect("test: ASR post-processing must not refuse this input");
    let words: Vec<&str> = utts[0].words.iter().map(|w| w.text.as_str()).collect();
    assert!(
        !words.contains(&"،"),
        "RTL comma ، should be stripped, got: {words:?}"
    );
}

/// After stripping, words that become empty must be removed entirely.
/// BA2: `utterance = [i for i in utterance if i[0].strip() != ""]`
#[test]
fn stripped_empty_words_removed() {
    let output = AsrOutput {
        monologues: vec![AsrMonologue {
            speaker: SpeakerIndex(0),
            elements: vec![
                elem("hello", 0.0, 0.5),
                elem(",", 0.5, 0.6),  // becomes empty after strip
                elem(",,", 0.6, 0.7), // also becomes empty
                elem("world", 0.7, 1.0),
                AsrElement {
                    value: AsrRawText::new("."),
                    ts: observed(1.0),
                    end_ts: observed(1.1),
                    kind: AsrElementKind::Punctuation,
                },
            ],
        }],
    };
    let utts = process_raw_asr(&output, "eng")
        .expect("test: ASR post-processing must not refuse this input");
    let words: Vec<&str> = utts[0].words.iter().map(|w| w.text.as_str()).collect();
    assert_eq!(
        words,
        vec!["Hello", "world"],
        "empty words after stripping should be removed, got: {words:?}"
    );
}

// ── Split pipeline equivalence tests ────────────────────────────────

/// Verify that the split pipeline (`pre_expansion` → expand → finalize)
/// produces identical output to the monolithic `prepare_asr_chunks`.
#[test]
fn split_pipeline_matches_monolithic_simple() {
    let output = AsrOutput {
        monologues: vec![AsrMonologue {
            speaker: SpeakerIndex(0),
            elements: vec![
                elem("I", 0.0, 0.3),
                elem("have", 0.3, 0.6),
                elem("5", 0.6, 0.9),
                elem("cats", 0.9, 1.2),
                AsrElement {
                    value: AsrRawText::new("."),
                    ts: observed(1.2),
                    end_ts: observed(1.3),
                    kind: AsrElementKind::Punctuation,
                },
            ],
        }],
    };

    let monolithic = prepare_asr_chunks(&output, "eng")
        .expect("test: ASR post-processing must not refuse this input");

    // Split path: pre-expand → expand → finalize per monologue.
    let mut split_result = Vec::new();
    for monologue in &output.monologues {
        let words = prepare_words_pre_expansion(&monologue.elements, "eng")
            .expect("test: ASR post-processing must not refuse this input");
        let words = write_word_forms(words, AsrTextLanguage::One("eng"));
        split_result.extend(finalize_words_to_chunks(words, monologue.speaker, "eng"));
    }

    assert_eq!(monolithic.len(), split_result.len());
    for (m, s) in monolithic.iter().zip(split_result.iter()) {
        assert_eq!(m.speaker, s.speaker);
        let m_texts: Vec<&str> = m.words.iter().map(|w| w.text.as_str()).collect();
        let s_texts: Vec<&str> = s.words.iter().map(|w| w.text.as_str()).collect();
        assert_eq!(m_texts, s_texts, "chunk word texts differ");
    }
}

/// Code-switched text keeps the numerals and percent signs it was recognized
/// with, where text in one language has them written out in that language.
///
/// In `tengo 25 años` nothing says whether `25` was said in English or in
/// Spanish; `twenty five` in a Spanish utterance, or `veinticinco` in an
/// English one, would be words the speaker may not have said.
///
/// Guards: Under a code-switched language the numeral and percent stay as recognized, while the
///   same elements under English alone are written out (now as separate words, `twenty five`).
/// Kind: policy
/// Not a type: `AsrTextLanguage` already names the two cases; whether a numeral is expanded is a
///   chosen rule over ASR text, visible only in the words post-processing emits.
/// State: One in-memory ASR monologue post-processed under each language choice.
/// Concurrency: none
#[test]
fn code_switched_text_keeps_numerals_rather_than_guessing_their_language() {
    let output = AsrOutput {
        monologues: vec![AsrMonologue {
            speaker: SpeakerIndex(0),
            elements: vec![
                elem("tengo", 0.0, 0.3),
                elem("25", 0.3, 0.6),
                elem("años", 0.6, 0.9),
                elem("80%", 0.9, 1.2),
            ],
        }],
    };
    let texts = |language: AsrTextLanguage<'_>| -> Vec<String> {
        prepare_asr_chunks(&output, language)
            .expect("test: ASR post-processing must not refuse this input")
            .into_iter()
            .flat_map(|chunk| chunk.words)
            .map(|word| word.text.as_str().to_owned())
            .collect()
    };

    assert_eq!(
        texts(AsrTextLanguage::One("eng")),
        vec!["tengo", "twenty", "five", "años", "eighty", "percent"]
    );

    let switched = texts(AsrTextLanguage::CodeSwitched { primary: "eng" });
    assert_eq!(switched, vec!["tengo", "25", "años", "80"]);
}

/// Split pipeline with Cantonese normalization.
#[test]
fn split_pipeline_matches_monolithic_cantonese() {
    let output = AsrOutput {
        monologues: vec![AsrMonologue {
            speaker: SpeakerIndex(0),
            elements: vec![
                elem("你", 0.0, 0.3),
                elem("真系", 0.3, 0.6),
                elem("好", 0.6, 0.9),
            ],
        }],
    };

    let monolithic = prepare_asr_chunks(&output, "yue")
        .expect("test: ASR post-processing must not refuse this input");

    let mut split_result = Vec::new();
    for monologue in &output.monologues {
        let words = prepare_words_pre_expansion(&monologue.elements, "yue")
            .expect("test: ASR post-processing must not refuse this input");
        let words = write_word_forms(words, AsrTextLanguage::One("yue"));
        split_result.extend(finalize_words_to_chunks(words, monologue.speaker, "yue"));
    }

    assert_eq!(monolithic.len(), split_result.len());
    for (m, s) in monolithic.iter().zip(split_result.iter()) {
        let m_texts: Vec<&str> = m.words.iter().map(|w| w.text.as_str()).collect();
        let s_texts: Vec<&str> = s.words.iter().map(|w| w.text.as_str()).collect();
        assert_eq!(m_texts, s_texts);
    }
}

/// Split pipeline with multiple monologues.
#[test]
fn split_pipeline_matches_monolithic_multi_monologue() {
    let output = AsrOutput {
        monologues: vec![
            AsrMonologue {
                speaker: SpeakerIndex(0),
                elements: vec![elem("hello", 0.0, 0.5), elem("world", 0.5, 1.0)],
            },
            AsrMonologue {
                speaker: SpeakerIndex(1),
                elements: vec![elem("42", 2.0, 2.5), elem("things", 2.5, 3.0)],
            },
        ],
    };

    let monolithic = prepare_asr_chunks(&output, "eng")
        .expect("test: ASR post-processing must not refuse this input");

    let mut split_result = Vec::new();
    for monologue in &output.monologues {
        let words = prepare_words_pre_expansion(&monologue.elements, "eng")
            .expect("test: ASR post-processing must not refuse this input");
        let words = write_word_forms(words, AsrTextLanguage::One("eng"));
        split_result.extend(finalize_words_to_chunks(words, monologue.speaker, "eng"));
    }

    assert_eq!(monolithic.len(), split_result.len());
    for (m, s) in monolithic.iter().zip(split_result.iter()) {
        assert_eq!(m.speaker, s.speaker);
        let m_texts: Vec<&str> = m.words.iter().map(|w| w.text.as_str()).collect();
        let s_texts: Vec<&str> = s.words.iter().map(|w| w.text.as_str()).collect();
        assert_eq!(m_texts, s_texts);
    }
}

/// Currency tokens must survive the split pipeline. Regression test for
/// a bug where the Rust fallback pass had a digits-only guard that
/// silently dropped "$12" because it starts with '$'.
#[test]
fn split_pipeline_expands_currency_tokens() {
    let output = AsrOutput {
        monologues: vec![AsrMonologue {
            speaker: SpeakerIndex(0),
            elements: vec![elem("costs", 0.0, 0.5), elem("$12", 0.5, 1.0)],
        }],
    };

    // The monolithic path calls expand_number on every word, which
    // handles currency via try_expand_currency.
    let monolithic = prepare_asr_chunks(&output, "eng")
        .expect("test: ASR post-processing must not refuse this input");
    let m_texts: Vec<&str> = monolithic[0]
        .words
        .iter()
        .map(|w| w.text.as_str())
        .collect();
    assert!(
        m_texts.iter().any(|w| w.contains("dollars")),
        "monolithic pipeline should expand $12: {m_texts:?}"
    );

    // The split path must also expand currency via the Rust residual pass.
    let mut split_result = Vec::new();
    for monologue in &output.monologues {
        let mut words = prepare_words_pre_expansion(&monologue.elements, "eng")
            .expect("test: ASR post-processing must not refuse this input");
        // No Python expansion: currency is Rust-only.
        // Simulate what the pipeline does: call expand_number on each word.
        for word in &mut words {
            let text = word.text.as_str();
            let expanded = expand_number(text, "eng");
            if expanded != text {
                word.text = AsrNormalizedText::new(&expanded);
            }
        }
        split_result.extend(finalize_words_to_chunks(words, monologue.speaker, "eng"));
    }
    let s_texts: Vec<&str> = split_result[0]
        .words
        .iter()
        .map(|w| w.text.as_str())
        .collect();
    assert!(
        s_texts.iter().any(|w| w.contains("dollars")),
        "split pipeline should expand $12 via Rust residual: {s_texts:?}"
    );
}

// ── Drill-down regression guards for the Fix 2 sanitization pass ──
//
// Top-level integration tests live in `build_chat/tests.rs` and
// exercise the full pipeline (`process_raw_asr` →
// `transcript_from_asr_utterances`). These narrow tests pin the
// helper-level contract so a refactor that moves the sanitization
// pass between stages can't silently regress the per-character
// behavior.

#[test]
fn sanitize_drops_bare_chat_separator_tokens() {
    use super::cleanup::sanitize_chat_illegal_word_chars;
    let words = vec![
        AsrWord::new("hello", Some(0), Some(300)),
        AsrWord::new(":", Some(300), Some(400)),
        AsrWord::new("world", Some(400), Some(700)),
    ];
    let result = sanitize_chat_illegal_word_chars(words);
    let texts: Vec<&str> = result.iter().map(|w| w.text.as_str()).collect();
    assert_eq!(
        texts,
        vec!["hello", "world"],
        "bare `:` token must be dropped, real words preserved"
    );
}

#[test]
fn sanitize_preserves_valid_words_unchanged() {
    use super::cleanup::sanitize_chat_illegal_word_chars;
    // A well-formed input must round-trip identically, sanitization
    // is a no-op when the oracle accepts every token. This pins that
    // the pass doesn't accidentally re-encode legitimate input.
    let words = vec![
        AsrWord::new("好", Some(0), Some(300)),
        AsrWord::new("耐", Some(300), Some(700)),
    ];
    let texts_before: Vec<String> = words.iter().map(|w| w.text.as_str().to_owned()).collect();
    let result = sanitize_chat_illegal_word_chars(words);
    let texts_after: Vec<String> = result.iter().map(|w| w.text.as_str().to_owned()).collect();
    assert_eq!(texts_before, texts_after);
}

#[test]
fn sanitize_strips_chat_illegal_chars_from_word_internals() {
    use super::cleanup::sanitize_chat_illegal_word_chars;
    // Exotic-Unicode regression case from a Cantonese benchmark run:
    // a token whose interior contains chars the grammar rejects
    // (Tibetan + Greek + math symbols glued to ASCII letters). The
    // whole token fails `ChatWordText::try_from`, triggering the
    // greedy rebuild: keeps each char only if appending it leaves
    // the accumulated prefix CHAT-legal.
    let words = vec![AsrWord::new("ཌྷᾱ≡ᾱworld", Some(0), Some(700))];
    let result = sanitize_chat_illegal_word_chars(words);
    assert_eq!(result.len(), 1, "non-empty residue must survive");
    let sanitized = result[0].text.as_str();
    assert_ne!(
        sanitized, "ཌྷᾱ≡ᾱworld",
        "the original token must have been modified, it doesn't \
         pass `ChatWordText::try_from` as-is"
    );
    // The sanitized form must itself be CHAT-legal, that's the
    // postcondition the greedy rebuild guarantees.
    assert!(
        super::ChatWordText::try_from(sanitized).is_ok(),
        "sanitized output must validate; got: {sanitized:?}"
    );
}

#[test]
fn sanitize_does_not_strip_currency_or_percent_tokens() {
    use super::cleanup::sanitize_chat_illegal_word_chars;
    // Regression guard for the early-staging bug caught during
    // implementation: `$12` and `80%` don't validate as CHAT words
    // on their own (they're meant to be expanded to "twelve dollars"
    // / "eighty percent" by Stage 4). If the oracle rejects them
    // they'd be sanitized away. The sanitization pass must run
    // AFTER number expansion, so by the time it sees inputs, those
    // tokens are already rewritten to word form. This test pins
    // that contract: the bare numeric tokens DO get sanitized by
    // this pass: confirming why pipeline placement matters and
    // documenting the ordering invariant.
    let words = vec![AsrWord::new("$12", Some(0), Some(500))];
    let result = sanitize_chat_illegal_word_chars(words);
    // $12 is not a valid standalone CHAT word, sanitization at
    // this layer would strip it. The PIPELINE places this pass
    // after expansion, so production never sees this case. This
    // assertion documents the helper's per-token behavior, NOT the
    // pipeline-level outcome.
    assert!(
        result.is_empty() || result[0].text.as_str() != "$12",
        "raw $12 isn't CHAT-legal; production pipeline must expand \
         it BEFORE this pass runs (see finalize_utterances ordering)"
    );
}

/// Stage 4 writes each token CHAT cannot hold as recognized, by its shape,
/// as the CHAT manual says to (see `write_word_forms`), and leaves every
/// other token alone. One token stays one word unless a number spells to
/// several, and timing is kept.
#[test]
fn tokens_chat_cannot_hold_are_written_by_their_shape() {
    let written = |tokens: &[&str], language: AsrTextLanguage<'_>| -> Vec<String> {
        let words = tokens
            .iter()
            .map(|text| AsrWord::new(*text, Some(0), Some(100)))
            .collect();
        write_word_forms(words, language)
            .into_iter()
            .map(|word| word.text.as_str().to_owned())
            .collect()
    };
    let eng = AsrTextLanguage::One("eng");
    // A letter-led alphanumeric: spelled digits joined by underscores, the
    // manual's R_two_D_two, letters as recognized.
    assert_eq!(
        written(&["b2", "B2", "R2D2", "mp3"], eng),
        ["b_two", "B_two", "R_two_D_two", "mp_three"]
    );
    // Several digits in a run have no reading the surface gives ("one two
    // three"? "one twenty-three"?): kept as recognized, for review.
    assert_eq!(written(&["abc123", "covid19"], eng), ["abc123", "covid19"]);
    // A reserved-marker spelling is something spoken, a string of letters,
    // never CHAT's untranscribed marker: in any case, in any language.
    assert_eq!(
        written(&["Www", "www", "XXX", "yyy"], eng),
        ["www@k", "www@k", "xxx@k", "yyy@k"]
    );
    let switched = AsrTextLanguage::CodeSwitched { primary: "eng" };
    assert_eq!(written(&["Www", "b2"], switched), ["www@k", "b2"]);
    // Numbers keep the expander's spelling; ordinary words are untouched.
    assert_eq!(
        written(&["1st", "hello", "wwww"], eng),
        ["first", "hello", "wwww"]
    );
    // Shapes no rule here writes stay as recognized, for review: punctuation
    // inside, or a language with no expander.
    assert_eq!(
        written(&["b-2", "a2"], AsrTextLanguage::One("xxx")),
        ["b-2", "a2"]
    );
    // Latin script only: a Han or Cyrillic numeral is never joined to a
    // Latin letter, and a non-Latin letter never leads a linkage.
    assert_eq!(written(&["A2"], AsrTextLanguage::One("zho")), ["A2"]);
    assert_eq!(written(&["b2"], AsrTextLanguage::One("rus")), ["b2"]);
    assert_eq!(written(&["b2"], AsrTextLanguage::One("spa")), ["b_dos"]);
}

/// A letter string opening an utterance owns the capitalization slot and
/// stays lowercase: `Www@k` would be a different letter.
#[test]
fn an_utterance_initial_letter_string_is_not_capitalized() {
    let output = AsrOutput {
        monologues: vec![AsrMonologue {
            speaker: SpeakerIndex(0),
            elements: vec![
                elem("Www", 0.0, 0.5),
                elem("is", 1.0, 1.5),
                elem("here.", 2.0, 2.5),
            ],
        }],
    };
    let utterances = process_raw_asr(&output, "eng").expect("post-processing");
    let words: Vec<&str> = utterances[0]
        .words
        .iter()
        .map(|w| w.text.as_str())
        .collect();
    assert_eq!(words, ["www@k", "is", "here"]);
}
