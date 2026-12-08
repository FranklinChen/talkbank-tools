//! Boundary contract tests for the morphotag pipeline's typed seams.
//!
//! - BUG-009 (fixed): bare CA separators such as `→` reached the Stanza
//!   payload and from there `%mor`.
//!   `a_ca_separator_never_reaches_the_stanza_payload` pins the payload
//!   boundary (`collect_payloads`): the parser classifies the separator, and
//!   no payload word contains one.
//! - `%gra` label form: UD `compound:prt` is written as a CHAT label.
//! - Code-switch spans: every word inside `<...> [@s:LANG]` reaches the
//!   payload in the span's language.
//! - Injection: a worker response of the wrong cardinality, or one for an
//!   utterance that is gone, is refused and the transcript is left as it
//!   was. (BUG-011's `%mor`/`%gra` count mismatch is refused there too, as
//!   `MisalignmentClass::MorGraCountMismatch`.)

// Integration tests are exempt from the crate's deny-level panic lints,
// matching the src/lib.rs `#![cfg_attr(test, allow(...))]` pattern.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::todo,
    clippy::unimplemented
)]

use batchalign_transform::morphosyntax::{
    MappingContext, MultilingualPolicy, UdId, UdPunctable, UdSentence, UdWord, UdWordAnalysis,
    UniversalPos, collect_payloads, declared_languages, map_ud_sentence,
};
use talkbank_model::model::LanguageCode;
use talkbank_parser::TreeSitterParser;
use talkbank_parser_tests::test_error::ParseProductTestExt;

/// Shared error type for these boundary tests: any failure (parser init,
/// parse, or a missing-fixture assertion) is propagated out of the test
/// via `?` so the harness reports it instead of panicking.
type TestResult = Result<(), Box<dyn std::error::Error>>;

fn parse_strict_file(
    parser: &TreeSitterParser,
    text: &str,
) -> Result<talkbank_model::model::ChatFile, Box<dyn std::error::Error>> {
    let product = parser.parse_chat_file(text);
    if product.has_error_diagnostics() {
        return Err(std::io::Error::other(format!(
            "strict CHAT parse failed: {:?}",
            product.diagnostics()
        ))
        .into());
    }
    Ok(product.expect_error_free().into_document())
}

/// Helper: parse a one-utterance CHAT fragment using the canonical
/// tree-sitter parser. Mirrors the helper used in
/// `crates/talkbank-transform/src/morphosyntax/tests.rs` so a future
/// reader can find one consistent idiom. Errors from parser init or
/// parsing propagate to the caller instead of panicking.
fn parse_one_utterance(
    main_tier: &str,
) -> Result<talkbank_model::model::ChatFile, Box<dyn std::error::Error>> {
    let chat = format!(
        "@UTF8\n\
         @Begin\n\
         @Languages:\teng\n\
         @Participants:\tCHI Target_Child\n\
         @ID:\teng|test|CHI||female|||Target_Child|||\n\
         *CHI:\t{main_tier}\n\
         @End\n"
    );
    let parser = TreeSitterParser::new()?;
    parse_strict_file(&parser, &chat)
}

// =====================================================================
// BUG-009 (fixed): bare CA separators must not reach the Stanza payload.
//
// The original trigger was `Yes→` (a level-pitch separator with no space)
// in an aphasia transcript; the separator reached `%mor`, where it is not
// an item. Contract: `collect_payloads` emits no payload word that is, or
// contains, a CA separator (`→`, `↗`, `↘`, `↖`, and the rest); it consumes
// the parser's classification of these as separators rather than reading
// raw text again.
// =====================================================================

/// Guards: BUG-009: a CA separator attached to a word (`Yes→`, and
/// `clothes→` before a time bullet) never reaches the Stanza payload; the
/// payload is exactly the utterance's words, with no separator and no
/// bullet.
/// Kind: boundary
/// Not a type: The payload words are typed, but whether the parser reads
/// `Yes→` as the word `Yes` plus a separator, rather than one word, is its
/// classification of external text, observable only by parsing it.
/// State: None. Two authored one-utterance transcripts parsed in memory.
/// Concurrency: None. Each case parses and collects its own values.
#[test]
fn a_ca_separator_never_reaches_the_stanza_payload() -> TestResult {
    let primary = LanguageCode::new("eng").expect("valid test language code");
    for (main_tier, expected) in [
        ("Yes\u{2192} .", vec!["Yes"]),
        (
            "I think you could use new clothes\u{2192} . \u{0015}0_2633\u{0015}",
            vec!["I", "think", "you", "could", "use", "new", "clothes"],
        ),
    ] {
        let chat_file = parse_one_utterance(main_tier)?;
        let langs =
            declared_languages(&chat_file, &primary).expect("admitted fixture language context");
        let collected = collect_payloads(
            &chat_file,
            &primary,
            langs.as_ref(),
            MultilingualPolicy::ProcessAll,
        );
        assert_eq!(collected.batch_items.len(), 1, "{main_tier}");
        let words: Vec<&str> = collected.batch_items[0]
            .item()
            .words()
            .iter()
            .map(|w| w.text().as_str())
            .collect();
        assert_eq!(words, expected, "{main_tier}");
    }
    Ok(())
}

// =====================================================================
// `%gra` label form: UD relations are written as CHAT relation labels.
// =====================================================================

#[test]
fn current_e316_compound_prt_surface_must_use_chat_relation_label() -> TestResult {
    let sentence = UdSentence {
        words: vec![
            UdWord::try_from(UdWordAnalysis {
                id: UdId::Single(1),
                text: "wake".to_string(),
                lemma: "wake".to_string(),
                upos: UdPunctable::Value(UniversalPos::Verb),
                xpos: None,
                feats: None,
                head: 0,
                deprel: "root".to_string(),
                deps: None,
                misc: None,
            })
            .expect("test analysis carries no padding feature"),
            UdWord::try_from(UdWordAnalysis {
                id: UdId::Single(2),
                text: "up".to_string(),
                lemma: "up".to_string(),
                upos: UdPunctable::Value(UniversalPos::Adp),
                xpos: None,
                feats: None,
                head: 1,
                deprel: "compound:prt".to_string(),
                deps: None,
                misc: None,
            })
            .expect("test analysis carries no padding feature"),
            UdWord::try_from(UdWordAnalysis {
                id: UdId::Single(3),
                text: ".".to_string(),
                lemma: ".".to_string(),
                upos: UdPunctable::Value(UniversalPos::Punct),
                xpos: None,
                feats: None,
                head: 1,
                deprel: "punct".to_string(),
                deps: None,
                misc: None,
            })
            .expect("test analysis carries no padding feature"),
        ],
    };
    let ctx = MappingContext {
        lang: LanguageCode::new("eng").expect("valid test language code"),
    };

    let (_mors, gras) = map_ud_sentence(&sentence, &ctx)?;
    let actual: Vec<String> = gras.iter().map(ToString::to_string).collect();
    assert_eq!(
        actual,
        vec![
            "1|0|ROOT".to_string(),
            "2|1|COMPOUND-PRT".to_string(),
            "3|1|PUNCT".to_string(),
        ],
        "E316 contract: ordinary UD->CHAT mapping must serialize `compound:prt` \
         using CHAT `%gra` label form `COMPOUND-PRT`, not the raw UD label."
    );
    Ok(())
}

// =====================================================================
// Code-switch spans: a `<...> [@s:hin]` span must reach L2 dispatch.
//
// The payload collector read a word's OWN `@s` marker only, so every
// unmarked word inside a span looked unlanguaged, was not deferred to
// L2 dispatch, and got morphotagged against the tier language.
// chatter 0.15.0 made the extractor carry the GOVERNING mark; this is
// the boundary test that the pipeline actually consumes it.
// =====================================================================

/// Every word inside `<...> [@s:hin]` resolves to Hindi at the payload
/// boundary, including the ones carrying no marker of their own.
///
/// A test rather than a type: nothing in a signature can say that the
/// collector's traversal reached the span.
#[test]
fn a_code_switch_span_reaches_the_stanza_payload_as_its_own_language() -> TestResult {
    let chat = "@UTF8\n\
                @Begin\n\
                @Languages:\teng, hin\n\
                @Participants:\tCHI Target_Child\n\
                @ID:\teng, hin|test|CHI||female|||Target_Child|||\n\
                *CHI:\tI said <kyaa hotaa hai> [@s:hin] .\n\
                @End\n";
    let parser = TreeSitterParser::new()?;
    let chat_file = parse_strict_file(&parser, chat)?;

    let primary = LanguageCode::new("eng").expect("valid test language code");
    let langs =
        declared_languages(&chat_file, &primary).expect("admitted fixture language context");
    let collected = collect_payloads(
        &chat_file,
        &primary,
        langs.as_ref(),
        MultilingualPolicy::ProcessAll,
    );
    assert_eq!(collected.batch_items.len(), 1, "one utterance, one item");

    let batch_item = collected.batch_items[0].item();
    let hin = LanguageCode::new("hin").expect("valid test language code");

    let resolved: Vec<Option<&talkbank_model::validation::LanguageResolution>> = batch_item
        .words()
        .iter()
        .map(|w| match w.role() {
            batchalign_transform::morphosyntax::WordRole::CodeSwitched(r) => Some(r.resolution()),
            batchalign_transform::morphosyntax::WordRole::Analysed
            | batchalign_transform::morphosyntax::WordRole::SpecialForm(_) => None,
        })
        .collect();

    // `I` and `said` are outside the span and carry no mark of their own.
    assert!(resolved[0].is_none(), "`I` takes the utterance language");
    assert!(resolved[1].is_none(), "`said` takes the utterance language");

    // All three span words resolve to Hindi, though none carries `@s`.
    for (offset, word) in ["kyaa", "hotaa", "hai"].iter().enumerate() {
        assert_eq!(
            resolved[2 + offset],
            Some(&talkbank_model::validation::LanguageResolution::Single(
                hin.clone()
            )),
            "`{word}` is governed by the span and must dispatch as Hindi"
        );
    }

    Ok(())
}

/// A missing or extra utterance response is a broken worker batch, not a
/// per-token linguistic disagreement. Reject it before touching CHAT.
/// Guards: A worker batch answering one payload with zero or two utterance responses is refused as a whole and the transcript text is left byte-for-byte as it was.
/// Kind: boundary
/// Not a type: The response count comes from the worker process over the wire, so a mismatch is outside bytes that must be refused at decode; pairing payloads with responses into one admitted batch type would move this check, not remove it.
/// State: none
/// Concurrency: none
#[test]
fn injection_rejects_response_cardinality_without_mutating_chat() -> TestResult {
    use batchalign_transform::morphosyntax::{
        MwtDict, TokenizationMode, UdResponse, inject_results,
    };
    let parser = TreeSitterParser::new()?;
    let language = LanguageCode::new("eng")?;
    for count in [0, 2] {
        let mut chat = parse_one_utterance("hello .")?;
        let before = chat.unvalidated_text().into_unvalidated_string();
        let languages =
            declared_languages(&chat, &language).expect("admitted fixture language context");
        let items = collect_payloads(
            &chat,
            &language,
            languages.as_ref(),
            MultilingualPolicy::ProcessAll,
        )
        .batch_items;
        assert_eq!(items.len(), 1);
        let responses = (0..count)
            .map(|_| UdResponse {
                sentences: Vec::new(),
            })
            .collect();
        let outcome = inject_results(
            &parser,
            &mut chat,
            items,
            responses,
            &language,
            TokenizationMode::Preserve,
            &MwtDict::default(),
        );
        assert!(
            outcome.is_err(),
            "one payload and {count} responses must not succeed"
        );
        assert_eq!(
            chat.unvalidated_text().into_unvalidated_string(),
            before,
            "rejected batch mutated CHAT"
        );
    }
    Ok(())
}

/// Payloads injected into a file other than the one they were collected from
/// name stale positions; injection must return an error rather than panic,
/// even when Stanza returns no sentences.
/// Guards: Payloads collected from a transcript whose utterance was later removed are refused with an error instead of a panic, and the transcript is not changed.
/// Kind: boundary
/// Not a type: Collected payloads name positions as plain indices into a document that remains freely mutable; the type that would remove this test (a payload batch that borrows or is stamped with the document it came from) is recorded as owed, and until it lands the refusal is the only guard.
/// State: none
/// Concurrency: none
#[test]
fn injection_rejects_stale_position_without_panicking() -> TestResult {
    use batchalign_transform::morphosyntax::{
        MwtDict, TokenizationMode, UdResponse, inject_results,
    };
    let parser = TreeSitterParser::new()?;
    let language = LanguageCode::new("eng")?;
    let mut chat = parse_one_utterance("hello .")?;
    let languages =
        declared_languages(&chat, &language).expect("admitted fixture language context");
    let items = collect_payloads(
        &chat,
        &language,
        languages.as_ref(),
        MultilingualPolicy::ProcessAll,
    )
    .batch_items;
    // The file changes after collection: its one utterance is gone, so the
    // collected position names a header or the end.
    chat.lines_mut()
        .retain(|line| !matches!(line, talkbank_model::Line::Utterance(_)));
    let before = chat.unvalidated_text().into_unvalidated_string();
    let result = inject_results(
        &parser,
        &mut chat,
        items,
        vec![UdResponse {
            sentences: Vec::new(),
        }],
        &language,
        TokenizationMode::Preserve,
        &MwtDict::default(),
    );
    assert!(result.is_err());
    assert_eq!(chat.unvalidated_text().into_unvalidated_string(), before);
    Ok(())
}
