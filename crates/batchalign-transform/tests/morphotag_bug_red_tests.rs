//! Boundary contract tests for known morphotag-pipeline bugs.
//!
//! Each test is annotated with its bug ID.
//!
//! Both bugs in this file reduce to the same architectural debt class:
//! "the typed AST is decorative, not contract." The fix routes through
//! the `StanzaInput` / `StanzaOutput` newtype directives recorded at
//! the end of session 2026-05-01.
//!
//! ## Empirical status (2026-05-01)
//!
//! BUG-009 was hypothesized to manifest at the
//! [`batchalign_transform::morphosyntax::collect_payloads`] boundary
//! (the typed-AST → Stanza-payload seam). The two BUG-009 tests below
//! show that this boundary is **already correct** for the realistic
//! `nobfield.cha` patterns: the parser correctly classifies `→` as a
//! separator, `extract::collect_utterance_content` correctly skips it,
//! and the resulting `MorphosyntaxBatchItem.words` does not contain
//! the separator. So these tests function as **forward-regression
//! gates** for the boundary, not RED reproducers of the bug.
//!
//! The actual `→`-into-`%mor` leak therefore lives downstream of
//! `collect_payloads`. Candidates (not verified in this session):
//! (a) Stanza-worker-side text reconstruction in
//! `crates/batchalign/src/morphosyntax/worker.rs`;
//! (b) post-Stanza injection paths in
//! `crates/talkbank-transform/src/morphosyntax/injection.rs`;
//! (c) the synthesis layer's surface-text round-trip in
//! `crates/talkbank-transform/src/morphosyntax/synthesis/`.
//! A reproducer at the actual leak boundary requires either running
//! Stanza or constructing a synthetic `UdResponse` to feed
//! `inject_results`. Both are larger work items deferred to the
//! architectural review's bug-ledger phase.
//!
//! BUG-011 (mor/gra count mismatch) is the same architectural class.
//! Its two ignored fixtures only counted chunks in output that was
//! already wrong; they were removed. Injection now refuses a `%gra`
//! that is not one relation per `%mor` chunk plus the terminator, as
//! `MisalignmentClass::MorGraCountMismatch`, instead of writing it.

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
// BUG-009: Text not cleaned before Stanza: bare CA separators leak
//            into the Stanza payload (and from there into %mor).
//
// Evidence: aphasia/nobfield.cha contains `Yes→` (level-pitch separator
// with no space). When the morphotag pipeline runs, the resulting
// `%mor` tier contains a `→` token, which is unparseable per CHAT
// %mor grammar (separators are not %mor items).
//
// Contract under test: `collect_payloads` MUST NOT emit a Stanza-payload
// word that is a CA separator (`→`, `↗`, `↘`, `↖`, …) or that contains
// such a separator as a substring. The parser already classifies these
// as `word_segment_forbidden_*` per `spec/symbols/symbol_registry.json`;
// the payload collector must consume that classification, not re-walk
// raw text.
//
// Root-cause class: typed AST is decorative, not contract, the
// morphotag pipeline string-hacks raw_text somewhere between the typed
// CST (where `→` IS a separator node) and the Stanza payload (where it
// reappears as a word).
// =====================================================================

/// Forward-regression gate (currently GREEN, empirical 2026-05-01):
/// a `Yes→` token (no space before the level-pitch separator, AND no
/// terminator: `→` ends the utterance) must not produce a Stanza-
/// payload word that contains the separator character.
///
/// Reproduces the nobfield.cha line 11 pattern verbatim:
///     *PAR: Yes→
/// (no terminator, separator at end-of-utterance). This is the
/// original BUG-009 trigger from the 2026-05-01 postmortem.
#[test]
fn bug_009_level_pitch_separator_no_space_must_not_leak_into_stanza_payload() -> TestResult {
    let chat_file = parse_one_utterance("Yes→")?;

    let primary = LanguageCode::new("eng").expect("valid test language code");
    let langs =
        declared_languages(&chat_file, &primary).expect("admitted fixture language context");
    let collected = collect_payloads(
        &chat_file,
        &primary,
        langs.as_ref(),
        MultilingualPolicy::ProcessAll,
    );

    // The utterance has alignable content (`Yes`), so it must produce
    // exactly one batch item.
    assert_eq!(
        collected.batch_items.len(),
        1,
        "expected one batch item for the single utterance"
    );

    let batch_item = collected.batch_items[0].item();

    // CONTRACT: no payload word may equal `→` or contain it as a
    // substring. The parser knows `→` is a separator
    // (`word_segment_forbidden_first_symbols` per the symbol
    // registry), and that classification must reach the Stanza
    // boundary.
    for (idx, word) in batch_item.words().iter().map(|w| w.text()).enumerate() {
        assert!(
            !word.as_str().contains('→'),
            "BUG-009: Stanza payload word #{idx} = {word:?} contains a \
             CA level-pitch separator. The parser classifies `→` as a \
             separator (spec/symbols/symbol_registry.json \
             `word_segment_forbidden_first_symbols`); the morphotag \
             payload collector must consume the typed AST, not \
             re-tokenize raw text."
        );
    }

    // Stronger contract: the payload word should be exactly `Yes`
    // (the separator is stripped at the AST boundary, not the word
    // boundary).
    let actual_strs: Vec<&str> = batch_item
        .words()
        .iter()
        .map(|w| w.text().as_str())
        .collect();
    assert_eq!(
        actual_strs,
        vec!["Yes"],
        "BUG-009: expected the single payload word to be `Yes`, \
         with the `→` separator already stripped by the typed-AST \
         walk; got {:?}",
        actual_strs
    );
    Ok(())
}

/// Forward-regression gate (currently GREEN, empirical 2026-05-01):
/// the same contract for the longer nobfield.cha line 12 pattern,
/// where `→` follows a multi-word utterance with no space and no
/// terminator (followed by an audio time bullet):
///     *PAT: I think you could use new clothes→ `0_2633`
/// The `→` and the bullet must NOT appear as Stanza-payload words.
#[test]
fn bug_009_level_pitch_separator_in_long_utterance_with_bullet_must_not_leak() -> TestResult {
    let chat_file =
        parse_one_utterance("I think you could use new clothes→ \u{0015}0_2633\u{0015}")?;
    let primary = LanguageCode::new("eng").expect("valid test language code");
    let langs =
        declared_languages(&chat_file, &primary).expect("admitted fixture language context");
    let collected = collect_payloads(
        &chat_file,
        &primary,
        langs.as_ref(),
        MultilingualPolicy::ProcessAll,
    );

    assert_eq!(
        collected.batch_items.len(),
        1,
        "expected one batch item for the single utterance"
    );
    let batch_item = collected.batch_items[0].item();

    for (idx, word) in batch_item.words().iter().map(|w| w.text()).enumerate() {
        assert!(
            !word.as_str().contains('→'),
            "BUG-009: Stanza payload word #{idx} = {word:?} contains \
             the level-pitch separator. Source location: \
             nobfield.cha:12 pattern."
        );
    }

    // Must also not contain the audio bullet markers as words.
    for word in batch_item.words().iter().map(|w| w.text()) {
        assert!(
            !word.as_str().contains('\u{0015}') && !word.as_str().contains('_'),
            "BUG-009: Stanza payload word {word:?} contains audio \
             bullet artifact. Audio bullets are typed nodes in the \
             CST and must not reach the Stanza payload."
        );
    }
    Ok(())
}

// =====================================================================
// Corpus-derived RED gold specs (2026-05-06)
//
// These are intentionally RED tests. Each fixture is a minimized
// one-utterance reproduction of current corpus output after BA3
// morphotagging, and each expected string is the manually adjudicated
// `%gra` surface that should have been emitted.
//
// Unlike the earlier contract tests in this file, these are gold-surface
// specs: they pin the exact `%gra` line we want, family by family, so the
// follow-up GREEN work has concrete targets instead of another
// whack-a-mole corpus rerun.
// =====================================================================

fn gra_content(chat: &str) -> Result<&str, Box<dyn std::error::Error>> {
    chat.lines()
        .find_map(|line| line.strip_prefix("%gra:\t"))
        .ok_or_else(|| "fixture must contain exactly one %gra line".into())
}

fn assert_current_gra_matches_adjudicated_gold(
    chat: &str,
    expected_gold: &str,
    source_label: &str,
    family: &str,
) -> TestResult {
    let actual = gra_content(chat)?;
    assert_eq!(
        actual, expected_gold,
        "corpus-derived RED %gra spec failed for {source_label} ({family}).\n\
         current minimized fixture still contains:\n  {actual}\n\
         but the adjudicated gold %gra is:\n  {expected_gold}\n\
         This test is intentionally RED until the emitting/injection path is fixed."
    );
    Ok(())
}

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

#[test]
#[ignore = "documentary corpus symptom fixture only; executable structural coverage belongs at the typed L2 splice seam in crates/talkbank-transform/src/morphosyntax/l2/splice.rs"]
fn current_e713_out_of_bounds_head_must_attach_cd_player_to_predicate() -> TestResult {
    let chat = "@UTF8\n\
                @Begin\n\
                @Languages:\thrv\n\
                @Participants:\tS PK Speaker\n\
                @ID:\thrv|test|SPK|||||Speaker|||\n\
                *SPK:\tonda kvarimo cd_player .\n\
                %mor:\tadv|onda verb|kvariti noun|cd .\n\
                %gra:\t1|2|ADVMOD 2|0|ROOT 3|5|COMPOUND 4|2|PUNCT\n\
                @End\n";

    assert_current_gra_matches_adjudicated_gold(
        chat,
        "1|2|ADVMOD 2|0|ROOT 3|2|OBJ 4|2|PUNCT",
        "Croatian cd-player sample",
        "E713",
    )
}

#[test]
#[ignore = "documentary corpus symptom fixture only; executable structural coverage belongs at the typed L2 splice seam in crates/talkbank-transform/src/morphosyntax/l2/splice.rs"]
fn current_e722_e724_cycle_must_promote_adult_to_single_root() -> TestResult {
    let chat = "@UTF8\n\
                @Begin\n\
                @Languages:\teng, spa\n\
                @Participants:\tS PK Speaker\n\
                @ID:\teng|test|SPK|||||Speaker|||\n\
                *SPK:\tay si too adult .\n\
                %mor:\tintj|ay noun|sí adv|too noun|adult .\n\
                %gra:\t1|2|ROOT 2|1|FIXED 3|4|ADVMOD 4|1|PARATAXIS 5|1|PUNCT\n\
                @End\n";

    assert_current_gra_matches_adjudicated_gold(
        chat,
        "1|4|DISCOURSE 2|1|FIXED 3|4|ADVMOD 4|0|ROOT 5|4|PUNCT",
        "Bangor Miami ay-si-too-adult sample",
        "E722 + E724",
    )
}

#[test]
#[ignore = "documentary corpus symptom fixture only; executable structural coverage belongs at the typed L2 splice seam in crates/talkbank-transform/src/morphosyntax/l2/splice.rs"]
fn current_e723_self_headed_relation_must_not_count_as_second_root() -> TestResult {
    let chat = "@UTF8\n\
                @Begin\n\
                @Languages:\teng, yue\n\
                @Participants:\tS PK Speaker\n\
                @ID:\teng|test|SPK|||||Speaker|||\n\
                *SPK:\tcolor ge go le .\n\
                %mor:\tnoun|color pron|嗰個-Int-S1 noun|咧 L2|xxx .\n\
                %gra:\t1|0|ROOT 2|1|DEP 3|3|NMOD 4|1|PUNCT 5|1|PUNCT\n\
                @End\n";

    assert_current_gra_matches_adjudicated_gold(
        chat,
        "1|0|ROOT 2|1|DEP 3|2|NMOD 4|1|PUNCT 5|1|PUNCT",
        "EACMC color-ge-go-le sample",
        "E723",
    )
}

#[test]
#[ignore = "documentary corpus symptom fixture only; executable structural coverage belongs at the typed L2 splice seam in crates/talkbank-transform/src/morphosyntax/l2/splice.rs"]
fn current_e724_genitive_cycle_must_attach_case_marker_under_year() -> TestResult {
    let chat = "@UTF8\n\
                @Begin\n\
                @Languages:\tdeu, eng\n\
                @Participants:\tS PK Speaker\n\
                @ID:\tdeu|test|SPK|||||Speaker|||\n\
                *SPK:\tnew years abend .\n\
                %mor:\tpropn|New noun|year~part|s noun|Abend-Masc-Nom adp|als pron|sie-Prs-Nom-S3 verb|feiern-Part-S aux|haben-Fin-Ind-Pres-S3 verb|feiern-Part-S aux|haben-Fin-Ind-Pres-S3 adp|in det|ein-Fem-Ind-Art-Sing +/.\n\
                %gra:\t1|4|AMOD 2|3|NMOD 3|2|CASE 4|9|OBJ 5|6|CASE 6|7|OBL 7|9|XCOMP 8|7|AUX 9|0|ROOT 10|9|AUX 11|12|CASE 12|9|OBL 13|9|PUNCT\n\
                @End\n";

    assert_current_gra_matches_adjudicated_gold(
        chat,
        "1|4|AMOD 2|4|NMOD 3|2|CASE 4|9|OBJ 5|6|CASE 6|7|OBL 7|9|XCOMP 8|7|AUX 9|0|ROOT 10|9|AUX 11|12|CASE 12|9|OBL 13|9|PUNCT",
        "CallHome German New-Year-s-Abend sample",
        "E724",
    )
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
