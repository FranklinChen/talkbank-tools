//! Unit tests for the morphosyntax module's classifier, outcome
//! conversion, UD type round-trips, and small text-sanitization
//! helpers.

#![cfg(test)]

use super::*;
use talkbank_model::alignment::helpers::{MorAlignableWordCount, MorItemCount};
use talkbank_model::model::ChatFile;
use talkbank_model::model::{LanguageCode, SpeakerCode, Utterance};
use talkbank_parser::TreeSitterParser;

use crate::inject::{MisalignmentClass, MisalignmentDiagnostic};

mod response_admission;
mod retokenization_annotations;
mod retokenization_word_tiers;

pub fn parse_chat(text: &str) -> ChatFile {
    let parser = TreeSitterParser::new().expect("parser init");
    talkbank_parser_tests::test_error::strict_parse(parser.parse_chat_file(text))
        .expect("fixture parses without errors")
        .into_document()
}

fn validate_morphosyntax(chat: &mut ChatFile) {
    if let Err(e) = chat.clone().validate_construction(
        talkbank_model::RuleSelection::new(),
        &talkbank_model::NullErrorSink,
        talkbank_model::model::TranscriptName::Anonymous,
    ) {
        panic!("Morphosyntax validation failed: {:#?}", e);
    }
}

fn one_utterance(main_tier: &str) -> String {
    one_utterance_in("eng", main_tier)
}

/// One-utterance fixture with an explicit `@Languages` list, for the
/// code-switching cases where a second declared language is the point.
pub fn one_utterance_in(languages: &str, main_tier: &str) -> String {
    format!(
        "@UTF8\n\
         @Begin\n\
         @Languages:\t{languages}\n\
         @Participants:\tCHI Target_Child\n\
         @ID:\teng|test|CHI||female|||Target_Child|||\n\
         *CHI:\t{main_tier}\n\
         @End\n"
    )
}

pub fn first_utterance(chat: &ChatFile) -> &Utterance {
    for line in chat.lines() {
        if let talkbank_model::model::Line::Utterance(u) = line {
            return u;
        }
    }
    panic!("no utterance in chat file")
}

#[test]
fn classify_filler_only() {
    let mut chat = parse_chat(&one_utterance("&-hmm ."));
    assert_eq!(
        classify_not_applicable(first_utterance(&chat)),
        NotApplicableReason::FillerOnly,
    );
    validate_morphosyntax(&mut chat);
}

/// Guards: An utterance with no Mor-alignable words is labelled by the one word kind it holds (filler, fragment, nonword, untranscribed, omission), and by the mixed label when it holds several, so the not-applicable evidence names what was actually there.
/// Kind: policy
/// Not a type: `WordKind` is a closed enum matched exhaustively from chatter's `WordCategory`, so no category can fall into the linguistic count; which reason each kind maps to, and that several kinds are reported as mixed, is a labelling choice only classification of real parsed utterances shows.
/// State: None. Main tiers parsed in memory by chatter's parser; no model or worker.
/// Concurrency: None. Each row parses its own transcript and classifies it before the next; no row shares a value with another.
#[test]
fn classify_names_the_one_kind_present() {
    for (main_tier, expected) in [
        ("&-hmm &-hmm .", NotApplicableReason::FillerOnly),
        ("&+le .", NotApplicableReason::FragmentOnly),
        ("&~ach .", NotApplicableReason::NonwordOnly),
        ("xxx .", NotApplicableReason::UntranscribedOnly),
        ("0is .", NotApplicableReason::OmissionOnly),
        ("&-hmm &+le .", NotApplicableReason::MixedNonLinguistic),
    ] {
        let chat = parse_chat(&one_utterance(main_tier));
        assert_eq!(
            classify_not_applicable(first_utterance(&chat)),
            expected,
            "{main_tier}"
        );
    }
}

#[test]
fn to_decision_record_aligned_is_none() {
    let outcome = MorOutcome {
        line_idx: 5,
        speaker: SpeakerCode::new("CHI"),
        kind: MorOutcomeKind::Aligned { n_words: 3 },
    };
    assert!(outcome.to_decision_record().is_none());
}

#[test]
fn to_decision_record_not_applicable_has_reason() {
    let outcome = MorOutcome {
        line_idx: 5,
        speaker: SpeakerCode::new("CHI"),
        kind: MorOutcomeKind::NotApplicable {
            reason: NotApplicableReason::FillerOnly,
        },
    };
    let d = outcome.to_decision_record().unwrap();
    assert!(matches!(
        d.strategy,
        crate::decisions::DecisionStrategy::Morphosyntax(
            crate::decisions::MorphosyntaxStrategy::NotApplicable
        )
    ));
    assert_eq!(d.reason, "reason=filler_only");
    assert!(!d.needs_review);
}

#[test]
fn to_decision_record_misalignment_has_diagnostic() {
    let outcome = MorOutcome {
        line_idx: 5,
        speaker: SpeakerCode::new("CHI"),
        kind: MorOutcomeKind::MisalignmentBug(MisalignmentDiagnostic {
            chat_words: vec!["hello".into(), "world".into()],
            stanza_tokens_after_mapping: vec!["hello".into()],
            expected: MorAlignableWordCount::new(2),
            actual: MorItemCount::new(1),
            suspected_class: MisalignmentClass::MergeCrossesContent,
        }),
    };
    let d = outcome.to_decision_record().unwrap();
    assert!(matches!(
        d.strategy,
        crate::decisions::DecisionStrategy::Morphosyntax(
            crate::decisions::MorphosyntaxStrategy::MisalignmentBug
        )
    ));
    assert!(d.needs_review);
    assert!(d.reason.contains("class=merge_crosses_content"));
    assert!(d.reason.contains("expected=2"));
    assert!(d.reason.contains("actual=1"));
}

#[test]
fn universal_pos_round_trips_to_chat_name_and_back() {
    for v in [
        UniversalPos::Adj,
        UniversalPos::Adp,
        UniversalPos::Adv,
        UniversalPos::Aux,
        UniversalPos::Cconj,
        UniversalPos::Det,
        UniversalPos::Intj,
        UniversalPos::Noun,
        UniversalPos::Num,
        UniversalPos::Part,
        UniversalPos::Pron,
        UniversalPos::Propn,
        UniversalPos::Punct,
        UniversalPos::Sconj,
        UniversalPos::Verb,
    ] {
        let name = v.to_chat_pos_name();
        assert_eq!(UniversalPos::from_pos_name(name), Some(v));
    }
    assert_eq!(UniversalPos::Sym.to_chat_pos_name(), "x");
    assert_eq!(UniversalPos::X.to_chat_pos_name(), "x");
    assert_eq!(UniversalPos::from_pos_name("x"), Some(UniversalPos::X));
    assert_eq!(UniversalPos::from_pos_name("sym"), Some(UniversalPos::X));
}

#[test]
fn universal_pos_accepts_case_insensitive_names() {
    assert_eq!(
        UniversalPos::from_pos_name("NOUN"),
        Some(UniversalPos::Noun)
    );
    assert_eq!(
        UniversalPos::from_pos_name("noun"),
        Some(UniversalPos::Noun)
    );
    assert_eq!(
        UniversalPos::from_pos_name("Noun"),
        Some(UniversalPos::Noun)
    );
    assert_eq!(UniversalPos::from_pos_name("notreal"), None);
}

#[test]
fn dep_rel_roundtrips_known_variants() {
    for rel in [
        "root",
        "nsubj",
        "nsubj:pass",
        "obj",
        "aux",
        "aux:pass",
        "cop",
        "case",
        "nmod:poss",
        "det",
        "cc",
        "conj",
        "compound",
        "compound:prt",
        "amod",
        "advmod",
        "punct",
        "discourse",
        "mark",
        "expl",
    ] {
        assert_eq!(DepRel::parse(rel).as_str(), rel);
    }
}

#[test]
fn dep_rel_preserves_unknown_values() {
    let rel = DepRel::parse("orphan");
    assert_eq!(rel, DepRel::Other("orphan".to_string()));
    assert_eq!(rel.as_str(), "orphan");
}

#[test]
fn verb_form_roundtrips() {
    for value in ["Fin", "Part", "Ger", "Inf", "Sup", "Conv", "Vnoun"] {
        assert_eq!(VerbForm::parse(value).as_str(), value);
    }
}

#[test]
fn ud_pair_value_reads_one_key_among_several() {
    let misc = Some("SpaceAfter=No|VerbReadingLemma=bark|Note=a=b");
    assert_eq!(ud_pair_value(misc, "VerbReadingLemma"), Some("bark"));
    assert_eq!(ud_pair_value(misc, "Note"), Some("a=b"));
    assert_eq!(ud_pair_value(misc, "Verb"), None);
    assert_eq!(ud_pair_value(None, "SpaceAfter"), None);
}

/// One analysis record for the admission tests below: a syntactic word
/// (`UdId::Single`) with the given lemma and relation, no features.
fn analysis(id: UdId, text: &str, lemma: &str, deprel: &str) -> UdWordAnalysis {
    UdWordAnalysis {
        id,
        text: text.to_string(),
        lemma: lemma.to_string(),
        upos: UdPunctable::Value(UniversalPos::Intj),
        xpos: None,
        feats: None,
        head: 0,
        deprel: deprel.to_string(),
        deps: None,
        misc: None,
    }
}

/// RED FIRST: the server used to REPAIR a punctuation-only lemma a second
/// time (`validate_and_clean`), after the worker had already repaired and
/// reported it, with a predicate of its own that disagreed with the worker's.
/// The worker is the one repair site; the server's admission refuses an
/// unrepaired lemma instead of rewriting it, as it does a padding feature.
#[test]
fn ud_admission_refuses_an_unrepaired_punctuation_lemma() {
    let refused = UdWord::try_from(analysis(UdId::Single(1), "hello", ".", "root"));
    assert!(
        matches!(
            refused,
            Err(UdWordAdmissionError::PunctuationLemma { ref word, ref lemma })
                if word == "hello" && lemma == "."
        ),
        "{refused:?}"
    );
    // The surface form itself, a real lemma, or punctuation lemmatized as
    // itself are all admitted: only a lettered word with a symbol-only
    // lemma is the defect.
    for (text, lemma) in [
        ("hello", "hello"),
        ("running", "run"),
        (".", "."),
        (",", "--"),
    ] {
        assert!(
            UdWord::try_from(analysis(UdId::Single(1), text, lemma, "root")).is_ok(),
            "{text:?} / {lemma:?}"
        );
    }
    // A multi-word token's range row carries the worker's empty lemma, which
    // is no repair target: the components carry the analysis.
    assert!(UdWord::try_from(analysis(UdId::Range(1, 2), "du", "", "dep")).is_ok());
}

/// RED FIRST: likewise for a padding relation (`<pad>`), which the server
/// silently rewrote to `dep` after the worker had reported its own
/// `pad_relation` repair, so the two could never be told apart.
#[test]
fn ud_admission_refuses_an_unrepaired_padding_relation() {
    let refused = UdWord::try_from(analysis(UdId::Single(1), "hello", "hello", "<pad>"));
    assert!(
        matches!(
            refused,
            Err(UdWordAdmissionError::PaddingRelation { ref word, ref relation })
                if word == "hello" && relation == "<pad>"
        ),
        "{refused:?}"
    );
    assert!(UdWord::try_from(analysis(UdId::Single(1), "hello", "hello", "root")).is_ok());
}

#[test]
fn sanitize_mor_text_replaces_structural_separators() {
    assert_eq!(sanitize_mor_text("foo|bar"), "foo_bar");
    assert_eq!(sanitize_mor_text("a#b-c&d$e~f"), "a_b_c_d_e_f");
}

#[test]
fn sanitize_mor_text_strips_whitespace() {
    assert_eq!(sanitize_mor_text("ふ す"), "ふす");
    assert_eq!(sanitize_mor_text(" hello world "), "helloworld");
    assert_eq!(sanitize_mor_text("a\tb\nc"), "abc");
}

#[test]
fn sanitize_mor_text_handles_combined_issues() {
    assert_eq!(sanitize_mor_text("foo | bar"), "foo_bar");
    assert_eq!(sanitize_mor_text("ふ す#test"), "ふす_test");
}

#[test]
fn sanitize_mor_text_passthroughs_clean_text() {
    assert_eq!(sanitize_mor_text("hello"), "hello");
    assert_eq!(sanitize_mor_text("ふす"), "ふす");
}

/// CA-prosody terminators on the main tier must be substituted with
/// Period in the morphotag payload so synthesized `%mor` is valid CHAT.
/// Guards: A CA prosody terminator such as `→` reaches the Stanza payload as a period, so the `%mor` synthesized from it ends in a terminator the `%mor` grammar accepts.
/// Kind: policy
/// Not a type: The payload terminator shares the model's full `Terminator` type; a narrower payload terminator type would move this mapping into its constructor, but which CA form becomes which ordinary terminator stays a choice someone made.
/// State: none
/// Concurrency: none
#[test]
fn ca_arrow_terminator_must_normalize_to_period_in_morphotag_payload() {
    use crate::morphosyntax::payload::{collect_payloads, declared_languages};
    use crate::morphosyntax::types::MultilingualPolicy;
    let parser = TreeSitterParser::new().unwrap();
    let chat = "@UTF8\n\
                @Begin\n\
                @Languages:\teng\n\
                @Participants:\tPAR Participant\n\
                @ID:\teng|test|PAR|||||Participant|||\n\
                @Options:\tCA\n\
                *PAR:\tyes →\n\
                @End\n";
    let chat_file = talkbank_parser_tests::test_error::strict_parse(parser.parse_chat_file(chat))
        .expect("fixture parses without errors")
        .into_document();

    let primary = LanguageCode::new("eng").expect("valid test language code");
    let langs =
        declared_languages(&chat_file, &primary).expect("admitted fixture language context");
    let items = collect_payloads(
        &chat_file,
        &primary,
        langs.as_ref(),
        MultilingualPolicy::ProcessAll,
    )
    .batch_items;

    assert_eq!(
        items.len(),
        1,
        "expected one batch item for the single utterance"
    );
    let item = items[0].item();

    assert!(
        matches!(item.terminator, talkbank_model::Terminator::Period { .. }),
        "got: {:?}",
        item.terminator,
    );
}

/// `@s` in a `cat,spa` document with `primary_lang="eng"` (the job-level
/// fallback the dispatch layer fabricates when the job's language is
/// `WorkerLanguage::Unspecified`) must resolve to the file's secondary
/// declared language `spa`, not to the bogus `eng`.
///
/// Pre-2026-05-02 this resolved to `Single("eng")` because
/// `collect_payloads` computed `tier_language = utt_lang.or(Some(primary_lang))`,
/// skipping the `declared_languages.first()` step that `utterance_lang`
/// already used. Combined with the resolver's then-fabricated
/// `Single(tier_lang)` sentinel, every `@s` token in a batch-default-eng
/// run produced fake `Single("eng")` resolutions that routed L2
/// secondary dispatch through the wrong Stanza pipeline.
/// Guards: In a `cat, spa` file processed under an English batch default, the tier language comes from the file and a bare `@s` word resolves to `spa`, so code-switched words are never routed to the batch-default pipeline.
/// Kind: policy
/// Not a type: collect_payloads still receives the batch default beside the file's language context, so a wrong resolution type-checks; resolving bare `@s` to the declared secondary language is a rule over the parsed headers.
/// State: none
/// Concurrency: none
#[test]
fn collect_payloads_resolves_at_s_against_file_languages_not_batch_default() {
    let parser = TreeSitterParser::new().unwrap();
    let chat = include_str!("../../../../test-fixtures/cat_spa_dona_at_s.cha");
    let chat_file = talkbank_parser_tests::test_error::strict_parse(parser.parse_chat_file(chat))
        .expect("fixture parses without errors")
        .into_document();

    let primary = LanguageCode::new("eng").expect("valid test language code"); // simulated batch default
    let langs =
        declared_languages(&chat_file, &primary).expect("admitted fixture language context");
    let items = collect_payloads(
        &chat_file,
        &primary,
        langs.as_ref(),
        MultilingualPolicy::ProcessAll,
    )
    .batch_items;

    assert_eq!(items.len(), 1);
    let item = items[0].item();
    assert_eq!(
        item.lang.as_str(),
        "cat",
        "dispatch lang must come from file header"
    );

    let dona = item
        .words()
        .iter()
        .find(|w| w.text().as_ref() == "dona")
        .expect("payload must include the dona word");

    let WordRole::CodeSwitched(resolved) = dona.role() else {
        panic!("dona@s must produce a language resolution");
    };
    let resolved_langs: Vec<&str> = resolved
        .resolution()
        .languages()
        .iter()
        .map(|c| c.as_str())
        .collect();
    assert_eq!(
        resolved_langs,
        vec!["spa"],
        "@s on cat-tier with declared [cat, spa] must resolve to spa, never eng",
    );
}

#[test]
fn lang2_normalizes_common_codes() {
    assert_eq!(lang2("eng"), "en");
    assert_eq!(lang2("fra"), "fr");
    assert_eq!(lang2("jpn"), "ja");
    assert_eq!(lang2("deu"), "de");
    assert_eq!(lang2("heb"), "he");
    assert_eq!(lang2("en"), "en");
}

/// Each batch word carries its own role, and the text the model receives
/// follows from the role: a special form sends the placeholder, a
/// code-switched word (even one with a form type) its own text.
#[test]
fn a_batch_word_carries_its_role_and_the_text_it_implies() {
    let chat = parse_chat(&one_utterance_in(
        "eng, spa",
        "the gumma@c and camino@s:spa go .",
    ));
    let eng = LanguageCode::new("eng").expect("valid language code");
    let spa = LanguageCode::new("spa").expect("valid language code");
    let payloads = payload::collect_payloads(
        &chat,
        &eng,
        talkbank_model::DeclaredLanguagesRef::new(&[eng.clone(), spa])
            .expect("nonempty fixture language context"),
        types::MultilingualPolicy::ProcessAll,
    );
    let item = payloads.batch_items[0].item();
    let roles: Vec<(&str, &str)> = item
        .words()
        .iter()
        .map(|word| {
            let role = match word.role() {
                WordRole::Analysed => "analysed",
                WordRole::SpecialForm(_) => "special form",
                WordRole::CodeSwitched(_) => "code-switched",
            };
            (word.text().as_str(), role)
        })
        .collect();
    assert_eq!(
        roles,
        [
            ("the", "analysed"),
            ("gumma", "special form"),
            ("and", "analysed"),
            ("camino", "code-switched"),
            ("go", "analysed"),
        ]
    );
    // On the wire, each word's role is a (form type, language) pair.
    let wire = serde_json::to_value(item).expect("the item serializes");
    assert_eq!(
        wire["words"],
        serde_json::json!(["the", "xbxxx", "and", "camino", "go"])
    );
    assert_eq!(
        wire["special_forms"],
        serde_json::json!([
            [null, null],
            ["c", null],
            [null, null],
            [null, "spa"],
            [null, null]
        ])
    );
}

/// Inject `primary` (fixture rows, see `l2::pipeline_tests::ud_sentence`)
/// as the analysis of one utterance in preserve mode; the `%mor` and `%gra`
/// lines written, and the injection's result.
fn inject_one(
    languages: &str,
    main_tier: &str,
    primary: &str,
) -> (String, String, InjectionResult) {
    use talkbank_model::WriteChat;
    let mut chat = parse_chat(&one_utterance_in(languages, main_tier));
    let codes: Vec<LanguageCode> = languages
        .split(',')
        .map(|code| LanguageCode::new(code.trim()).expect("fixture language code"))
        .collect();
    let payloads = payload::collect_payloads(
        &chat,
        &codes[0],
        talkbank_model::DeclaredLanguagesRef::new(&codes).expect("nonempty fixture languages"),
        types::MultilingualPolicy::ProcessAll,
    );
    let parser = TreeSitterParser::new().expect("parser");
    let injection = inject_results(
        &parser,
        &mut chat,
        payloads.batch_items,
        vec![UdResponse {
            sentences: vec![l2::pipeline_tests::ud_sentence(primary)],
        }],
        &codes[0],
        TokenizationMode::Preserve,
        &std::collections::BTreeMap::new(),
    )
    .expect("injection");
    let utt = first_utterance(&chat);
    let mor = utt
        .mor_tier()
        .map(|t| t.to_chat_string())
        .expect("injection writes %mor");
    let gra = utt
        .gra_tier()
        .map(|t| t.to_chat_string())
        .expect("injection writes %gra");
    (mor, gra, injection)
}

/// A special form after a contraction is relabelled at its own chunk.
///
/// `it's` is one `%mor` item of two chunks, so the special form is item 1
/// but chunk 3. The relabel used to pair items with relations by position,
/// so it rewrote chunk 2, the clitic `'s`, from `COP` to `DEP`.
#[test]
fn a_special_form_after_a_contraction_is_relabelled_at_its_own_chunk() {
    let (mor, gra, _injection) = inject_one(
        "eng",
        "it's gumma@c .",
        "1-2 it's _ X _ 0 dep
         1 it it PRON Case=Nom|Number=Sing|Person=3|PronType=Prs 3 nsubj
         2 's be AUX Mood=Ind|Number=Sing|Person=3|Tense=Pres|VerbForm=Fin 3 cop
         3 xbxxx xbxxx NOUN Number=Sing 0 root",
    );
    assert!(mor.contains("~aux|be"), "{mor}");
    assert_eq!(gra, "%gra:\t1|3|NSUBJ 2|3|COP 3|0|ROOT 4|3|PUNCT");
}

/// Placeholder spelling is not evidence of a special form. The same model
/// surface can represent a literal lexical word or a masked typed form;
/// source-bound roles, including replacement/retrace selection, decide which.
/// Guards: A word spelled like the special-form placeholder keeps its own analysis under both tokenization modes, and only source-bound roles (including replacement and retrace selection) decide which items are placeholders, so no lexical word is relabelled.
/// Kind: policy
/// Not a type: The placeholder and a literal word share one surface string on the worker wire; which slot is masked is carried by the batch item's roles, and only injection over real parsed main tiers shows the roles, not the spelling, are read back.
/// State: none
/// Concurrency: none
#[test]
fn morphosyntax_placeholder_spelling_does_not_choose_a_word_role() {
    use talkbank_model::model::{MorStem, PosCategory};

    let ordinary = "1 xbxxx xbxxx NOUN Number=Sing 0 root
                    2 xbxxxness xbxxxness NOUN Number=Sing 1 dep";
    let mixed = "1 xbxxx xbxxx NOUN Number=Sing 0 root
                 2 xbxxx xbxxx NOUN Number=Sing 1 dep
                 3 xbxxxness xbxxxness NOUN Number=Sing 1 dep";
    let ordinary_items = [("noun", "xbxxx"), ("noun", "xbxxxness")];
    let mixed_items = [("noun", "xbxxx"), ("on", "boom"), ("noun", "xbxxxness")];
    let retraced_items = [("on", "boom"), ("noun", "xbxxxness")];
    type CollisionCase<'a> = (&'a str, &'a str, &'a [(&'a str, &'a str)]);
    let cases: [CollisionCase<'_>; 4] = [
        ("xbxxx xbxxxness .", ordinary, &ordinary_items),
        ("xbxxx boom@o xbxxxness .", mixed, &mixed_items),
        ("nam [: xbxxx] boom@o xbxxxness .", mixed, &mixed_items),
        ("xbxxx [/] boom@o xbxxxness .", ordinary, &retraced_items),
    ];
    let parser = TreeSitterParser::new().expect("parser");
    let eng = LanguageCode::new("eng").expect("fixture language");
    for (main, rows, expected) in cases {
        for mode in [
            TokenizationMode::Preserve,
            TokenizationMode::StanzaRetokenize,
        ] {
            let mut chat = parse_chat(&one_utterance(main));
            validate_morphosyntax(&mut chat);
            let collection = payload::collect_payloads(
                &chat,
                &eng,
                talkbank_model::DeclaredLanguagesRef::new(std::slice::from_ref(&eng))
                    .expect("nonempty fixture languages"),
                types::MultilingualPolicy::ProcessAll,
            );
            assert_eq!(collection.batch_items.len(), 1, "{main}");
            let result = inject_results(
                &parser,
                &mut chat,
                collection.batch_items,
                vec![UdResponse {
                    sentences: vec![l2::pipeline_tests::ud_sentence(rows)],
                }],
                &eng,
                mode,
                &std::collections::BTreeMap::new(),
            )
            .expect("role-bound injection must complete");
            assert!(result.l2().positions().is_empty(), "{main}");
            validate_morphosyntax(&mut chat);
            let utt = first_utterance(&chat);
            let mor = utt.mor_tier().expect("complete morphology");
            assert!(utt.gra_tier().is_some(), "{main}");
            assert_eq!(mor.items().len(), expected.len(), "{main}");
            for (item, (pos, lemma)) in mor.items().iter().zip(expected) {
                assert_eq!(
                    item.main.pos,
                    PosCategory::new(*pos).expect("fixture PosCategory"),
                    "{main}"
                );
                assert_eq!(
                    item.main.lemma,
                    MorStem::new(*lemma).expect("fixture MorStem"),
                    "{main}"
                );
            }
        }
    }
}

/// The `@s` positions are read from the analysis the `%mor` mapping reads:
/// after the grammatical invariants rewrote it.
///
/// Stanza 1.14 reads `hafta` as one AUX under `put`, the root; the
/// contraction invariant expands it and raises `have` over `put`, which
/// becomes its `xcomp`. The `%gra` says so, and the deferred position of
/// `put@s` must too. Extraction used to read the raw analysis, so the
/// position called `put` the utterance root while the `%gra` hung it under
/// `have`.
#[test]
fn at_s_positions_read_the_analysis_the_mapping_reads() {
    let (_, gra, injection) = inject_one(
        "eng, spa",
        "you hafta put@s:spa .",
        "1 you you PRON Case=Nom|Person=2|PronType=Prs 3 nsubj
         2 hafta hafta AUX Mood=Ind|Number=Sing|Person=2|Tense=Pres|VerbForm=Fin 3 aux
         3 put put VERB VerbForm=Inf 0 root",
    );
    assert_eq!(
        gra,
        "%gra:\t1|2|NSUBJ 2|0|ROOT 3|4|MARK 4|2|XCOMP 5|2|PUNCT"
    );
    let position = injection
        .l2()
        .positions()
        .first()
        .expect("put@s is deferred");
    assert_eq!(position.word_idx().as_usize(), 2);
    assert_eq!(position.primary().deprel().base(), "xcomp");
    assert_eq!(
        position.primary().head(),
        l2::HeadTarget::Word(talkbank_model::alignment::MorItemIndex::new(1))
    );
}

/// Guards: A file with no `@Languages` falls back to the configured language and says so, a declared header is reported as the source, and a repeated header is refused rather than silently resolved to the batch language.
/// Kind: boundary
/// Not a type: A repeated `@Languages` header still parses into the model as two lines, so the reader is the first place that can refuse it; the origin enum names the outcome, but only reading real headers shows which origin each input earns.
/// State: none
/// Concurrency: none
#[test]
fn language_context_distinguishes_configured_absence_from_rejected_or_repeated_headers() {
    use payload::{InputLanguageOrigin, declared_languages};
    let primary = LanguageCode::new("eng").expect("fixture code");
    let absent = ChatFile::new(Vec::new());
    let context =
        declared_languages(&absent, &primary).expect("explicit configured fallback for absence");
    assert_eq!(context.origin(), InputLanguageOrigin::ConfiguredWhenAbsent);
    assert_eq!(context.as_ref().primary(), &primary);
    let source = one_utterance("hello .");
    let declared = parse_chat(&source);
    assert_eq!(
        declared_languages(&declared, &primary).unwrap().origin(),
        InputLanguageOrigin::SourceHeader
    );
    // An empty or unreadable `@Languages:` no longer parses (Chatter 0.35),
    // so neither can reach this reader; a repeated header still does.
    let repeated =
        parse_chat(&source.replace("@Languages:\teng", "@Languages:\teng\n@Languages:\tspa"));
    assert!(
        declared_languages(&repeated, &primary).is_err(),
        "a repeated header must not become the configured language"
    );
}

#[test]
fn ambiguous_inline_language_keeps_surrounding_analysis_and_reports_its_absence() {
    let (mor, _, injection) = inject_one(
        "eng, spa, fra",
        "hello mundo@s:spa&fra .",
        "1 hello hello INTJ _ 0 root\n2 mundo mundo NOUN _ 1 obj\n3 . . PUNCT _ 1 punct",
    );
    assert_eq!(mor, "%mor:\tintj|hello L2|xxx .");
    let extraction = injection.into_parts().l2;
    assert_eq!(extraction.unaligned().len(), 1);
    assert_eq!(extraction.unaligned()[0].at_s_words, 1);
    assert!(matches!(
        extraction.unaligned()[0].error,
        l2::L2ExtractError::LanguageUnresolved
    ));
}
