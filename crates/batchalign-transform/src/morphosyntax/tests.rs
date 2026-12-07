//! Morphotag transcript, payload, and UD mapping controls.

#![cfg(test)]

use super::*;
use talkbank_model::model::ChatFile;
use talkbank_model::model::{LanguageCode, Utterance};
use talkbank_parser::TreeSitterParser;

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

/// Guards: A same-word incremental candidate with different isolation gets
/// fresh morphology, using the current source’s observation in the rewrite.
/// Kind: transcript
/// Not a type: A filler can occupy a speech position without appearing in the
/// diff words. Removing it changes whether English analysis reads a standalone
/// communicator, which cannot be proved from response types.
/// State: An authored prior CHAT and current revision, plus a synthetic noun reply.
/// Concurrency: Source texts and model data belong to this test. No worker runs.
#[test]
fn changed_isolation_refuses_prior_morphology_and_guides_fresh_writeback() {
    use talkbank_model::model::TranscriptName;
    use talkbank_transform::parse_source_with_parser;

    let prior_text = one_utterance("&-uh hello .\n%mor:\tnoun|hello .\n%gra:\t1|0|ROOT 2|1|PUNCT");
    let parser = TreeSitterParser::new().expect("parser");
    let prior = parse_source_with_parser(&parser, &prior_text)
        .admit(TranscriptName::Anonymous, &talkbank_model::NullErrorSink)
        .expect("valid prior CHAT");
    let current = parse_chat(&one_utterance("hello ."));
    let deltas = crate::diff::diff_chat(prior.document(), &current);
    assert!(
        matches!(
            deltas.as_slice(),
            [crate::diff::UtteranceDelta::Unchanged { .. }]
        ),
        "the MOR word diff must nominate this pair: {deltas:?}"
    );
    let IncrementalSelection {
        plan: IncrementalMorphology::Inference(pending),
        ..
    } = select_incremental_morphology(
        &prior,
        current,
        &deltas,
        &LanguageCode::new("eng").expect("valid language"),
        MultilingualPolicy::ProcessAll,
    )
    .expect("compatible language declarations")
    else {
        panic!("removing the filler must invalidate prior morphology");
    };
    let reply = AdmittedUdResponse::try_from(UdResponse {
        sentences: vec![l2::pipeline_tests::ud_sentence(
            "1 hello hello NOUN _ 0 root\n2 . . PUNCT _ 1 punct",
        )],
    })
    .expect("one model sentence");
    let (written, _) = pending
        .inject(
            &parser,
            vec![reply],
            TokenizationMode::Preserve,
            &MwtDict::default(),
        )
        .expect("pending source and reply admit writeback");
    let (mut output, reused) = written.into_parts();
    validate_morphosyntax(&mut output);
    assert!(reused.is_none());
    let mor = first_utterance(&output).mor_tier().expect("written %mor");
    assert_eq!(mor.items()[0].main.pos.as_ref(), "intj");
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
    let (chat, injection) = inject_preserve_fixture(languages, main_tier, primary);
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

fn inject_preserve_fixture(
    languages: &str,
    main_tier: &str,
    primary: &str,
) -> (talkbank_model::ChatFile, InjectionResult) {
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
    (chat, injection)
}

/// A special form after a contraction is relabelled at its own chunk.
///
/// `it's` is one `%mor` item of two chunks, so the special form is item 1
/// but chunk 3. The relabel used to pair items with relations by position,
/// so it rewrote chunk 2, the clitic `'s`, from `COP` to `DEP`.
/// Guards: A special form after a contraction rewrites its own relation, preserving COP. A compound placeholder is declined by the relabel stage before either dependent tier is installed.
/// Kind: transcript
/// Not a type: The placeholder's width, grammatical head, and CHAT role depend on the authored model response and source. Admission decides before the writer can change a tier.
/// State: In-memory source and UD responses exercise the production preserve injector.
/// Concurrency: none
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

    let (chat, injection) = inject_preserve_fixture(
        "eng",
        "go gumma@c .",
        "1 go go VERB VerbForm=Inf 0 root
         2-3 xbxxx _ X _ 0 dep
         2 xb xb NOUN Number=Sing 1 obj
         3 xxx xxx NOUN Number=Sing 2 fixed",
    );
    let diagnostics = injection.into_parts().declined;
    let [declined] = diagnostics.as_slice() else {
        panic!("expected one declined utterance, got {diagnostics:?}");
    };
    assert_eq!(declined.cause, DeclineCause::MappingFailed);
    assert!(
        declined.reason.contains("maps to 2 chunks; expected one"),
        "{declined:?}"
    );
    assert!(first_utterance(&chat).mor_tier().is_none());
    assert!(first_utterance(&chat).gra_tier().is_none());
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

/// Guards: A compound language marker keeps its placeholder and produces
/// one unresolved-language finding while neighboring single targets defer
/// with their own source words, positions, and question terminator.
/// Kind: journey
/// Not a type: CHAT marker resolution and model output determine which words
/// can be placed. The test checks the actual written tiers and deferred input.
/// State: One authored multilingual transcript and primary model reply use
/// the production collector and writer in memory.
/// Concurrency: none
#[test]
fn unique_l2_targets_defer_even_when_another_marker_is_unresolved() {
    let (mor, _, injection) = inject_one(
        "eng, spa, fra",
        "hello mundo@s:spa&fra camino@s:spa rue@s:fra ?",
        "1 hello hello INTJ _ 0 root
2 mundo mundo NOUN _ 1 obj
3 camino camino NOUN _ 1 obj
4 rue rue NOUN _ 1 obj
5 ? ? PUNCT _ 1 punct",
    );
    assert_eq!(mor, "%mor:\tintj|hello L2|xxx L2|xxx L2|xxx ?");
    let extraction = injection.into_parts().l2;
    let [finding] = extraction.unaligned() else {
        panic!(
            "one unresolved-language finding: {:?}",
            extraction.unaligned()
        );
    };
    assert_eq!(finding.at_s_words, 1);
    assert!(matches!(
        finding.error,
        l2::L2ExtractError::LanguageUnresolved
    ));

    let deferred: Vec<_> = extraction
        .positions()
        .iter()
        .map(|position| {
            assert!(matches!(
                position.terminator(),
                talkbank_model::Terminator::Question { .. }
            ));
            (
                position.word_idx().as_usize(),
                position.word().as_str(),
                position.target_lang().as_str(),
            )
        })
        .collect();
    assert_eq!(deferred, [(2, "camino", "spa"), (3, "rue", "fra")]);
}
