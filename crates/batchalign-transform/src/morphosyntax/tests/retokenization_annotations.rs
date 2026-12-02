//! Valid-source regression deck for complete scoped contraction expansion.

use super::*;
use talkbank_model::WriteChat;

const CONTRACTION: &str = "1 I I PRON Case=Nom|Person=1 4 nsubj
    2-3 can't _ X _ 0 dep
    2 ca can AUX VerbForm=Fin 4 aux
    3 n't not PART _ 4 advmod
    4 go go VERB VerbForm=Inf 0 root
    5 . . PUNCT _ 4 punct";
const EXCLUDED: &str = "1 I I PRON Case=Nom|Person=1 2 nsubj
    2 go go VERB VerbForm=Inf 0 root
    3 . . PUNCT _ 2 punct";

fn inject_case(
    body: &str,
    rows: &str,
    mode: TokenizationMode,
) -> (ChatFile, Result<InjectionResult, InjectionError>) {
    inject_language_case(body, rows, mode, "eng")
}

fn inject_language_case(
    body: &str,
    rows: &str,
    mode: TokenizationMode,
    language: &str,
) -> (ChatFile, Result<InjectionResult, InjectionError>) {
    let parser = TreeSitterParser::new().expect("parser");
    let source = one_utterance(body).replace("eng", language);
    let mut chat = crate::parse_and_validate_with_parser(
        &parser,
        &source,
        talkbank_model::ParseValidateOptions::default(),
    )
    .expect("the algorithm fixture must be fully valid CHAT")
    .into_document();
    let language = LanguageCode::new(language).expect("language");
    let payloads = collect_payloads(
        &chat,
        &language,
        talkbank_model::DeclaredLanguagesRef::new(std::slice::from_ref(&language))
            .expect("nonempty fixture languages"),
        MultilingualPolicy::ProcessAll,
    );
    let result = inject_results(
        &parser,
        &mut chat,
        payloads.batch_items,
        vec![UdResponse {
            sentences: vec![l2::pipeline_tests::ud_sentence(rows)],
        }],
        &language,
        mode,
        &std::collections::BTreeMap::new(),
    );
    (chat, result)
}

/// Guards: a Spanish multiword token whose components are spelled
///   differently from its surface (`decírmelo` to `decir me lo`) is owned by
///   its explicit UD range, so the expansion replaces the word bare, inside an
///   existing group, under a scoped annotation (which gains a new group) and
///   as a replacement target, and the written file reparses as valid CHAT.
/// Kind: policy
/// Not a type: ownership is read from the model's `1-3` range row and the
///   component spellings are model output; where the expanded tokens sit
///   relative to `[= ...]` and `[: ...]` scopes is a choice about CHAT
///   grouping that only the rewritten main tier shows.
/// State: none; four authored one-utterance transcripts and a fixed UD
///   double, each parsed, injected and reparsed in memory.
/// Concurrency: none; every case owns its own parsed document.
#[test]
fn explicit_mwt_ownership_survives_spelling_changes_and_annotation_scopes() {
    // Controlled UD double, not a captured model response. The paired managed
    // run separately establishes that the model produces this expansion.
    let rows = "1-3 decírmelo _ X _ 0 dep\n1 decir decir VERB VerbForm=Inf 0 root\n2 me yo PRON Case=Dat|Person=1 1 obl:arg\n3 lo él PRON Case=Acc|Person=3 1 obj\n4 . . PUNCT _ 1 punct";
    let cases = [
        ("decírmelo .", "decir me lo ."),
        (
            "decírmelo [= infinitive] .",
            "<decir me lo> [= infinitive] .",
        ),
        (
            "<decírmelo> [= infinitive] .",
            "<decir me lo> [= infinitive] .",
        ),
        (
            "decirlo [: decírmelo] [= infinitive] .",
            "decirlo [: decir me lo] [= infinitive] .",
        ),
    ];
    let mut contracts = Vec::new();
    for (body, expected) in cases {
        let (mut chat, result) =
            inject_language_case(body, rows, TokenizationMode::StanzaRetokenize, "spa");
        result.expect("explicit MWT ownership admits every component");
        validate_morphosyntax(&mut chat);
        let utterance = first_utterance(&chat);
        let expected = parse_chat(&one_utterance(expected));
        assert_eq!(
            utterance.main.to_chat_string(),
            first_utterance(&expected).main.to_chat_string()
        );
        crate::parse_and_validate_with_parser(
            &TreeSitterParser::new().expect("parser"),
            &chat.unvalidated_text().into_unvalidated_string(),
            talkbank_model::ParseValidateOptions::default().with_alignment(),
        )
        .expect("serialized expansion must remain fully valid CHAT");
        contracts.push(utterance.main.to_chat_string());
    }
    insta::assert_debug_snapshot!(contracts, @r###"
    [
        "*CHI:\tdecir me lo .",
        "*CHI:\t<decir me lo> [= infinitive] .",
        "*CHI:\t<decir me lo> [= infinitive] .",
        "*CHI:\tdecirlo [: decir me lo] [= infinitive] .",
    ]
    "###);
}

/// Guards: expanding `can't` to `ca n't` keeps every token and wraps the
///   pair in a group exactly when an annotation scoped the single word,
///   through nested groups, quotation marks and replacements, and the written
///   file reparses as valid CHAT with its alignment checks on.
/// Kind: policy
/// Not a type: which scope an expanded token pair inherits, and when a new
///   `<...>` group is needed for it, is a CHAT grouping rule applied to parsed
///   content; the seven source shapes are the cases that rule distinguishes.
/// State: none; seven authored one-utterance transcripts and the shared
///   `CONTRACTION` UD double, injected and reparsed in memory.
/// Concurrency: none; each source shape is parsed into its own document.
#[test]
fn scoped_expansion_preserves_every_token_and_the_complete_annotation_scope() {
    let cases = [
        ("I can't [= cannot] go .", "I <ca n't> [= cannot] go ."),
        ("<I can't> [= refusal] go .", "<I ca n't> [= refusal] go ."),
        (
            "I <can't [= cannot] go> [= scope] .",
            "I <<ca n't> [= cannot] go> [= scope] .",
        ),
        ("“I can't [= cannot]” go .", "“I <ca n't> [= cannot]” go ."),
        ("I cannot [: can't] go .", "I cannot [: ca n't] go ."),
        (
            "I <cannot [: can't] go> [= scope] .",
            "I <cannot [: ca n't] go> [= scope] .",
        ),
        (
            "I cannot [: can't] [= corrected] go .",
            "I cannot [: ca n't] [= corrected] go .",
        ),
    ];
    let mut contracts = Vec::new();
    for (source, expected) in cases {
        let (mut chat, admitted) =
            inject_case(source, CONTRACTION, TokenizationMode::StanzaRetokenize);
        admitted.expect("the whole expansion must complete");
        validate_morphosyntax(&mut chat);
        let actual = first_utterance(&chat);
        let expected_chat = parse_chat(&one_utterance(expected));
        assert_eq!(
            actual.main.to_chat_string(),
            first_utterance(&expected_chat).main.to_chat_string(),
            "{source}"
        );
        // Serialization/grammar boundary: typed output must also be valid
        // when consumed by another parser, including nested group scopes.
        let parser = TreeSitterParser::new().expect("parser");
        crate::parse_and_validate_with_parser(
            &parser,
            &chat.unvalidated_text().into_unvalidated_string(),
            talkbank_model::ParseValidateOptions::default().with_alignment(),
        )
        .expect("serialized output must be fully valid CHAT");
        contracts.push(actual.main.to_chat_string());
    }
    insta::assert_debug_snapshot!(contracts, @r###"
    [
        "*CHI:\tI <ca n't> [= cannot] go .",
        "*CHI:\t<I ca n't> [= refusal] go .",
        "*CHI:\tI <<ca n't> [= cannot] go> [= scope] .",
        "*CHI:\t“I <ca n't> [= cannot]” go .",
        "*CHI:\tI cannot [: ca n't] go .",
        "*CHI:\tI <cannot [: ca n't] go> [= scope] .",
        "*CHI:\tI cannot [: ca n't] [= corrected] go .",
    ]
    "###);
}

#[test]
fn preserve_mode_does_not_expand_scoped_words_or_replacement_targets() {
    for body in ["I can't [= cannot] go .", "I cannot [: can't] go ."] {
        let (mut chat, admitted) = inject_case(body, CONTRACTION, TokenizationMode::Preserve);
        admitted.expect("preserved contraction");
        validate_morphosyntax(&mut chat);
        let source = parse_chat(&one_utterance(body));
        assert_eq!(
            first_utterance(&chat).main.to_chat_string(),
            first_utterance(&source).main.to_chat_string()
        );
        assert_eq!(
            first_utterance(&chat)
                .mor_tier()
                .expect("MOR")
                .items()
                .len(),
            3
        );
    }
}

#[test]
fn excluded_scoped_words_and_replacements_consume_no_model_positions() {
    for body in ["I can't [e] go .", "I cannot [: can't] [e] go ."] {
        let (mut chat, admitted) = inject_case(body, EXCLUDED, TokenizationMode::StanzaRetokenize);
        admitted.expect("excluded source stays excluded");
        validate_morphosyntax(&mut chat);
        let source = parse_chat(&one_utterance(body));
        assert_eq!(
            first_utterance(&chat).main.to_chat_string(),
            first_utterance(&source).main.to_chat_string()
        );
        assert_eq!(
            first_utterance(&chat)
                .mor_tier()
                .expect("MOR")
                .items()
                .len(),
            2
        );
    }
}

#[test]
fn an_unsafe_expansion_is_declined_without_mutating_the_source_or_claiming_completion() {
    for (body, rows) in [
        ("I can't$n [= cannot] go .", CONTRACTION),
        // Equal cardinality cannot disguise a length-guessed correspondence.
        (
            "I dog [= animal] go .",
            "1 I I PRON _ 3 nsubj\n2 cat cat NOUN _ 3 obj\n3 go go VERB _ 0 root\n4 . . PUNCT _ 3 punct",
        ),
        // Normalized concatenation matches, but a token would cross scope.
        (
            "I can [= ability] not go .",
            "1 I I PRON _ 3 nsubj\n2 cannot can AUX _ 3 aux\n3 go go VERB _ 0 root\n4 . . PUNCT _ 3 punct",
        ),
    ] {
        let source = parse_chat(&one_utterance(body));
        let (chat, injected) = inject_case(body, rows, TokenizationMode::StanzaRetokenize);
        let declined = injected.expect("the batch binds").into_parts().declined;
        assert_eq!(
            declined.len(),
            1,
            "{body}: the unsafe expansion is declined, not completed"
        );
        let actual = first_utterance(&chat);
        assert_eq!(
            actual.main.to_chat_string(),
            first_utterance(&source).main.to_chat_string()
        );
        assert!(actual.mor_tier().is_none());
        assert!(actual.gra_tier().is_none());
    }
}
