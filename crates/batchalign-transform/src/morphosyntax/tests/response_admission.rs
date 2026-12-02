//! Valid CHAT controls with adversarial model-protocol doubles, not corpus gold.

use super::*;

const HELLO: &str = "1 hello hello INTJ _ 0 root
    2 . . PUNCT _ 1 punct";

fn response(count: usize) -> UdResponse {
    UdResponse {
        sentences: (0..count)
            .map(|_| l2::pipeline_tests::ud_sentence(HELLO))
            .collect(),
    }
}

fn admitted_chat(parser: &TreeSitterParser, source: &str) -> ChatFile {
    crate::parse_and_validate_with_parser(
        parser,
        source,
        talkbank_model::ParseValidateOptions::default().with_alignment(),
    )
    .expect("every algorithm input must be fully valid CHAT")
    .into_document()
}

fn items(chat: &ChatFile, language: &LanguageCode) -> Vec<CollectedUtterance> {
    collect_payloads(
        chat,
        language,
        talkbank_model::DeclaredLanguagesRef::new(std::slice::from_ref(language))
            .expect("nonempty fixture languages"),
        MultilingualPolicy::ProcessAll,
    )
    .batch_items
}

#[test]
fn response_admission_preserves_the_whole_single_sentence_or_explicit_absence() {
    assert_eq!(AdmittedUdResponse::empty().analysis(), &UdAnalysis::Empty);
    assert_eq!(
        AdmittedUdResponse::try_from(response(0))
            .expect("empty admitted")
            .analysis(),
        &UdAnalysis::Empty
    );
    let raw = response(1);
    let expected = raw.sentences[0].clone();
    let admitted = AdmittedUdResponse::try_from(raw).expect("one sentence admitted");
    assert_eq!(admitted.analysis(), &UdAnalysis::Sentence(expected));
    for count in [2, 3, 8] {
        let error = AdmittedUdResponse::try_from(response(count)).expect_err("no prefix selection");
        assert_eq!(error.actual, count);
    }
}

#[test]
fn response_admission_keeps_wire_deserialization_distinct_from_model_admission() {
    let raw: UdResponse = serde_json::from_str(r#"{"sentences":[{"words":[]},{"words":[]}]}"#)
        .expect("raw wire remains representable for diagnostics");
    assert_eq!(raw.sentences.len(), 2);
    assert_eq!(
        AdmittedUdResponse::try_from(raw)
            .expect_err("unusable analysis")
            .actual,
        2
    );
}

/// Guards: A response batch whose length differs from the payloads is refused as ResponseCount with expected and actual counts, even when each response is itself malformed (two sentences).
/// Kind: policy
/// Not a type: `MatchedMorphosyntaxResponses::new` takes the worker's raw vector, whose length is known only at run time; checking the count before per-response admission is an ordering choice inside that one constructor.
/// State: One validated one-utterance transcript and generated response doubles of length 0 and 2.
/// Concurrency: none
#[test]
fn response_admission_preserves_batch_count_precedence_and_refuses_before_mutation() {
    let parser = TreeSitterParser::new().expect("parser");
    let language = LanguageCode::new("eng").expect("language");
    for count in [0, 2] {
        let mut chat = admitted_chat(&parser, &one_utterance("hello ."));
        let before = chat.unvalidated_text().into_unvalidated_string();
        let payloads = items(&chat, &language);
        let error = inject_results(
            &parser,
            &mut chat,
            payloads,
            (0..count).map(|_| response(2)).collect(),
            &language,
            TokenizationMode::Preserve,
            &MwtDict::default(),
        )
        .expect_err("a mismatched batch is refused independently of its sentences");
        assert!(matches!(error, InjectionError::ResponseCount(error)
            if error.expected == 1 && error.actual == count));
        assert_eq!(chat.unvalidated_text().into_unvalidated_string(), before);
    }
}

/// Guards: An empty model analysis declines an ordinary word with NoAnalysis and leaves it untouched, while an `@o` form still gets its synthesized `on|boom` and stays valid, in both tokenization modes.
/// Kind: policy
/// Not a type: `UdAnalysis::Empty` is an admitted state; what each word category does without an analysis is a per-form choice the injector makes.
/// State: Transcripts parsed and validated in memory; the special-form output is reparsed to prove it is valid.
/// Concurrency: none
#[test]
fn response_admission_empty_analysis_is_not_lexical_completion_but_special_forms_still_complete() {
    let parser = TreeSitterParser::new().expect("parser");
    let language = LanguageCode::new("eng").expect("language");
    for mode in [
        TokenizationMode::Preserve,
        TokenizationMode::StanzaRetokenize,
    ] {
        for (body, special_form) in [("hello .", false), ("boom@o .", true)] {
            let mut chat = admitted_chat(&parser, &one_utterance(body));
            let before = chat.unvalidated_text().into_unvalidated_string();
            let payloads = items(&chat, &language);
            let result = MatchedMorphosyntaxResponses::from_admitted(
                payloads,
                vec![AdmittedUdResponse::empty()],
            )
            .expect("paired empty analysis")
            .inject(&parser, &mut chat, mode, &MwtDict::default());
            let declined = result.expect("the batch binds").into_parts().declined;
            if special_form {
                assert!(
                    declined.is_empty(),
                    "typed onomatopoeia synthesis needs no model"
                );
                assert!(
                    chat.unvalidated_text()
                        .into_unvalidated_string()
                        .contains("on|boom")
                );
                admitted_chat(&parser, &chat.unvalidated_text().into_unvalidated_string());
            } else {
                let [utterance] = declined.as_slice() else {
                    panic!("the analysed utterance is declined: {declined:?}");
                };
                assert_eq!(
                    utterance.cause,
                    crate::morphosyntax::DeclineCause::NoAnalysis
                );
                assert_eq!(
                    chat.unvalidated_text().into_unvalidated_string(),
                    before,
                    "a declined utterance is untouched"
                );
            }
        }
    }
}
