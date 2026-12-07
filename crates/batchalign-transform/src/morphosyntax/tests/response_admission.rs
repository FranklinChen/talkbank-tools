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

/// Guards: Sparse and reordered replies write only their paired utterances in reply order. Duplicate or missing destinations fail before any write.
/// Kind: transcript
/// Not a type: An admitted reply batch still has to bind against the current document's positions. Written tier text and producer order are observable results.
/// State: Authored CHAT, paired replies for the first and last turns, and a shorter current document supply real binding and injection.
/// Concurrency: Every case owns its admitted document and replies.
#[test]
fn sparse_morphology_writeback_binds_all_destinations_before_mutating() {
    let parser = TreeSitterParser::new().expect("parser");
    let language = LanguageCode::new("eng").expect("language");
    let source =
        one_utterance("hello .\n@Comment:\tIntervening note\n*CHI:\thello .\n*CHI:\thello .");

    for order in [[0, 2], [2, 0]] {
        let mut chat = admitted_chat(&parser, &source);
        let payloads = items(&chat, &language);
        let responses = order
            .map(|position| {
                let stem = if position == 0 {
                    "greeting"
                } else {
                    "salutation"
                };
                let sentence = l2::pipeline_tests::ud_sentence(&format!(
                    "1 hello {stem} INTJ _ 0 root\n2 . . PUNCT _ 1 punct"
                ));
                AdmittedUdResponse::try_from(UdResponse {
                    sentences: vec![sentence],
                })
                .unwrap()
                .with_evidence(position)
            })
            .into();
        let result = MatchedMorphosyntaxResponses::from_admitted(
            order
                .iter()
                .map(|&position| payloads[position].clone())
                .collect(),
            responses,
        )
        .unwrap()
        .inject(
            &parser,
            &mut chat,
            TokenizationMode::Preserve,
            &MwtDict::default(),
        )
        .unwrap()
        .into_parts();
        assert!(
            result.declined.is_empty(),
            "both selected analyses were usable"
        );
        assert_eq!(
            result
                .written
                .into_iter()
                .map(|receipt| receipt.into_evidence())
                .collect::<Vec<_>>(),
            order
        );
        let written = chat.unvalidated_text().into_unvalidated_string();
        assert!(
            written.contains("%mor:\tintj|greeting .\n%gra:")
                && written.contains("%mor:\tintj|salutation .\n%gra:"),
            "{written}"
        );
        let reparsed = admitted_chat(&parser, &written);
        assert_eq!(
            reparsed
                .utterances()
                .map(|turn| turn.mor_tier().is_some())
                .collect::<Vec<_>>(),
            [true, false, true]
        );
        assert!(
            written.find("intj|greeting") < written.find("intj|salutation"),
            "{written}"
        );
    }

    let submitted = admitted_chat(&parser, &source);
    let payloads = items(&submitted, &language);
    let shorter = one_utterance("hello .");
    for (target, order) in [
        (source.as_str(), &[0, 0][..]),
        (source.as_str(), &[2, 0, 2][..]),
        (shorter.as_str(), &[0, 2][..]),
    ] {
        let mut chat = admitted_chat(&parser, target);
        let before = chat.unvalidated_text().into_unvalidated_string();
        let expected = payloads[*order.last().unwrap()].line().raw();
        let error = inject_results(
            &parser,
            &mut chat,
            order.iter().map(|&index| payloads[index].clone()).collect(),
            order.iter().map(|_| response(1)).collect(),
            &language,
            TokenizationMode::Preserve,
            &MwtDict::default(),
        )
        .expect_err("the final destination is missing or already claimed");
        assert!(matches!(error, InjectionError::InvalidPosition { index } if index == expected));
        assert_eq!(chat.unvalidated_text().into_unvalidated_string(), before);
    }
}

/// Guards: Batch count mismatches take precedence over malformed replies. With matching counts, a multi-sentence reply is refused before any write.
/// Kind: policy
/// Not a type: `MatchedMorphosyntaxResponses::new` takes the worker's raw vector, whose length is known only at run time; checking the count before per-response admission is an ordering choice inside that one constructor.
/// State: One validated one-utterance transcript and generated response doubles of length 0, 1 and 2.
/// Concurrency: none
#[test]
fn response_admission_preserves_batch_count_precedence_and_refuses_before_mutation() {
    let parser = TreeSitterParser::new().expect("parser");
    let language = LanguageCode::new("eng").expect("language");
    for count in [0, 1, 2] {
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
        .expect_err("the raw batch violates count or sentence admission");
        if count == 1 {
            assert!(
                matches!(error, InjectionError::SentenceCount { index: 0, error }
                if error.actual == 2)
            );
        } else {
            assert!(matches!(error, InjectionError::ResponseCount(error)
                if error.expected == 1 && error.actual == count));
        }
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
                vec![AdmittedUdResponse::try_from(response(0)).unwrap()],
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
