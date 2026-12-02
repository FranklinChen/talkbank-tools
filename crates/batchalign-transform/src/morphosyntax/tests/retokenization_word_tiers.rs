//! What a `--retokenize` rewrite does to the utterance's other word-aligned
//! tiers: a `%wor` whose words change is removed and align is owed, an
//! authored `%pho` whose words would change refuses the rewrite, and tiers
//! whose words the rewrite leaves alone stay as they were.
//!
//! Every case is an authored Mandarin transcript with a recording header, a
//! timed utterance and a fixed UD double standing in for the model, so the
//! transform runs without Stanza.

use super::*;
use talkbank_model::WriteChat;

// Test state retokenize-word-tiers: an authored Mandarin transcript with a
// recording header and a timed utterance, and a fixed UD double standing in
// for the model; everything is parsed, injected and reparsed in memory.
// Test concurrency retokenize-word-tiers: none; each test builds and owns its
// own document, and nothing outside the process is touched.

/// The bullet delimiter CHAT writes around a time span.
const BULLET: char = '\u{15}';

/// The model's analysis of `我想吃苹果 .`: four words and the terminator.
const SPLIT: &str = "1 我 我 PRON _ 3 nsubj
    2 想 想 AUX _ 3 aux
    3 吃 吃 VERB _ 0 root
    4 苹果 苹果 NOUN _ 3 obj
    5 . . PUNCT _ 3 punct";

/// A one-utterance Mandarin transcript with a recording, whose utterance is
/// `main` followed by the dependent tier lines in `tiers`.
fn timed_document(main: &str, tiers: &[&str]) -> String {
    let mut source = String::from(
        "@UTF8\n@Begin\n@Languages:\tzho\n@Participants:\tCHI Target_Child\n\
         @ID:\tzho|test|CHI||female|||Target_Child|||\n@Media:\tretok, audio\n",
    );
    source.push_str(&format!("*CHI:\t{main}\n"));
    for tier in tiers {
        source.push_str(tier);
        source.push('\n');
    }
    source.push_str("@End\n");
    source
}

/// Admit `source` as valid CHAT with its tiers aligned, then inject `rows`
/// as the model's analysis in retokenize mode.
fn retokenize(source: &str, rows: &str) -> (ChatFile, Result<InjectionResult, InjectionError>) {
    let parser = TreeSitterParser::new().expect("parser");
    let mut chat = crate::parse_and_validate_with_parser(
        &parser,
        source,
        talkbank_model::ParseValidateOptions::default().with_alignment(),
    )
    .expect("the fixture must be valid CHAT with aligned tiers")
    .into_document();
    let language = LanguageCode::new("zho").expect("language");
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
        TokenizationMode::StanzaRetokenize,
        &std::collections::BTreeMap::new(),
    );
    (chat, result)
}

/// The utterance's dependent tier lines, as written.
fn tier_lines(chat: &ChatFile) -> Vec<String> {
    first_utterance(chat)
        .dependent_tiers
        .iter()
        .map(ToString::to_string)
        .collect()
}

/// Guards: the `--retokenize` defect where `我想吃苹果` was rewritten to
///   `我 想 吃 苹果` while its `%wor` kept timing the one old word. The rewrite
///   lands, the `%wor` is removed (no sub-word timing is invented), the
///   utterance bullet is kept, the injection names the utterance as owing
///   align, and the written file is valid CHAT with aligned tiers.
/// Kind: policy
/// Not a type: `AdmittedRewrite` already makes writing new words without
///   applying the `%wor` decision unrepresentable; what no type holds is the
///   decision itself, which compares the `%wor` the old and new main tiers
///   generate, and whether the report carries it out of the batch.
/// State: [retokenize-word-tiers]
/// Concurrency: [retokenize-word-tiers]
#[test]
fn a_rewrite_that_splits_timed_words_removes_wor_and_owes_align() {
    let source = timed_document(
        &format!("我想吃苹果 . {BULLET}0_1200{BULLET}"),
        &[&format!("%wor:\t我想吃苹果 {BULLET}0_1200{BULLET} .")],
    );
    let (chat, result) = retokenize(&source, SPLIT);

    let parts = result.expect("the batch binds").into_parts();
    assert!(parts.declined.is_empty(), "{:?}", parts.declined);
    let [owed] = parts.align_owed.as_slice() else {
        panic!("one utterance owes align: {:?}", parts.align_owed);
    };
    assert_eq!(owed.utterance().raw(), 0);
    let utterance = first_utterance(&chat);
    assert_eq!(
        utterance.main.to_chat_string(),
        format!("*CHI:\t我 想 吃 苹果 . {BULLET}0_1200{BULLET}")
    );
    let tiers = tier_lines(&chat);
    assert!(
        tiers.iter().all(|tier| !tier.starts_with("%wor")),
        "{tiers:?}"
    );
    assert!(
        tiers.iter().any(|tier| tier.starts_with("%mor")),
        "{tiers:?}"
    );
    crate::parse_and_validate_with_parser(
        &TreeSitterParser::new().expect("parser"),
        &chat.unvalidated_text().into_unvalidated_string(),
        talkbank_model::ParseValidateOptions::default().with_alignment(),
    )
    .expect("the rewritten utterance is valid CHAT without its %wor");
}

/// Guards: an authored `%pho` cannot follow a rewrite of the words it
///   transcribes, so the rewrite is refused: the utterance is declined with
///   its own cause and the authored tier named, the document is byte for
///   byte as it was (main tier, `%pho` and `%wor` alike), and nothing is
///   reported owing align.
/// Kind: policy
/// Not a type: which tiers are authored is an exhaustive classification
///   the compiler checks, but whether this rewrite changes the words `%pho`
///   aligns with is a comparison of two main tiers' Pho-domain units, known
///   only once the model's tokens are placed.
/// State: [retokenize-word-tiers]
/// Concurrency: [retokenize-word-tiers]
#[test]
fn an_authored_pho_refuses_a_rewrite_that_changes_its_words() {
    let source = timed_document(
        &format!("我想吃苹果 . {BULLET}0_1200{BULLET}"),
        &[
            "%pho:\twɔɕjɑŋʈʂʰɨpʰiŋkwo",
            &format!("%wor:\t我想吃苹果 {BULLET}0_1200{BULLET} ."),
        ],
    );
    let (chat, result) = retokenize(&source, SPLIT);

    let parts = result.expect("the batch binds").into_parts();
    let [declined] = parts.declined.as_slice() else {
        panic!("one declined utterance: {:?}", parts.declined);
    };
    assert_eq!(declined.cause, DeclineCause::AuthoredTierBlocksRewrite);
    assert_eq!(declined.reason, "authored_tiers=%pho");
    assert!(parts.align_owed.is_empty(), "{:?}", parts.align_owed);
    assert_eq!(chat.unvalidated_text().into_unvalidated_string(), source);
}

/// Guards: a rewrite whose tokens are the transcript's own words changes no
///   word, so the `%wor` and an authored `%pho` both still align and are kept
///   exactly as written, the morphology is installed, and nothing is
///   declined or owed. Without this, every timed or phonologically
///   transcribed utterance would lose its `%wor` or its `%mor` under
///   `--retokenize` even where the model agrees with the transcript.
/// Kind: policy
/// Not a type: the rebuild produces new content values whether or not the
///   tokens differ, so "unchanged" is the comparison of the words each tier
///   aligns with before and after, made per tier at admission.
/// State: [retokenize-word-tiers]
/// Concurrency: [retokenize-word-tiers]
#[test]
fn a_rewrite_that_keeps_the_words_keeps_wor_and_pho() {
    let pho = "%pho:\twɔ ɕjɑŋ ʈʂʰɨ pʰiŋkwo";
    let wor = format!(
        "%wor:\t我 {BULLET}0_300{BULLET} 想 {BULLET}300_600{BULLET} \
         吃 {BULLET}600_900{BULLET} 苹果 {BULLET}900_1200{BULLET} ."
    );
    let source = timed_document(
        &format!("我 想 吃 苹果 . {BULLET}0_1200{BULLET}"),
        &[pho, &wor],
    );
    let (chat, result) = retokenize(&source, SPLIT);

    let parts = result.expect("the batch binds").into_parts();
    assert!(parts.declined.is_empty(), "{:?}", parts.declined);
    assert!(parts.align_owed.is_empty(), "{:?}", parts.align_owed);
    let tiers = tier_lines(&chat);
    assert!(tiers.contains(&pho.to_owned()), "{tiers:?}");
    assert!(tiers.contains(&wor), "{tiers:?}");
    assert!(
        tiers.iter().any(|tier| tier.starts_with("%mor")),
        "{tiers:?}"
    );
}
