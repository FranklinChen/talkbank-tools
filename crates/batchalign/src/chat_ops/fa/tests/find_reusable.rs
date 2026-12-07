//! Submitted timing reuse exercises the actual mutation and its retained evidence.

use super::*;

/// Guards: The audio route retains usable submitted tiers before and after the first refusal across two attempts.
/// Kind: transcript
/// Not a type: The input text supplies absent tiers or intervals, lexical drift, short or dominant words and a hull running past the next start. Their policy outcomes depend on the admitted geometry.
/// State: Each authored transcript and declared clock supply one checked source and two pristine attempts, whose retained slots and written output are compared.
/// Concurrency: Cases are independent and need no worker, media file or cache.
#[test]
fn audio_attempts_preserve_admitted_timing_on_both_sides_of_a_refused_tier() {
    let header = "@UTF8\n@Begin\n@Languages:\teng\n@Participants:\tCHI Target_Child\n@ID:\teng|test|CHI|||||Target_Child|||\n";
    let prefix = "*CHI:\tfirst words . \u{15}200_600\u{15}\n%wor:\tfirst \u{15}250_390\u{15} words \u{15}420_550\u{15} .\n";
    let usable = "*CHI:\tdone now . \u{15}3000_3400\u{15}\n%wor:\tdone \u{15}3050_3200\u{15} now \u{15}3250_3400\u{15} .\n";
    let cases = [
        ("missing word tier", "alpha beta", None),
        (
            "missing interval",
            "alpha beta",
            Some("alpha \u{15}1000_1300\u{15} beta"),
        ),
        (
            "same-count lexical drift",
            "alpha beta",
            Some("alpha \u{15}1000_1300\u{15} gamma \u{15}1300_1600\u{15}"),
        ),
        (
            "internal short interval",
            "alpha beta gamma",
            Some(
                "alpha \u{15}1000_1150\u{15} beta \u{15}1150_1155\u{15} gamma \u{15}1155_1300\u{15}",
            ),
        ),
        (
            "short final interval",
            "alpha beta gamma",
            Some(
                "alpha \u{15}1000_1150\u{15} beta \u{15}1150_1300\u{15} gamma \u{15}1300_1305\u{15}",
            ),
        ),
        (
            "dominant first interval",
            "alpha beta gamma",
            Some(
                "alpha \u{15}1000_1600\u{15} beta \u{15}1600_1700\u{15} gamma \u{15}1700_1800\u{15}",
            ),
        ),
        (
            "overruns the next main bullet",
            "alpha beta",
            Some("alpha \u{15}1000_1400\u{15} beta \u{15}1400_3200\u{15}"),
        ),
    ];
    for (reason, main, word_tier) in cases {
        let word_tier = word_tier.map_or_else(String::new, |tier| format!("%wor:\t{tier} .\n"));
        let source = SourceBoundDocument::capture(crate::fixture_edit(&parse_chat(&format!(
            "{header}{prefix}*CHI:\t{main} .\n{word_tier}{usable}@End\n"
        ))));
        let CompleteWorAdmission::NeedsAudio { source, assessment } =
            CompleteWorDocument::admit(source)
        else {
            panic!("the refused tier still needs a recording: {reason}");
        };
        let refused = get_utterance(&source, 1).to_chat_string();
        let recording = coordinates::Recording::of_duration(coordinates::Ms(4_000)).unwrap();
        let (source, withheld_wor) = RecoverySource::freeze(
            source,
            Some(recording),
            &MainBulletAuthority::DeriveFromWords,
        );
        let assessment = assessment.after_clock(withheld_wor);

        for mut attempt in [source.fork_attempt(), source.fork_attempt()] {
            let lines = assessment
                .refresh(&mut attempt)
                .expect("same admitted source");
            let [before, after] = lines.try_into().ok().expect("both usable tiers");
            assert_eq!(
                refused,
                get_utterance(&attempt, 1).to_chat_string(),
                "{reason}"
            );
            for (entry, ordinal, expected) in [
                (
                    before,
                    0,
                    [TimeSpan::new(250, 390), TimeSpan::new(420, 550)],
                ),
                (
                    after,
                    2,
                    [TimeSpan::new(3050, 3200), TimeSpan::new(3250, 3400)],
                ),
            ] {
                let (index, retained) = entry.into_parts();
                assert_eq!(index, UtteranceIdx::new(ordinal), "{reason}");
                let mut written = Vec::new();
                postprocess::collect_word_timings(
                    &get_utterance(&attempt, ordinal).main.content.content,
                    &mut written,
                );
                assert_eq!(written, expected.map(Some), "{reason}");
                let retained: Vec<_> = retained
                    .timings_for_ledger()
                    .map(|timing| {
                        timing.map(|word| {
                            assert!(matches!(
                                word.start_origin,
                                origin::Origin::TranscriptBullet
                            ));
                            assert!(matches!(word.end_origin, origin::Origin::TranscriptBullet));
                            *word
                        })
                    })
                    .collect();
                assert_eq!(retained, written, "{reason}");
            }
        }
    }
}
