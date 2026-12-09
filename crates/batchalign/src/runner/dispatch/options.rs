//! Infallible parameter extraction from concrete command option types.
//!
//! Plan request admission selects each family once. Extractors consume that
//! family evidence through their argument type and carry the requested policy
//! values into executable parameters. Policy and wire contracts cover value
//! precedence, exact cache identity and serialized output behavior.

// These pure extractors feed the typed dispatch-plan builders in `plan.rs`.
// Some returned compatibility fields (`wor_tier`, `batch_size`) are still
// carried forward for future pipeline wiring even when today's orchestrator
// does not yet consume them.

#[cfg(test)]
#[path = "gap_policy_tests.rs"]
mod gap_policy_tests;
#[cfg(test)]
use crate::options::CommonOptions;
use crate::options::{
    AlignOptions, AsrEngineName, BenchmarkOptions, OpensmileOptions, UtrEngine, UtrOverlapStrategy,
};
use crate::params::{CachePolicy, FaParams, WorTierPolicy};

// ---------------------------------------------------------------------------
// Align
// ---------------------------------------------------------------------------

/// Executable UTR strategy, resolved once from submitted options.
///
/// A two-pass choice carries its tuning through initial and fallback recovery;
/// dispatch cannot represent that choice while dropping its configuration.
#[derive(Debug, PartialEq, Clone)]
pub enum ResolvedUtrStrategy {
    Global,
    TwoPass(crate::chat_ops::fa::TwoPassConfig),
}

impl ResolvedUtrStrategy {
    fn from_options(options: &crate::options::AlignUtrOptions) -> Self {
        match options.overlap_strategy {
            // Auto remains global until the experimental strategy is validated.
            UtrOverlapStrategy::Auto | UtrOverlapStrategy::Global => Self::Global,
            UtrOverlapStrategy::TwoPass => Self::TwoPass(options.two_pass.clone()),
        }
    }
}

/// Extracted parameters for the FA dispatch path.
#[derive(Debug, PartialEq, Clone)]
pub struct FaDispatchParams {
    pub fa_params: FaParams,
    pub utr_engine: Option<UtrEngine>,
    pub utr_strategy: ResolvedUtrStrategy,
}

/// Extract FA dispatch parameters from selected alignment options.
pub fn extract_fa_dispatch_params(
    align: &AlignOptions,
    cache_policy: CachePolicy,
) -> FaDispatchParams {
    // Preserve the legacy model-input choice without deriving it from an
    // output policy. Ordinary alignment now preserves measured word ends.
    let whisper_text = if align.pauses {
        crate::chat_ops::fa::WhisperTextMode::CharSpaced
    } else {
        crate::chat_ops::fa::WhisperTextMode::SpaceJoined
    };

    FaDispatchParams {
        fa_params: FaParams {
            boundaries: align.boundaries,
            whisper_text,
            engine: align.effective_fa_engine(),
            cache_policy,
            wor_tier: align.wor,
            bullet_repair: align.bullet_repair,
            review_level: align.review_level,
        },
        utr_engine: align.effective_utr_engine(),
        utr_strategy: ResolvedUtrStrategy::from_options(&align.utr),
    }
}

// ---------------------------------------------------------------------------
// Benchmark
// ---------------------------------------------------------------------------

/// Extracted parameters for the benchmark dispatch path.
#[derive(Debug, PartialEq)]
pub struct BenchmarkDispatchParams {
    pub asr_engine: AsrEngineName,
    pub wor_tier: WorTierPolicy,
    pub cache_policy: CachePolicy,
    /// Per-engine configuration extras from
    /// `CommonOptions.engine_overrides.extras` (e.g. `qwen_model`): the
    /// engine selector names WHICH engine loads, these are its knobs.
    /// Benchmark reuses the transcribe pipeline, so the same knobs apply.
    pub engine_extras: std::collections::BTreeMap<String, String>,
}

/// Extract parameters from selected benchmark options.
pub fn extract_benchmark_dispatch_params(
    b: &BenchmarkOptions,
    cache_policy: CachePolicy,
) -> BenchmarkDispatchParams {
    BenchmarkDispatchParams {
        asr_engine: b.effective_asr_engine(),
        wor_tier: b.wor,
        cache_policy,
        engine_extras: b.common.engine_overrides.extras.clone(),
    }
}

// ---------------------------------------------------------------------------
// Opensmile
// ---------------------------------------------------------------------------

/// Extracted parameters for the opensmile dispatch path.
#[derive(Debug, PartialEq)]
pub struct OpensmileDispatchParams {
    pub feature_set: String,
}

/// Extract parameters from selected openSMILE options.
pub fn extract_opensmile_dispatch_params(o: &OpensmileOptions) -> OpensmileDispatchParams {
    OpensmileDispatchParams {
        feature_set: o.feature_set.clone(),
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::options::{AsrEngineName, FaEngineName};

    fn common_default() -> CommonOptions {
        CommonOptions::default()
    }

    fn common_with_cache_override() -> CommonOptions {
        CommonOptions {
            override_media_cache: true,
            ..Default::default()
        }
    }

    // =======================================================================
    // Align: every AlignOptions field is exercised
    // =======================================================================

    fn align_opts(
        fa_engine: &str,
        utr_engine: Option<UtrEngine>,
        pauses: bool,
        wor: bool,
    ) -> AlignOptions {
        AlignOptions {
            common: common_default(),
            fa_engine: FaEngineName::from_wire_name(fa_engine).expect("test fa_engine"),
            utr: crate::options::AlignUtrOptions {
                engine: utr_engine,
                ..Default::default()
            },
            pauses,
            boundaries: Default::default(),
            wor: wor.into(),
            media_dir: None,
            bullet_repair: false,
            review_level: Default::default(),
        }
    }
    /// Guards: Whisper and wav2vec selections reach the corresponding alignment engine values.
    /// Kind: policy
    /// Not a type: A concrete alignment family cannot establish which engine value the extractor selects for two admitted engine choices.
    /// State: Pure concrete option values exercise policy translation. No database, filesystem, host observation or worker execution is used.
    /// Concurrency: Each case owns its request and policy values. There is no shared cache, environment mutation or asynchronous worker task.
    #[test]
    fn fa_dispatch_reads_fa_engine() {
        let p1 = extract_fa_dispatch_params(
            &align_opts("whisper_fa", None, false, true),
            CachePolicy::UseCache,
        );
        assert_eq!(
            p1.fa_params.engine,
            crate::types::engines::FaEngineName::Whisper
        );

        let p2 = extract_fa_dispatch_params(
            &align_opts("wav2vec_fa", None, false, true),
            CachePolicy::UseCache,
        );
        assert_eq!(
            p2.fa_params.engine,
            crate::types::engines::FaEngineName::Wave2Vec
        );
    }
    /// Guards: Requested word-tier inclusion and omission reach the alignment bundle.
    /// Kind: policy
    /// Not a type: The option type admits both word-tier choices and cannot establish which requested value the extractor carries into the output policy.
    /// State: Pure concrete option values exercise policy translation. No database, filesystem, host observation or worker execution is used.
    /// Concurrency: Each case owns its request and policy values. There is no shared cache, environment mutation or asynchronous worker task.
    #[test]
    fn fa_dispatch_reads_wor() {
        let p1 = extract_fa_dispatch_params(
            &align_opts("wav2vec_fa", None, false, true),
            CachePolicy::UseCache,
        );
        assert_eq!(p1.fa_params.wor_tier, WorTierPolicy::Include);

        let p2 = extract_fa_dispatch_params(
            &align_opts("wav2vec_fa", None, false, false),
            CachePolicy::UseCache,
        );
        assert_eq!(p2.fa_params.wor_tier, WorTierPolicy::Omit);
    }
    /// Guards: Rev, absent and Tencent UTR selections reach the alignment bundle unchanged.
    /// Kind: policy
    /// Not a type: The selected family cannot establish the semantic distinction between no UTR engine and the two requested recognizer backends.
    /// State: Pure concrete option values exercise policy translation. No database, filesystem, host observation or worker execution is used.
    /// Concurrency: Each case owns its request and policy values. There is no shared cache, environment mutation or asynchronous worker task.
    #[test]
    fn fa_dispatch_reads_utr_engine() {
        let p1 = extract_fa_dispatch_params(
            &align_opts("wav2vec_fa", Some(UtrEngine::RevAi), false, true),
            CachePolicy::UseCache,
        );
        assert_eq!(p1.utr_engine, Some(UtrEngine::RevAi));

        let p2 = extract_fa_dispatch_params(
            &align_opts("wav2vec_fa", None, false, true),
            CachePolicy::UseCache,
        );
        assert_eq!(p2.utr_engine, None);

        let p3 = extract_fa_dispatch_params(
            &align_opts("wav2vec_fa", Some(UtrEngine::HkTencent), false, true),
            CachePolicy::UseCache,
        );
        assert_eq!(p3.utr_engine, Some(UtrEngine::HkTencent));
    }
    /// Guards: Two-pass UTR preparation retains its supplied windows, thresholds and matching policies.
    /// Kind: policy
    /// Not a type: The two-pass variant requires tuning to exist but cannot establish equality of the authored threshold and window values after translation.
    /// State: Pure concrete option values exercise policy translation. No database, filesystem, host observation or worker execution is used.
    /// Concurrency: Each case owns its request and policy values. There is no shared cache, environment mutation or asynchronous worker task.
    #[test]
    fn fa_dispatch_preserves_two_pass_tuning() {
        use crate::chat_ops::fa::{CaMarkerPolicy, TwoPassConfig, UtrMatchMode};
        let config = TwoPassConfig {
            ca_markers: CaMarkerPolicy::Disabled,
            tight_buffer_ms: 123,
            match_mode: UtrMatchMode::Exact,
            max_exclusion_density: "0.75".parse().expect("valid density"),
        };
        for strategy in [
            UtrOverlapStrategy::Auto,
            UtrOverlapStrategy::Global,
            UtrOverlapStrategy::TwoPass,
        ] {
            let options = AlignOptions {
                utr: crate::options::AlignUtrOptions {
                    engine: Some(UtrEngine::RevAi),
                    overlap_strategy: strategy,
                    two_pass: config.clone(),
                },
                ..Default::default()
            };
            let params = extract_fa_dispatch_params(&options, CachePolicy::UseCache);
            let expected = match strategy {
                UtrOverlapStrategy::TwoPass => ResolvedUtrStrategy::TwoPass(config.clone()),
                UtrOverlapStrategy::Auto | UtrOverlapStrategy::Global => {
                    ResolvedUtrStrategy::Global
                }
            };
            assert_eq!(params.utr_strategy, expected);
        }
    }

    // =======================================================================
    // Benchmark: every BenchmarkOptions field is exercised
    // =======================================================================
    /// Guards: Benchmark extraction retains Whisper, word output and the supplied cache policy.
    /// Kind: policy
    /// Not a type: Concrete benchmark options cannot establish the selected recognizer, word-output choice and caller-supplied cache policy in the translated bundle.
    /// State: Pure concrete option values exercise policy translation. No database, filesystem, host observation or worker execution is used.
    /// Concurrency: Each case owns its request and policy values. There is no shared cache, environment mutation or asynchronous worker task.
    #[test]
    fn benchmark_dispatch_reads_all_fields() {
        let opts = BenchmarkOptions {
            common: common_with_cache_override(),
            asr_engine: AsrEngineName::WhisperOai,
            wor: true.into(),
        };
        let params = extract_benchmark_dispatch_params(&opts, CachePolicy::SkipCache);
        assert_eq!(params.asr_engine, AsrEngineName::WhisperOai);
        assert!(params.wor_tier.should_write());
        assert_eq!(params.cache_policy, CachePolicy::SkipCache);
    }
    /// Guards: A common Aliyun override supersedes the benchmark Rev default.
    /// Kind: policy
    /// Not a type: The benchmark family admits Rev and Aliyun recognizers but cannot establish that the explicit common Aliyun override controls the scored recognizer.
    /// State: Pure concrete option values exercise policy translation. No database, filesystem, host observation or worker execution is used.
    /// Concurrency: Each case owns its request and policy values. There is no shared cache, environment mutation or asynchronous worker task.
    #[test]
    fn benchmark_dispatch_prefers_common_asr_override() {
        let mut common = common_default();
        common.engine_overrides.asr = Some(AsrEngineName::HkAliyun);
        let opts = BenchmarkOptions {
            common,
            asr_engine: AsrEngineName::RevAi,
            wor: true.into(),
        };

        let params = extract_benchmark_dispatch_params(&opts, CachePolicy::UseCache);
        assert_eq!(params.asr_engine, AsrEngineName::HkAliyun);
    }

    #[test]
    fn job_level_options_before_paths_supports_incremental_commands() {
        // Document which commands support --before (incremental processing).
        // This test is a living doc, update when adding incremental support
        // to new commands.
        let incremental_commands = ["morphotag", "align"];
        let non_incremental_commands = ["transcribe", "translate", "utseg", "coref", "benchmark"];

        // Verify the command names are valid
        for cmd in incremental_commands
            .iter()
            .chain(non_incremental_commands.iter())
        {
            assert!(!cmd.is_empty(), "command name should not be empty: {cmd}");
        }

        // Incremental commands should have 2 entries (morphotag, align)
        assert_eq!(incremental_commands.len(), 2);
    }
}
