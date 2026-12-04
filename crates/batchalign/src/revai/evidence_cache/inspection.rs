//! Read-only replay inspection. No prepared media, inference capability,
//! writable cache backend or schema migration enters this module.

use super::*;
use crate::api::{AsrLanguageRequest, LanguageSpec};
use sqlx::{ConnectOptions, Connection, Row, SqliteConnection};

/// A request identity validated against this build, not authority to upload.
pub(super) struct AdmittedRevReplayRequest {
    pub(super) key: CacheKey,
    pub(super) language: RevLanguage,
}

#[derive(Deserialize)]
struct RetainedRequestTrace {
    trace_schema_version: u32,
    source_media_blake3: String,
    provider_media_blake3: String,
    preparation_recipe: String,
    upload_file_name: String,
    upload_mime: String,
    upload_metadata: String,
    requested_language: String,
    #[serde(deserialize_with = "required_speaker_field")]
    expected_speakers: Option<u32>,
    request_policy_revision: String,
    model_revision: String,
    raw_evidence_key: CacheKey,
}

fn required_speaker_field<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<u32>, D::Error> {
    Option::<u32>::deserialize(deserializer)
}

impl AdmittedRevReplayRequest {
    pub(super) fn from_production(request: &RevAsrEvidenceRequest) -> Self {
        Self {
            key: request.cache_key.clone(),
            language: request.requested_language.clone(),
        }
    }

    /// The same request as it was keyed before 2026-11-03, for reading
    /// evidence stored under that key: the stored envelope's fingerprint is
    /// the legacy key, so that is the key it is validated against. `None`
    /// when the request's key never changed, so no caller can admit a
    /// current-key envelope as legacy evidence.
    pub(super) fn for_legacy_key(request: &RevAsrEvidenceRequest) -> Option<Self> {
        match &request.legacy_key {
            LegacyEvidenceKey::SameAsCurrent => None,
            LegacyEvidenceKey::Distinct(key) => Some(Self {
                key: key.clone(),
                language: request.requested_language.clone(),
            }),
        }
    }

    fn from_trace(bytes: &[u8]) -> Result<Self, RevAsrEvidenceCacheError> {
        let trace: RetainedRequestTrace = serde_json::from_slice(bytes)?;
        let refuse = |reason: &str| RevAsrEvidenceCacheError::InvalidRequest(reason.to_owned());
        let valid_digest = |digest: &str| {
            digest.len() == 64
                && digest
                    .bytes()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        };
        // The retained presentation must be one this build produces: the
        // container named by the upload file name decides the recipe, type
        // and name, and the trace must agree with all of them. A trace that
        // declared a WAV as `audio/mpeg` (every non-MPEG upload before
        // 2026-11-03) is a presentation no longer sent, so its evidence is
        // not this build's identity and is refused rather than replayed.
        let presentation = trace
            .upload_file_name
            .strip_prefix("provider-media.")
            .and_then(ProviderMediaContainer::from_upload_extension)
            // The metadata label is cut from the digest, so the digest must
            // be whole before a presentation is built from it.
            .filter(|_| valid_digest(&trace.provider_media_blake3))
            .map(|container| {
                RevProviderPresentation::for_container(
                    container,
                    RevProviderMediaDigest(trace.provider_media_blake3.clone()),
                )
            });
        let Some(presentation) = presentation else {
            return Err(refuse(
                "retained presentation is incompatible with this build",
            ));
        };
        if trace.trace_schema_version != REV_ASR_TRACE_SCHEMA_VERSION
            || !valid_digest(&trace.source_media_blake3)
            || trace.source_media_blake3 != trace.provider_media_blake3
            || serde_json::to_value(&trace.preparation_recipe)?
                != serde_json::to_value(presentation.preparation_recipe)?
            || trace.upload_mime != presentation.upload_mime
            || trace.upload_metadata != presentation.upload_metadata
            || trace.request_policy_revision != REV_ASR_REQUEST_POLICY_REVISION
            || trace.model_revision != RevAsrModelRevision::current().as_str()
            || trace.expected_speakers == Some(0)
        {
            return Err(refuse(
                "retained presentation is incompatible with this build",
            ));
        }
        let spec: LanguageSpec =
            serde_json::from_value(serde_json::Value::String(trace.requested_language.clone()))
                .map_err(|_| refuse("invalid retained language"))?;
        let language_request = AsrLanguageRequest::try_from(&spec)
            .map_err(|_| refuse("retained language is not an ASR request"))?;
        let language = RevLanguage::admit(&language_request)
            .map_err(|_| refuse("unsupported retained Rev language"))?;
        if language.to_string() != trace.requested_language {
            return Err(refuse("retained language is not canonical"));
        }
        let revision = RevAsrModelRevision::current();
        let material = RevAsrEvidenceKeyMaterial {
            domain: "rev_asr_evidence",
            request_identity_revision: REV_ASR_REQUEST_IDENTITY_REVISION,
            provider_presentation: &presentation,
            requested_language: language.to_string(),
            expected_speakers: trace.expected_speakers,
            request_policy_revision: REV_ASR_REQUEST_POLICY_REVISION,
            model_revision: revision.as_str(),
        };
        let key = CacheKey::from_content(&serde_json::to_string(&material)?);
        if key != trace.raw_evidence_key {
            return Err(refuse(
                "retained raw key does not match the current request fingerprint",
            ));
        }
        Ok(Self { key, language })
    }
}

#[derive(Debug, Serialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum InspectedEvidence {
    Missing,
    NamespaceMismatch { recorded: String, expected: String },
    Refused { reason: String },
    Replayable { fidelity: RevTranscriptFidelity },
    DerivedReplayable,
}

#[derive(Debug, Serialize)]
pub struct RevCacheInspection {
    raw_evidence_key: String,
    raw: InspectedEvidence,
    derived_utr: Option<UtrCacheInspection>,
    /// Retained trace compatibility is not a fresh media-content attestation.
    recording_bytes_revalidated: bool,
}

impl RevCacheInspection {
    pub(crate) const fn raw_is_replayable(&self) -> bool {
        matches!(self.raw, InspectedEvidence::Replayable { .. })
    }
}

/// What a derived UTR lookup would find for one recording. It reports the
/// stored row only; it does not replay or re-verify a recognition.
#[derive(Debug, Serialize)]
pub struct UtrCacheInspection {
    /// The key a run reads and writes: from the recording's content identity.
    cache_key: String,
    /// Which key `evidence` describes.
    #[serde(flatten)]
    found_under: InspectedKey,
    namespace: String,
    audio_identity: String,
    evidence: InspectedEvidence,
    recording_bytes_revalidated: bool,
}

/// Which key an inspected UTR row was read from, serialized as a
/// `found_under` tag beside the report's other fields.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "found_under", rename_all = "snake_case")]
pub enum InspectedKey {
    /// The current, content-identity key (`cache_key`).
    Current,
    /// The same request under the recording's pre-2026-12-04
    /// path/mtime/size identity, read because `cache_key` had no row; a run
    /// would carry the row forward.
    Carried { carried_cache_key: String },
}

impl UtrCacheInspection {
    pub(crate) const fn is_replayable(&self) -> bool {
        matches!(self.evidence, InspectedEvidence::DerivedReplayable)
    }
}

async fn inspect_utr_response(
    connection: &mut SqliteConnection,
    audio: &Path,
    language: &LanguageCode3,
    engine: &crate::options::UtrEngine,
) -> Result<UtrCacheInspection, crate::cli::error::CliError> {
    use crate::cli::error::CliError;
    if !tokio::fs::metadata(audio).await?.is_file() {
        return Err(CliError::InvalidArgument(
            "UTR audio path must identify a regular file".into(),
        ));
    }
    // The identity the runner keys this recording's rows by, read the same way.
    let identity = crate::chat_ops::fa::RecordingIdentity::inspect(audio).await;
    if let crate::chat_ops::fa::RecordingIdentityView::Unidentified(why) = identity.view() {
        return Err(CliError::InvalidArgument(why.to_string()));
    }
    // Read from the account's settings the way the server reads them, so the
    // namespace inspected is the one this account's runs write under.
    let tencent = crate::model_manifest::TencentEngineSetting::from_account();
    let models = crate::model_manifest::utr_pinned_models(engine, language, &tencent)
        .map_err(|error| CliError::InvalidArgument(error.to_string()))?;
    let crate::cache::UtrAsrCacheEligibility::Pinned(namespace) =
        crate::cache::UtrAsrCacheNamespace::for_pinned_plan(
            engine,
            &models,
            // The language a UTR pass requests recognition in.
            &crate::transcribe::SingleAsrLanguage::One(language.clone()),
        )
        .map_err(|error| CliError::InvalidArgument(error.to_string()))?
    else {
        return Err(CliError::InvalidArgument(
            "floating UTR model plan cannot admit a cache row".into(),
        ));
    };
    let key = identity.utr_whole_key(engine, language);
    let (found_under, evidence) = peek_utr_response(connection, &key, &namespace).await?;
    Ok(UtrCacheInspection {
        cache_key: key.current().to_string(),
        found_under,
        namespace: namespace.namespace().to_owned(),
        audio_identity: identity.recording_id().to_string(),
        evidence,
        recording_bytes_revalidated: false,
    })
}

/// What a run's read of one UTR response would find, read only: the row
/// under the current key, then, only when it has none, the same request
/// under the recording's earlier identity, as the run reads them. Takes no
/// lease, carries no row forward and writes nothing.
///
/// Shared by `cache inspect-utr` and the paid-work pre-pass, so the count a
/// job announces and the report an operator reads cannot disagree about
/// what is stored. A row is [`InspectedEvidence::DerivedReplayable`] only
/// if it is in `namespace` and parses as the response a run replays.
pub(crate) async fn peek_utr_response(
    connection: &mut SqliteConnection,
    key: &crate::chat_ops::fa::RecordingKey,
    namespace: &crate::cache::UtrAsrCacheNamespace,
) -> Result<(InspectedKey, InspectedEvidence), sqlx::Error> {
    let task = crate::chat_ops::CacheTaskName::UtrAsr.as_str();
    let current = read_row(connection, key.current(), task, namespace.namespace()).await?;
    let (found_under, row) = match (current, key.carried()) {
        (Err(InspectedEvidence::Missing), Some(carried)) => (
            InspectedKey::Carried {
                carried_cache_key: carried.stored().to_string(),
            },
            read_row(connection, carried.stored(), task, namespace.namespace()).await?,
        ),
        (current, _) => (InspectedKey::Current, current),
    };
    let evidence = match row {
        Err(status) => status,
        Ok(value) => match serde_json::from_value::<crate::transcribe::AsrResponse>(value) {
            Ok(_) => InspectedEvidence::DerivedReplayable,
            Err(error) => InspectedEvidence::Refused {
                reason: error.to_string(),
            },
        },
    };
    Ok((found_under, evidence))
}

/// Open a cache database for reading only. A missing file is an error, never
/// a new empty database: a reader must not create the store it inspects.
pub(crate) async fn open_read_only_cache(db: &Path) -> Result<SqliteConnection, sqlx::Error> {
    sqlx::sqlite::SqliteConnectOptions::new()
        .filename(db)
        .read_only(true)
        .create_if_missing(false)
        .connect()
        .await
}

/// Inspect derived UTR evidence independently: no raw trace need exist when
/// production can already replay a compatible derived response.
pub async fn inspect_retained_utr_cache(
    audio: &Path,
    db: &Path,
    language: &str,
    engine: &crate::options::UtrEngine,
) -> Result<UtrCacheInspection, crate::cli::error::CliError> {
    use crate::cli::error::CliError;
    let language: LanguageSpec =
        serde_json::from_value(serde_json::Value::String(language.to_owned()))
            .map_err(|error| CliError::InvalidArgument(error.to_string()))?;
    let LanguageSpec::Resolved(language) = language else {
        return Err(CliError::InvalidArgument(
            "UTR inspection requires one explicit language".into(),
        ));
    };
    let mut connection = open_read_only_cache(db).await?;
    let report = inspect_utr_response(&mut connection, audio, &language, engine).await?;
    connection.close().await?;
    Ok(report)
}

async fn read_row(
    connection: &mut SqliteConnection,
    key: &CacheKey,
    task: &str,
    namespace: &str,
) -> Result<Result<serde_json::Value, InspectedEvidence>, sqlx::Error> {
    let row =
        sqlx::query("SELECT data, engine_version FROM cache_entries WHERE key = ? AND task = ?")
            .bind(key.as_str())
            .bind(task)
            .fetch_optional(connection)
            .await?;
    let Some(row) = row else {
        return Ok(Err(InspectedEvidence::Missing));
    };
    let recorded: String = row.try_get("engine_version")?;
    if recorded != namespace {
        return Ok(Err(InspectedEvidence::NamespaceMismatch {
            recorded,
            expected: namespace.to_owned(),
        }));
    }
    let bytes: String = row.try_get("data")?;
    Ok(
        serde_json::from_str(&bytes).map_err(|error| InspectedEvidence::Refused {
            reason: error.to_string(),
        }),
    )
}

/// Read a retained trace and existing cache only. An optional audio path is
/// inspected for filesystem metadata, never read/hashed or decoded. Its content
/// binding to the trace remains an external provenance requirement.
pub async fn inspect_retained_rev_cache(
    trace: &Path,
    db: &Path,
    utr_audio: Option<&Path>,
) -> Result<RevCacheInspection, crate::cli::error::CliError> {
    use crate::cli::error::CliError;
    let request = AdmittedRevReplayRequest::from_trace(&std::fs::read(trace)?)
        .map_err(|error| CliError::InvalidArgument(error.to_string()))?;
    let mut connection = open_read_only_cache(db).await?;
    let raw = match read_row(
        &mut connection,
        &request.key,
        crate::chat_ops::CacheTaskName::RevAsrEvidence.as_str(),
        RevAsrModelRevision::current().as_str(),
    )
    .await?
    {
        Err(status) => status,
        Ok(value) => match StoredRevAsrEvidence::decode_for_replay(value, &request) {
            Ok(evidence) => InspectedEvidence::Replayable {
                fidelity: evidence.transcript_evidence().fidelity(),
            },
            Err(error) => InspectedEvidence::Refused {
                reason: error.to_string(),
            },
        },
    };
    let derived_utr = if let Some(audio) = utr_audio {
        let AsrLanguageRequest::One(language) = request.language.request() else {
            return Err(CliError::InvalidArgument(
                "UTR inspection requires one explicit language".into(),
            ));
        };
        Some(
            inspect_utr_response(
                &mut connection,
                audio,
                &language,
                &crate::options::UtrEngine::RevAi,
            )
            .await?,
        )
    } else {
        None
    };
    connection.close().await?;
    Ok(RevCacheInspection {
        raw_evidence_key: request.key.to_string(),
        raw,
        derived_utr,
        recording_bytes_revalidated: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};

    async fn fixture(root: &Path) -> (RevAsrEvidenceRequest, PathBuf, PathBuf) {
        let audio = root.join("audio.wav");
        crate::media::probe::fixtures::write_pcm_wav(&audio, 0);
        let request = RevAsrEvidenceRequest::from_audio(
            &audio,
            &RevLanguage::admit(&AsrLanguageRequest::One(LanguageCode3::eng())).unwrap(),
            crate::transcribe::SpeakerCount::Known(std::num::NonZeroU8::MIN),
            &RevAsrModelRevision::current(),
        )
        .await
        .unwrap();
        let mut trace = serde_json::to_value(request.trace_seed()).unwrap();
        trace["cache_outcome"] = json!("inferred_not_found");
        trace["transcript_fidelity"] = json!("exact_provider_json");
        trace["projection_revision"] = json!("rev-transcript-to-utr-asr-response-v1");
        let trace_path = root.join("trace.json");
        std::fs::write(&trace_path, serde_json::to_vec(&trace).unwrap()).unwrap();
        (request, trace_path, audio)
    }

    async fn database(path: &Path, request: &RevAsrEvidenceRequest, namespace: &str, value: Value) {
        let mut db = sqlx::sqlite::SqliteConnectOptions::new()
            .filename(path)
            .create_if_missing(true)
            .connect()
            .await
            .unwrap();
        sqlx::query(
            "CREATE TABLE cache_entries (key TEXT, task TEXT, data TEXT, engine_version TEXT)",
        )
        .execute(&mut db)
        .await
        .unwrap();
        sqlx::query("INSERT INTO cache_entries VALUES (?, 'rev_asr_evidence', ?, ?)")
            .bind(request.cache_key.as_str())
            .bind(value.to_string())
            .bind(namespace)
            .execute(&mut db)
            .await
            .unwrap();
        db.close().await.unwrap();
    }

    fn envelope(request: &RevAsrEvidenceRequest) -> Value {
        serde_json::to_value(StoredRevAsrEvidence {
            schema_version: REV_ASR_EVIDENCE_STORAGE_SCHEMA_VERSION,
            request_fingerprint: request.cache_key.to_string(),
            evidence: FetchedRevAsrEvidence {
                transcript_evidence: RevTranscriptEvidence::from_provider_json(
                    r#"{"monologues":[],"unknown":"preserved"}"#.into(),
                )
                .unwrap(),
                resolved_language: TranscriptLanguage::One(LanguageCode3::eng()),
            },
        })
        .unwrap()
    }

    /// Guards: Read-only inspection reopens exact cache evidence without the recording and preserves database bytes.
    /// Kind: journey
    /// Not a type: An inspector may open SQLite in a write-capable mode or accidentally demand source media.
    /// State: Private database, serialized trace and absent source make storage and verification effects observable.
    /// Concurrency: Private directory and ordered byte snapshots.
    #[tokio::test]
    async fn retained_cache_inspection_is_read_only_and_media_need_not_exist() {
        let root = tempfile::tempdir().unwrap();
        let (request, trace, audio) = fixture(root.path()).await;
        let db = root.path().join("cache.db");
        database(
            &db,
            &request,
            request.model_revision.as_str(),
            envelope(&request),
        )
        .await;
        let original = std::fs::read(&db).unwrap();
        std::fs::remove_file(audio).unwrap();
        let report = inspect_retained_rev_cache(&trace, &db, None).await.unwrap();
        assert!(report.raw_is_replayable());
        assert_eq!(std::fs::read(&db).unwrap(), original);
        assert_eq!(report.raw_evidence_key, request.cache_key.to_string());
        assert!(!report.recording_bytes_revalidated);
        assert!(report.derived_utr.is_none());
        insta::assert_json_snapshot!(report.raw, @r#"
        {
          "status": "replayable",
          "fidelity": "exact_provider_json"
        }
        "#);
    }

    /// Guards: Incompatible trace bytes are refused before opening or creating the database.
    /// Kind: boundary
    /// Not a type: Operator-supplied trace JSON can name incompatible revisions or missing provenance.
    /// State: Private trace fixtures and absent database witness failure ordering.
    /// Concurrency: Private directory with fixture mutations before each read.
    #[tokio::test]
    async fn retained_cache_inspection_refuses_incompatible_traces_without_opening_database() {
        let root = tempfile::tempdir().unwrap();
        let (_, trace, _) = fixture(root.path()).await;
        let value: Value = serde_json::from_slice(&std::fs::read(trace).unwrap()).unwrap();
        for (field, replacement) in [
            ("trace_schema_version", json!(1)),
            // The fixture is a WAV: the pre-2026-11-03 `audio/mpeg`
            // declaration, and the recipe that went with it, are no longer
            // what this build sends for one.
            ("upload_mime", json!("audio/mpeg")),
            (
                "preparation_recipe",
                json!("source_bytes_legacy_audio_mpeg_v1"),
            ),
            ("upload_file_name", json!("original.wav")),
            ("upload_file_name", json!("provider-media.aiff")),
            ("upload_metadata", json!("other")),
            ("request_policy_revision", json!("old")),
            ("model_revision", json!("other")),
            ("expected_speakers", json!(0)),
            ("expected_speakers", json!(2)),
            ("raw_evidence_key", json!("0".repeat(64))),
            ("source_media_blake3", json!("short")),
            ("requested_language", json!("fra")),
        ] {
            let mut changed = value.clone();
            changed[field] = replacement;
            assert!(
                AdmittedRevReplayRequest::from_trace(&serde_json::to_vec(&changed).unwrap())
                    .is_err(),
                "{field}"
            );
        }
        let mut missing = value;
        missing.as_object_mut().unwrap().remove("expected_speakers");
        assert!(
            AdmittedRevReplayRequest::from_trace(&serde_json::to_vec(&missing).unwrap()).is_err()
        );
    }

    /// Guards: Inspection differentiates missing cache, wrong namespace and corruption without changing the database.
    /// Kind: boundary
    /// Not a type: Retained SQLite state can be absent or incompatible despite valid current request schema.
    /// State: Private database and trace exercise namespace lookup and corrupt payload while checking bytes.
    /// Concurrency: Private directory with state transitions ordered before inspection.
    #[tokio::test]
    async fn retained_cache_inspection_distinguishes_missing_namespace_and_corruption() {
        let root = tempfile::tempdir().unwrap();
        let (request, trace, _) = fixture(root.path()).await;
        let absent = root.path().join("absent.db");
        assert!(
            inspect_retained_rev_cache(&trace, &absent, None)
                .await
                .is_err()
        );
        assert!(!absent.exists());
        for (index, namespace, value) in [
            (0, "old", envelope(&request)),
            (
                1,
                request.model_revision.as_str(),
                json!({"schema_version": 999}),
            ),
            (2, request.model_revision.as_str(), {
                let mut value = envelope(&request);
                value["request_fingerprint"] = json!("0".repeat(64));
                value
            }),
        ] {
            let db = root.path().join(format!("cache{index}.db"));
            database(&db, &request, namespace, value).await;
            let before = std::fs::read(&db).unwrap();
            let report = inspect_retained_rev_cache(&trace, &db, None).await.unwrap();
            assert!(!report.raw_is_replayable());
            assert_eq!(std::fs::read(&db).unwrap(), before);
            if index == 0 {
                assert!(matches!(
                    report.raw,
                    InspectedEvidence::NamespaceMismatch { .. }
                ));
            } else {
                assert!(matches!(report.raw, InspectedEvidence::Refused { .. }));
            }
        }
    }

    /// Guards: Derived UTR metadata can be inspected independently and does not overstate raw or media fidelity.
    /// Kind: contract
    /// Not a type: Optional persisted metadata belongs to a separate namespace and may be independently supplied.
    /// State: Private SQLite and saved trace expose both raw and derived metadata lookups.
    /// Concurrency: Private directory with writes completed before inspection.
    #[tokio::test]
    async fn retained_cache_inspection_keeps_derived_metadata_lookup_separate() {
        let root = tempfile::tempdir().unwrap();
        let (request, trace, audio) = fixture(root.path()).await;
        let db = root.path().join("cache.db");
        database(
            &db,
            &request,
            request.model_revision.as_str(),
            envelope(&request),
        )
        .await;
        let report = inspect_retained_rev_cache(&trace, &db, Some(&audio))
            .await
            .unwrap();
        assert!(matches!(
            report.derived_utr.as_ref().map(|report| &report.evidence),
            Some(InspectedEvidence::Missing)
        ));
        let path = audio.canonicalize().unwrap();
        let metadata = path.metadata().unwrap();
        let mtime = metadata
            .modified()
            .unwrap()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs();
        // Seeded the way a build before 2026-12-04 stored it: under the
        // path/mtime/size identity, which inspection reads as the carried key.
        let identity = crate::chat_ops::fa::MetadataIdentity::for_tests(
            path.to_str().unwrap(),
            mtime,
            metadata.len(),
        );
        let engine = crate::options::UtrEngine::RevAi;
        let models = crate::model_manifest::utr_pinned_models(
            &engine,
            &LanguageCode3::eng(),
            &crate::model_manifest::TencentEngineSetting::Unset,
        )
        .unwrap();
        let crate::cache::UtrAsrCacheEligibility::Pinned(namespace) =
            crate::cache::UtrAsrCacheNamespace::for_pinned_plan(
                &engine,
                &models,
                &crate::transcribe::SingleAsrLanguage::One(LanguageCode3::eng()),
            )
            .unwrap()
        else {
            panic!("pinned Rev model")
        };
        let key = crate::chat_ops::fa::utr_asr_cache_key(identity.audio(), &engine, "eng");
        let mut connection = sqlx::sqlite::SqliteConnectOptions::new()
            .filename(&db)
            .connect()
            .await
            .unwrap();
        sqlx::query("INSERT INTO cache_entries VALUES (?, 'utr_asr', ?, ?)")
            .bind(key.as_str())
            .bind(json!({"tokens": [], "lang": "eng"}).to_string())
            .bind(namespace.namespace())
            .execute(&mut connection)
            .await
            .unwrap();
        connection.close().await.unwrap();
        let before = std::fs::read(&db).unwrap();
        let report = inspect_retained_rev_cache(&trace, &db, Some(&audio))
            .await
            .unwrap();
        assert!(report.raw_is_replayable());
        assert!(matches!(
            report.derived_utr.as_ref().map(|report| &report.evidence),
            Some(InspectedEvidence::DerivedReplayable)
        ));
        assert!(!report.recording_bytes_revalidated);
        assert_eq!(std::fs::read(&db).unwrap(), before);
        let independent = inspect_retained_utr_cache(&audio, &db, "eng", &engine)
            .await
            .unwrap();
        assert!(independent.is_replayable());
        assert_eq!(
            independent.found_under,
            InspectedKey::Carried {
                carried_cache_key: key.to_string()
            }
        );
        assert_eq!(std::fs::read(&db).unwrap(), before);
    }
}
