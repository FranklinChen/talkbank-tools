//! Parse and validate raw Stanza `doc.to_dict()` output into typed UD structures.
//!
//! After the CHAT divorce, Python workers return Stanza's native `to_dict()`
//! output (a `Vec<Vec<serde_json::Value>>`, one sentence of word dicts per
//! utterance), already repaired at the worker's repair boundary
//! (`RepairedSentence`), with every repair reported beside it. This module
//! parses that raw output into typed UD structures; the admission of each
//! word (`TryFrom<UdWordAnalysis> for UdWord`) refuses a value the worker
//! should have repaired rather than repairing it a second time.
//!
//! Managed replies admit one populated sentence and decode the rows the
//! worker emitted. The offline raw parser also reads native `to_dict()` dumps,
//! where Stanza can omit fields that Python normally supplies before emitting
//! the worker's reply.

use std::borrow::Cow;

use serde::Deserialize;
use serde_json::Value;

use super::{UdResponse, UdSentence, UdWord};

/// One populated UD sentence decoded from a managed worker's analyzed item.
#[derive(Debug)]
pub struct WorkerUdSentence(UdSentence);

/// The worker's analyzed item could not supply one decoded UD sentence.
#[derive(Debug, thiserror::Error)]
pub enum WorkerSentenceRefusal {
    /// The analyzed item's sentence array did not have the promised shape.
    #[error("morphotag: analyzed worker item received {actual} sentences; expected exactly one")]
    SentenceCount {
        /// Number of sentences returned by the worker.
        actual: usize,
    },
    /// The worker reported analysis but supplied no UD rows.
    #[error("morphotag: analyzed worker item supplied an empty sentence")]
    Empty,
    /// A sentence or row failed decoding.
    #[error(transparent)]
    Parse(#[from] StanzaParseError),
}

impl WorkerUdSentence {
    /// Admit the worker's one analyzed sentence without applying the offline
    /// raw Stanza defaults.
    ///
    /// # Errors
    /// Returns a refusal for incorrect cardinality, an empty sentence, or a
    /// row that fails decoding.
    pub fn parse(raw: &[Value]) -> Result<Self, WorkerSentenceRefusal> {
        let [sentence] = raw else {
            return Err(WorkerSentenceRefusal::SentenceCount { actual: raw.len() });
        };
        let rows = sentence
            .as_array()
            .ok_or(StanzaParseError::NotAnArray { sentence_idx: 0 })?;
        if rows.is_empty() {
            return Err(WorkerSentenceRefusal::Empty);
        }
        parse_rows(rows, 0, |word| {
            UdWord::deserialize(normalize_id(word).as_ref())
        })
        .map(Self)
        .map_err(Into::into)
    }

    pub(super) fn into_sentence(self) -> UdSentence {
        self.0
    }
}

/// Parse raw Stanza `doc.to_dict()` output into a [`UdResponse`].
///
/// Stanza's `to_dict()` returns a list of sentences, each a list of word dicts.
/// This function deserializes each word dict into a [`UdWord`], which admits
/// it or refuses it (`UdWordAdmissionError`, surfaced as a word parse error).
///
/// # Errors
///
/// Returns `Err` if a word dict cannot be deserialized into [`UdWord`],
/// including a word the admission refuses.
pub fn parse_raw_stanza_output(
    raw_sentences: &[serde_json::Value],
) -> Result<UdResponse, StanzaParseError> {
    let sentences = raw_sentences
        .iter()
        .enumerate()
        .map(|(sentence_idx, sentence)| {
            let rows = sentence
                .as_array()
                .ok_or(StanzaParseError::NotAnArray { sentence_idx })?;
            parse_rows(rows, sentence_idx, |word| {
                serde_json::from_value(normalize_word_dict(normalize_id(word).into_owned()))
            })
        })
        .collect::<Result<_, _>>()?;
    Ok(UdResponse { sentences })
}

fn parse_rows(
    rows: &[Value],
    sentence_idx: usize,
    decode: impl Fn(&Value) -> Result<UdWord, serde_json::Error>,
) -> Result<UdSentence, StanzaParseError> {
    let words = rows
        .iter()
        .enumerate()
        .map(|(word_idx, row)| {
            decode(row).map_err(|source| StanzaParseError::WordParse {
                sentence_idx,
                word_idx,
                source,
            })
        })
        .collect::<Result<_, _>>()?;
    Ok(UdSentence { words })
}

/// Diagnostic for a single problematic word in raw Stanza output.
#[derive(Debug, Clone)]
pub struct StanzaWordDiagnostic {
    /// Sentence index in the raw output.
    pub sentence_idx: usize,
    /// Word index within the sentence.
    pub word_idx: usize,
    /// The field that has a problem.
    pub field: String,
    /// Human-readable description of the issue.
    pub issue: String,
}

impl std::fmt::Display for StanzaWordDiagnostic {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "sentence {} word {}: field '{}', {}",
            self.sentence_idx, self.word_idx, self.field, self.issue
        )
    }
}

/// Diagnose problems in raw Stanza output without attempting full deserialization.
///
/// Scans each word dict for known issues: missing required fields, null values,
/// `<pad>` sentinels, and type mismatches. Returns a list of diagnostics, one
/// per problem found. An empty list means the output looks structurally valid.
#[must_use]
pub fn diagnose_parse_failure(raw_sentences: &[serde_json::Value]) -> Vec<StanzaWordDiagnostic> {
    let required_string_fields = ["text", "lemma", "upos", "deprel"];
    let mut diagnostics = Vec::new();

    for (si, sent_value) in raw_sentences.iter().enumerate() {
        let Some(words) = sent_value.as_array() else {
            diagnostics.push(StanzaWordDiagnostic {
                sentence_idx: si,
                word_idx: 0,
                field: "sentence".into(),
                issue: "not a JSON array".into(),
            });
            continue;
        };

        for (wi, word) in words.iter().enumerate() {
            let Some(obj) = word.as_object() else {
                diagnostics.push(StanzaWordDiagnostic {
                    sentence_idx: si,
                    word_idx: wi,
                    field: "word".into(),
                    issue: "not a JSON object".into(),
                });
                continue;
            };

            let id_val = obj.get("id");
            let is_range = id_val
                .and_then(|v| v.as_array())
                .is_some_and(|a| a.len() > 1);

            for field in &required_string_fields {
                if is_range {
                    continue;
                }

                match obj.get(*field) {
                    None => {
                        let keys: Vec<&String> = obj.keys().collect();
                        diagnostics.push(StanzaWordDiagnostic {
                            sentence_idx: si,
                            word_idx: wi,
                            field: (*field).into(),
                            issue: format!(
                                "field absent (keys present: {keys:?}). \
                                 Stanza's processor likely failed silently for this token."
                            ),
                        });
                    }
                    Some(v) if v.is_null() => {
                        let text = obj.get("text").and_then(|t| t.as_str()).unwrap_or("?");
                        diagnostics.push(StanzaWordDiagnostic {
                            sentence_idx: si,
                            word_idx: wi,
                            field: (*field).into(),
                            issue: format!(
                                "value is null for word '{text}'. \
                                 Stanza's processor likely failed silently."
                            ),
                        });
                    }
                    Some(v) if !v.is_string() => {
                        diagnostics.push(StanzaWordDiagnostic {
                            sentence_idx: si,
                            word_idx: wi,
                            field: (*field).into(),
                            issue: format!(
                                "expected string, got {}",
                                match v {
                                    serde_json::Value::Number(_) => "number",
                                    serde_json::Value::Bool(_) => "bool",
                                    serde_json::Value::Array(_) => "array",
                                    serde_json::Value::Object(_) => "object",
                                    _ => "unknown",
                                }
                            ),
                        });
                    }
                    _ => {}
                }
            }

            if let Some(deprel) = obj.get("deprel").and_then(|v| v.as_str())
                && deprel.starts_with('<')
                && deprel.ends_with('>')
            {
                diagnostics.push(StanzaWordDiagnostic {
                    sentence_idx: si,
                    word_idx: wi,
                    field: "deprel".into(),
                    issue: format!("pad sentinel value '{deprel}'"),
                });
            }

            match id_val {
                None => {
                    diagnostics.push(StanzaWordDiagnostic {
                        sentence_idx: si,
                        word_idx: wi,
                        field: "id".into(),
                        issue: "field absent".into(),
                    });
                }
                Some(v) if !(v.is_number() || v.is_array()) => {
                    diagnostics.push(StanzaWordDiagnostic {
                        sentence_idx: si,
                        word_idx: wi,
                        field: "id".into(),
                        issue: format!("expected number or array, got {v}"),
                    });
                }
                _ => {}
            }
        }
    }

    diagnostics
}

/// Errors from parsing raw Stanza output.
#[derive(Debug, thiserror::Error)]
pub enum StanzaParseError {
    /// A sentence value was not a JSON array.
    #[error("sentence {sentence_idx} is not a JSON array")]
    NotAnArray {
        /// Index of the sentence in the raw output.
        sentence_idx: usize,
    },
    /// A word dict could not be parsed into [`UdWord`].
    #[error("sentence {sentence_idx} word {word_idx}: {source}")]
    WordParse {
        /// Sentence index.
        sentence_idx: usize,
        /// Word index within the sentence.
        word_idx: usize,
        /// Underlying deserialization error.
        source: serde_json::Error,
    },
}

/// A singleton array is the same word ID as its integer. Only this spelling
/// clones the JSON row on the worker path.
fn normalize_id(value: &Value) -> Cow<'_, Value> {
    if let Some(object) = value.as_object()
        && let Some([id]) = object
            .get("id")
            .and_then(Value::as_array)
            .map(Vec::as_slice)
        && id.is_u64()
    {
        let mut normalized = object.clone();
        normalized.insert("id".to_owned(), id.clone());
        return Cow::Owned(Value::Object(normalized));
    }
    Cow::Borrowed(value)
}

/// Fill fields permitted to be absent in an offline Stanza dump.
fn normalize_word_dict(mut value: Value) -> Value {
    if let Some(obj) = value.as_object_mut() {
        let is_range = obj
            .get("id")
            .is_some_and(|v| v.as_array().is_some_and(|a| a.len() > 1));

        if is_range {
            obj.entry("lemma").or_insert(serde_json::json!(""));
            obj.entry("upos").or_insert(serde_json::json!("X"));
            obj.entry("head").or_insert(serde_json::json!(0));
            obj.entry("deprel").or_insert(serde_json::json!("dep"));
            obj.entry("feats").or_insert(serde_json::json!(""));
        } else {
            let lemma_empty = obj
                .get("lemma")
                .is_none_or(|v| v.is_null() || v.as_str().is_some_and(|s| s.is_empty()));
            if lemma_empty && let Some(text) = obj.get("text").and_then(|v| v.as_str()) {
                obj.insert("lemma".to_string(), serde_json::json!(text));
            }
        }

        for (field, default) in [("upos", "X"), ("deprel", "dep"), ("feats", "")] {
            if obj.get(field).is_some_and(|v| v.is_null()) {
                obj.insert(field.to_string(), serde_json::json!(default));
            }
        }
    }

    value
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::morphosyntax::UdId;
    use serde_json::json;

    #[test]
    fn parse_raw_stanza_single_sentence() {
        let raw = vec![json!([
            {
                "id": [1],
                "text": "hello",
                "lemma": "hello",
                "upos": "INTJ",
                "head": 0,
                "deprel": "root"
            }
        ])];

        let resp = parse_raw_stanza_output(&raw).unwrap();
        assert_eq!(resp.sentences.len(), 1);
        assert_eq!(resp.sentences[0].words.len(), 1);
        assert_eq!(resp.sentences[0].words[0].text, "hello");
        assert_eq!(resp.sentences[0].words[0].id, UdId::Single(1));
    }

    #[test]
    fn parse_raw_stanza_mwt() {
        let raw = vec![json!([
            {
                "id": [1, 2],
                "text": "du",
                "lemma": "",
                "upos": "X",
                "head": 0,
                "deprel": "root"
            },
            {
                "id": [1],
                "text": "de",
                "lemma": "de",
                "upos": "ADP",
                "head": 3,
                "deprel": "case"
            },
            {
                "id": [2],
                "text": "le",
                "lemma": "le",
                "upos": "DET",
                "head": 3,
                "deprel": "det"
            }
        ])];

        let resp = parse_raw_stanza_output(&raw).unwrap();
        assert_eq!(resp.sentences[0].words.len(), 3);
        assert_eq!(resp.sentences[0].words[0].id, UdId::Range(1, 2));
        assert!(resp.sentences[0].words[0].lemma.is_empty());
    }

    #[test]
    fn parse_raw_stanza_mwt_absent_fields() {
        let raw = vec![json!([
            {
                "id": [4, 5],
                "text": "au",
                "start_char": 20,
                "end_char": 22
            },
            {
                "id": [4],
                "text": "à",
                "lemma": "à",
                "upos": "ADP",
                "head": 6,
                "deprel": "case"
            },
            {
                "id": [5],
                "text": "le",
                "lemma": "le",
                "upos": "DET",
                "head": 6,
                "deprel": "det"
            }
        ])];

        let resp = parse_raw_stanza_output(&raw).unwrap();
        assert_eq!(resp.sentences[0].words.len(), 3);
        assert_eq!(resp.sentences[0].words[0].id, UdId::Range(4, 5));
        assert_eq!(resp.sentences[0].words[0].text, "au");
        assert!(resp.sentences[0].words[0].lemma.is_empty());
    }

    /// A padding relation or a punctuation-only lemma the worker did not
    /// repair is refused as that word's parse error, naming the word, rather
    /// than repaired here a second time. (Both used to be rewritten in place.)
    #[test]
    fn parse_raw_stanza_refuses_what_the_worker_should_have_repaired() {
        for (lemma, deprel, expected) in [
            ("hello", "<pad>", "is model padding"),
            (".", "root", "is punctuation only"),
        ] {
            let raw = vec![json!([
                {
                    "id": 1,
                    "text": "hello",
                    "lemma": lemma,
                    "upos": "INTJ",
                    "head": 0,
                    "deprel": deprel
                }
            ])];
            let err = parse_raw_stanza_output(&raw).unwrap_err();
            let message = err.to_string();
            assert!(
                matches!(
                    err,
                    StanzaParseError::WordParse {
                        sentence_idx: 0,
                        word_idx: 0,
                        ..
                    }
                ) && message.contains(expected),
                "{message}"
            );
        }
    }

    /// Guards: The offline decoder uses the surface form when Stanza omits its lemma or supplies null.
    /// Kind: wire
    /// Not a type: Missing and null fields are separate JSON inputs whose compatibility behavior is observed after decoding.
    /// State: Two raw dump rows with the same surface text and different lemma encodings.
    /// Concurrency: Independent local values with no external resources.
    #[test]
    fn parse_raw_stanza_missing_and_null_lemmas_default_to_text() {
        for lemma in [None, Some(Value::Null)] {
            let mut row = json!({
                "id": 1,
                "text": "hello",
                "upos": "INTJ",
                "head": 0,
                "deprel": "root"
            });
            if let Some(lemma) = lemma {
                row["lemma"] = lemma;
            }
            let resp = parse_raw_stanza_output(&[json!([row])]).unwrap();
            assert_eq!(resp.sentences[0].words[0].lemma, "hello");
        }
    }

    #[test]
    fn parse_raw_stanza_null_upos_does_not_crash() {
        let raw = vec![json!([
            {
                "id": 1,
                "text": "xyz",
                "lemma": "xyz",
                "upos": null,
                "head": 0,
                "deprel": "root"
            }
        ])];

        let result = parse_raw_stanza_output(&raw);
        assert!(result.is_ok(), "null upos should not crash: {result:?}");
    }

    #[test]
    fn parse_raw_stanza_not_array() {
        let raw = vec![json!("not an array")];
        let err = parse_raw_stanza_output(&raw).unwrap_err();
        assert!(err.to_string().contains("not a JSON array"));
    }

    #[test]
    fn diagnose_detects_missing_lemma() {
        let raw = vec![json!([
            {
                "id": 1,
                "text": "au",
                "upos": "ADP",
                "head": 0,
                "deprel": "root"
            }
        ])];
        let diags = diagnose_parse_failure(&raw);
        assert!(!diags.is_empty());
        assert!(
            diags
                .iter()
                .any(|d| d.field == "lemma" && d.issue.contains("absent"))
        );
    }

    #[test]
    fn diagnose_detects_null_lemma() {
        let raw = vec![json!([
            {
                "id": 1,
                "text": "au",
                "lemma": null,
                "upos": "ADP",
                "head": 0,
                "deprel": "root"
            }
        ])];
        let diags = diagnose_parse_failure(&raw);
        assert!(!diags.is_empty());
        assert!(
            diags
                .iter()
                .any(|d| d.field == "lemma" && d.issue.contains("null"))
        );
    }

    #[test]
    fn diagnose_detects_pad_deprel() {
        let raw = vec![json!([
            {
                "id": 1,
                "text": "hello",
                "lemma": "hello",
                "upos": "INTJ",
                "head": 0,
                "deprel": "<pad>"
            }
        ])];
        let diags = diagnose_parse_failure(&raw);
        assert!(
            diags
                .iter()
                .any(|d| d.field == "deprel" && d.issue.contains("pad"))
        );
    }

    #[test]
    fn diagnose_clean_output_produces_no_diagnostics() {
        let raw = vec![json!([
            {
                "id": 1,
                "text": "hello",
                "lemma": "hello",
                "upos": "INTJ",
                "head": 0,
                "deprel": "root"
            }
        ])];
        let diags = diagnose_parse_failure(&raw);
        assert!(
            diags.is_empty(),
            "Clean output should produce no diagnostics: {diags:?}"
        );
    }

    #[test]
    fn diagnose_skips_lemma_for_range_tokens() {
        let raw = vec![json!([
            {
                "id": [1, 2],
                "text": "du",
                "upos": "X",
                "head": 0,
                "deprel": "root"
            }
        ])];
        let diags = diagnose_parse_failure(&raw);
        assert!(
            !diags.iter().any(|d| d.field == "lemma"),
            "Range token should not be flagged for missing lemma: {diags:?}"
        );
    }
}
