//! Reading a `--speaker-roster` file into a typed [`SpeakerRoster`].
//!
//! The file is the lab's knowledge of who speaks in each recording, written
//! down once: a tab-separated table with the header `path<TAB>speakers` and
//! one row per recording, for example (each `<TAB>` one tab character)
//!
//! ```text
//! path<TAB>speakers
//! visit1/child01.wav<TAB>exactly 2
//! visit1/child02.wav<TAB>at least 2
//! ```
//!
//! It is read the way a `--file-list` file is (`cli::resolve`): numbered
//! lines, `#` comments and blank lines skipped, a leading byte-order mark
//! dropped, relative paths resolved against the file's own folder. Each
//! recording is canonicalized and spelled with [`ClientPath::of_local`], the
//! spelling the CLI gives every discovered input in `source_paths`, so a row
//! and its recording carry the same key. Whether the rows and the job's
//! recordings correspond one to one is decided by submission validation,
//! which every route (managed daemon, direct, named server) passes through,
//! so it is decided once.

use std::collections::btree_map::Entry;
use std::path::{Path, PathBuf};

use crate::cli::resolve::FileListLine;
use crate::options::{InvalidRosterSpeakerCount, RosterSpeakerCount, SpeakerRoster};
use batchalign_types::paths::ClientPath;

/// The header the file must start with, column for column.
const HEADER: [&str; 2] = ["path", "speakers"];

/// Why a roster file could not be read. Every variant names the file, and a
/// row's variant its line, so the operator can go straight to it.
#[derive(Debug, thiserror::Error)]
pub enum SpeakerRosterFileError {
    /// The file could not be read.
    #[error("speaker roster {path} cannot be read: {source}")]
    Read {
        /// The roster file.
        path: PathBuf,
        /// Why.
        #[source]
        source: std::io::Error,
    },
    /// The file's text is not a roster.
    #[error("speaker roster {path}: {source}")]
    Text {
        /// The roster file.
        path: PathBuf,
        /// What is wrong with it.
        #[source]
        source: RosterTextError,
    },
    /// A row names a recording that does not exist.
    #[error("speaker roster {path}, line {line}: recording {recording} cannot be opened: {source}")]
    Recording {
        /// The roster file.
        path: PathBuf,
        /// The row's line.
        line: FileListLine,
        /// The recording as resolved against the roster's folder.
        recording: PathBuf,
        /// Why it could not be resolved.
        #[source]
        source: std::io::Error,
    },
    /// Two rows name the same recording (perhaps by different spellings).
    #[error(
        "speaker roster {path}: lines {first_line} and {line} both name {recording}; give each recording one row"
    )]
    Duplicate {
        /// The roster file.
        path: PathBuf,
        /// The earlier row's line.
        first_line: FileListLine,
        /// The later row's line.
        line: FileListLine,
        /// The recording both rows name.
        recording: ClientPath,
    },
    /// The file has a header and no rows.
    #[error("speaker roster {path} has no rows")]
    Empty {
        /// The roster file.
        path: PathBuf,
    },
}

/// One row as written: the recording's path as the file spells it, its
/// count, and its line. Nothing about the filesystem is known yet.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WrittenRosterRow {
    /// The recording's path as written (relative to the roster, or absolute).
    pub recording: String,
    /// Its count.
    pub count: RosterSpeakerCount,
    /// Its line.
    pub line: FileListLine,
}

/// Why a roster's text is not a roster. [`SpeakerRosterFileError`] adds the
/// file's name to each.
#[derive(Debug, thiserror::Error)]
pub enum RosterTextError {
    /// The text has no line that is not a comment, so no header.
    #[error("it is empty; the first line must be the header 'path<TAB>speakers'")]
    NoHeader,
    /// The first line that is not a comment is not `path<TAB>speakers`.
    #[error("line {line} must be the header 'path<TAB>speakers', found {found:?}")]
    Header {
        /// The line.
        line: FileListLine,
        /// Its fields.
        found: Vec<String>,
    },
    /// A row has other than two fields.
    #[error("line {line} has {found} fields; each row is a path and a count, separated by one tab")]
    Width {
        /// The row's line.
        line: FileListLine,
        /// How many fields it has.
        found: usize,
    },
    /// A row's count is not `exactly N` or `at least N`.
    #[error("line {line}: {source}")]
    Count {
        /// The row's line.
        line: FileListLine,
        /// What was wrong with the count.
        #[source]
        source: InvalidRosterSpeakerCount,
    },
}

/// Parse a roster's text into its written rows: the header, every row's
/// width and every count are checked here, with no filesystem access, so
/// what a roster file may say is decided by this function alone. Whether it
/// has any rows is [`SpeakerRoster::new`]'s to decide.
///
/// # Errors
///
/// [`RosterTextError`] for a missing or wrong header, a row that is not two
/// fields, or a count that is not `exactly N` / `at least N`.
pub fn parse_roster_text(text: &str) -> Result<Vec<WrittenRosterRow>, RosterTextError> {
    // Some editors prefix UTF-8 text with a byte-order mark: encoding, not
    // part of the header (as `--file-list` reads it).
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    let mut lines = text
        .lines()
        .enumerate()
        .map(|(index, raw)| (FileListLine::from_index(index), raw))
        .filter(|(_, raw)| {
            let trimmed = raw.trim();
            !trimmed.is_empty() && !trimmed.starts_with('#')
        });
    let (header_line, header) = lines.next().ok_or(RosterTextError::NoHeader)?;
    if header.split('\t').ne(HEADER) {
        return Err(RosterTextError::Header {
            line: header_line,
            found: header.split('\t').map(str::to_owned).collect(),
        });
    }
    lines
        .map(|(line, raw)| {
            let mut fields = raw.split('\t');
            let (Some(recording), Some(count), None) =
                (fields.next(), fields.next(), fields.next())
            else {
                return Err(RosterTextError::Width {
                    line,
                    found: raw.split('\t').count(),
                });
            };
            let count = count
                .parse::<RosterSpeakerCount>()
                .map_err(|source| RosterTextError::Count { line, source })?;
            Ok(WrittenRosterRow {
                recording: recording.to_owned(),
                count,
                line,
            })
        })
        .collect()
}

/// Read one roster file and resolve each row to its recording.
///
/// # Errors
///
/// [`SpeakerRosterFileError`] for an unreadable file, text that
/// [`parse_roster_text`] refuses, a recording that does not exist, two rows
/// for one recording, or no rows.
pub fn read_speaker_roster(path: &Path) -> Result<SpeakerRoster, SpeakerRosterFileError> {
    let text = std::fs::read_to_string(path).map_err(|source| SpeakerRosterFileError::Read {
        path: path.to_owned(),
        source,
    })?;
    let written = parse_roster_text(&text).map_err(|source| SpeakerRosterFileError::Text {
        path: path.to_owned(),
        source,
    })?;
    // Relative rows are read against the roster's folder, never the shell's
    // working directory: the file means the same wherever it is run from.
    let folder = path.parent().unwrap_or_else(|| Path::new(""));
    // Recording -> (its count, the line that gave it).
    let mut rows =
        std::collections::BTreeMap::<ClientPath, (RosterSpeakerCount, FileListLine)>::new();
    for row in written {
        let named = folder.join(&row.recording);
        let canonical =
            std::fs::canonicalize(&named).map_err(|source| SpeakerRosterFileError::Recording {
                path: path.to_owned(),
                line: row.line,
                recording: named,
                source,
            })?;
        match rows.entry(ClientPath::of_local(&canonical)) {
            Entry::Vacant(vacant) => {
                vacant.insert((row.count, row.line));
            }
            Entry::Occupied(occupied) => {
                return Err(SpeakerRosterFileError::Duplicate {
                    path: path.to_owned(),
                    first_line: occupied.get().1,
                    line: row.line,
                    recording: occupied.key().clone(),
                });
            }
        }
    }
    SpeakerRoster::new(
        rows.into_iter()
            .map(|(recording, (count, _))| (recording, count))
            .collect(),
    )
    .map_err(|_| SpeakerRosterFileError::Empty {
        path: path.to_owned(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn exactly(count: u8) -> RosterSpeakerCount {
        RosterSpeakerCount::Exactly {
            count: std::num::NonZeroU8::new(count).expect("a test count is nonzero"),
        }
    }

    fn at_least(count: u8) -> RosterSpeakerCount {
        RosterSpeakerCount::AtLeast {
            count: std::num::NonZeroU8::new(count).expect("a test count is nonzero"),
        }
    }

    /// Guards: A roster's text yields one row per recording line, with comments skipped and each row's file line kept.
    /// Kind: boundary
    /// Not a type: The tab-separated text is written by people outside the program; its shape is only known once read.
    /// State: Pure: parses an in-memory string; no file is read.
    /// Concurrency: None.
    #[test]
    fn a_roster_reads_as_its_rows_with_their_lines() {
        let text = "\u{feff}# speaker roster\n\
                    path\tspeakers\n\
                    # the child and the clinician\n\
                    visit1/a.wav\texactly 2\n\
                    /abs/b.wav\tat least 3\n";
        let rows = parse_roster_text(text).expect("a well-formed roster");
        assert_eq!(
            rows,
            vec![
                WrittenRosterRow {
                    recording: "visit1/a.wav".into(),
                    count: exactly(2),
                    line: FileListLine::from_index(3),
                },
                WrittenRosterRow {
                    recording: "/abs/b.wav".into(),
                    count: at_least(3),
                    line: FileListLine::from_index(4),
                },
            ]
        );
    }

    /// Guards: A roster is refused for a missing or wrong header, a row of the wrong width or an unreadable count, and a roster with no rows cannot be built.
    /// Kind: boundary
    /// Not a type: These are mistakes in text a person wrote; the refusal is where the text becomes a type.
    /// State: Pure: parses in-memory strings.
    /// Concurrency: None.
    #[test]
    fn a_malformed_roster_is_refused_and_says_why() {
        let refused = |text: &str| parse_roster_text(text).expect_err(text).to_string();
        assert!(refused("# only a comment\n").contains("empty"));
        assert!(refused("file\tcount\na.wav\texactly 2\n").contains("line 1 must be the header"));
        assert!(
            refused("path\tspeakers\na.wav\texactly 2\textra\n").contains("line 2 has 3 fields")
        );
        assert!(refused("path\tspeakers\na.wav\n").contains("line 2 has 1 fields"));
        for count in ["2", "exactly 0", "exactly 256", "at most 2", "exactly two"] {
            let message = refused(&format!("path\tspeakers\na.wav\t{count}\n"));
            assert!(message.contains("line 2:"), "{message}");
            assert!(message.contains(count), "{message}");
        }
        assert!(SpeakerRoster::new(std::collections::BTreeMap::new()).is_err());
    }
}
