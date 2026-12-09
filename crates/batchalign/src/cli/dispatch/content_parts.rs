//! Splitting a content submission so every request body fits the server.
//!
//! A server refuses any request body over its `max_body_bytes_mb`
//! (`RequestBodyLimitLayer`), and a content submission carries every
//! transcript's text in one `POST /jobs`. Before 2026-12-08 a submission
//! over the limit was refused whole, often as a bare transport error because
//! the server closes the connection before the client finishes sending.
//! The server now reports its limit on `/health`, and the client
//! splits the submission into parts that each fit, submitted one after
//! another as separate jobs.
//!
//! ```mermaid
//! flowchart LR
//!     prep[prepare_content_submission] --> sub[ContentSubmission]
//!     health[/health/] --> admit[SameBuildServer::admit]
//!     admit --> limit[RequestBodyLimitMb]
//!     sub --> layout{ContentSubmission::layout}
//!     limit --> layout
//!     layout -->|an input over the limit alone| refuse[refused; nothing submitted]
//!     layout -->|dry run| count[the plan's job count]
//!     layout -->|run| split[ContentSubmission::split]
//!     split --> parts[ContentParts: each body sealed within the limit]
//!     parts --> send[submit_content_part, in order]
//! ```
//!
//! The tricky part is measuring without building every candidate body.
//! Compact JSON is deterministic: an array's bytes are `[`, its elements
//! joined by `,`, and `]`, and an element serializes the same inside the
//! array as alone. So a part's size is the envelope (the submission with
//! both lists empty) plus each element's own size plus one comma between
//! neighbours. Every size is taken by serializing into a byte counter, which
//! allocates nothing; the envelope is the whole submission's size less its
//! elements and commas. The grouping is decided from those numbers alone, by
//! one function that the dry run and the run share, so the plan's job count
//! is the run's.
//!
//! The run then serializes each part once, into a buffer of the predicted
//! size, and seals it only if those exact bytes are within the limit: the
//! check that makes a [`ContentPart`] a proof rests on the bytes sent, not on
//! the arithmetic.

use talkbank_model::model::NonEmptyVec;

use crate::api::{FilePayload, JobSubmission, RequestBodyLimitMb};
use crate::cli::client::JsonBody;
use crate::cli::error::CliError;

/// A submission that sends its inputs as text in the request body, never by
/// path. Minted by `prepare_content_submission`, or from a
/// [`JobSubmission`] that is not in paths mode. Only this is ever split, and
/// a part of a split is the only way content reaches a server.
#[derive(Debug, Clone)]
pub struct ContentSubmission(JobSubmission);

impl TryFrom<JobSubmission> for ContentSubmission {
    type Error = CliError;

    fn try_from(submission: JobSubmission) -> Result<Self, CliError> {
        // The one field that says which way the inputs travel; a paths-mode
        // submission names paths for the server to read.
        match submission.paths_mode {
            false => Ok(Self(submission)),
            true => Err(CliError::InvalidArgument(
                "a paths-mode submission names its inputs by path; it is not content".into(),
            )),
        }
    }
}

impl ContentSubmission {
    /// The submission as it would be sent whole, to read its settings.
    pub fn as_submission(&self) -> &JobSubmission {
        &self.0
    }

    /// How this submission would go to a server accepting at most `limit`:
    /// the parts and their sizes, with no body built.
    ///
    /// Parts are contiguous runs of the inputs in their submitted order
    /// (transcripts, then media names), each as large as fits. An input that
    /// does not fit even alone refuses the whole submission: no part goes
    /// out when another cannot.
    pub fn layout(&self, limit: RequestBodyLimitMb) -> Result<Layout, CliError> {
        let submission = &self.0;
        let files = submission
            .files
            .iter()
            .map(|file| Ok((file.filename.as_ref(), json_len(file)?)))
            .collect::<Result<Vec<_>, CliError>>()?;
        let media_files = submission
            .media_files
            .iter()
            .map(|name| Ok((name.as_str(), json_len(name)?)))
            .collect::<Result<Vec<_>, CliError>>()?;
        // Exact by the determinism above. Were it ever not, the envelope
        // would be misjudged, and `seal` would refuse the over-limit body
        // its arithmetic let through; nothing over the limit is sent.
        let envelope =
            json_len(submission)?.saturating_sub(array_body(&files) + array_body(&media_files));

        let mut packer = Packer::new(envelope, limit);
        for (name, size) in files {
            packer.push(List::Files, name, size)?;
        }
        for (name, size) in media_files {
            packer.push(List::MediaFiles, name, size)?;
        }
        Ok(Layout {
            parts: packer.parts,
            limit,
        })
    }

    /// Split into parts each within `limit`, by [`Self::layout`].
    pub fn split(self, limit: RequestBodyLimitMb) -> Result<ContentParts, CliError> {
        let Layout { parts: shapes, .. } = self.layout(limit)?;
        let mut envelope = self.0;
        let mut files = std::mem::take(&mut envelope.files).into_iter();
        let mut media_files = std::mem::take(&mut envelope.media_files).into_iter();
        // Each shape takes the next run of each list, in order.
        let mut seal_next = |shape: PartShape| {
            seal(
                &envelope,
                files.by_ref().take(shape.files).collect(),
                media_files.by_ref().take(shape.media_files).collect(),
                shape.bytes,
                limit,
            )
        };
        Ok(match shapes.rest() {
            [] => ContentParts::One(seal_next(*shapes.first())?),
            [_, ..] => ContentParts::Split {
                parts: shapes.try_map(seal_next)?,
                limit,
            },
        })
    }
}

/// How a content submission splits against one limit: the size of each part
/// and what it holds, never empty.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Layout {
    parts: NonEmptyVec<PartShape>,
    limit: RequestBodyLimitMb,
}

impl Layout {
    /// How many jobs the submission goes as, at least one.
    pub fn jobs(&self) -> usize {
        self.parts.len()
    }

    /// The limit every part was measured against.
    pub const fn limit(&self) -> RequestBodyLimitMb {
        self.limit
    }
}

/// One part of a layout: how many of each list's inputs it takes, in order,
/// and its body's size.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PartShape {
    files: usize,
    media_files: usize,
    bytes: u64,
}

/// One part of a content submission: its request body, serialized once and
/// within the server's limit. Minted only by [`ContentSubmission::split`],
/// so holding one proves the body fits.
#[derive(Debug)]
pub struct ContentPart {
    body: JsonBody,
    files: usize,
}

impl ContentPart {
    /// The exact bytes to send, given up to the request that sends them.
    pub(crate) fn into_body(self) -> JsonBody {
        self.body
    }

    /// How many files (transcripts and media names) this part carries.
    pub const fn files(&self) -> usize {
        self.files
    }
}

/// A content submission as the requests it is sent in.
#[derive(Debug)]
pub enum ContentParts {
    /// It fits in one request: one job, as an unsplit submission.
    One(ContentPart),
    /// It goes as several jobs, in input order, one after another.
    Split {
        /// The parts, in the order they are sent; more than one.
        parts: NonEmptyVec<ContentPart>,
        /// The server limit every part was sealed within.
        limit: RequestBodyLimitMb,
    },
}

/// Which of the submission's two input arrays an element belongs to; an
/// element is joined by a comma only to a neighbour in the same array.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum List {
    Files,
    MediaFiles,
}

/// The bytes of a JSON array's elements and the commas between them: what
/// the array adds to the body beyond its empty `[]`.
fn array_body(elements: &[(&str, u64)]) -> u64 {
    let commas = elements.len().saturating_sub(1) as u64;
    elements.iter().map(|(_, size)| size).sum::<u64>() + commas
}

/// Parts being filled, the last one open for the next input.
struct Packer {
    envelope: u64,
    limit: RequestBodyLimitMb,
    parts: NonEmptyVec<PartShape>,
}

impl Packer {
    fn new(envelope: u64, limit: RequestBodyLimitMb) -> Self {
        Self {
            envelope,
            limit,
            parts: NonEmptyVec::new(Self::opened(envelope), []),
        }
    }

    fn opened(envelope: u64) -> PartShape {
        PartShape {
            files: 0,
            media_files: 0,
            bytes: envelope,
        }
    }

    /// Add the input `name` of `size` bytes to `list` in the open part, or
    /// to a fresh part when it would take the open one over the limit. An
    /// input that does not fit even in a fresh part is refused, so the part
    /// opened for it always holds it.
    fn push(&mut self, list: List, name: &str, size: u64) -> Result<(), CliError> {
        if self.envelope + size > self.limit.bytes() {
            return Err(CliError::InputOverBodyLimit {
                input: name.to_owned(),
                bytes: self.envelope + size,
                limit: self.limit,
            });
        }
        let open = self.parts.last_mut();
        let held = match list {
            List::Files => &mut open.files,
            List::MediaFiles => &mut open.media_files,
        };
        // A comma joins this element to one already in the same array.
        let joined = size + u64::from(*held > 0);
        if open.bytes + joined <= self.limit.bytes() {
            open.bytes += joined;
            *held += 1;
        } else {
            let mut fresh = Self::opened(self.envelope);
            fresh.bytes += size;
            match list {
                List::Files => fresh.files = 1,
                List::MediaFiles => fresh.media_files = 1,
            }
            self.parts.push(fresh);
        }
        Ok(())
    }
}

/// A byte counter to serialize into: a value's JSON length without the JSON.
/// Six lines of `std::io::Write`, so not worth a dependency.
struct ByteCount(u64);

impl std::io::Write for ByteCount {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0 += bytes.len() as u64;
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// The length of `value` as compact JSON, the form sent on the wire.
fn json_len(value: &impl serde::Serialize) -> Result<u64, CliError> {
    let mut count = ByteCount(0);
    serde_json::to_writer(&mut count, value)?;
    Ok(count.0)
}

/// Serialize one part and seal it: the bytes sent are within the limit.
fn seal(
    envelope: &JobSubmission,
    files: Vec<FilePayload>,
    media_files: Vec<String>,
    predicted: u64,
    limit: RequestBodyLimitMb,
) -> Result<ContentPart, CliError> {
    let count = files.len() + media_files.len();
    let body = JsonBody::encode_sized(
        &JobSubmission {
            files,
            media_files,
            ..envelope.clone()
        },
        predicted,
    )?;
    debug_assert_eq!(body.byte_len(), predicted, "the layout's arithmetic");
    // The proof rests on the bytes, not on the prediction above.
    if body.byte_len() > limit.bytes() {
        return Err(CliError::InvalidArgument(format!(
            "a content part serialized to {} bytes, over the server's limit of {} bytes, \
             though its layout predicted {predicted}; nothing was submitted",
            body.byte_len(),
            limit.bytes()
        )));
    }
    Ok(ContentPart { body, files: count })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{DisplayPath, LanguageCode3, LanguageSpec, NumSpeakers, ReleasedCommand};
    use crate::options::{CommandOptions, MorphotagOptions};

    /// A one-mebibyte limit, so test inputs measured in kilobytes split.
    const ONE_MIB: RequestBodyLimitMb = RequestBodyLimitMb::literal::<1>();

    fn submission(files: &[(&str, usize)], media: &[&str]) -> ContentSubmission {
        ContentSubmission::try_from(JobSubmission {
            command: ReleasedCommand::Morphotag,
            lang: LanguageSpec::Resolved(LanguageCode3::eng()),
            num_speakers: NumSpeakers(1),
            files: files
                .iter()
                .map(|(name, size)| FilePayload {
                    filename: DisplayPath::from(*name),
                    content: "x".repeat(*size),
                })
                .collect(),
            media_files: media.iter().map(|name| (*name).to_owned()).collect(),
            media_mapping: Default::default(),
            media_subdir: Default::default(),
            source_dir: Default::default(),
            options: CommandOptions::Morphotag(MorphotagOptions::default()),
            paths_mode: false,
            source_paths: vec![],
            output_paths: vec![],
            display_names: vec![],
            debug_traces: false,
            before_paths: vec![],
        })
        .unwrap()
    }

    /// The inputs of each request, by name, decoded as the server would.
    fn received(parts: ContentParts) -> Vec<Vec<String>> {
        let parts = match parts {
            ContentParts::One(part) => vec![part],
            ContentParts::Split { parts, .. } => parts.into_iter().collect(),
        };
        parts
            .into_iter()
            .map(|part| {
                let body = part.into_body();
                assert!(body.byte_len() <= ONE_MIB.bytes());
                let sent: JobSubmission = serde_json::from_slice(body.as_bytes()).unwrap();
                sent.files
                    .iter()
                    .map(|file| file.filename.to_string())
                    .chain(sent.media_files)
                    .collect()
            })
            .collect()
    }

    /// Guards: the packing algorithm and its one measurement. Inputs go out
    /// in their submitted order, none lost or repeated, each part as full as
    /// fits and each body within the limit as the server measures it (the
    /// bytes sent are decoded here); the dry run's layout counts the jobs the
    /// run sends; a submission that fits goes as one request, unchanged.
    /// Kind: policy
    /// Not a type: which inputs share a part depends on their sizes, known
    /// only at run time; the type proves each part was sealed within the
    /// limit, not that the grouping is order-preserving and greedy.
    /// State: pure; the submissions are built in memory and nothing is sent.
    /// Concurrency: none; one thread splits and decodes values it owns.
    #[test]
    fn inputs_are_split_in_order_into_full_parts_within_the_limit() {
        // Three 400 KB transcripts and a media name: two transcripts fit in
        // 1 MiB; the third shares a part with the media name.
        let three = submission(
            &[("a.cha", 400_000), ("b.cha", 400_000), ("c.cha", 400_000)],
            &["d.wav"],
        );
        assert_eq!(three.layout(ONE_MIB).unwrap().jobs(), 2);
        assert_eq!(
            received(three.split(ONE_MIB).unwrap()),
            [vec!["a.cha", "b.cha"], vec!["c.cha", "d.wav"]],
        );

        let whole = submission(&[("a.cha", 10), ("b.cha", 10)], &["x.wav"]);
        let ContentParts::One(part) = whole.clone().split(ONE_MIB).unwrap() else {
            panic!("a submission under the limit is one request");
        };
        let sent: JobSubmission = serde_json::from_slice(part.into_body().as_bytes()).unwrap();
        assert_eq!(&sent, whole.as_submission());
    }

    /// Guards: an input too large for the limit even alone refuses the whole
    /// submission and names the input, before any part exists to be sent.
    /// Kind: policy
    /// Not a type: the size of a transcript is a run-time fact about its text.
    /// State: pure; one in-memory submission, nothing sent or written.
    /// Concurrency: none; the refusal is returned on the calling thread.
    #[test]
    fn an_input_over_the_limit_alone_refuses_the_submission() {
        let error = submission(&[("small.cha", 10), ("huge.cha", 2 * 1024 * 1024)], &[])
            .layout(ONE_MIB)
            .unwrap_err();
        let CliError::InputOverBodyLimit { input, limit, .. } = error else {
            panic!("expected InputOverBodyLimit, got {error:?}");
        };
        assert_eq!(input, "huge.cha");
        assert_eq!(limit, ONE_MIB);
    }
}
