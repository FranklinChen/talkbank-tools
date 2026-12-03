//! What a transcript says about its own recording.
//!
//! Split out of `media.rs` for the same reason as `extensions`: one
//! concept per file, matching the rest of the module.

/// What a transcript SAYS about its own recording.
///
/// A sum type rather than a bool, because the three cases are three different
/// things for an operator to DO. When resolution fails, the message previously
/// said "Cannot find audio file" for all three, which is only true of one:
///
/// * [`Expected`](Self::Expected): the transcript names a recording and means
///   it. Nothing found means a staging or media-mapping fault, and the roots
///   are what to look at.
/// * [`Absent`](Self::Absent): the transcript declares the recording gone. The
///   pipeline found nothing because there is nothing, which is a fact about the
///   corpus and not a fault of the run.
/// * [`Undeclared`](Self::Undeclared): no `@Media` header at all, so there was
///   never a declared name to look for and stem matching was the only route.
///
/// **Read only AFTER the search has failed, never before it**, and the reason
/// is not the one first written here. That said 2,618 transcripts "declare
/// their media `missing` or `unlinked` while a file of that name is on disk",
/// which conflated the two: `unlinked` never declared anything absent, and
/// measured over the same corpus, ZERO of the 3,018 transcripts declaring
/// `missing` have a recording on disk. Short-circuiting would cost nothing
/// today.
///
/// It stays after the search anyway, because a declaration is a hand-written
/// CLAIM about a file somewhere else, and the run has the actual filesystem in
/// front of it. Trusting the claim over the evidence would make a stale header
/// silently skip a file that can be aligned, and the ordering costs nothing:
/// this is reached only once the search has already failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeclaredMedia {
    /// `@Media: name, audio|video` with no status qualifier.
    Expected,
    /// `@Media: name, audio|video, missing`: the `missing` status, only it.
    /// The message spells it through `MediaStatus::Missing`, the one place
    /// its spelling lives.
    Absent,
    /// No `@Media` header.
    Undeclared,
}

impl DeclaredMedia {
    /// Inspect the already-produced header structure, without a second parse.
    /// This classifies a declaration, not the presence of an actual recording.
    #[must_use]
    pub fn from_document(file: &crate::chat_ops::ChatFile) -> Self {
        use talkbank_model::model::Header;
        file.lines()
            .iter()
            .take_while(|line| line.is_header())
            .filter_map(|line| line.as_header())
            .find_map(|header| match header {
                Header::Media(media) => Some(Self::from_media(media)),
                _ => None,
            })
            .unwrap_or(Self::Undeclared)
    }

    /// ONLY a `missing` status means absent. `unlinked` and `notrans` say the
    /// media exists (`unlinked` is the normal state before `align`, whose
    /// whole point is to create the links that are absent), so telling an
    /// operator such a transcript declares its media absent would be the
    /// reverse of true. Matched exhaustively, so a status added to Chatter
    /// has to be classified here instead of defaulting to "expected".
    ///
    /// The media type is not consulted: Chatter 0.35 has no `missing` media
    /// type, and an admitted document cannot hold an unknown one.
    fn from_media(media: &talkbank_model::model::MediaHeader) -> Self {
        use talkbank_model::model::KnownMediaStatus;
        use talkbank_model::model::header::MediaStatus;
        match media.status.as_ref() {
            Some(MediaStatus::Known(KnownMediaStatus::Missing)) => Self::Absent,
            Some(
                MediaStatus::Known(KnownMediaStatus::Unlinked | KnownMediaStatus::Notrans)
                | MediaStatus::Unsupported(_),
            )
            | None => Self::Expected,
        }
    }
}

#[cfg(test)]
mod declared_media_tests {
    use super::DeclaredMedia;

    /// Guards: each media status of an admitted transcript classifies as its declaration.
    /// Kind: transcript
    /// Not a type: the status spelling in the CHAT bytes decides which
    /// declaration the admitted header carries.
    /// State: One in-memory complete CHAT input per distinct declaration.
    /// Concurrency: The parser reads independently owned input strings.
    #[test]
    fn produced_header_structure_uses_the_same_declaration_policy() {
        for (payload, expected) in [
            ("audio", DeclaredMedia::Expected),
            ("audio, unlinked", DeclaredMedia::Expected),
            ("video, notrans", DeclaredMedia::Expected),
            ("audio, missing", DeclaredMedia::Absent),
        ] {
            let timing = if payload == "audio" {
                " \u{15}0_100\u{15}"
            } else {
                ""
            };
            let source = format!(
                "@UTF8\n@Begin\n@Languages:\teng\n\
@Participants:\tCHI Target_Child\n@ID:\teng|test|CHI|||||Target_Child|||\n\
@Media:\tsample, {payload}\n*CHI:\thello .{timing}\n@End\n"
            );
            let admitted = crate::pipeline::text_infer::admit_retained_text(
                &crate::chat_parser(),
                &source,
                talkbank_model::model::TranscriptName::Anonymous,
            )
            .expect("the declaration fixture is completely valid");
            assert_eq!(DeclaredMedia::from_document(admitted.document()), expected);
        }
    }
}
