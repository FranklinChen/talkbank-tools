use talkbank_model::Location;

use talkbank_model::model::{
    Header, IDHeader, LanguageCodes, Line, ParticipantDetails, ParticipantEntries,
    ParticipantEntry, SpeakerCode,
};

use super::BuildChatError;
use super::TranscriptDescription;

/// What a fresh transcript writes in the `@ID` corpus field.
///
/// Nobody knows, when a recording is transcribed, which corpus the transcript
/// will end up in; the corpus is assigned when the transcript enters one
/// (tb-merge does this for IISRP and MichiganChild donors). CHAT has no way
/// to say "not yet assigned": a blank field is invalid (E514, CHECK error
/// 63), and an invalid generated file would stop every later stage. So the
/// field holds this fixed, recognizable name until the transcript is filed.
/// It names no real corpus and is never a fact about the recording.
const UNASSIGNED_CORPUS: &str = "corpus_name";

pub(super) fn build_header_lines(
    desc: &TranscriptDescription,
) -> Result<Vec<Line>, BuildChatError> {
    let participant_entries = build_participant_entries(desc);
    let id_headers = build_id_headers(desc);
    let mut lines: Vec<Line> = vec![
        Line::header(Location::Unlocated, Header::Utf8),
        Line::header(Location::Unlocated, Header::Begin),
        Line::header(
            Location::Unlocated,
            Header::Languages {
                codes: LanguageCodes::new(desc.langs.all()),
            },
        ),
        Line::header(
            Location::Unlocated,
            Header::Participants {
                entries: ParticipantEntries::new(participant_entries),
            },
        ),
    ];

    for id in id_headers {
        lines.push(Line::header(Location::Unlocated, Header::ID(id)));
    }

    if let Some(media) = &desc.media {
        lines.push(Line::header(
            Location::Unlocated,
            Header::Media(media.header()),
        ));
    }

    Ok(lines)
}

fn build_participant_entries(desc: &TranscriptDescription) -> Vec<ParticipantEntry> {
    desc.participants
        .iter()
        .map(|participant| ParticipantEntry {
            speaker_code: SpeakerCode::new(participant.id.as_str()),
            details: ParticipantDetails::Complete {
                name: participant.name.clone(),
                role: participant.role.into(),
            },
        })
        .collect()
}

fn build_id_headers(desc: &TranscriptDescription) -> Vec<IDHeader> {
    // @ID headers carry the primary language.
    let lang_code = desc.langs.primary();

    desc.participants
        .iter()
        .map(|participant| {
            IDHeader::new(lang_code.clone(), participant.id.as_str(), participant.role)
                .with_corpus(UNASSIGNED_CORPUS)
        })
        .collect()
}
