use talkbank_model::Location;

use talkbank_model::model::{
    Header, IDHeader, LanguageCodes, Line, ParticipantDetails, ParticipantEntries,
    ParticipantEntry, SpeakerCode,
};

use super::BuildChatError;
use super::TranscriptDescription;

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
            let corpus = if participant.corpus.is_empty() {
                "corpus_name"
            } else {
                participant.corpus.as_str()
            };
            IDHeader::new(lang_code.clone(), participant.id.as_str(), participant.role)
                .with_corpus(corpus)
        })
        .collect()
}
