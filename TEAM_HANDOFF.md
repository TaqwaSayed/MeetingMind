# MeetingMind Team Handoff

## Team Roster

| Member | Name | Responsibility | Main Output |
|---|---|---|---|
| 1 | Taqwa | Audio Processing & Speech-to-Text | Timestamped transcript JSON/TXT + batch report |
| 2 | Farha | Speaker Diarization | Speaker-labelled transcript JSON |
| 3 | Malak | Text Preprocessing | Cleaned and segmented transcript |
| 4 | Manna | Meeting Summarization | Summary and key topics |
| 5 | Hend | Decision Extraction | Confirmed decisions with evidence |
| 6 | Fatma | Action Items & Deadlines | Tasks, owners, deadlines, unresolved fields |
| 7 | Dina | Frontend & Backend Integration | Integrated application and end-to-end tests |

## Agreed Dataset IDs

ES2004a-d, ES2014a-d, IS1009a-d, TS3003a-d, and TS3007a-d.

This is the team's 20-recording working subset, not the official AMI 16-meeting evaluation split.

## Dataset Download Responsibilities

- Taqwa downloads the 20 Headset Mix WAV files and the Manual Annotations archive once.
- Farha uses the same audio files. She should not download a duplicate copy. Separate Individual Headsets are an optional extra only if her diarization method requires them and the team approves the added size.
- Malak, Manna, Hend, and Fatma work from pipeline outputs and do not need raw AMI audio downloads.
- Dina integrates using agreed sample JSON outputs and does not need a separate raw audio download.

Official download page: https://groups.inf.ed.ac.uk/ami/download/

## Shared Segment Contract

```json
{
  "start": 0.0,
  "end": 2.5,
  "text": "Recognized speech goes here.",
  "words": [
    {
      "start": 0.1,
      "end": 0.8,
      "text": "Recognized"
    }
  ]
}
```

Member 2 may add `speaker_id`. The original `start`, `end`, and `text` fields must remain unchanged.

## Integration Rules

- Keep one output JSON per meeting recording.
- Preserve `meeting_id` across all stages.
- Never overwrite raw Member 1 transcripts.
- Store each stage's output in a separate folder.
- Use the same meeting IDs and timestamps throughout the pipeline.
- Do not commit AMI recordings or large outputs to GitHub.
