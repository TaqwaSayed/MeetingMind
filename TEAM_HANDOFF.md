# MeetingMind Team Handoff

## Pipeline

```text
AMI audio -> Taqwa -> Farha -> Malak -> Manna / Hend / Fatma -> Dina
              STT    speakers  cleaning  summary / decisions / actions  app
```

| Name | Folder | Reads | Writes |
|---|---|---|---|
| Taqwa | `Taqwa/` | `Taqwa/data/input/*.wav` | `shared/stage1_transcripts/{meeting_id}.json` + `.txt` |
| Farha | `Farha/` | stage 1 transcripts + audio | `shared/stage2_diarization/{meeting_id}.json` + `.txt` |
| Malak | `Malak/` | stage 2 output | cleaned transcripts (folder to be agreed, e.g. `shared/stage3_cleaned/`) |
| Manna | `Manna/` | Malak's cleaned transcripts | summaries |
| Hend | `Hend/` | Malak's cleaned transcripts | decisions |
| Fatma | `Fatma/` | Malak's cleaned transcripts | action items |
| Dina | `Dina/` | sample outputs of every stage | integrated application |

Output folder names for Malak, Manna, Hend and Fatma are proposals; agree on them as a team before writing files.

## Agreed Dataset IDs

ES2004a-d, ES2014a-d, IS1009a-d, TS3003a-d, and TS3007a-d.

This is the team's 20-recording working subset, not the official AMI 16-meeting evaluation split.

## Dataset Download Responsibilities

- Taqwa downloads the 20 Headset Mix WAV files and the Manual Annotations archive once.
- Farha uses the same audio files (shared via Drive). She should not download a duplicate copy. Separate Individual Headsets are an optional extra only if her method requires them and the team approves the added size.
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

The speaker diarization stage adds `speaker_id` to each segment. The original `start`, `end`, `text` and `words` fields must remain unchanged.

## Notes on `speaker_id`

- Speaker IDs (`SPEAKER_00`, `SPEAKER_01`, ...) are only meaningful inside one meeting.
- A meeting can contain fewer than 4 speaker IDs; see `diarization.warnings` in its JSON.
- Each segment has exactly one speaker. Overlapping speech is not modelled.
- Do not depend on a specific label such as `SPEAKER_00` being the same person across meetings.

## Integration Rules

- Keep one output JSON per meeting recording.
- Preserve `meeting_id` across all stages (for example `ES2004a`).
- Never overwrite another person's outputs, in particular Taqwa's raw transcripts in `shared/stage1_transcripts/`.
- Store each stage's output in a separate folder under `shared/`.
- Use the same meeting IDs and timestamps throughout the pipeline.
- Work on your own Git branch and open a Pull Request; do not push directly to `main`.
- Do not commit AMI recordings or large outputs to GitHub.
