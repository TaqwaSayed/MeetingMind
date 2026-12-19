# shared/

Outputs passed from one stage to the next. One sub-folder per stage, one JSON per meeting named by `meeting_id`.

| Folder | Written by | Content |
|---|---|---|
| `stage1_transcripts/` | Taqwa | timestamped transcript JSON + TXT, `batch_report.json` |
| `stage2_diarization/` | Farha | same JSON with `speaker_id` on each segment, `diarization_report.json` |

Do not edit another person's folder. Do not put audio files here.
