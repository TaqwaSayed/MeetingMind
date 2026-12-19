# Who Downloads What

Official AMI download page: https://groups.inf.ed.ac.uk/ami/download/
Corpus homepage: https://groups.inf.ed.ac.uk/ami/corpus/

Rule: **only Taqwa downloads from the AMI website.** Everyone else gets what they need from Git
(code, schemas, small stage outputs) or from the shared Drive folder (audio).

| Name | Downloads from AMI? | What they need | Where it comes from |
|---|---|---|---|
| Taqwa | **Yes** | 20 Headset Mix WAV + Manual Annotations v1.6.2 | AMI download page |
| Farha | No | The same 20 WAV files + `shared/stage1_transcripts/` | Audio from the shared Drive, transcripts from Git |
| Malak | No | `shared/stage2_diarization/` (or stage 1 until it is ready) | Git |
| Manna | No | Malak's cleaned transcripts | Git |
| Hend | No | Malak's cleaned transcripts | Git |
| Fatma | No | Malak's cleaned transcripts | Git |
| Dina | No | Sample outputs of every stage + schemas | Git |

## Taqwa - exact selections on the AMI page

1. Scenario meetings: ES2004, ES2014, IS1009, TS3003, TS3007, parts a, b, c, d (20 recordings).
2. Media streams: **Headset mix** only.
3. Annotations: **Manual Annotations v1.6.2** (required). Automatic v1.5.1 is optional.
4. Download the audio with `python scripts/download_ami.py` from inside the `Taqwa/` folder (files go to `Taqwa/data/input/`).

## Sharing the audio

Do not put WAV files in Git. Share the audio through the team's Drive folder. Whoever receives it puts the files in
`Taqwa/data/input/` of their clone (the diarization code looks there by default).

## Sharing outputs between stages

Small JSON/TXT outputs go in the matching `shared/stageN_...` folder and are committed to Git.
Nobody edits another person's stage folder.
