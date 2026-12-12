# Who Downloads What

Official AMI download page: https://groups.inf.ed.ac.uk/ami/download/
Corpus homepage: https://groups.inf.ed.ac.uk/ami/corpus/

Rule: **only Member 1 downloads from the AMI website.** Everyone else gets what they need from Git
(code, schemas, small samples) or from the output files of the stage before them.

| Member | Name | Downloads from AMI? | What they need | Where it comes from |
|---|---|---|---|---|
| 1 | Taqwa | **Yes** | 20 Headset Mix WAV + Manual Annotations v1.6.2 | AMI download page |
| 2 | Farha | No | The same 20 WAV files (+ Member 1 transcript JSON) | Shared copy from Taqwa (same IDs). Individual Headsets only if the team approves |
| 3 | Malak | No | Raw transcript JSON (speaker-labelled once Member 2 is done) | Member 1/2 outputs |
| 4 | Manna | No | Cleaned transcript JSON | Member 3 output |
| 5 | Hend | No | Cleaned transcript JSON | Member 3 output |
| 6 | Fatma | No | Cleaned transcript JSON | Member 3 output |
| 7 | Dina | No | Sample JSON outputs of every stage + schemas | Git repo / each member's sample output |

## Member 1 - exact selections on the AMI page

1. Scenario meetings: ES2004, ES2014, IS1009, TS3003, TS3007 - tick parts a, b, c, d for each (20 recordings).
2. Media streams: **Headset mix** only. Leave everything else unticked.
3. Annotations: **Manual Annotations v1.6.2** (required). Automatic v1.5.1 is optional.
4. Run the generated `.wget.bat` from inside a `MeetingMind_Dataset` folder, then copy/move the WAVs into `data/input/` of the project.

## Sharing the audio with Farha

Do not put the WAV files in Git. Share them via Google Drive / OneDrive (a shared folder), or Farha
downloads the identical selection above herself if she cannot access it.

## Sharing outputs between stages

Small JSON/TXT outputs may be shared through Git only if the team agrees (e.g. in `samples/`).
Large outputs go in the shared drive. Keep one folder per stage and never overwrite another stage's files.
