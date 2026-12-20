# MeetingMind - Meeting Intelligence

MeetingMind turns meeting recordings into timestamped transcripts, speaker-labelled conversations, summaries, confirmed decisions, and action items with owners and deadlines.

## Team

| Name | Folder | Responsibility |
|---|---|---|
| Taqwa | `Taqwa/` | Audio Processing & Speech-to-Text |
| Farha | `Farha/` | Speaker Diarization |
| Malak | `Malak/` | Text Preprocessing |
| Manna | `Manna/` | Meeting Summarization |
| Hend | `Hend/` | Decision Extraction |
| Fatma | `Fatma/` | Action Items & Deadlines |
| Dina | `Dina/` | Frontend & Backend Integration |

Each person works inside their own folder. Stage outputs that other people consume go in `shared/`. Hand-off rules are in `TEAM_HANDOFF.md`.

## Project Structure

```text
MeetingMind/
├── Taqwa/              speech-to-text (code, tests, data/input, data/output)
├── Farha/              speaker diarization
├── Malak/  Manna/  Hend/  Fatma/  Dina/
├── shared/             outputs passed between stages
│   ├── stage1_transcripts/
│   └── stage2_diarization/
├── docs/
├── pytest.ini          runs the tests of all folders
├── requirements-all.txt
├── README.md  TEAM_HANDOFF.md  TEAM_ROSTER.md
└── .gitignore
```

## Current Dataset Scope

The team's working subset is 20 AMI recordings (parts a-d of five meetings; each part is roughly 15-40 minutes):

- ES2004a-d, ES2014a-d, IS1009a-d, TS3003a-d, TS3007a-d

This is a team-selected working subset. It must not be described as the official AMI 16-meeting evaluation split. The corpus is released under CC BY 4.0; keep the AMI attribution.

## Dataset Download Protocol

Official AMI download page: https://groups.inf.ed.ac.uk/ami/download/

Only Taqwa downloads from AMI (see `docs/WHO_DOWNLOADS_WHAT.md`):
1. Sessions ES2004, ES2014, IS1009, TS3003, TS3007; parts a, b, c, d.
2. Media streams: **Headset mix** only.
3. Annotations: **Manual Annotations v1.6.2** (required for reference text); Automatic v1.5.1 is optional.
4. Do not download videos, lapels, individual headsets or microphone arrays unless the team agrees on a specific experiment.

AMI Manual Annotations are distributed as an NXT archive. Converting them to per-recording reference text is not implemented yet, so do not report WER/DER against a reference until that is done.

## Pipeline Status

| Stage | Folder | Output | Status |
|---|---|---|---|
| Speech-to-text | `Taqwa/` | `shared/stage1_transcripts/` | done for the 20 recordings |
| Speaker diarization | `Farha/` | `shared/stage2_diarization/` | done for the 20 recordings (segment-level, see `Farha/README.md` for limitations) |
| Text preprocessing | `Malak/` | to be agreed | not started |
| Summarization, decisions, action items | `Manna/` `Hend/` `Fatma/` | to be agreed | not started |
| Integration | `Dina/` | - | not started |

## Quick Start (Windows, from the repository root)

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-all.txt      # or only Taqwa\requirements.txt / Farha\requirements.txt
pytest -q                                 # tests of every folder; no audio or model download needed
```

If PowerShell blocks activation: `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`

Then run your own part:
- Speech-to-text: see `Taqwa/README.md`
- Speaker diarization: see `Farha/README.md`

## Git and Dataset Hygiene

- Never commit raw AMI WAV files, extracted annotation archives, processed audio or large generated outputs.
- Keep code, documentation, schemas and small stage outputs in Git. Audio is shared through the team's Drive folder.
- Work on your own branch (for example `farha-diarization`) and open a Pull Request.

## Official References

- AMI download page: https://groups.inf.ed.ac.uk/ami/download/
- AMI corpus homepage: https://groups.inf.ed.ac.uk/ami/corpus/
- Audio signal documentation: https://groups.inf.ed.ac.uk/ami/corpus/signals.shtml
