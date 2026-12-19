# Taqwa - Audio Processing & Speech-to-Text

Run everything in this file from inside the `Taqwa/` folder (`cd Taqwa`).

## What it does
- Validates and preprocesses audio (WAV/MP3).
- Runs Faster-Whisper on CPU (INT8 by default).
- Processes all Headset Mix recordings in batch mode and can resume if interrupted (finished recordings are skipped).
- Exports transcript JSON and TXT with timestamps, plus a batch report.

## Setup (Windows)

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The first run downloads the Whisper model, so it needs internet access.

## Download the audio (only Taqwa)

```powershell
python scripts/download_ami.py ES2004a   # test with one file first
python scripts/download_ami.py           # then all 20 files
```

Files go to `data/input/`. Manual Annotations are downloaded from the AMI page as a ZIP and kept outside Git.

## Transcribe

```powershell
python main.py data/input                         # all recordings (resumable)
python main.py data/input/ES2004a.Mix-Headset.wav # one recording
```

Results are written to `data/output/`. Copy the finished `.json`/`.txt` files and `batch_report.json` into
`../shared/stage1_transcripts/` to hand them over.

Evaluate against a matched reference transcript:

```powershell
python main.py data/input/meeting.wav --reference data/input/meeting_reference.txt
```

The reference must correspond to the exact audio. Converting AMI NXT annotations to reference text is not implemented yet.

## Output contract

Each JSON contains `meeting_id` (for example `ES2004a`), `source_file`, `audio_duration_seconds`, `processing_time_seconds`,
`language`, `language_probability`, `model`, `device`, `segments` (`start`, `end`, `text`, `words`) and `transcript`.

## Tests

From the repository root: `pytest -q`
