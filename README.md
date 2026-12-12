# MeetingMind – Meeting Intelligence

MeetingMind turns meeting recordings into timestamped transcripts, speaker-labelled conversations, summaries, confirmed decisions, and action items with owners and deadlines.

## Team Members

| Member | Name | Responsibility |
|---|---|---|
| Member 1 | Taqwa | Audio Processing & Speech-to-Text |
| Member 2 | Farha | Speaker Diarization |
| Member 3 | Malak | Text Preprocessing |
| Member 4 | Manna | Meeting Summarization |
| Member 5 | Hend | Decision Extraction |
| Member 6 | Fatma | Action Items & Deadlines |
| Member 7 | Dina | Frontend & Backend Integration |

## Current Dataset Scope

The team has selected the following 20 one-hour AMI recordings:

- ES2004a, ES2004b, ES2004c, ES2004d
- ES2014a, ES2014b, ES2014c, ES2014d
- IS1009a, IS1009b, IS1009c, IS1009d
- TS3003a, TS3003b, TS3003c, TS3003d
- TS3007a, TS3007b, TS3007c, TS3007d

This is the team's selected working subset. It must not be described as the official AMI 16-meeting evaluation split. The official download page provides the session and stream selector; the exact selected IDs should remain consistent across all members.

## Dataset Download Protocol

Official AMI download page: https://groups.inf.ed.ac.uk/ami/download/

For the current shared baseline:
1. Select sessions ES2004, ES2014, IS1009, TS3003, and TS3007.
2. For each session, select parts a, b, c, and d.
3. Under Audio-related media streams, select **Headset mix** only.
4. Download **AMI Manual Annotations v1.6.2** from the annotations section.
5. The **AMI Automatic Annotations v1.5.1** archive is optional for this project's current pipeline.
6. Do not download videos, lapel streams, individual headsets, or microphone-array streams unless the team agrees to a specific additional experiment.

The Headset mix is one mixed WAV file per meeting. Member 1 owns the initial download and validation. Member 2 should use the same files rather than downloading a duplicate copy. If Member 2's selected diarization approach specifically requires separate microphone channels, the team must agree on that extra download first.

Members 3–7 do not need to download raw AMI audio from the website. See `docs/WHO_DOWNLOADS_WHAT.md`. They consume the outputs produced by earlier stages.

### Important note about annotations

AMI Manual Annotations are distributed separately as an archive in NXT format. The official page states that the archive includes orthographic transcription and other annotations. The current Member 1 code exports timestamped ASR JSON/TXT and computes WER/CER when a correctly matched plain-text reference is supplied. Automatic conversion of AMI NXT annotations into per-recording reference TXT files is not implemented in this starter package; do not claim WER results against an unrelated or automatically generated reference.

## Member Responsibilities and Handoffs

### Member 1 – Taqwa: Audio Processing & Speech-to-Text
- Validate MP3/WAV inputs.
- Preprocess audio for inference.
- Run Faster-Whisper on CPU using INT8 by default.
- Process all agreed Headset Mix recordings in batch mode.
- Export transcript JSON and TXT with timestamps.
- Provide a batch report and pass raw transcript JSON to Member 2.

### Member 2 – Farha: Speaker Diarization
- Detect speakers and assign stable speaker IDs within each meeting.
- Add speaker labels while preserving original timestamps and recognized text.
- Pass speaker-labelled transcripts to Member 3.
- Confirm before requesting separate headset channels.

### Member 3 – Malak: Text Preprocessing
- Clean the transcript while preserving the raw version.
- Tokenize and segment text.
- Remove non-linguistic noise where appropriate.
- Pass cleaned, structured transcripts to Members 4, 5, and 6.

### Member 4 – Manna: Meeting Summarization
- Generate concise, structured summaries.
- Extract key topics.
- Compare at least two summarization approaches.

### Member 5 – Hend: Decision Extraction
- Identify confirmed decisions rather than tentative discussion.
- Preserve evidence and transcript references.
- Classify and present decisions.

### Member 6 – Fatma: Action Items & Deadlines
- Extract tasks, owners, and deadlines.
- Represent missing or uncertain owners/deadlines explicitly.
- Preserve evidence references.

### Member 7 – Dina: Frontend & Backend Integration
- Build the user interface and backend integration.
- Support meeting upload and pipeline execution.
- Display transcript, summary, decisions, and action items.
- Test the complete workflow using agreed sample data.

## Member 1 – Run the Speech-to-Text Module

### Requirements
- Python 3.10 or 3.11 is recommended.
- Internet access is required on the first run to download the Faster-Whisper model.
- CPU mode is configured by default.

### Windows setup

```powershell
py -3.11 -m venv .venv
.venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks virtual-environment activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\\Scripts\\Activate.ps1
```

### Download the audio (Member 1 only)

```powershell
python scripts/download_ami.py ES2004a   # test with one file first
python scripts/download_ami.py           # then all 20 files
```

The files are saved directly into `data/input/`. Manual Annotations are downloaded from the AMI page as a ZIP and kept outside Git.

### Input placement

Copy the downloaded Headset Mix WAV files into `data/input/`. Nested folders are supported.

### Batch processing

```powershell
python main.py data/input
```

### Single-file processing

```powershell
python main.py data/input/meeting.wav
```

### Evaluate with a matched reference transcript

```powershell
python main.py data/input/meeting.wav --reference data/input/meeting_reference.txt
```

The reference transcript must correspond to the exact audio recording and use consistent text normalization.

## Member 1 Output Contract

Each JSON transcript includes:
- `meeting_id`
- `source_file`
- `audio_duration_seconds`
- `language`
- `language_probability`
- `model`
- `device`
- `segments` with `start`, `end`, `text`, and word timestamps when available
- `transcript`

Each source recording receives a JSON and TXT output. A `batch_report.json` records successful and failed files.

Member 2 may add `speaker_id` to each segment but must preserve `start`, `end`, and `text`. Member 3 must preserve the raw transcript and create cleaned outputs separately.

## Project Structure

```text
MeetingMind_Member1/
├── audio_processing/
├── data/
│   ├── input/
│   └── output/
├── docs/
│   ├── AMI_DATASET_DOWNLOAD_GUIDE.md
│   └── WHO_DOWNLOADS_WHAT.md
├── tests/
├── config.py
├── main.py
├── requirements.txt
├── README.md
├── TEAM_HANDOFF.md
└── TEAM_ROSTER.md
```

## Tests

```powershell
pytest -q
```

The unit tests do not require downloaded AMI audio or a model download.

## Git and Dataset Hygiene

- Do not commit raw AMI WAV recordings, extracted annotation archives, processed audio, or large generated outputs to GitHub.
- Keep the dataset locally or in an institution-approved shared storage location.
- Share the official AMI download page and this exact meeting/stream selection with the team.
- Keep code, schemas, documentation, and small synthetic/sample fixtures in Git.
- Preserve AMI attribution and follow the dataset license terms when redistributing data.

## Official References

- AMI download page: https://groups.inf.ed.ac.uk/ami/download/
- AMI corpus homepage: https://groups.inf.ed.ac.uk/ami/corpus/
- Audio signal documentation: https://groups.inf.ed.ac.uk/ami/corpus/signals.shtml
