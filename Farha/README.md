# Farha - Speaker Diarization

Run everything in this file from inside the `Farha/` folder (`cd Farha`).
First implementation written by Taqwa; Farha owns this folder from here on.

## Inputs and outputs
- Audio: `../Taqwa/data/input/*.wav` (Headset Mix; get the files from the shared Drive folder)
- Transcripts: `../shared/stage1_transcripts/{meeting_id}.json`
- Output: `../shared/stage2_diarization/{meeting_id}.json` and `.txt`, plus `diarization_report.json`

## Setup

```powershell
pip install -r requirements.txt
```

The first run downloads the public SpeechBrain ECAPA-TDNN model (about 80 MB; no Hugging Face token needed).

## Run

```powershell
python main_diarization.py --only ES2004a --num-speakers 4   # test on one meeting
python main_diarization.py --num-speakers 4                  # all meetings (resumable)
python main_diarization.py --force --only ES2004a            # redo one meeting
```

## Method
For every Whisper segment, a speaker embedding is computed from that segment's audio. All embeddings of the meeting are
clustered (agglomerative, cosine). Labels are `SPEAKER_00...`, numbered by first appearance. Segments shorter than 0.8 s
copy the label of the previous clustered segment.

Output JSON = transcript JSON + `speaker_id` on each segment + a `diarization` block.
`start`, `end`, `text`, `words` are never changed.

## Known limitations (state these in the report)
- One speaker per Whisper segment: a segment containing two speakers gets one label; overlapping speech is not modelled.
- The Headset Mix is a single mixed channel, which makes speaker separation harder than with individual headsets.
- Automatic speaker-count estimation is a heuristic; `--num-speakers` fixes it. AMI scenario meetings normally have 4
  participants, which can be checked in `meetings.xml` inside the Manual Annotations archive.
- No DER or accuracy is reported: the AMI annotations have not been converted to a reference.
- Speaker IDs are only meaningful inside one meeting.

## Tests
From the repository root: `pytest -q` (no audio or model download needed).
