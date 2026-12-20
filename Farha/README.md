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
python main_diarization.py --num-speakers 4 --force          # redo everything (embeddings are reused from the cache)
python main_diarization.py --summary                         # speaking time per speaker, per meeting
python main_diarization.py --repair                          # fix tiny speakers in existing output (seconds; no audio or model)
```

Embeddings are cached in `Farha/embeddings_cache/` (not committed). Only the first run is slow (about 2 hours for the
20 meetings on CPU); redoing the clustering afterwards takes seconds.

Other options: `--clustering auto|ward|kmeans|average|complete`, `--min-speaker-seconds 15`, `--no-cache`, `--output-dir`.

`--repair` is a fast alternative to re-running everything: speakers with under 15 s of speech are given to the neighbouring
speaker in time. It is cruder than the voice-similarity merge done during a normal run (it uses no embeddings), and it is
marked in the output (`diarization.repaired_without_embeddings`).

## Method
1. For every Whisper segment, a speaker embedding is computed from that segment's audio (segments shorter than 0.8 s are
   skipped; segments longer than 15 s use their centre part).
2. All embeddings of the meeting are L2-normalised and clustered. With `--clustering auto` (default) Ward and k-means are
   both tried and the result whose smallest speaker has the most speech is kept.
3. A cluster with less than 15 s of speech is treated as an outlier cluster, not a person, and is merged into the most
   similar remaining cluster (`--min-speaker-seconds`, 0 turns this off). This is recorded in the output
   (`diarization.tiny_clusters_merged` and `diarization.warnings`), so a meeting can end up with fewer than the requested
   number of speakers.
4. Labels are `SPEAKER_00...`, numbered by first appearance. Segments shorter than 0.8 s copy the previous label.

Output JSON = transcript JSON + `speaker_id` on each segment + a `diarization` block.
`start`, `end`, `text`, `words` are never changed.

## Known limitations (state these in the report)
- One speaker per Whisper segment: a segment containing two speakers gets one label; overlapping speech is not modelled.
- The Headset Mix is a single mixed channel, which makes speaker separation harder than with individual headsets.
- `--num-speakers 4` is an assumption (AMI scenario meetings normally have 4 participants; this can be checked in
  `meetings.xml` inside the Manual Annotations archive). It is a requested number, not a detection result.
- Automatic speaker-count estimation (no `--num-speakers`) is only a heuristic.
- No DER or accuracy is reported: the AMI annotations have not been converted to a reference.
- Speaker IDs are only meaningful inside one meeting (SPEAKER_00 in ES2004a is not the same person as in ES2004b).

## Tests
From the repository root: `pytest -q` (no audio or model download needed).
