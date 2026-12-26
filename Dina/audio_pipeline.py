"""Audio (WAV/MP3) -> transcript with speakers, using Taqwa's and Farha's code.

Run from the repository root:
    py Dina/audio_pipeline.py recording.mp3 2      (2 = number of speakers)
"""
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for folder in ("Taqwa", "Farha"):
    sys.path.insert(0, str(ROOT / folder))


def audio_to_transcript(audio_path, num_speakers=4, engine=None, embedder=None):
    """Return the same JSON structure as shared/stage2_diarization.

    `engine` and `embedder` can be passed in to reuse loaded models (or in tests).
    """
    from audio_processing.pipeline import transcribe_file
    from diarization.pipeline import diarize_meeting

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        stage1 = transcribe_file(audio_path, tmp / "stage1", engine)
        if not stage1["segments"]:
            raise ValueError("No speech was found in the recording.")
        if embedder is None:
            from diarization.embedder import SpeechBrainEmbedder
            cache = Path.home() / ".cache" / "meetingmind" / "ecapa"
            embedder = SpeechBrainEmbedder(savedir=str(cache))
        # Taqwa saves a 16 kHz WAV copy, so MP3 files work with Farha's WAV reader.
        wav = next((tmp / "stage1" / "processed").glob("*.wav"))
        # Farha merges speakers under 15 s, which is too strict for short clips.
        min_seconds = 3.0 if stage1["audio_duration_seconds"] < 300 else 15.0
        result = diarize_meeting(Path(stage1["json_output"]), wav, tmp / "stage2", embedder,
                                 num_speakers=num_speakers, min_speaker_seconds=min_seconds)
        data = json.loads(Path(result["json_file"]).read_text(encoding="utf-8"))
    data.pop("json_output", None)
    data.pop("text_output", None)
    return data


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Usage: py Dina/audio_pipeline.py <audio file> [number of speakers]")
    speakers = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    print("Working... the first run downloads the models and takes longer.")
    data = audio_to_transcript(sys.argv[1], speakers)
    out = Path(f"{data['meeting_id']}_transcript.json").resolve()
    out.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Done. Upload this file in the app:\n{out}")
