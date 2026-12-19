import json
import time
from pathlib import Path
from audio_processing.audio_loader import validate_audio_file
from audio_processing.audio_preprocessor import preprocess_audio
from audio_processing.transcriber import SpeechToTextEngine
from config import settings


def meeting_id_from_path(path: Path) -> str:
    """AMI files are named ES2004a.Mix-Headset.wav -> meeting id ES2004a."""
    return path.stem.split(".")[0]


def transcribe_file(audio_path: str | Path, output_dir: str | Path | None = None, engine: SpeechToTextEngine | None = None) -> dict:
    started = time.perf_counter()
    source = validate_audio_file(audio_path)
    target_dir = Path(output_dir or settings.output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    prepared_path, duration = preprocess_audio(source, target_dir / "processed")
    speech_engine = engine or SpeechToTextEngine()
    result = speech_engine.transcribe(str(prepared_path))
    processing_time = time.perf_counter() - started
    payload = {
        "meeting_id": meeting_id_from_path(source),
        "source_file": source.name,
        "audio_duration_seconds": round(duration, 3),
        "processing_time_seconds": round(processing_time, 3),
        "language": result["language"],
        "language_probability": result["language_probability"],
        "model": speech_engine.model_size,
        "device": speech_engine.device,
        "segments": result["segments"],
        "transcript": " ".join(segment["text"] for segment in result["segments"]).strip(),
    }
    json_path = target_dir / f"{meeting_id_from_path(source)}.json"
    text_path = target_dir / f"{meeting_id_from_path(source)}.txt"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    text_path.write_text(payload["transcript"], encoding="utf-8")
    payload["json_output"] = str(json_path)
    payload["text_output"] = str(text_path)
    return payload
