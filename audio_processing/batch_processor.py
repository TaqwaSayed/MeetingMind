import json
import time
from pathlib import Path
from audio_processing.audio_loader import SUPPORTED_EXTENSIONS
from audio_processing.pipeline import transcribe_file, meeting_id_from_path
from audio_processing.transcriber import SpeechToTextEngine
from config import settings


def transcribe_directory(input_dir: str | Path, output_dir: str | Path | None = None) -> dict:
    source_dir = Path(input_dir).expanduser().resolve()
    if not source_dir.exists() or not source_dir.is_dir():
        raise ValueError(f"Input directory does not exist or is not a directory: {source_dir}")

    target_dir = Path(output_dir or settings.output_dir).expanduser().resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    audio_files = sorted(
        path for path in source_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    if not audio_files:
        raise FileNotFoundError(f"No MP3 or WAV files were found in: {source_dir}")

    engine = SpeechToTextEngine()
    results = []
    started = time.perf_counter()

    for audio_file in audio_files:
        relative_parent = audio_file.relative_to(source_dir).parent
        file_output_dir = target_dir / relative_parent
        existing_json = file_output_dir / f"{meeting_id_from_path(audio_file)}.json"
        existing_txt = existing_json.with_suffix(".txt")
        if existing_json.exists() and existing_txt.exists():
            try:
                previous = json.loads(existing_json.read_text(encoding="utf-8"))
                print(f"[skip] {audio_file.name}: transcript already exists")
                results.append({
                    "source_file": str(audio_file.relative_to(source_dir)),
                    "status": "success",
                    "transcript_file": str(existing_txt),
                    "json_file": str(existing_json),
                    "audio_duration_seconds": previous.get("audio_duration_seconds"),
                    "processing_time_seconds": previous.get("processing_time_seconds"),
                    "error": None,
                })
                continue
            except Exception:
                pass  # corrupted previous output: transcribe again
        try:
            print(f"[run] {audio_file.name}", flush=True)
            result = transcribe_file(audio_file, file_output_dir, engine)
            results.append({
                "source_file": str(audio_file.relative_to(source_dir)),
                "status": "success",
                "transcript_file": result["text_output"],
                "json_file": result["json_output"],
                "audio_duration_seconds": result["audio_duration_seconds"],
                "processing_time_seconds": result["processing_time_seconds"],
                "error": None,
            })
        except Exception as exc:
            results.append({
                "source_file": str(audio_file.relative_to(source_dir)),
                "status": "failed",
                "transcript_file": None,
                "json_file": None,
                "audio_duration_seconds": None,
                "processing_time_seconds": None,
                "error": str(exc),
            })

    successful = sum(item["status"] == "success" for item in results)
    failed = len(results) - successful
    report = {
        "input_directory": str(source_dir),
        "total_files": len(results),
        "successful_files": successful,
        "failed_files": failed,
        "total_processing_time_seconds": round(time.perf_counter() - started, 3),
        "results": results,
    }
    report_path = target_dir / "batch_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    report["report_file"] = str(report_path)
    return report
