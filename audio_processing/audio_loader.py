from pathlib import Path


SUPPORTED_EXTENSIONS = {".mp3", ".wav"}


def validate_audio_file(audio_path: str | Path) -> Path:
    path = Path(audio_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Audio file was not found: {path}")
    if not path.is_file():
        raise ValueError(f"Audio path is not a file: {path}")
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError("Supported audio formats are MP3 and WAV.")
    if path.stat().st_size == 0:
        raise ValueError("Audio file is empty.")
    return path
