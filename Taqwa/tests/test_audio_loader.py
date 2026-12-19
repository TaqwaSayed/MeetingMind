from pathlib import Path
import pytest
from audio_processing.audio_loader import validate_audio_file


def test_validate_audio_file_accepts_mp3(tmp_path: Path):
    audio = tmp_path / "sample.mp3"
    audio.write_bytes(b"audio")
    assert validate_audio_file(audio) == audio.resolve()


def test_validate_audio_file_rejects_unsupported_extension(tmp_path: Path):
    audio = tmp_path / "sample.txt"
    audio.write_text("data")
    with pytest.raises(ValueError):
        validate_audio_file(audio)


def test_validate_audio_file_rejects_empty_file(tmp_path: Path):
    audio = tmp_path / "sample.wav"
    audio.touch()
    with pytest.raises(ValueError):
        validate_audio_file(audio)


def test_supported_extensions_include_mp3_and_wav():
    from audio_processing.audio_loader import SUPPORTED_EXTENSIONS

    assert SUPPORTED_EXTENSIONS == {".mp3", ".wav"}
