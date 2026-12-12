import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    model_size: str = os.getenv("WHISPER_MODEL", "small")
    device: str = os.getenv("WHISPER_DEVICE", "cpu")
    compute_type: str = os.getenv("WHISPER_COMPUTE_TYPE", "int8")
    language: str = os.getenv("WHISPER_LANGUAGE", "en")
    beam_size: int = int(os.getenv("WHISPER_BEAM_SIZE", "5"))
    vad_filter: bool = os.getenv("WHISPER_VAD_FILTER", "true").lower() == "true"
    word_timestamps: bool = os.getenv("WHISPER_WORD_TIMESTAMPS", "true").lower() == "true"
    output_dir: str = os.getenv("OUTPUT_DIR", "data/output")


settings = Settings()
