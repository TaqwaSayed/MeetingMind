import os
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


@dataclass(frozen=True)
class Settings:
    transcripts_dir: str = os.getenv("SUMMARIZATION_TRANSCRIPTS", str(ROOT / "shared" / "stage2_diarization"))
    references_dir: str = os.getenv("SUMMARIZATION_REFERENCES", str(HERE / "data" / "ami-summaries"))
    output_dir: str = os.getenv("SUMMARIZATION_OUTPUT", str(ROOT / "shared" / "stage4_summaries"))
    max_words: int = int(os.getenv("SUMMARIZATION_MAX_WORDS", "120"))
    chunk_tokens: int = int(os.getenv("SUMMARIZATION_CHUNK_TOKENS", "900"))
    chunk_words_min: int = int(os.getenv("SUMMARIZATION_CHUNK_WORDS_MIN", "20"))
    grounding_threshold: float = float(os.getenv("SUMMARIZATION_GROUNDING_THRESHOLD", "0.35"))
    bart_model: str = os.getenv("SUMMARIZATION_BART_MODEL", "facebook/bart-large-cnn")
    device: str = os.getenv("SUMMARIZATION_DEVICE", "auto")
    key_point_limit: int = int(os.getenv("SUMMARIZATION_KEY_POINTS", "6"))
    key_point_min_words: int = int(os.getenv("SUMMARIZATION_KEY_POINT_MIN_WORDS", "4"))


settings = Settings()
