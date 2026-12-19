from faster_whisper import WhisperModel
from config import settings


class SpeechToTextEngine:
    def __init__(self, model_size: str | None = None, device: str | None = None, compute_type: str | None = None):
        self.model_size = model_size or settings.model_size
        self.device = device or settings.device
        self.compute_type = compute_type or settings.compute_type
        self.model = WhisperModel(self.model_size, device=self.device, compute_type=self.compute_type)

    def transcribe(self, audio_path: str, language: str | None = None) -> dict:
        segments, info = self.model.transcribe(
            audio_path,
            language=language or settings.language,
            beam_size=settings.beam_size,
            vad_filter=settings.vad_filter,
            word_timestamps=settings.word_timestamps,
        )
        collected = []
        for segment in segments:
            words = []
            for word in segment.words or []:
                words.append({"start": round(word.start, 3), "end": round(word.end, 3), "text": word.word})
            collected.append({
                "start": round(segment.start, 3),
                "end": round(segment.end, 3),
                "text": segment.text.strip(),
                "words": words,
            })
        return {
            "language": info.language,
            "language_probability": round(float(info.language_probability), 4),
            "segments": collected,
        }
