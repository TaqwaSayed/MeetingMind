"""Minimal WAV reader (standard library + numpy only).

AMI Headset-Mix files are PCM WAV, so we do not need torchaudio/ffmpeg for I/O.
"""
import wave
from pathlib import Path

import numpy as np

TARGET_SR = 16000


class WavReader:
    """Reads time ranges (seconds) from a PCM WAV as mono float32 at 16 kHz."""

    def __init__(self, path):
        self.path = Path(path)
        self._wav = None

    def __enter__(self):
        self._wav = wave.open(str(self.path), "rb")
        self.sample_rate = self._wav.getframerate()
        self.channels = self._wav.getnchannels()
        self.sample_width = self._wav.getsampwidth()
        self.n_frames = self._wav.getnframes()
        if self.sample_width not in (1, 2, 4):
            raise ValueError(f"Unsupported WAV sample width: {self.sample_width} bytes")
        return self

    def __exit__(self, *exc):
        if self._wav is not None:
            self._wav.close()
        self._wav = None

    @property
    def duration(self) -> float:
        return self.n_frames / self.sample_rate

    def read(self, start: float, end: float) -> np.ndarray:
        start_frame = max(0, int(round(start * self.sample_rate)))
        end_frame = min(self.n_frames, int(round(end * self.sample_rate)))
        if end_frame <= start_frame:
            return np.zeros(0, dtype=np.float32)
        self._wav.setpos(start_frame)
        raw = self._wav.readframes(end_frame - start_frame)
        if self.sample_width == 2:
            data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        elif self.sample_width == 4:
            data = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
        else:  # 8-bit unsigned
            data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        if self.channels > 1:
            data = data[: len(data) // self.channels * self.channels]
            data = data.reshape(-1, self.channels).mean(axis=1)
        if self.sample_rate != TARGET_SR and len(data) > 1:
            new_len = int(round(len(data) * TARGET_SR / self.sample_rate))
            data = np.interp(
                np.linspace(0, len(data) - 1, new_len), np.arange(len(data)), data
            ).astype(np.float32)
        return data
