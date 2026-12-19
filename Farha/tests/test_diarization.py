import json
import wave

import numpy as np

from diarization.audio_io import WavReader
from diarization.clustering import cluster_embeddings
from diarization.diarizer import diarize_segments
from diarization.pipeline import diarize_directory, diarize_meeting

SR = 16000


class FakeEmbedder:
    """Speaker identity is encoded as the constant level of the audio (level 0.1 -> A, 0.2 -> B)."""

    def embed(self, waveform):
        speaker = int(round(float(np.mean(waveform)) * 10))
        vec = np.zeros(4, dtype=np.float32)
        vec[speaker] = 1.0
        return vec + 0.01


def make_wav(path, levels):
    """levels: list of (seconds, level). Writes a 16 kHz mono 16-bit WAV."""
    chunks = [np.full(int(sec * SR), lvl, dtype=np.float32) for sec, lvl in levels]
    audio = (np.concatenate(chunks) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(audio.tobytes())


def make_stage1(path, segments, meeting_id="TEST001a"):
    data = {"meeting_id": meeting_id, "transcript": "x", "segments": segments}
    path.write_text(json.dumps(data), encoding="utf-8")
    return data


SEGMENTS = [
    {"start": 0.0, "end": 3.0, "text": "hello", "words": []},
    {"start": 3.0, "end": 6.0, "text": "hi there", "words": []},
    {"start": 6.0, "end": 6.4, "text": "yes", "words": []},   # too short
    {"start": 6.4, "end": 9.4, "text": "again me", "words": []},
    {"start": 9.4, "end": 12.4, "text": "and you", "words": []},
]
LEVELS = [(3, 0.1), (3, 0.2), (0.4, 0.2), (3, 0.1), (3, 0.2)]


def test_wav_reader_reads_range(tmp_path):
    wav = tmp_path / "a.wav"
    make_wav(wav, [(2, 0.1), (2, 0.3)])
    with WavReader(wav) as reader:
        assert abs(reader.duration - 4.0) < 1e-6
        chunk = reader.read(2.5, 3.5)
    assert len(chunk) == SR
    assert abs(float(chunk.mean()) - 0.3) < 1e-3


def test_cluster_fixed_and_auto():
    a = np.tile([1.0, 0.0, 0.0], (6, 1))
    b = np.tile([0.0, 1.0, 0.0], (6, 1))
    emb = np.vstack([a, b]) + np.random.RandomState(0).normal(0, 0.01, (12, 3))
    fixed = cluster_embeddings(emb, num_speakers=2)
    assert len(set(fixed[:6])) == 1 and len(set(fixed[6:])) == 1 and fixed[0] != fixed[-1]
    auto = cluster_embeddings(emb)
    assert len(set(auto)) == 2


def test_cluster_edge_cases():
    assert list(cluster_embeddings(np.zeros((0, 3)))) == []
    assert list(cluster_embeddings(np.ones((1, 3)))) == [0]
    assert set(cluster_embeddings(np.ones((3, 3)), num_speakers=1)) == {0}


def test_diarize_segments_labels_and_short_fill(tmp_path):
    wav = tmp_path / "m.wav"
    make_wav(wav, LEVELS)
    with WavReader(wav) as reader:
        result = diarize_segments(SEGMENTS, reader, FakeEmbedder(), num_speakers=2)
    assert result.speaker_ids == ["SPEAKER_00", "SPEAKER_01", "SPEAKER_01", "SPEAKER_00", "SPEAKER_01"]
    assert result.num_reliable == 4 and result.num_filled == 1


def test_diarize_meeting_preserves_stage1_fields(tmp_path):
    wav = tmp_path / "TEST001a.Mix-Headset.wav"
    make_wav(wav, LEVELS)
    stage1 = tmp_path / "TEST001a.json"
    original = make_stage1(stage1, SEGMENTS)
    info = diarize_meeting(stage1, wav, tmp_path / "out", FakeEmbedder(), num_speakers=2)
    out = json.loads((tmp_path / "out" / "TEST001a.json").read_text(encoding="utf-8"))
    assert info["status"] == "success" and out["meeting_id"] == "TEST001a"
    for before, after in zip(original["segments"], out["segments"]):
        for key in ("start", "end", "text", "words"):
            assert before[key] == after[key]
        assert after["speaker_id"].startswith("SPEAKER_")
    assert out["diarization"]["num_speakers_found"] == 2
    assert "SPEAKER_00:" in (tmp_path / "out" / "TEST001a.txt").read_text(encoding="utf-8")
    # the Stage 1 file itself must not change
    assert json.loads(stage1.read_text(encoding="utf-8")) == original


def test_directory_resume_and_missing_audio(tmp_path):
    audio_dir, stage1_dir, out_dir = tmp_path / "audio", tmp_path / "s1", tmp_path / "out"
    (audio_dir / "TEST001a" / "audio").mkdir(parents=True)
    stage1_dir.mkdir()
    make_wav(audio_dir / "TEST001a" / "audio" / "TEST001a.Mix-Headset.wav", LEVELS)
    make_stage1(stage1_dir / "TEST001a.json", SEGMENTS, "TEST001a")
    make_stage1(stage1_dir / "TEST002a.json", SEGMENTS, "TEST002a")  # no audio
    (stage1_dir / "batch_report.json").write_text("{}", encoding="utf-8")

    first = diarize_directory(audio_dir, stage1_dir, out_dir, FakeEmbedder, num_speakers=2)
    assert (first["success"], first["failed"], first["skipped"]) == (1, 1, 0)
    second = diarize_directory(audio_dir, stage1_dir, out_dir, FakeEmbedder, num_speakers=2)
    assert (second["success"], second["failed"], second["skipped"]) == (0, 1, 1)
