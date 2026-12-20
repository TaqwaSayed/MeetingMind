import json
import wave

import numpy as np

from diarization.audio_io import WavReader
from diarization.clustering import cluster_auto, cluster_embeddings, merge_small_clusters, normalize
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
        result = diarize_segments(SEGMENTS, reader, FakeEmbedder(), num_speakers=2, min_speaker_seconds=0)
    assert result.speaker_ids == ["SPEAKER_00", "SPEAKER_01", "SPEAKER_01", "SPEAKER_00", "SPEAKER_01"]
    assert result.num_reliable == 4 and result.num_filled == 1


def test_diarize_meeting_preserves_stage1_fields(tmp_path):
    wav = tmp_path / "TEST001a.Mix-Headset.wav"
    make_wav(wav, LEVELS)
    stage1 = tmp_path / "TEST001a.json"
    original = make_stage1(stage1, SEGMENTS)
    info = diarize_meeting(stage1, wav, tmp_path / "out", FakeEmbedder(), num_speakers=2, min_speaker_seconds=0)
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


class CountingEmbedder(FakeEmbedder):
    def __init__(self):
        self.calls = 0

    def embed(self, waveform):
        self.calls += 1
        return super().embed(waveform)


def test_all_clustering_methods_run():
    a = np.tile([1.0, 0.0, 0.0], (8, 1))
    b = np.tile([0.0, 1.0, 0.0], (8, 1))
    emb = np.vstack([a, b]) + np.random.RandomState(1).normal(0, 0.01, (16, 3))
    for method in ("ward", "average", "complete", "kmeans"):
        labels = cluster_embeddings(emb, num_speakers=2, method=method)
        assert len(set(labels[:8])) == 1 and len(set(labels[8:])) == 1 and labels[0] != labels[-1]
        assert len(set(cluster_embeddings(emb, method=method))) == 2


def test_unknown_method_rejected():
    import pytest
    with pytest.raises(ValueError):
        cluster_embeddings(np.ones((4, 3)), num_speakers=2, method="nope")


def test_embedding_cache_is_reused(tmp_path):
    wav = tmp_path / "m.wav"
    make_wav(wav, LEVELS)
    cache = tmp_path / "cache" / "m.npz"
    first = CountingEmbedder()
    with WavReader(wav) as reader:
        r1 = diarize_segments(SEGMENTS, reader, first, num_speakers=2, cache_path=cache, min_speaker_seconds=0)
    assert first.calls == 4 and not r1.embeddings_from_cache and cache.exists()
    second = CountingEmbedder()
    with WavReader(wav) as reader:
        r2 = diarize_segments(SEGMENTS, reader, second, num_speakers=2, method="kmeans", cache_path=cache,
                              min_speaker_seconds=0)
    assert second.calls == 0 and r2.embeddings_from_cache
    assert r2.speaker_ids == r1.speaker_ids


def test_cache_ignored_when_segment_count_changes(tmp_path):
    wav = tmp_path / "m.wav"
    make_wav(wav, LEVELS)
    cache = tmp_path / "m.npz"
    with WavReader(wav) as reader:
        diarize_segments(SEGMENTS, reader, FakeEmbedder(), num_speakers=2, cache_path=cache)
        embedder = CountingEmbedder()
        diarize_segments(SEGMENTS[:4], reader, embedder, num_speakers=2, cache_path=cache)
    assert embedder.calls > 0


def _tiny_speaker_meeting(tmp_path):
    """Two real speakers (20 s each) and one outlier segment of 1.2 s."""
    wav = tmp_path / "TEST001a.Mix-Headset.wav"
    make_wav(wav, [(20, 0.1), (1.2, 0.3), (20, 0.2)])
    stage1 = tmp_path / "TEST001a.json"
    segs = [{"start": 0.0, "end": 20.0, "text": "a", "words": []},
            {"start": 20.0, "end": 21.2, "text": "b", "words": []},
            {"start": 21.2, "end": 41.2, "text": "c", "words": []}]
    make_stage1(stage1, segs)
    return stage1, wav


def test_tiny_speaker_is_flagged_when_merging_is_off(tmp_path):
    stage1, wav = _tiny_speaker_meeting(tmp_path)
    info = diarize_meeting(stage1, wav, tmp_path / "out", FakeEmbedder(), num_speakers=3,
                           method="ward", min_speaker_seconds=0)
    assert info["num_speakers_found"] == 3
    out = json.loads((tmp_path / "out" / "TEST001a.json").read_text(encoding="utf-8"))
    assert out["diarization"]["tiny_clusters_merged"] == 0


def test_tiny_cluster_is_merged_by_default(tmp_path):
    from diarization.pipeline import summarize_directory
    stage1, wav = _tiny_speaker_meeting(tmp_path)
    info = diarize_meeting(stage1, wav, tmp_path / "out", FakeEmbedder(), num_speakers=3)
    out = json.loads((tmp_path / "out" / "TEST001a.json").read_text(encoding="utf-8"))
    assert info["num_speakers_found"] == 2
    assert out["diarization"]["tiny_clusters_merged"] == 1
    assert any("merged" in w for w in out["diarization"]["warnings"])
    row = summarize_directory(tmp_path / "out")[0]
    assert row[0] == "TEST001a" and row[2] == [] and row[3] == 1


def test_summary_flags_a_real_problem(tmp_path):
    from diarization.pipeline import summarize_directory
    out = tmp_path / "out"
    out.mkdir()
    (out / "X.json").write_text(json.dumps({"diarization": {
        "speaker_seconds": {"SPEAKER_00": 300.0, "SPEAKER_01": 2.0}, "min_speaker_seconds": 15.0}}), encoding="utf-8")
    row = summarize_directory(out)[0]
    assert row[2] == ["SPEAKER_01 has only 2s"]


def test_merge_small_clusters_moves_to_nearest():
    x = normalize(np.array([[1, 0, 0], [1, 0.1, 0], [0, 1, 0], [0, 1, 0.1], [0.9, 0.2, 0]], dtype=float))
    labels = np.array([0, 0, 1, 1, 2])
    durations = np.array([30.0, 30.0, 30.0, 30.0, 2.0])
    merged, n = merge_small_clusters(x, labels, durations, 15.0)
    assert n == 1 and merged[4] == 0 and set(merged.tolist()) == {0, 1}
    unchanged, n0 = merge_small_clusters(x, labels, durations, 0)
    assert n0 == 0 and list(unchanged) == list(labels)


def test_cluster_auto_prefers_balanced_result():
    a = np.tile([1.0, 0.0, 0.0], (10, 1))
    b = np.tile([0.0, 1.0, 0.0], (10, 1))
    emb = np.vstack([a, b]) + np.random.RandomState(2).normal(0, 0.01, (20, 3))
    labels, method = cluster_auto(emb, np.full(20, 5.0), num_speakers=2)
    assert method in ("ward", "kmeans") and len(set(labels.tolist())) == 2


def test_repair_reassigns_tiny_speakers_in_time(tmp_path):
    from diarization.repair import repair_output
    segs = []
    spk = ["SPEAKER_00", "SPEAKER_01", "SPEAKER_02", "SPEAKER_00", "SPEAKER_03", "SPEAKER_01"]
    secs = [40, 40, 2, 40, 1, 40]
    t = 0.0
    for s, d in zip(spk, secs):
        segs.append({"start": t, "end": t + d, "text": f"t{t}", "words": [], "speaker_id": s})
        t += d
    path = tmp_path / "X.json"
    path.write_text(json.dumps({"meeting_id": "X", "segments": segs, "diarization": {
        "speaker_seconds": {"SPEAKER_00": 80, "SPEAKER_01": 80, "SPEAKER_02": 2, "SPEAKER_03": 1}}}), encoding="utf-8")
    info = repair_output(path)
    out = json.loads(path.read_text(encoding="utf-8"))
    assert info["removed"] == 2 and out["diarization"]["num_speakers_found"] == 2
    assert [s["speaker_id"] for s in out["segments"]] == [
        "SPEAKER_00", "SPEAKER_01", "SPEAKER_01", "SPEAKER_00", "SPEAKER_00", "SPEAKER_01"]
    assert [s["text"] for s in out["segments"]] == ["t0.0", "t40.0", "t80.0", "t82.0", "t122.0", "t123.0"]
    assert out["diarization"]["repaired_without_embeddings"] is True
    assert path.with_suffix(".txt").exists()
    assert repair_output(path) is None  # nothing left to repair
