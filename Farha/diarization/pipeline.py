"""Run diarization for one meeting or a whole folder (resumable)."""
import json
import time
from pathlib import Path

from diarization.audio_io import WavReader
from diarization.diarizer import diarize_segments

METHOD = "ECAPA-TDNN speaker embeddings per transcript segment + clustering"
MIN_SPEAKER_SECONDS = 15.0  # a "speaker" with less speech than this is suspicious (likely an outlier cluster)
SKIP_FILES = {"batch_report.json", "diarization_report.json"}


class _LazyEmbedder:
    """Loads the speaker model only when an embedding is really needed (not for cached meetings)."""

    def __init__(self, factory):
        self._factory = factory
        self._embedder = None

    def embed(self, waveform):
        if self._embedder is None:
            print("Loading speaker model (first run downloads ~80 MB)...", flush=True)
            self._embedder = self._factory()
        return self._embedder.embed(waveform)


def find_audio(audio_dir: Path, meeting_id: str) -> Path | None:
    matches = sorted(Path(audio_dir).rglob(f"{meeting_id}*.wav"))
    return matches[0] if matches else None


def _fmt_time(seconds: float) -> str:
    seconds = int(seconds)
    return f"{seconds // 3600:02d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


def diarize_meeting(stage1_json: Path, audio_path: Path, output_dir: Path,
                    embedder, num_speakers=None, min_speakers=2, max_speakers=6,
                    method="auto", cache_dir=None,
                    min_speaker_seconds=MIN_SPEAKER_SECONDS) -> dict:
    started = time.time()
    data = json.loads(Path(stage1_json).read_text(encoding="utf-8"))
    meeting_id = data["meeting_id"]
    segments = data["segments"]

    cache_path = Path(cache_dir) / f"{meeting_id}.npz" if cache_dir else None
    with WavReader(audio_path) as reader:
        result = diarize_segments(segments, reader, embedder, num_speakers,
                                  min_speakers, max_speakers, method, cache_path, min_speaker_seconds)

    new_segments, speaker_seconds = [], {}
    for seg, speaker in zip(segments, result.speaker_ids):
        updated = dict(seg)            # start, end, text, words stay untouched
        updated["speaker_id"] = speaker
        new_segments.append(updated)
        speaker_seconds[speaker] = speaker_seconds.get(speaker, 0.0) + (seg["end"] - seg["start"])

    payload = dict(data)
    payload["segments"] = new_segments
    payload["diarization"] = {
        "method": METHOD,
        "granularity": "segment (one speaker per Whisper segment; overlapping speech not modelled)",
        "clustering_method": result.method_used or method,
        "tiny_clusters_merged": result.clusters_merged,
        "min_speaker_seconds": min_speaker_seconds,
        "requested_num_speakers": num_speakers,
        "num_speakers_found": len(speaker_seconds),
        "speaker_seconds": {k: round(v, 2) for k, v in sorted(speaker_seconds.items())},
        "segments_total": len(segments),
        "segments_clustered": result.num_reliable,
        "segments_short_filled": result.num_filled,
        "embeddings_from_cache": result.embeddings_from_cache,
        "processing_time_seconds": round(time.time() - started, 2),
    }
    warnings = [f"{spk} has only {round(sec)}s of speech (possible outlier cluster, not a real speaker)"
                for spk, sec in sorted(speaker_seconds.items()) if sec < min_speaker_seconds]
    if result.clusters_merged:
        warnings.append(f"{result.clusters_merged} tiny cluster(s) with < {min_speaker_seconds:g}s of speech were "
                        f"merged into the closest speaker")
    if num_speakers and len(speaker_seconds) < num_speakers:
        warnings.append(f"only {len(speaker_seconds)} speakers found, {num_speakers} requested")
    payload["diarization"]["warnings"] = warnings

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"{meeting_id}.json"
    txt_path = output_dir / f"{meeting_id}.txt"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    txt_path.write_text(
        "\n".join(f"[{_fmt_time(s['start'])}] {s['speaker_id']}: {s['text']}" for s in new_segments),
        encoding="utf-8",
    )
    return {"meeting_id": meeting_id, "status": "success", "json_file": str(json_path),
            **{k: payload["diarization"][k] for k in ("num_speakers_found", "segments_total",
                                                       "segments_short_filled", "processing_time_seconds", "warnings")}}


def diarize_directory(audio_dir, transcripts_dir, output_dir, embedder_factory,
                      num_speakers=None, min_speakers=2, max_speakers=6,
                      only=None, force=False, method="auto", cache_dir=None,
                      min_speaker_seconds=MIN_SPEAKER_SECONDS) -> dict:
    audio_dir, transcripts_dir, output_dir = Path(audio_dir), Path(transcripts_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in transcripts_dir.glob("*.json") if p.name not in SKIP_FILES)
    if only:
        files = [p for p in files if p.stem in set(only)]

    embedder = _LazyEmbedder(embedder_factory)
    results = []
    for stage1 in files:
        meeting_id = stage1.stem
        if (output_dir / f"{meeting_id}.json").exists() and not force:
            print(f"[skip] {meeting_id}: already diarized")
            results.append({"meeting_id": meeting_id, "status": "skipped"})
            continue
        audio = find_audio(audio_dir, meeting_id)
        if audio is None:
            print(f"[FAIL] {meeting_id}: no WAV found in {audio_dir}")
            results.append({"meeting_id": meeting_id, "status": "failed", "error": "audio not found"})
            continue
        try:
            print(f"[run] {meeting_id}", flush=True)
            info = diarize_meeting(stage1, audio, output_dir, embedder, num_speakers,
                                   min_speakers, max_speakers, method, cache_dir, min_speaker_seconds)
            print(f"      speakers found: {info['num_speakers_found']}, "
                  f"time: {info['processing_time_seconds']}s")
            for warning in info["warnings"]:
                print(f"      WARNING: {warning}")
            results.append(info)
        except Exception as exc:  # keep going with the other meetings
            print(f"[FAIL] {meeting_id}: {exc}")
            results.append({"meeting_id": meeting_id, "status": "failed", "error": str(exc)})

    report = {
        "total": len(results),
        "success": sum(r["status"] == "success" for r in results),
        "skipped": sum(r["status"] == "skipped" for r in results),
        "failed": sum(r["status"] == "failed" for r in results),
        "results": results,
    }
    (output_dir / "diarization_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def summarize_directory(output_dir) -> list:
    """Rows (meeting_id, {speaker: seconds}, problems, tiny_clusters_merged) for finished meetings."""
    rows = []
    for path in sorted(Path(output_dir).glob("*.json")):
        if path.name in SKIP_FILES:
            continue
        block = json.loads(path.read_text(encoding="utf-8")).get("diarization", {})
        seconds = block.get("speaker_seconds", {})
        floor = block.get("min_speaker_seconds", MIN_SPEAKER_SECONDS)
        problems = [f"{spk} has only {round(sec)}s" for spk, sec in seconds.items() if sec < floor]
        rows.append((path.stem, seconds, problems, block.get("tiny_clusters_merged", 0)))
    return rows
