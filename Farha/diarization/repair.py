"""Fix existing stage-2 outputs without recomputing embeddings.

A speaker with only a few seconds of speech is an outlier cluster, not a person. Its segments are given
to the neighbouring speaker in time (the closest earlier segment of a real speaker, or the next one if
there is none). This is cruder than merging by voice similarity (which needs the embeddings), but it takes
seconds and removes the obviously wrong speakers. `start`, `end`, `text` and `words` are never changed.
"""
import json
from pathlib import Path

from diarization.pipeline import MIN_SPEAKER_SECONDS, SKIP_FILES, _fmt_time

NOTE = "tiny speaker(s) reassigned to the neighbouring speaker in time (repair step, no voice embeddings used)"


def _speaker_seconds(segments):
    totals = {}
    for seg in segments:
        totals[seg["speaker_id"]] = totals.get(seg["speaker_id"], 0.0) + (seg["end"] - seg["start"])
    return totals


def repair_output(json_path, min_seconds: float = MIN_SPEAKER_SECONDS):
    """Repair one meeting in place. Returns a dict describing the change, or None if nothing was needed."""
    json_path = Path(json_path)
    data = json.loads(json_path.read_text(encoding="utf-8"))
    segments = data["segments"]
    totals = _speaker_seconds(segments)
    tiny = {spk for spk, sec in totals.items() if sec < min_seconds}
    if not tiny or len(tiny) == len(totals):
        return None

    last_good = None
    labels = []
    for seg in segments:
        spk = seg["speaker_id"]
        if spk in tiny:
            labels.append(last_good)
        else:
            labels.append(spk)
            last_good = spk
    next_good = None
    for i in range(len(segments) - 1, -1, -1):
        if labels[i] is None:
            labels[i] = next_good
        elif segments[i]["speaker_id"] not in tiny:
            next_good = labels[i]

    mapping = {}
    for lab in labels:
        mapping.setdefault(lab, f"SPEAKER_{len(mapping):02d}")
    for seg, lab in zip(segments, labels):
        seg["speaker_id"] = mapping[lab]

    new_totals = {k: round(v, 2) for k, v in sorted(_speaker_seconds(segments).items())}
    block = data.setdefault("diarization", {})
    before = block.get("speaker_seconds", {})
    block["speaker_seconds"] = new_totals
    block["num_speakers_found"] = len(new_totals)
    block["tiny_clusters_merged"] = block.get("tiny_clusters_merged", 0) + len(tiny)
    block["min_speaker_seconds"] = min_seconds
    block["repaired_without_embeddings"] = True
    block["warnings"] = [w for w in block.get("warnings", []) if "of speech" not in w] + [NOTE]

    json_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    json_path.with_suffix(".txt").write_text(
        "\n".join(f"[{_fmt_time(s['start'])}] {s['speaker_id']}: {s['text']}" for s in segments),
        encoding="utf-8")
    return {"meeting_id": data.get("meeting_id", json_path.stem), "removed": len(tiny),
            "before": before, "after": new_totals}


def repair_directory(output_dir, min_seconds: float = MIN_SPEAKER_SECONDS) -> list:
    results = []
    for path in sorted(Path(output_dir).glob("*.json")):
        if path.name in SKIP_FILES:
            continue
        info = repair_output(path, min_seconds)
        if info:
            results.append(info)
    return results
