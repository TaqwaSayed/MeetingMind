"""Assign a speaker label to every transcript segment."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from diarization.clustering import cluster_auto, cluster_embeddings, merge_small_clusters, normalize

MIN_SEGMENT_SECONDS = 0.8   # shorter segments give unreliable embeddings
MAX_SEGMENT_SECONDS = 15.0  # long segments: embed the centre part only


@dataclass
class DiarizationResult:
    speaker_ids: list          # one "SPEAKER_XX" per segment, same order as input
    num_reliable: int          # segments that were embedded and clustered
    num_filled: int            # short segments that copied a neighbour's label
    embeddings_from_cache: bool = False
    method_used: str = ""
    clusters_merged: int = 0


def _load_cache(cache_path, n_segments):
    if cache_path is None or not Path(cache_path).exists():
        return None
    try:
        with np.load(cache_path) as data:
            if int(data["n_segments"]) != n_segments:
                return None
            embeddings, indices = data["embeddings"], data["indices"]
        if len(embeddings) != len(indices):
            return None
        return [row for row in embeddings], [int(i) for i in indices]
    except Exception:
        return None


def _save_cache(cache_path, embeddings, indices, n_segments):
    if cache_path is None or not embeddings:
        return
    Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, embeddings=np.vstack(embeddings),
             indices=np.asarray(indices, dtype=int), n_segments=n_segments)


def _embed_segments(segments, reader, embedder):
    embeddings, indices = [], []
    for i, seg in enumerate(segments):
        start, end = float(seg["start"]), float(seg["end"])
        duration = end - start
        if duration < MIN_SEGMENT_SECONDS:
            continue
        if duration > MAX_SEGMENT_SECONDS:
            start += (duration - MAX_SEGMENT_SECONDS) / 2
            end = start + MAX_SEGMENT_SECONDS
        wave = reader.read(start, end)
        if len(wave) < MIN_SEGMENT_SECONDS * 16000 * 0.9:
            continue
        embeddings.append(embedder.embed(wave))
        indices.append(i)
    return embeddings, indices


def _fill_unreliable(labels):
    """Short segments take the label of the previous reliable one (else the next)."""
    filled = list(labels)
    last = None
    for i, lab in enumerate(filled):
        if lab is None:
            filled[i] = last
        else:
            last = lab
    nxt = None
    for i in range(len(filled) - 1, -1, -1):
        if labels[i] is not None:
            nxt = labels[i]
        elif filled[i] is None:
            filled[i] = nxt
    return [0 if lab is None else lab for lab in filled]


def _renumber_by_first_appearance(labels):
    mapping = {}
    for lab in labels:
        if lab not in mapping:
            mapping[lab] = len(mapping)
    return [mapping[lab] for lab in labels]


def diarize_segments(
    segments,
    reader,
    embedder,
    num_speakers: int | None = None,
    min_speakers: int = 2,
    max_speakers: int = 6,
    method: str = "auto",
    cache_path=None,
    min_speaker_seconds: float = 15.0,
) -> DiarizationResult:
    """`cache_path` (a .npz file) stores the embeddings so that trying another clustering
    method does not need the slow embedding step again."""
    if not segments:
        return DiarizationResult([], 0, 0)
    cached = _load_cache(cache_path, len(segments))
    if cached is not None:
        embeddings, indices = cached
    else:
        embeddings, indices = _embed_segments(segments, reader, embedder)
        _save_cache(cache_path, embeddings, indices, len(segments))

    labels = [None] * len(segments)
    method_used, merged = method, 0
    if embeddings:
        x = np.vstack(embeddings)
        durations = np.array([float(segments[i]["end"]) - float(segments[i]["start"]) for i in indices])
        if method == "auto":
            clustered, method_used = cluster_auto(x, durations, num_speakers, min_speakers, max_speakers)
        else:
            clustered = cluster_embeddings(x, num_speakers, min_speakers, max_speakers, method)
        clustered, merged = merge_small_clusters(normalize(x), clustered, durations, min_speaker_seconds)
        for idx, lab in zip(indices, clustered):
            labels[idx] = int(lab)

    num_reliable = len(indices)
    final = _renumber_by_first_appearance(_fill_unreliable(labels))
    return DiarizationResult(
        speaker_ids=[f"SPEAKER_{lab:02d}" for lab in final],
        num_reliable=num_reliable,
        num_filled=len(segments) - num_reliable,
        embeddings_from_cache=cached is not None,
        method_used=method_used,
        clusters_merged=merged,
    )
