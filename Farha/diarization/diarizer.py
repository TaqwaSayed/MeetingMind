"""Assign a speaker label to every transcript segment."""
from dataclasses import dataclass

import numpy as np

from diarization.clustering import cluster_embeddings

MIN_SEGMENT_SECONDS = 0.8   # shorter segments give unreliable embeddings
MAX_SEGMENT_SECONDS = 15.0  # long segments: embed the centre part only


@dataclass
class DiarizationResult:
    speaker_ids: list          # one "SPEAKER_XX" per segment, same order as input
    num_reliable: int          # segments that were embedded and clustered
    num_filled: int            # short segments that copied a neighbour's label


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
) -> DiarizationResult:
    if not segments:
        return DiarizationResult([], 0, 0)
    embeddings, indices = _embed_segments(segments, reader, embedder)

    labels = [None] * len(segments)
    if embeddings:
        clustered = cluster_embeddings(
            np.vstack(embeddings), num_speakers, min_speakers, max_speakers
        )
        for idx, lab in zip(indices, clustered):
            labels[idx] = int(lab)

    num_reliable = len(indices)
    final = _renumber_by_first_appearance(_fill_unreliable(labels))
    return DiarizationResult(
        speaker_ids=[f"SPEAKER_{lab:02d}" for lab in final],
        num_reliable=num_reliable,
        num_filled=len(segments) - num_reliable,
    )
