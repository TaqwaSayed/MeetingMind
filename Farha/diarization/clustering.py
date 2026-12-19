"""Clustering of speaker embeddings."""
import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score


def _normalize(embeddings: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    return embeddings / np.clip(norms, 1e-9, None)


def _cluster(x: np.ndarray, k: int) -> np.ndarray:
    model = AgglomerativeClustering(n_clusters=k, metric="cosine", linkage="average")
    return model.fit_predict(x)


def cluster_embeddings(
    embeddings: np.ndarray,
    num_speakers: int | None = None,
    min_speakers: int = 2,
    max_speakers: int = 6,
) -> np.ndarray:
    """Return one integer label per embedding.

    If `num_speakers` is given it is used (capped by the number of embeddings).
    Otherwise the number of speakers in [min_speakers, max_speakers] with the best
    silhouette score is chosen. Automatic estimation is only a heuristic.
    """
    embeddings = np.asarray(embeddings, dtype=np.float32)
    n = len(embeddings)
    if n < 2:
        return np.zeros(n, dtype=int)
    x = _normalize(embeddings)

    if num_speakers is not None:
        k = min(int(num_speakers), n)
        return np.zeros(n, dtype=int) if k <= 1 else _cluster(x, k)

    best_k, best_score = None, -2.0
    for k in range(max(2, min_speakers), min(max_speakers, n - 1) + 1):
        labels = _cluster(x, k)
        if len(set(labels)) < 2:
            continue
        score = silhouette_score(x, labels, metric="cosine")
        if score > best_score:
            best_k, best_score = k, score
    if best_k is None:
        return np.zeros(n, dtype=int)
    return _cluster(x, best_k)
