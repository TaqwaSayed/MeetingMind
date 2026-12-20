"""Clustering of speaker embeddings."""
import numpy as np
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import silhouette_score

METHODS = ("ward", "average", "complete", "kmeans")
CLUSTERING_CHOICES = ("auto",) + METHODS


def normalize(embeddings: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    return embeddings / np.clip(norms, 1e-9, None)


def _cluster(x: np.ndarray, k: int, method: str) -> np.ndarray:
    if method == "ward":
        return AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(x)
    if method in ("average", "complete"):
        return AgglomerativeClustering(n_clusters=k, metric="cosine", linkage=method).fit_predict(x)
    if method == "kmeans":
        return KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(x)
    raise ValueError(f"Unknown clustering method: {method} (use one of {METHODS})")


def cluster_embeddings(
    embeddings: np.ndarray,
    num_speakers: int | None = None,
    min_speakers: int = 2,
    max_speakers: int = 6,
    method: str = "ward",
) -> np.ndarray:
    """Return one integer label per embedding.

    Embeddings are L2-normalised first. If `num_speakers` is given it is used (capped by the
    number of embeddings). Otherwise the number of speakers in [min_speakers, max_speakers]
    with the best silhouette score is chosen; this is only a heuristic.

    method: "ward" and "kmeans" favour clusters of similar size; "average"/"complete" use
    cosine distance and tend to split off small outlier clusters.
    """
    if method not in METHODS:
        raise ValueError(f"Unknown clustering method: {method} (use one of {METHODS})")
    embeddings = np.asarray(embeddings, dtype=np.float32)
    n = len(embeddings)
    if n < 2:
        return np.zeros(n, dtype=int)
    x = normalize(embeddings)

    if num_speakers is not None:
        k = min(int(num_speakers), n)
        return np.zeros(n, dtype=int) if k <= 1 else _cluster(x, k, method)

    metric = "euclidean" if method in ("ward", "kmeans") else "cosine"
    best_k, best_score = None, -2.0
    for k in range(max(2, min_speakers), min(max_speakers, n - 1) + 1):
        labels = _cluster(x, k, method)
        if len(set(labels)) < 2:
            continue
        score = silhouette_score(x, labels, metric=metric)
        if score > best_score:
            best_k, best_score = k, score
    if best_k is None:
        return np.zeros(n, dtype=int)
    return _cluster(x, best_k, method)


def merge_small_clusters(x: np.ndarray, labels: np.ndarray, durations: np.ndarray, min_seconds: float):
    """Merge clusters with less than `min_seconds` of speech into the most similar remaining cluster.

    A "speaker" with a few seconds of speech is almost always a cluster of noisy/outlier segments, not a
    person. Returns (new_labels, number_of_merges). `x` must be the L2-normalised embeddings.
    """
    labels = np.asarray(labels).copy()
    merges = 0
    if min_seconds <= 0:
        return labels, merges
    while len(set(labels.tolist())) > 1:
        ids = sorted(set(labels.tolist()))
        totals = {i: float(durations[labels == i].sum()) for i in ids}
        small = [i for i in ids if totals[i] < min_seconds]
        if not small:
            break
        victim = min(small, key=lambda i: totals[i])
        centroid = x[labels == victim].mean(axis=0)
        others = {i: x[labels == i].mean(axis=0) for i in ids if i != victim}

        def similarity(i):
            other = others[i]
            return float(centroid @ other / (np.linalg.norm(centroid) * np.linalg.norm(other) + 1e-9))

        labels[labels == victim] = max(others, key=similarity)
        merges += 1
    return labels, merges


def cluster_auto(embeddings, durations, num_speakers=None, min_speakers=2, max_speakers=6,
                 candidates=("ward", "kmeans")):
    """Try several methods and keep the one whose smallest speaker has the most speech.

    Returns (labels, method_name).
    """
    durations = np.asarray(durations, dtype=float)
    best = None
    for method in candidates:
        labels = cluster_embeddings(embeddings, num_speakers, min_speakers, max_speakers, method)
        totals = [durations[labels == i].sum() for i in set(labels.tolist())]
        score = min(totals) if totals else 0.0
        if best is None or score > best[0]:
            best = (score, labels, method)
    return best[1], best[2]
