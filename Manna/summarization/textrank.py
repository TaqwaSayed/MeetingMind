"""Method 1: TextRank, extractive. Sentences are scored with tf-idf plus PageRank and quoted."""
import re

import numpy as np

from config import settings

STOP = set("""a an the and or but if of to in on at by for with from as is are was were be been it its
this that these those i we you he she they them our your their not no so do does did have has had can
could would should will just about into over after before than then there here what which who whom how
why when where also very much many more most some any all im gonna got get like okay ok right yeah""".split())

MIN_SENTENCE_WORDS = 5      # shorter pieces are not worth scoring
PAGERANK_DAMPING = 0.85
PAGERANK_ITERATIONS = 100


def words_of(text):
    """Lowercase words that carry meaning."""
    return [w for w in re.findall(r"[a-z0-9']+", text.lower()) if w not in STOP]


def textrank_summary(sentences, max_words=None):
    """Score every sentence, then keep the best ones until max_words is full."""
    max_words = settings.max_words if max_words is None else max_words
    texts = [s["text"] for s in sentences if len(s["text"].split()) >= MIN_SENTENCE_WORDS]
    if not texts:
        return "", 0

    # one tf-idf row per sentence, scaled to length 1
    vocab = {}
    for text in texts:
        for w in words_of(text):
            vocab.setdefault(w, len(vocab))
    matrix = np.zeros((len(texts), max(len(vocab), 1)))
    for i, text in enumerate(texts):
        for w in words_of(text):
            matrix[i, vocab[w]] += 1
    df = (matrix > 0).sum(axis=0)
    matrix = matrix * (np.log((1 + len(texts)) / (1 + df)) + 1)
    matrix = matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-9)

    # cosine similarity between every pair of sentences, then PageRank on that graph
    sim = matrix @ matrix.T
    np.fill_diagonal(sim, 0)
    sim = sim / np.maximum(sim.sum(axis=1, keepdims=True), 1e-9)
    score = np.full(len(texts), 1 / len(texts))
    for _ in range(PAGERANK_ITERATIONS):
        score = (1 - PAGERANK_DAMPING) / len(texts) + PAGERANK_DAMPING * (sim.T @ score)

    # best sentences first, stop at the budget, then put them back in the original order
    chosen, total = [], 0
    for i in np.argsort(-score):
        n = len(texts[i].split())
        if chosen and total + n > max_words:
            continue
        chosen.append(int(i))
        total += n
    chosen.sort()
    return " ".join(texts[i] for i in chosen), total
