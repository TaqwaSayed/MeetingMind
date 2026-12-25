"""Method 2: BART, abstractive. Each chunk is summarised with a share of the word budget."""
import re
import time

from config import settings
from summarization.textrank import words_of

SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
NAME_PATTERN = re.compile(r"[A-Z][a-zA-Z]{2,}")


def chunk_text(text, encode, size=None):
    """Cut the text into pieces of at most size tokens, on sentence ends."""
    size = settings.chunk_tokens if size is None else size
    chunks, current, count = [], [], 0
    for piece in SENTENCE_SPLIT.split(text):
        length = encode(piece)
        if current and count + length > size:
            chunks.append(" ".join(current))
            current, count = [], 0
        current.append(piece)
        count += length
    if current:
        chunks.append(" ".join(current))
    return chunks


def grounding(summary, source):
    """How many of the summary's content words actually appear in the source."""
    words = set(words_of(summary))
    if not words:
        return 0.0
    return round(len(words & set(words_of(source))) / len(words), 2)


def made_up_names(summary, source):
    """Capitalised words the summary invented, like a place or a company nobody mentioned."""
    names = []
    for match in NAME_PATTERN.finditer(summary):
        before = summary[:match.start()].rstrip()
        if not before or before.endswith((".", "!", "?")):
            continue                      # first word of a sentence, just a capital
        if match.group(0).lower() not in source.lower():
            names.append(match.group(0))
    return names


def keep_piece(piece, chunk, threshold=None):
    """(kept, grounding score, invented names) for one chunk summary."""
    threshold = settings.grounding_threshold if threshold is None else threshold
    score = grounding(piece, chunk)
    invented = made_up_names(piece, chunk)
    return (score >= threshold and not invented), score, invented


class BartSummarizer:
    """facebook/bart-large-cnn, loaded on first use so the model is only downloaded when BART runs."""

    def __init__(self, model_name=None, device=None):
        self.model_name = model_name or settings.bart_model
        self._device = device
        self._tokenizer = None
        self._model = None

    @property
    def device(self):
        if self._device is None:
            import torch
            configured = settings.device
            self._device = configured if configured != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
        return self._device

    def load(self):
        """Load the tokenizer and the model once; the first call downloads the checkpoint."""
        if self._model is None:
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name).to(self.device)
            print("device:", self.device)
        return self._model

    def encode(self, text):
        """Token count of a piece of text, without the special tokens."""
        self.load()
        return len(self._tokenizer.encode(text, add_special_tokens=False))

    def chunks_of(self, text, size=None):
        return chunk_text(text, self.encode, size)

    def summarise_piece(self, text, max_length, min_length):
        """One short summary of one piece of text."""
        self.load()
        inputs = self._tokenizer(text, return_tensors="pt", truncation=True, max_length=1024).to(self.device)
        out = self._model.generate(**inputs, max_length=max_length, min_length=min_length,
                                   num_beams=4, length_penalty=2.0, no_repeat_ngram_size=3)
        return self._tokenizer.decode(out[0], skip_special_tokens=True).strip()

    def summarise(self, text, max_words=None):
        """Summarise every chunk with its share of the budget, drop anything ungrounded, join."""
        max_words = settings.max_words if max_words is None else max_words
        start = time.time()
        chunks = self.chunks_of(text)
        print("chunks:", len(chunks))

        # each chunk gets an equal share of the word budget, with a floor
        share = max(settings.chunk_words_min, max_words // len(chunks))
        max_length = int(share * 1.3)           # BART counts tokens, about 1.3 per word
        min_length = max(12, max_length // 2)

        parts = []
        for i, chunk in enumerate(chunks, 1):
            piece = self.summarise_piece(chunk, max_length, min_length)
            ok, score, invented = keep_piece(piece, chunk)
            print("chunk %d/%d: %d words, grounding %s%s%s" % (
                i, len(chunks), len(piece.split()), score,
                ", invented " + ", ".join(invented) if invented else "",
                "" if ok else " -> dropped"))
            if ok:
                parts.append(piece)

        summary = " ".join(parts)
        print("final: %d words, %d of %d chunks kept" % (len(summary.split()), len(parts), len(chunks)))
        return summary, round(time.time() - start, 1)
