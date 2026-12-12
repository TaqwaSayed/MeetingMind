import re


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s']", "", text.lower())).strip()


def _edit_distance(reference: list[str], hypothesis: list[str]) -> int:
    previous = list(range(len(hypothesis) + 1))
    for row_index, reference_token in enumerate(reference, start=1):
        current = [row_index]
        for column_index, hypothesis_token in enumerate(hypothesis, start=1):
            substitution_cost = 0 if reference_token == hypothesis_token else 1
            current.append(min(
                current[column_index - 1] + 1,
                previous[column_index] + 1,
                previous[column_index - 1] + substitution_cost,
            ))
        previous = current
    return previous[-1]


def evaluate_transcription(reference_text: str, hypothesis_text: str) -> dict:
    reference = _normalize(reference_text)
    hypothesis = _normalize(hypothesis_text)
    if not reference:
        raise ValueError("Reference transcript cannot be empty.")
    if not hypothesis:
        raise ValueError("Hypothesis transcript cannot be empty.")
    reference_words = reference.split()
    hypothesis_words = hypothesis.split()
    reference_characters = list(reference.replace(" ", ""))
    hypothesis_characters = list(hypothesis.replace(" ", ""))
    return {
        "wer": round(_edit_distance(reference_words, hypothesis_words) / len(reference_words), 4),
        "cer": round(_edit_distance(reference_characters, hypothesis_characters) / len(reference_characters), 4),
        "reference_word_count": len(reference_words),
        "hypothesis_word_count": len(hypothesis_words),
    }
