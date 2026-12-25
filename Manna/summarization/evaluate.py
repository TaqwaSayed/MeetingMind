"""ROUGE-1/2/L F1 of a summary against the human summary of the same meeting."""
from pathlib import Path

from rouge_score import rouge_scorer

# the four headings the AMI reference summaries are divided into
HEADINGS = {"ABSTRACT", "DECISIONS", "PROBLEMS", "PROBLEMS/ISSUES", "ACTIONS"}

scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)


def read_reference(path):
    """The reference text with its heading lines removed."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return " ".join(line.strip() for line in lines if line.strip() and line.strip().upper() not in HEADINGS)


def rouge_scores(candidate, reference_path):
    """ROUGE-1/2/L F1 against one reference file, with its heading lines removed."""
    scores = scorer.score(read_reference(reference_path), candidate)
    return {k: round(v.fmeasure, 4) for k, v in scores.items()}
