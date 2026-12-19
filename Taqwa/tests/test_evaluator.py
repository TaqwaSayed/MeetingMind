import pytest
from audio_processing.evaluator import evaluate_transcription


def test_evaluator_returns_zero_for_identical_text():
    result = evaluate_transcription("hello world", "hello world")
    assert result["wer"] == 0.0
    assert result["cer"] == 0.0


def test_evaluator_rejects_empty_reference():
    with pytest.raises(ValueError):
        evaluate_transcription("", "hello")
