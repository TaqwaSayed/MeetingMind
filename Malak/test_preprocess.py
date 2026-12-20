import json
from pathlib import Path
import pytest

from preprocess import clean_text_conservative, split_sentences_conservative, preprocess_meeting


def test_clean_text_conservative_preserves_meaning_and_numbers():
    raw = "  We   agreed on  25 euros ,  and £17.50  for a user -friendly  model .... "
    cleaned = clean_text_conservative(raw)
    assert cleaned == "We agreed on 25 euros, and £17.50 for a user-friendly model..."


def test_split_sentences_conservative_handles_abbreviations_and_decimals():
    text = "Dr. Smith checked 12.50 euros. Then we agreed! Did it work?"
    sentences = split_sentences_conservative(text)
    assert sentences == [
        "Dr. Smith checked 12.50 euros.",
        "Then we agreed!",
        "Did it work?",
    ]


def test_preprocess_meeting_preserves_contract_fields(tmp_path: Path):
    sample = {
        "meeting_id": "ES2004a",
        "source_file": "ES2004a.Mix-Headset.wav",
        "language": "en",
        "segments": [
            {
                "start": 10.0,
                "end": 10.5,
                "text": "Yes , okay .",
                "words": [],
                "speaker_id": "SPEAKER_00",
            },
            {
                "start": 11.0,
                "end": 14.2,
                "text": "We will sell it for 25 euros . It must be user -friendly .",
                "words": [],
                "speaker_id": "SPEAKER_01",
            },
        ],
        "diarization": {"warnings": ["short_segment_warning"]},
    }
    input_file = tmp_path / "ES2004a.json"
    input_file.write_text(json.dumps(sample), encoding="utf-8")

    result = preprocess_meeting(input_file, short_threshold=0.8)

    assert result["meeting_id"] == "ES2004a"
    assert result["preprocessing"]["stage"] == "stage3_cleaned"
    assert result["preprocessing"]["segment_count"] == 2
    assert result["preprocessing"]["short_segment_count"] == 1
    assert result["preprocessing"]["diarization_warnings"] == ["short_segment_warning"]

    seg0 = result["segments"][0]
    assert seg0["speaker_id"] == "SPEAKER_00"
    assert seg0["raw_text"] == "Yes , okay ."
    assert seg0["cleaned_text"] == "Yes, okay."
    assert seg0["is_short_segment"] is True

    seg1 = result["segments"][1]
    assert seg1["speaker_id"] == "SPEAKER_01"
    assert seg1["is_short_segment"] is False
    assert seg1["sentences"] == [
        "We will sell it for 25 euros.",
        "It must be user-friendly.",
    ]
