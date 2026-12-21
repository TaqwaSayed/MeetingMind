import json
from pathlib import Path
import pytest

from preprocess import (
    clean_text_conservative,
    split_sentences_conservative,
    preprocess_meeting,
    tokenize,
    is_meeting_file,
    remove_fillers,
    build_paragraphs,
)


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


def test_tokenize_keeps_numbers_contractions_and_hyphens():
    tokens = tokenize("We wouldn't pay \u00a317.50 for a user-friendly model...")
    assert tokens == [
        "We", "wouldn't", "pay", "\u00a3", "17.50", "for", "a",
        "user-friendly", "model", "...",
    ]


def test_preprocess_meeting_adds_tokens_and_keeps_top_level_fields(tmp_path: Path):
    sample = {
        "meeting_id": "ES2004a",
        "audio_duration_seconds": 1234.5,
        "model": "whisper",
        "segments": [
            {"start": 0.0, "end": 2.0, "text": "It costs 25 euros .", "words": [], "speaker_id": "SPEAKER_00"}
        ],
        "diarization": {"warnings": []},
    }
    f = tmp_path / "ES2004a.json"
    f.write_text(json.dumps(sample), encoding="utf-8")

    result = preprocess_meeting(f)

    assert result["segments"][0]["tokens"] == ["It", "costs", "25", "euros", "."]
    assert result["audio_duration_seconds"] == 1234.5
    assert result["model"] == "whisper"


def test_is_meeting_file_rejects_reports(tmp_path: Path):
    report = tmp_path / "diarization_report.json"
    report.write_text(json.dumps({"summary": "x"}), encoding="utf-8")
    meeting = tmp_path / "ES2004a.json"
    meeting.write_text(json.dumps({"segments": []}), encoding="utf-8")
    assert is_meeting_file(report) is False
    assert is_meeting_file(meeting) is True


def test_remove_fillers_removes_only_hesitation_sounds():
    cases = {
        "So, um, we agreed.": "So we agreed.",
        "Um, we agreed.": "We agreed.",
        "Yes. Uh, we agreed.": "Yes. We agreed.",
        "We need a remote, um.": "We need a remote.",
        "Um.": "",
        "Yes. Um. Okay.": "Yes. Okay.",
        "Uh-huh, okay, yeah.": "Uh-huh, okay, yeah.",      # back-channel words are kept
        "Her umbrella is here.": "Her umbrella is here.",     # words that only contain um/er are kept
        "It costs 25 euros, uh, maybe 17.50.": "It costs 25 euros maybe 17.50.",
    }
    for raw, expected in cases.items():
        assert remove_fillers(raw) == expected, raw


def test_fillers_flag_and_empty_segment_handling(tmp_path: Path):
    sample = {
        "meeting_id": "M1",
        "segments": [
            {"start": 0.0, "end": 1.0, "text": "Um, we agreed .", "words": [], "speaker_id": "S0"},
            {"start": 1.2, "end": 1.5, "text": "Uh .", "words": [], "speaker_id": "S1"},
        ],
        "diarization": {"warnings": []},
    }
    f = tmp_path / "M1.json"
    f.write_text(json.dumps(sample), encoding="utf-8")

    on = preprocess_meeting(f)
    assert on["segments"][0]["cleaned_text"] == "We agreed."
    assert on["segments"][0]["raw_text"] == "Um, we agreed ."
    assert on["segments"][1]["cleaned_text"] == ""
    assert on["segments"][1]["sentences"] == [] and on["segments"][1]["tokens"] == []
    assert on["segments"][1]["paragraph_id"] is None
    assert on["preprocessing"]["fillers_removed"] is True

    off = preprocess_meeting(f, strip_fillers=False)
    assert off["segments"][0]["cleaned_text"] == "Um, we agreed."
    assert off["preprocessing"]["fillers_removed"] is False


def test_build_paragraphs_groups_by_speaker_and_gap():
    def seg(start, end, speaker, text):
        return {"start": start, "end": end, "speaker_id": speaker, "cleaned_text": text}

    segs = [
        seg(0.0, 2.0, "A", "We need a"),
        seg(2.5, 4.0, "A", "remote control."),   # gap 0.5 -> same paragraph, sentence repaired
        seg(4.2, 5.0, "B", "Okay."),               # speaker change -> new paragraph
        seg(9.0, 10.0, "B", "Fine."),              # gap 4.0 > 2.0 -> new paragraph
    ]
    paragraphs = build_paragraphs(segs, gap=2.0)

    assert [p["segment_indices"] for p in paragraphs] == [[0, 1], [2], [3]]
    assert paragraphs[0]["text"] == "We need a remote control."
    assert paragraphs[0]["sentences"] == ["We need a remote control."]
    assert paragraphs[0]["start"] == 0.0 and paragraphs[0]["end"] == 4.0
    assert [s["paragraph_id"] for s in segs] == ["P0001", "P0001", "P0002", "P0003"]
