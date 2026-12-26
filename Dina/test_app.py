"""System tests for the MeetingMind app. Run from the repository root:  py -m pytest Dina -v"""
import importlib.util
import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parent / "app.py"
STAGE2 = APP.parent.parent / "shared" / "stage2_diarization"

spec = importlib.util.spec_from_file_location("dina_app", APP)
app = importlib.util.module_from_spec(spec)
spec.loader.exec_module(app)


def open_app():
    return AppTest.from_file(str(APP), default_timeout=60).run()


def test_app_opens_without_errors():
    at = open_app()
    assert not at.exception
    assert len(at.tabs) == 4


def test_all_meetings_are_listed_and_open():
    at = open_app()
    meetings = at.sidebar.selectbox[0].options
    assert len(meetings) == 20
    for meeting in meetings:
        at.sidebar.selectbox[0].set_value(meeting).run()
        assert not at.exception, meeting


def test_search_filters_the_transcript():
    at = open_app()
    total = len(at.dataframe[0].value)
    at.text_input[0].set_value("agenda").run()
    found = at.dataframe[0].value
    assert 0 < len(found) < total
    assert all("agenda" in text.lower() for text in found["Text"])


def test_upload_is_cleaned_and_gives_action_items():
    cleaned, actions = app.process((STAGE2 / "TS3003a.json").read_bytes())
    assert all("cleaned_text" in s for s in cleaned["segments"])
    assert len(actions["action_items"]) == 4


def test_filler_words_are_removed():
    raw = {"segments": [{"start": 0.0, "end": 2.0, "text": "Um, I will send the report.", "speaker_id": "SPEAKER_00"}]}
    cleaned, actions = app.process(json.dumps(raw).encode())
    assert cleaned["segments"][0]["cleaned_text"] == "I will send the report."
    assert actions["action_items"][0]["assignee"] == "SPEAKER_00"
    assert actions["action_items"][0]["deadline"] is None


def test_deadline_is_extracted():
    raw = {"segments": [{"start": 0.0, "end": 2.0, "text": "I will send the report by Friday.", "speaker_id": "SPEAKER_01"}]}
    _, actions = app.process(json.dumps(raw).encode())
    assert actions["action_items"][0]["deadline"].lower() == "by friday"


@pytest.mark.parametrize("bad", [b"not json", b"[]", b'{"segments": [{"text": "no times"}]}'])
def test_bad_file_is_rejected(bad):
    with pytest.raises((ValueError, KeyError, TypeError, AttributeError)):
        app.process(bad)


def test_upload_gives_decisions():
    raw = {"segments": [{"start": 0.0, "end": 3.0, "text": "We decided to use a yellow case.", "speaker_id": "SPEAKER_00"}]}
    _, results = app.process(json.dumps(raw).encode())
    assert results["decisions"][0]["decision"] == "We decided to use a yellow case."


def test_upload_gives_summary():
    _, results = app.process((STAGE2 / "TS3003a.json").read_bytes())
    assert 0 < len(results["summary"].split()) <= 120
    assert results["key_points"]


def test_bad_recording_is_rejected():
    with pytest.raises(ValueError):
        app.transcribe_audio(b"not audio", ".mp3", 2)
