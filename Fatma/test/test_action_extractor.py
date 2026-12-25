import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from action_extractor import build_sentences, classify, extract_action_items  # noqa: E402
from assignee_extractor import extract_assignee  # noqa: E402
from deadline_extractor import extract_deadline  # noqa: E402


def seg(text, start=0.0, speaker="SPEAKER_00"):
    return {"start": start, "end": start + 1, "cleaned_text": text, "speaker_id": speaker}


def test_own_commitment():
    item = extract_action_items([seg("I will send the report by Friday.")])[0][0]
    assert item["assignee"] == "SPEAKER_00"
    assert item["deadline"] == "by Friday"
    assert item["missing_fields"] == []


def test_role_assignment():
    assert extract_assignee("The industrial designer will do the concept.", "SPEAKER_01") == (
        "Industrial Designer", "role")


def test_request_leaves_assignee_unknown():
    item = extract_action_items([seg("Can you check the budget?")])[0][0]
    assert item["assignee"] is None
    assert "assignee" in item["missing_fields"]


def test_ignores_small_talk_and_negation():
    for text in ["I'll go first.", "I'll say they're free-spirited.", "We don't need to send it."]:
        assert classify(text) is None


def test_joins_split_sentence():
    sentences = build_sentences([seg("I will send", 0), seg("the minutes.", 1)])
    assert [s["text"] for s in sentences] == ["I will send the minutes."]


def test_speaker_change_splits():
    assert len(build_sentences([seg("I will", 0), seg("okay", 1, "SPEAKER_01")])) == 2


def test_no_deadline_from_previous_sentence():
    items, _ = extract_action_items([seg("We meet again in 30 minutes.", 0),
                                     seg("I will prepare the slides.", 1)])
    assert items[0]["deadline"] is None


def test_meeting_time_is_not_a_deadline():
    assert extract_deadline("The next meeting starts in 30 minutes.") is None


@pytest.mark.parametrize("text", [
    "There's something we have to find out, I think.",
    "I assume it would cost extra, but maybe we'll find out how much that does cost.",
    "I always think it's restrictive just to say that you have to design a remote.",
    "I'm just wondering how much you need to send the data.",
])
def test_discussion_is_not_an_action_item(text):
    assert extract_action_items([seg(text)])[0] == []


def test_suggestion_goes_to_review():
    items, review = extract_action_items([seg("Maybe we should do some research.")])
    assert items == [] and review[0]["type"] == "suggestion"


def test_sentences_in_one_segment_get_their_own_times():
    words = [{"text": " " + w, "start": t, "end": t + 1} for w, t in
             [("I", 0), ("agree.", 1), ("I", 30), ("will", 31), ("check.", 32)]]
    segment = {"start": 0, "end": 40, "speaker_id": "SPEAKER_00",
               "cleaned_text": "I agree. I will check.", "words": words}
    first, second = build_sentences([segment])
    assert (first["start"], first["end"]) == (0, 2)
    assert (second["start"], second["end"]) == (30, 33)


def test_no_deadline():
    assert extract_deadline("The next button is big.") is None
