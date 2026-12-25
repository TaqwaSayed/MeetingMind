"""Read a stage-2 diarization file and cut it into the sentence units both methods use."""
import json
import re
from pathlib import Path

SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
MAX_PIECE_WORDS = 40        # a long run-on sentence becomes several pieces of at most this many words


def load_meeting(path):
    """Read a stage-2 file. Use paragraphs if they are there, otherwise the transcript."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("paragraphs"):
        turns = [{"speaker": p["speaker_id"], "text": p["text"]} for p in data["paragraphs"]]
    else:
        turns = [{"speaker": "", "text": data.get("transcript", "")}]

    sentences = []
    for turn in turns:
        for piece in SENTENCE_SPLIT.split(turn["text"]):
            words = piece.split()
            if not words:
                continue
            for i in range(0, len(words), MAX_PIECE_WORDS):
                sentences.append({"speaker": turn["speaker"],
                                  "text": " ".join(words[i:i + MAX_PIECE_WORDS])})
    return {"id": data["meeting_id"], "turns": turns, "sentences": sentences}


def build_document(sentences):
    """The transcript with a speaker label in front of each turn, so the model sees who is talking."""
    turns, last = [], ""
    for sentence in sentences:
        if sentence["speaker"] and sentence["speaker"] != last:
            turns.append(sentence["speaker"] + ":")
            last = sentence["speaker"]
        turns.append(sentence["text"])
    return " ".join(turns)


def find_transcripts(directory):
    """Every meeting transcript in a folder, sorted; the other stages' report files are skipped."""
    return sorted(p for p in Path(directory).glob("*.json") if not p.stem.endswith("_report"))
