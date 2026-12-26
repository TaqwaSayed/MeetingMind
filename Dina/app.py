"""MeetingMind viewer. Run from the repository root:  py -m streamlit run Dina/app.py"""
import importlib.util
import json
from importlib.machinery import SourceFileLoader
import sys
import tempfile
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
SHARED = ROOT / "shared"
sys.path.insert(0, str(ROOT / "Fatma" / "src"))


def malak():
    """Load Malak's script by path, whatever its file name is (preprocess.py or 'preprocess (1).py')."""
    path = sorted((ROOT / "Malak").glob("preprocess*.py"))[0]
    spec = importlib.util.spec_from_file_location("malak_preprocess", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def hend():
    """Load Hend's script by path (the file is 'decision_extractor', with or without .py)."""
    path = sorted((ROOT / "Hend" / "src").glob("decision_extractor*"))[0]
    loader = SourceFileLoader("hend_decisions", str(path))
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader(loader.name, loader))
    loader.exec_module(module)
    return module


def summarize(segments: list) -> dict:
    """Summarize with Manna's TextRank method (no model download)."""
    if str(ROOT / "Manna") not in sys.path:
        sys.path.insert(0, str(ROOT / "Manna"))
    from summarization import loader, textrank, writer

    text = " ".join(s.get("cleaned_text") or s["text"] for s in segments)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "meeting.json"
        path.write_text(json.dumps({"meeting_id": "upload", "transcript": text}), encoding="utf-8")
        meeting = loader.load_meeting(path)
    # A third of the words at most, so a short recording is not simply repeated.
    summary, _ = textrank.textrank_summary(meeting["sentences"], max(30, min(120, len(text.split()) // 3)))
    return {"summary": summary, "key_points": writer.bullets(summary)}


def process(raw: bytes) -> tuple[dict, dict]:
    """Run an uploaded transcript through Malak's cleaning, then Manna's summary, Hend's decisions and Fatma's action items."""
    from action_extractor import extract_action_items

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "upload.json"
        path.write_bytes(raw)
        cleaned = malak().preprocess_meeting(path)
    items, _ = extract_action_items(cleaned["segments"])
    decisions, review = hend().extract_decisions(cleaned["segments"])
    return cleaned, {**summarize(cleaned["segments"]), "action_items": items, "decisions": decisions, "review_candidates": review}


def load(stage: str, meeting_id: str) -> dict | None:
    path = SHARED / stage / f"{meeting_id}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def clock(seconds: float) -> str:
    return f"{int(seconds) // 60:02d}:{int(seconds) % 60:02d}"


st.set_page_config(page_title="MeetingMind", layout="wide")
st.title("MeetingMind")

meetings = sorted(p.stem for p in (SHARED / "stage3_cleaned").glob("*.json"))
if not meetings:
    st.error("No meetings found in shared/stage3_cleaned. Check that app.py is inside the Dina folder.")
    st.stop()

meeting = st.sidebar.selectbox("Meeting", meetings)
upload = st.sidebar.file_uploader("Or upload a transcript (JSON)", type="json")
uploaded = None
if upload:
    try:
        uploaded = process(upload.getvalue())
        st.sidebar.success("Showing the uploaded file. Remove it to go back to the list.")
    except (ValueError, KeyError, TypeError, AttributeError):
        st.sidebar.error("This file is not a transcript. It needs a 'segments' list with start, end and text.")
tabs = st.tabs(["Transcript", "Summary", "Decisions", "Action items"])

with tabs[0]:
    data = uploaded[0] if uploaded else load("stage3_cleaned", meeting)
    search = st.text_input("Search the transcript")
    rows = [
        {"Time": clock(s["start"]), "Speaker": s.get("speaker_id") or "", "Text": s.get("cleaned_text") or s["text"]}
        for s in data["segments"]
    ]
    rows = [r for r in rows if search.lower() in r["Text"].lower()]
    st.dataframe(rows, width="stretch", hide_index=True, height=500)

with tabs[1]:
    data = uploaded[1] if uploaded else load("stage4_summaries", meeting)
    if data and data["summary"]:
        st.write(data["summary"])
        st.subheader("Key points")
        for point in data.get("key_points", []):
            st.markdown(f"- {point}")
    else:
        st.info("No summary for this meeting.")

with tabs[2]:
    data = uploaded[1] if uploaded else load("stage5_decisions", meeting)

    def decision_rows(entries):
        return [
            {
                "Time": clock(d["evidence"]["start"]),
                "Speaker": d["evidence"].get("speaker_id") or "",
                "Decision": d["decision"],
            }
            for d in entries
        ]

    if data is None:
        st.info("No decisions file for this meeting yet.")
    else:
        if data["decisions"]:
            st.dataframe(decision_rows(data["decisions"]), width="stretch", hide_index=True)
        else:
            st.info("No decisions were found in this meeting.")
        if data.get("review_candidates"):
            with st.expander("Possible decisions (need a manual check)"):
                st.dataframe(decision_rows(data["review_candidates"]), width="stretch", hide_index=True)

with tabs[3]:
    data = uploaded[1] if uploaded else load("stage6_action_items", meeting)
    if data is None:
        st.info("No action items file for this meeting yet.")
    elif not data["action_items"]:
        st.info("No action items were found in this meeting.")
    else:
        st.dataframe(
            [
                {
                    "Task": a["task"],
                    "Owner": a.get("assignee") or "Not specified",
                    "Deadline": str(a.get("deadline") or "Not specified"),
                }
                for a in data["action_items"]
            ],
            width="stretch",
            hide_index=True,
        )
