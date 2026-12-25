"""MeetingMind viewer. Run from the repository root:  py -m streamlit run Dina/app.py"""
import importlib.util
import json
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


def process(raw: bytes) -> tuple[dict, dict]:
    """Run an uploaded transcript through Malak's cleaning, then Fatma's action items."""
    from action_extractor import extract_action_items

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "upload.json"
        path.write_bytes(raw)
        cleaned = malak().preprocess_meeting(path)
    items, _ = extract_action_items(cleaned["segments"])
    return cleaned, {"action_items": items}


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
    data = None if uploaded else load("stage4_summaries", meeting)
    if data:
        st.write(data["summary"])
        st.subheader("Key points")
        for point in data.get("key_points", []):
            st.markdown(f"- {point}")
    else:
        st.info("No summary for this meeting. Summaries are not generated for uploaded files.")

with tabs[2]:
    data = None if uploaded else load("stage5_decisions", meeting)
    if data is None:
        st.info("Decision extraction is not ready yet.")
    elif not data.get("decisions"):
        st.info("No decisions were found in this meeting.")
    else:
        st.dataframe(data["decisions"], width="stretch", hide_index=True)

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
