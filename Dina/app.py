"""MeetingMind viewer. Run from the repository root:  py -m streamlit run Dina/app.py"""
import json
from pathlib import Path

import streamlit as st

SHARED = Path(__file__).resolve().parent.parent / "shared"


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
tabs = st.tabs(["Transcript", "Summary", "Decisions", "Action items"])

with tabs[0]:
    data = load("stage3_cleaned", meeting)
    search = st.text_input("Search the transcript")
    rows = [
        {"Time": clock(s["start"]), "Speaker": s.get("speaker_id", ""), "Text": s.get("cleaned_text") or s["text"]}
        for s in data["segments"]
    ]
    rows = [r for r in rows if search.lower() in r["Text"].lower()]
    st.dataframe(rows, width="stretch", hide_index=True, height=500)

with tabs[1]:
    data = load("stage4_summaries", meeting)
    if data:
        st.write(data["summary"])
        st.subheader("Key points")
        for point in data.get("key_points", []):
            st.markdown(f"- {point}")
    else:
        st.info("No summary for this meeting yet.")

with tabs[2]:
    data = load("stage5_decisions", meeting)
    if data is None:
        st.info("Decision extraction is not ready yet.")
    elif not data.get("decisions"):
        st.info("No decisions were found in this meeting.")
    else:
        st.dataframe(data["decisions"], width="stretch", hide_index=True)

with tabs[3]:
    data = load("stage6_action_items", meeting)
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
