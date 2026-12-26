"""MeetingMind viewer. Run from the repository root:  py -m streamlit run Dina/app.py"""
import html
import importlib.util
import json
import os
import subprocess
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


@st.cache_data(show_spinner=False)
def transcribe_audio(raw: bytes, suffix: str, speakers: int) -> bytes:
    """Run Taqwa's and Farha's code on a recording and return the transcript JSON.

    It runs as a separate program because Taqwa and Manna both have a module called 'config'.
    """
    with tempfile.TemporaryDirectory() as folder:
        audio = Path(folder) / f"upload{suffix}"
        audio.write_bytes(raw)
        run = subprocess.run(
            [sys.executable, str(ROOT / "Dina" / "audio_pipeline.py"), str(audio), str(speakers)],
            cwd=folder, capture_output=True, encoding="utf-8", errors="replace",
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        )
        result = Path(folder) / "upload_transcript.json"
        if run.returncode or not result.is_file():
            lines = run.stderr.strip().splitlines()
            raise ValueError(lines[-1] if lines else "The recording could not be processed.")
        return result.read_bytes()


def load(stage: str, meeting_id: str) -> dict | None:
    path = SHARED / stage / f"{meeting_id}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def clock(seconds: float) -> str:
    return f"{int(seconds) // 60:02d}:{int(seconds) % 60:02d}"


# One colour per speaker, used in both the timeline and the transcript.
COLOURS = [("#4f7cac", "🔵"), ("#d08c60", "🟠"), ("#6a9f7a", "🟢"), ("#8e7dbe", "🟣"), ("#c06c6c", "🔴"), ("#c2a14d", "🟡")]

STYLE = """<style>
.block-container {max-width:1150px; padding-top:3rem}
.hero {border-left:5px solid #2f7f86; padding:.2rem 0 .2rem 1.1rem; margin-bottom:1.6rem}
.hero h1 {margin:0; padding:0; font-size:2rem; letter-spacing:-.01em}
.hero p {margin:.25rem 0 0; opacity:.7}
.timeline {position:relative; height:14px; background:rgba(128,128,128,.14); border-radius:7px; overflow:hidden; margin-top:1.2rem}
.timeline span {position:absolute; top:0; height:100%}
.legend {display:flex; flex-wrap:wrap; gap:1.2rem; margin:.6rem 0 1.2rem; font-size:.85rem; opacity:.8}
[data-testid="stMetric"] {background:rgba(47,127,134,.08); border-radius:10px; padding:.8rem 1rem}
.stTabs [data-baseweb="tab-list"] {gap:1.8rem}
.stTabs [aria-selected="true"] {color:#2f7f86}
.stTabs [data-baseweb="tab-highlight"] {background:#2f7f86}
.summary {line-height:1.75; max-width:70ch; font-size:1.05rem}
</style>"""


def speaker_colours(segments: list) -> dict:
    names = sorted({str(s.get("speaker_id") or "Unknown") for s in segments})
    return {name: COLOURS[i % len(COLOURS)] for i, name in enumerate(names)}


def timeline(segments: list, colours: dict) -> str:
    """A bar showing who spoke when."""
    end = max((s["end"] for s in segments), default=0) or 1
    bars = "".join(
        f'<span style="left:{s["start"] / end * 100:.2f}%;width:{max(s["end"] - s["start"], 0) / end * 100:.2f}%;'
        f'background:{colours[str(s.get("speaker_id") or "Unknown")][0]}"></span>'
        for s in segments
    )
    legend = "".join(f"<div>{dot} {html.escape(name)}</div>" for name, (_, dot) in colours.items())
    return f'<div class="timeline">{bars}</div><div class="legend">{legend}</div>'


st.set_page_config(page_title="MeetingMind", page_icon="🎙️", initial_sidebar_state="expanded", layout="wide")
st.markdown(STYLE, unsafe_allow_html=True)
st.markdown(
    '<div class="hero"><h1>MeetingMind</h1><p>Who said what, what was decided, and who does what next.</p></div>',
    unsafe_allow_html=True,
)

meetings = sorted(p.stem for p in (SHARED / "stage3_cleaned").glob("*.json"))
if not meetings:
    st.error("No meetings found in shared/stage3_cleaned. Check that app.py is inside the Dina folder.")
    st.stop()

st.sidebar.header("Choose a meeting")
meeting = st.sidebar.selectbox("Saved meetings", meetings)
st.sidebar.divider()
st.sidebar.header("Or add your own")
upload = st.sidebar.file_uploader("Recording (MP3, WAV) or transcript (JSON)", type=["mp3", "wav", "json"])
speakers = st.sidebar.number_input("Number of speakers in the recording", 1, 6, 2)
uploaded = None
if upload:
    suffix = Path(upload.name).suffix.lower()
    try:
        raw = upload.getvalue()
        if suffix != ".json":
            with st.spinner("Turning speech into text. This can take a few minutes."):
                raw = transcribe_audio(raw, suffix, int(speakers))
            st.sidebar.download_button("Download the transcript", raw, f"{Path(upload.name).stem}_transcript.json")
        uploaded = process(raw)
        st.sidebar.success("Showing your file. Remove it to go back to the saved meetings.")
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        if suffix == ".json":
            st.sidebar.error("This file is not a transcript. It needs a 'segments' list with start, end and text.")
        else:
            st.sidebar.error(f"The recording could not be processed: {error}")

transcript = uploaded[0] if uploaded else load("stage3_cleaned", meeting)
segments = transcript["segments"]
colours = speaker_colours(segments)
found_decisions = uploaded[1] if uploaded else load("stage5_decisions", meeting)
found_actions = uploaded[1] if uploaded else load("stage6_action_items", meeting)

cards = st.columns(4)
cards[0].metric("Length", clock(max((s["end"] for s in segments), default=0)))
cards[1].metric("Speakers", len(colours))
cards[2].metric("Decisions", len(found_decisions["decisions"]) if found_decisions else "–")
cards[3].metric("Action items", len(found_actions["action_items"]) if found_actions else "–")
st.markdown(timeline(segments, colours), unsafe_allow_html=True)

tabs = st.tabs(["📝 Transcript", "📌 Summary", "✅ Decisions", "📋 Action items"])

with tabs[0]:
    search = st.text_input("Search the transcript")
    rows = [
        {"Time": clock(s["start"]), "Speaker": "{1} {0}".format(str(s.get("speaker_id") or "Unknown"), colours[str(s.get("speaker_id") or "Unknown")][1]), "Text": s.get("cleaned_text") or s["text"]}
        for s in segments
    ]
    rows = [r for r in rows if search.lower() in r["Text"].lower()]
    st.dataframe(rows, width="stretch", hide_index=True, height=500,
                 column_config={"Time": st.column_config.TextColumn(width="small"),
                                "Speaker": st.column_config.TextColumn(width="small"),
                                "Text": st.column_config.TextColumn(width="large")})

with tabs[1]:
    data = uploaded[1] if uploaded else load("stage4_summaries", meeting)
    if data and data["summary"]:
        st.markdown(f'<div class="summary">{html.escape(data["summary"])}</div>', unsafe_allow_html=True)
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
