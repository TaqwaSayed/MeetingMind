"""The JSON the frontend reads: one file per meeting in shared/stage4_summaries."""
import json
import re
from pathlib import Path

from config import settings

SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
COLUMNS = (("meeting", "left"), ("method", "left"), ("words", "right"),
           ("rouge1", "right"), ("rouge2", "right"), ("rougeL", "right"))
ROUGE_KEYS = ("rouge1", "rouge2", "rougeL")


def bullets(summary, most=None, min_words=None):
    """At most 6 key points: the sentences of the summary that are at least 4 words long."""
    most = settings.key_point_limit if most is None else most
    min_words = settings.key_point_min_words if min_words is None else min_words
    return [p.strip() for p in SENTENCE_SPLIT.split(summary) if len(p.split()) >= min_words][:most]


def source_label(transcript_path, root):
    """Where the transcript came from, as written inside the JSON (relative to the repository root)."""
    path = Path(transcript_path).resolve()
    try:
        return path.relative_to(Path(root).resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def build_record(meeting_id, transcript_path, root, textrank_text, textrank_rouge,
                 bart_text, bart_rouge):
    """One meeting's record: the chosen summary and its key points, plus both methods' scores."""
    chosen = "textrank"
    if bart_rouge and bart_rouge.get("rougeL", 0) > textrank_rouge.get("rougeL", 0):
        chosen = "bart"
    summary = textrank_text if chosen == "textrank" else bart_text

    return {
        "meeting_id": meeting_id,
        "stage": "stage4_summaries",
        "source": source_label(transcript_path, root),
        "methods": {
            "textrank": {"summary": textrank_text, "rouge": textrank_rouge},
            "bart": {"summary": bart_text, "rouge": bart_rouge},
        },
        "chosen_method": chosen,
        "summary": summary,
        "key_points": bullets(summary),
    }


def write_record(record, output_dir):
    """Write {meeting_id}.json and return its path."""
    path = Path(output_dir) / ("%s.json" % record["meeting_id"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return path


def read_records(output_dir):
    """Every record already written to the output folder, in file order."""
    directory = Path(output_dir)
    if not directory.is_dir():
        return []
    records = []
    for path in sorted(directory.glob("*.json")):
        try:
            records.append(json.loads(path.read_text(encoding="utf-8")))
        except json.JSONDecodeError:
            continue
    return records


def results_rows(output_dir):
    """One row per method per meeting, read back from the output files."""
    rows = []
    for record in read_records(output_dir):
        for method in ("textrank", "bart"):
            entry = record.get("methods", {}).get(method, {})
            summary = entry.get("summary", "")
            if method == "bart" and not summary:
                continue
            row = {"meeting": record["meeting_id"], "method": method,
                   "words": len(summary.split())}
            rouge = entry.get("rouge") or {}
            for key in ROUGE_KEYS:
                row[key] = rouge.get(key)
            rows.append(row)
    return sorted(rows, key=lambda row: (row["meeting"], row["method"]))


def format_table(rows):
    """The results table: meeting, method, words, ROUGE-1/2/L F1."""
    cells = []
    for row in rows:
        cells.append([str(row["meeting"]), str(row["method"]), str(row["words"])] +
                     ["-" if row.get(key) is None else "%.4f" % row[key] for key in ROUGE_KEYS])
    if not cells:
        return "no results yet"
    widths = [max(len(name), *(len(cell[i]) for cell in cells))
              for i, (name, _) in enumerate(COLUMNS)]
    lines = ["  ".join(name.ljust(widths[i]) if align == "left" else name.rjust(widths[i])
                       for i, (name, align) in enumerate(COLUMNS)).rstrip()]
    for cell in cells:
        lines.append("  ".join(value.ljust(widths[i]) if align == "left" else value.rjust(widths[i])
                               for i, (value, (_, align)) in enumerate(zip(cell, COLUMNS))).rstrip())
    return "\n".join(lines)


def table_caption(rows):
    """The line printed under the table."""
    meetings, count = len({row["meeting"] for row in rows}), len(rows)
    return "%d meeting%s, %d row%s" % (meetings, "" if meetings == 1 else "s", count, "" if count == 1 else "s")
