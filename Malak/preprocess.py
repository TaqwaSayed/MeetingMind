from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


def clean_text_conservative(text: str) -> str:
    """Clean spacing and minor STT punctuation artifacts without altering meaning."""
    cleaned = text.replace("\u00a0", " ")
    # Collapse repeated whitespace
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    # Fix spaces around hyphens in split STT tokens like "user -friendly" or "tele -text"
    cleaned = re.sub(r"\s*-\s*", "-", cleaned)
    # Remove space before punctuation marks
    cleaned = re.sub(r"\s+([,?.!:])", r"\1", cleaned)
    # Normalize 4+ dots to ellipsis
    cleaned = re.sub(r"\.{4,}", "...", cleaned)
    return cleaned


def split_sentences_conservative(text: str) -> list[str]:
    """Split cleaned segment text into sentences while preserving abbreviations and decimals."""
    if not text:
        return []
    # Protect common abbreviations and decimal numbers temporarily
    protected = re.sub(r"\b(Mr|Mrs|Ms|Dr|Prof|vs|etc)\.", r"\1<DOT>", text)
    protected = re.sub(r"(?<=\d)\.(?=\d)", "<DOT>", protected)

    parts = re.split(r"(?<=[.!?])\s+", protected)
    sentences = [p.replace("<DOT>", ".").strip() for p in parts if p.strip()]
    return sentences or [text]


def preprocess_meeting(input_path: Path, short_threshold: float = 0.8) -> dict[str, Any]:
    data = json.loads(input_path.read_text(encoding="utf-8"))
    meeting_id = data.get("meeting_id") or input_path.stem
    raw_segments = data.get("segments", [])
    diarization = data.get("diarization", {})

    processed_segments: list[dict[str, Any]] = []
    for seg in raw_segments:
        raw_text = seg.get("text", "")
        cleaned_text = clean_text_conservative(raw_text)
        start = seg.get("start")
        end = seg.get("end")
        duration = (
            round(float(end) - float(start), 4)
            if isinstance(start, (int, float)) and isinstance(end, (int, float))
            else None
        )

        new_seg = dict(seg)
        new_seg["raw_text"] = raw_text
        new_seg["cleaned_text"] = cleaned_text
        new_seg["sentences"] = split_sentences_conservative(cleaned_text)
        new_seg["is_short_segment"] = duration is not None and duration < short_threshold
        processed_segments.append(new_seg)

    return {
        "meeting_id": meeting_id,
        "source_file": data.get("source_file"),
        "language": data.get("language"),
        "preprocessing": {
            "stage": "stage3_cleaned",
            "owner": "Malak",
            "conservative_cleaning": True,
            "short_segment_threshold_seconds": short_threshold,
            "diarization_warnings": diarization.get("warnings", []),
            "segment_count": len(processed_segments),
            "short_segment_count": sum(1 for s in processed_segments if s["is_short_segment"]),
        },
        "segments": processed_segments,
        "diarization": diarization,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3 conservative text preprocessing.")
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("shared/stage2_diarization"),
        help="Directory containing stage 2 diarization JSON files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("shared/stage3_cleaned"),
        help="Agreed output directory for cleaned stage 3 JSON files.",
    )
    parser.add_argument(
        "--only",
        type=str,
        default=None,
        help="Process a single meeting_id (e.g. ES2004a).",
    )
    parser.add_argument(
        "--short-threshold",
        type=float,
        default=0.8,
        help="Threshold in seconds to flag short segments.",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.only:
        files = [args.input_dir / f"{args.only}.json"]
    else:
        files = sorted(args.input_dir.glob("*.json"))

    for path in files:
        if not path.exists():
            raise FileNotFoundError(f"Input JSON not found: {path}")
        result = preprocess_meeting(path, short_threshold=args.short_threshold)
        out_path = args.output_dir / f"{result['meeting_id']}.json"
        out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Wrote {out_path} ({result['preprocessing']['segment_count']} segments)")


if __name__ == "__main__":
    main()
