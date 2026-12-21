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


# Hesitation sounds only (um, uh, uhm, er, erm). Words that carry meaning
# (okay, yeah, right, uh-huh, mm-hmm, hmm, you know, I mean) are NEVER removed.
_FILLER = r"(?<![\w'\-])(?:uh+m*|um+|erm?)(?![\w'\-])"


def remove_fillers(text: str) -> str:
    """Remove hesitation sounds (um/uh/er) and tidy the punctuation they leave behind."""
    if not text:
        return text
    started_with_filler = re.match(rf"\s*{_FILLER}", text, flags=re.I) is not None
    t = text
    # "so, um, we" -> "so we"
    t = re.sub(rf",\s*{_FILLER}\s*,", " ", t, flags=re.I)
    # sentence start: "Um, we agreed" / "Yes. Uh, we agreed" -> capitalised next word
    t = re.sub(
        rf"(^|(?<=[.?!])\s+){_FILLER}[,\s]*([A-Za-z])",
        lambda m: m.group(1) + m.group(2).upper(),
        t,
        flags=re.I,
    )
    # trailing: "we agreed, um." -> "we agreed."
    t = re.sub(rf",\s*{_FILLER}(?=\s*[.?!]|\s*$)", "", t, flags=re.I)
    # any remaining filler
    t = re.sub(rf"{_FILLER}\s*", "", t, flags=re.I)
    # tidy leftovers
    t = re.sub(r"\s+", " ", t).strip()
    t = re.sub(r"([.?!])\s+[.?!,]+(?=\s|$)", r"\1", t)  # "Yes. . Okay." -> "Yes. Okay."
    t = re.sub(r",\s*,", ",", t)
    t = re.sub(r"\s+([,?.!:])", r"\1", t)
    t = re.sub(r"^[,.;:\s]+", "", t)
    if started_with_filler and t and t[0].islower():
        t = t[0].upper() + t[1:]
    return t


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


# Word tokenizer: keeps numbers (17.50), contractions (wouldn't) and hyphenated
# words (user-friendly) as ONE token; punctuation marks become separate tokens.
TOKEN_RE = re.compile(
    r"\.\.\."                                   # ellipsis
    r"|\d+(?:[.,]\d+)*"                         # numbers: 25, 17.50, 1,000
    r"|[^\W\d_]+(?:['\u2019\-][^\W\d_]+)*"      # words, contractions, hyphenated words
    r"|[^\w\s]"                                 # any other single symbol: , . ? ! £ %
)


def tokenize(text: str) -> list[str]:
    """Split cleaned text into word and punctuation tokens (no external libraries)."""
    return TOKEN_RE.findall(text)


def is_meeting_file(path: Path) -> bool:
    """True only for real meeting JSONs (a dict with a 'segments' list)."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(data, dict) and isinstance(data.get("segments"), list)


def build_paragraphs(segments: list[dict[str, Any]], gap: float) -> list[dict[str, Any]]:
    """Group consecutive segments of the same speaker into paragraphs.

    A new paragraph starts when the speaker changes or the silence between two
    segments is longer than `gap` seconds. Segments whose cleaned text is empty
    are skipped (their paragraph_id is None). Each segment gets a `paragraph_id`.
    """
    paragraphs: list[dict[str, Any]] = []
    texts: list[list[str]] = []
    current: dict[str, Any] | None = None

    for idx, seg in enumerate(segments):
        if not seg.get("cleaned_text"):
            seg["paragraph_id"] = None
            continue
        start, end, speaker = seg.get("start"), seg.get("end"), seg.get("speaker_id")

        same_paragraph = False
        if current is not None and current["speaker_id"] == speaker:
            prev_end = current["end"]
            if all(isinstance(v, (int, float)) for v in (start, prev_end)):
                same_paragraph = (start - prev_end) <= gap

        if not same_paragraph:
            current = {
                "paragraph_id": f"P{len(paragraphs) + 1:04d}",
                "speaker_id": speaker,
                "start": start,
                "end": end,
                "segment_indices": [],
            }
            paragraphs.append(current)
            texts.append([])

        current["segment_indices"].append(idx)
        texts[-1].append(seg["cleaned_text"])
        if isinstance(end, (int, float)) and isinstance(current["end"], (int, float)):
            current["end"] = max(current["end"], end)
        seg["paragraph_id"] = current["paragraph_id"]

    for para, parts in zip(paragraphs, texts):
        para["text"] = " ".join(parts)
        # re-split the joined text: repairs sentences that Whisper cut across segments
        para["sentences"] = split_sentences_conservative(para["text"])
    return paragraphs


def preprocess_meeting(
    input_path: Path,
    short_threshold: float = 0.8,
    paragraph_gap: float = 2.0,
    strip_fillers: bool = True,
) -> dict[str, Any]:
    data = json.loads(input_path.read_text(encoding="utf-8"))
    meeting_id = data.get("meeting_id") or input_path.stem
    raw_segments = data.get("segments", [])
    diarization = data.get("diarization", {})

    processed_segments: list[dict[str, Any]] = []
    for seg in raw_segments:
        raw_text = seg.get("text", "")
        cleaned_text = clean_text_conservative(raw_text)
        if strip_fillers:
            cleaned_text = remove_fillers(cleaned_text)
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
        new_seg["tokens"] = tokenize(cleaned_text)
        new_seg["is_short_segment"] = duration is not None and duration < short_threshold
        processed_segments.append(new_seg)

    paragraphs = build_paragraphs(processed_segments, paragraph_gap)

    result = {k: v for k, v in data.items() if k not in ("segments", "diarization")}
    result.update({
        "meeting_id": meeting_id,
        "source_file": data.get("source_file"),
        "language": data.get("language"),
        "preprocessing": {
            "stage": "stage3_cleaned",
            "owner": "Malak",
            "conservative_cleaning": True,
            "fillers_removed": strip_fillers,
            "tokenization": "regex_word_punct",
            "short_segment_threshold_seconds": short_threshold,
            "paragraph_gap_seconds": paragraph_gap,
            "diarization_warnings": diarization.get("warnings", []),
            "segment_count": len(processed_segments),
            "short_segment_count": sum(1 for s in processed_segments if s["is_short_segment"]),
            "paragraph_count": len(paragraphs),
        },
        "segments": processed_segments,
        "paragraphs": paragraphs,
        "diarization": diarization,
    })
    return result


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
    parser.add_argument(
        "--paragraph-gap",
        type=float,
        default=2.0,
        help="Max silence (seconds) between same-speaker segments inside one paragraph.",
    )
    parser.add_argument(
        "--keep-fillers",
        action="store_true",
        help="Do NOT remove hesitation sounds (um/uh/er) from cleaned_text.",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.only:
        files = [args.input_dir / f"{args.only}.json"]
    else:
        files = []
        for candidate in sorted(args.input_dir.glob("*.json")):
            if is_meeting_file(candidate):
                files.append(candidate)
            else:
                print(f"Skipped (not a meeting file): {candidate.name}")

    for path in files:
        if not path.exists():
            raise FileNotFoundError(f"Input JSON not found: {path}")
        result = preprocess_meeting(
            path,
            short_threshold=args.short_threshold,
            paragraph_gap=args.paragraph_gap,
            strip_fillers=not args.keep_fillers,
        )
        out_path = args.output_dir / f"{result['meeting_id']}.json"
        out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        pre = result["preprocessing"]
        print(f"Wrote {out_path} ({pre['segment_count']} segments, {pre['paragraph_count']} paragraphs)")


if __name__ == "__main__":
    main()
