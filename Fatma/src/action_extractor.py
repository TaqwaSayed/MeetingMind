"""Extract action items from the stage 3 cleaned transcripts (rule-based baseline).

Run from the repository root:
    python Fatma/src/action_extractor.py --only ES2004a
"""
import argparse
import json
import re
import sys
from difflib import SequenceMatcher
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from assignee_extractor import extract_assignee  # noqa: E402
from deadline_extractor import extract_deadline  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
INPUT_DIR = ROOT / "shared" / "stage3_cleaned"
OUTPUT_DIR = ROOT / "shared" / "stage4_action_items"

_VERB = (
    r"(?:send|email|e-mail|prepare|write|draft|design|research|investigate|"
    r"create|update|finish|collect|present|check|find out|look into|look at|"
    r"look up|work on|follow up|set up|take (?:the )?(?:notes|minutes)|"
    r"put (?:the |my )?(?:minutes|notes|presentation|report|files?)|"
    r"do (?:some |the |a |my )?research|"
    r"make (?:a|an|the|some) (?:\w+ )?(?:prototype|presentation|report|list|model|document))"
)
# Group tasks use a narrower list: "we have to design a remote" is the project goal.
_TEAM_VERB = (
    r"(?:send|email|prepare|write|research|investigate|collect|check|find out|"
    r"look into|look up|follow up|do (?:some |the |a )?research)"
)
_FILL = r"(?: (?:also|just|then|now|probably|try to|go and))*"
_OWN = re.compile(
    rf"\b(?:i will|i'll|i'm going to|i am going to|i have to|i need to|let me){_FILL} {_VERB}\b", re.I)
_ROLE = re.compile(
    rf"\b(?:designer|expert|manager|person|guy),? ?(?:will|'ll|is going to|has to|needs to){_FILL} "
    rf"(?:{_VERB}|do|work)\b", re.I)
_REQUEST = re.compile(
    rf"\b(?:can you|could you|you will|you'll|you have to|you need to|you're going to){_FILL} {_VERB}\b", re.I)
_TEAM = re.compile(
    rf"\b(?:we need to|we have to|we should|we will|we'll|we're going to|let's){_FILL} {_TEAM_VERB}\b", re.I)
# Not tasks: conditions, negations, opinions about the discussion, vague objects.
_REJECT = re.compile(
    r"\b(?:if (?:i|we|you|it)|don't|not going to|shouldn't|won't|would|"
    r"i always|just to say|wondering|how much (?:you|we)|"
    r"something (?:we|i) (?:have|need) to|that's what)\b", re.I)
# Possible tasks that nobody committed to: kept apart for manual review.
_HEDGE = re.compile(
    r"\b(?:maybe|perhaps|might|probably|i think|i suppose|i guess|i assume|"
    r"we should|we could|you could|let's see)\b", re.I)

MAX_PAUSE = 4.0


def _norm(token: str) -> str:
    return re.sub(r"[^a-z0-9']", "", token.lower().replace("\u2019", "'"))


def timed_tokens(segment):
    """Give every token of cleaned_text the time of its matching ASR word."""
    text = (segment.get("cleaned_text") or segment.get("text") or "").split()
    words = segment.get("words") or []
    times = [None] * len(text)
    matcher = SequenceMatcher(None, [_norm(t) for t in text],
                              [_norm(w["text"]) for w in words], autojunk=False)
    for block in matcher.get_matching_blocks():
        for k in range(block.size):
            word = words[block.b + k]
            times[block.a + k] = (word["start"], word["end"])
    tokens = []
    for i, (token, time) in enumerate(zip(text, times)):
        exact = time is not None
        if not exact:  # fall back to the gap between the matched neighbours
            before = next((t[1] for t in reversed(times[:i]) if t), segment["start"])
            after = next((t[0] for t in times[i + 1:] if t), segment["end"])
            time = (before, max(before, after))
        tokens.append((token, time[0], time[1], exact))
    return tokens


def build_sentences(segments):
    """Build whole sentences per speaker, timed from their first and last word."""
    sentences, current = [], None
    for segment in segments:
        speaker = segment.get("speaker_id")
        for token, start, end, exact in timed_tokens(segment):
            if current and (speaker != current["speaker_id"] or start - current["end"] > MAX_PAUSE):
                sentences.append(current)
                current = None
            if current is None:
                current = {"speaker_id": speaker, "start": start, "end": end,
                           "text": token, "exact": exact}
            else:
                current["text"] += " " + token
                current["end"] = end
                current["exact"] = current["exact"] and exact
            if token.endswith((".", "?", "!")):
                sentences.append(current)
                current = None
    if current:
        sentences.append(current)
    return sentences


def classify(sentence: str):
    """Return commitment, assignment, request, group_task, suggestion or None."""
    text = sentence.replace("\u2019", "'")
    if _REJECT.search(text):
        return None
    for kind, regex in (("assignment", _ROLE), ("commitment", _OWN),
                        ("request", _REQUEST), ("group_task", _TEAM)):
        if regex.search(text):
            if text.endswith("?") and kind != "request":
                return None
            return "suggestion" if _HEDGE.search(text) else kind
    return None


def extract_action_items(segments):
    """Return (action_items, review_candidates)."""
    items, review = [], []
    for sent in build_sentences(segments):
        kind = classify(sent["text"])
        if kind is None:
            continue
        assignee, assignee_type = extract_assignee(sent["text"], sent["speaker_id"])
        # Only a deadline said in the same sentence: nearby ones are often unrelated.
        deadline = extract_deadline(sent["text"])
        fields = {"assignee": assignee, "deadline": deadline}
        target = review if kind == "suggestion" else items
        target.append({
            "id": f"{'R' if kind == 'suggestion' else 'A'}{len(target) + 1:03d}",
            "type": kind,
            "task": sent["text"],
            "assignee": assignee,
            "assignee_type": assignee_type,
            "deadline": deadline,
            "missing_fields": [name for name, value in fields.items() if value is None],
            "evidence": {"speaker_id": sent["speaker_id"],
                         "start": round(sent["start"], 2), "end": round(sent["end"], 2),
                         "timing": "words" if sent["exact"] else "approximate",
                         "text": sent["text"]},
        })
    return items, review


def process_file(path: Path, output_dir: Path) -> int:
    data = json.loads(path.read_text(encoding="utf-8"))
    meeting_id = data.get("meeting_id", path.stem)
    items, review = extract_action_items(data["segments"])
    result = {"meeting_id": meeting_id, "stage": output_dir.name,
              "source": f"shared/stage3_cleaned/{path.name}", "action_items": items,
              "review_candidates": review}
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / f"{meeting_id}.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return len(items)


def main():
    parser = argparse.ArgumentParser(description="Extract action items")
    parser.add_argument("--only", help="one meeting id, e.g. ES2004a")
    parser.add_argument("--input-dir", type=Path, default=INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    files = sorted(args.input_dir.glob(f"{args.only or '*'}.json"))
    if not files:
        sys.exit(f"No transcripts found in {args.input_dir}")
    for path in files:
        print(f"{path.stem}: {process_file(path, args.output_dir)} action items")


if __name__ == "__main__":
    main()
