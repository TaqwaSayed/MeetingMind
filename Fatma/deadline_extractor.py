"""Find a deadline phrase inside a sentence. The phrase is returned as spoken."""
import re

_DAY = r"(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)"
_NUM = r"(?:\d+|a|an|one|two|three|five|ten|fifteen|twenty|thirty|forty|half an?)"
_PATTERNS = [
    rf"\b(?:for|by|before|at|until) (?:the )?next (?:meeting|week|session|time|month)\b",
    rf"\b(?:by|before|until|on|next) {_DAY}\b",
    r"\b(?:by|before) (?:tomorrow|tonight|lunch|the end of (?:the )?(?:day|week|month|meeting))\b",
    rf"\b(?:in|within) {_NUM} (?:minutes?|hours?|days?|weeks?)\b",
    r"\b(?:tomorrow|after (?:the |this )?(?:meeting|lunch))\b",
]
_REGEX = re.compile("|".join(_PATTERNS), re.IGNORECASE)


def extract_deadline(sentence: str):
    # "the next meeting starts in 30 minutes" is a schedule, not a task deadline.
    if re.search(r"\bmeeting (?:will be|starts|is) in\b", sentence, re.IGNORECASE):
        return None
    match = _REGEX.search(sentence)
    return match.group(0) if match else None
