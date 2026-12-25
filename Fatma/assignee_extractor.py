"""Decide who is responsible. Returns None when the sentence does not say."""
import re

_ROLES = {
    r"industrial designer": "Industrial Designer",
    r"(?:user )?interface designer": "User Interface Designer",
    r"marketing (?:expert|person|guy)": "Marketing Expert",
    r"project manager": "Project Manager",
}
_MODAL = r"(?:will|'ll|is going to|has to|needs to|should|can)"


def extract_assignee(sentence: str, speaker_id: str):
    """Return (assignee, type); type is 'role', 'speaker', 'team' or None."""
    text = sentence.lower()
    for pattern, role in _ROLES.items():
        if re.search(rf"\b{pattern}\b,? ?{_MODAL}\b", text):
            return role, "role"
    if re.search(r"\b(?:i will|i'll|i'm going to|i am going to|i have to|i need to|let me)\b", text):
        return speaker_id, "speaker"
    if re.search(r"\b(?:we|let's)\b", text):
        return "team", "team"
    # "you" may mean any listener, so the person stays unknown.
    return None, None
