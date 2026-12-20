# Malak — Stage 3 Preprocessing

Conservative text preprocessing for meeting diarization outputs (`shared/stage2_diarization/*.json`), preparing clean segment text and sentence splits for downstream stages without modifying raw transcripts or diarization contracts.

## What's Inside

- `Malak/preprocess.py`: Main CLI and conservative preprocessing pipeline.
- `Malak/tests/test_preprocess.py`: Unit tests for cleaning, sentence splitting, and contract preservation.
- `Malak/README.md`: Documentation and usage notes.

## Usage

Run from the repository root:

```powershell
# Single meeting smoke test
python Malak\preprocess.py --only ES2004a

# All meetings
python Malak\preprocess.py

# Run unit tests
python -m pytest Malak/tests/test_preprocess.py -q
