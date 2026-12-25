# Fatma - Action Items & Deadlines

Rule-based baseline that reads `shared/stage3_cleaned/*.json` and writes one JSON per
meeting to `shared/stage4_action_items/`. Standard library only; tests need `pytest`.

## Run (from the repository root)

```
python Fatma/src/action_extractor.py                  # all meetings
python Fatma/src/action_extractor.py --only ES2004a   # one meeting
pytest Fatma/tests -q
```

`--input-dir` and `--output-dir` override the folders.

## Files

- `src/action_extractor.py`: builds sentences, finds action cues, writes the JSON.
- `src/assignee_extractor.py`: role, speaker, `team`, or `null`.
- `src/deadline_extractor.py`: deadline phrase exactly as spoken, or `null`.

## Output

`action_items`: commitments, assignments, requests and group tasks.
`review_candidates`: hedged suggestions, to be checked by hand (not confirmed tasks).

Each entry has `id, type, task, assignee, assignee_type, deadline, missing_fields, evidence`.
`task` and `evidence.text` are the spoken sentence. Times come from word timestamps
(`timing: approximate` when a word could not be matched). A deadline is taken only from the
same sentence.



