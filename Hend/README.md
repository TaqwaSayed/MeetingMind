# Hend - Decision Extraction

Rule-based baseline that reads `shared/stage3_cleaned/*.json` and writes one JSON per
meeting to `shared/stage5_decisions/`. Standard library only.

## Run (from the repository root)

```
python Hend/src/decision_extractor.py                  # all meetings
python Hend/src/decision_extractor.py --only ES2004a   # one meeting
```

## Output

`decisions`: explicit statements ("we decided ...") and group commitments ("we'll have ...").
`review_candidates`: hedged or very long statements, to be checked by hand.
Each entry has `id, type, decision, evidence` (speaker, start, end, text, context).


