# Meeting Summarization (Manna)

Turns each diarized meeting transcript into a summary, using two different methods, and scores both
against the human summaries that ship with the AMI corpus.

## Input and output

- **Reads:** `shared/stage2_diarization/{meeting_id}.json` (or the cleaned transcripts from stage 3)
- **Writes:** `shared/stage4_summaries/{meeting_id}.json`, one file per meeting

## The two methods

| Method | Type | What it does |
|---|---|---|
| TextRank | extractive | scores every sentence against the rest of the meeting and keeps the highest ones |
| facebook/bart-large-cnn | abstractive | a pretrained Hugging Face model, split the transcript into chunks and summarise each |

Nothing is trained here. TextRank is written by hand, BART is used as published.

## Output format

```json
{
  "meeting_id": "ES2004a",
  "stage": "stage4_summaries",
  "source": "shared/stage2_diarization/ES2004a.json",
  "methods": {
    "textrank": {
      "summary": "...",
      "rouge": {"rouge1": 0.2303, "rouge2": 0.0199, "rougeL": 0.1184}
    },
    "bart": {
      "summary": "...",
      "rouge": {"rouge1": 0.31, "rouge2": 0.0223, "rougeL": 0.1476}
    }
  },
  "chosen_method": "bart",
  "summary": "...",
  "key_points": ["...", "...", "..."]
}
```

- `summary` is the text to display. It is the same as whichever method `chosen_method` names.
- `key_points` is 3 to 6 bullets taken from the extractive summary.
- Both methods keep their text and scores in the file, so the comparison can be checked later.
- Meeting ids and timestamps follow the same contract as the earlier stages.

## How to run it

Kaggle notebook, GPU T4, Internet on. Two private datasets attached:

1. the stage 2 or stage 3 transcript JSONs
2. the AMI human summaries (`{meeting_id}.txt`)

Set `TRANSCRIPT_DIR` and `SUMMARY_DIR` at the top, then run the cells in order.

## Results

20 AMI meetings, ROUGE F1 against the AMI abstractive summary:

| Method | ROUGE-1 | ROUGE-2 | ROUGE-L |
|---|---|---|---|
| TextRank (extractive) | 0.2098 | 0.0289 | 0.1126 |
| BART (abstractive) | 0.2513 | 0.0410 | 0.1323 |

Mean over the 20 meetings. BART wins ROUGE-1 on 17 of 20, ROUGE-2 on 14 and ROUGE-L on 15.

## Limitations

- Only 20 recordings, and the reference summaries average around 290 words while both systems output about 120.
- ROUGE measures word overlap, so it favours the extractive method, which copies the meeting's own words.
- The input is ASR output, so both systems are scored on transcripts that contain recognition errors.
- These scores are not comparable with published BART numbers, which are on CNN/DailyMail news articles.
