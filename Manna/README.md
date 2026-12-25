# Manna - Meeting Summarization (Stage 4)

Turns one diarized meeting transcript into a summary, a few key points, and a ROUGE score against the
human summary of the same meeting. Two methods run on the same input so they can be compared.

## Input and output

- **Reads** `shared/stage2_diarization/{meeting_id}.json` - the speaker-labelled transcript from stage 2
- **Reads** `Manna/data/ami-summaries/{meeting_id}.txt` - the AMI human summary, used only for scoring
- **Writes** `shared/stage4_summaries/{meeting_id}.json`

```json
{
  "meeting_id": "ES2004a",
  "stage": "stage4_summaries",
  "source": "shared/stage2_diarization/ES2004a.json",
  "methods": {
    "textrank": {"summary": "...", "rouge": {"rouge1": 0.2303, "rouge2": 0.0199, "rougeL": 0.1184}},
    "bart":     {"summary": "...", "rouge": {"rouge1": 0.31, "rouge2": 0.0223, "rougeL": 0.1476}}
  },
  "chosen_method": "bart",
  "summary": "...",
  "key_points": ["...", "..."]
}
```

`summary` is the text to display and matches whichever method `chosen_method` names. `key_points` are
taken from that same summary. Both methods keep their text and scores so the comparison stays checkable.

## Files

| File | What it does |
|---|---|
| `main_summarization.py` | the CLI; start here |
| `config.py` | settings, each overridable by an environment variable |
| `summarization/loader.py` | reads a transcript JSON and splits it into speaker turns and sentences |
| `summarization/textrank.py` | the extractive method |
| `summarization/bart_summarizer.py` | the abstractive method |
| `summarization/evaluate.py` | ROUGE against the human summary |
| `summarization/writer.py` | builds and writes the stage-4 JSON |
| `tests/` | 32 tests, no GPU and no model download needed |

## Run

From inside the `Manna/` folder:

```
python main_summarization.py                          # every transcript found
python main_summarization.py --only ES2004a           # one meeting
python main_summarization.py --method textrank        # skip BART, no model download
python main_summarization.py --summary                # results table from existing output
```

Paths can be overridden with `--transcripts`, `--references` and `--output-dir`, or through the
`SUMMARIZATION_*` environment variables in `config.py`.

## The two methods

**TextRank** scores every sentence against the rest of the meeting (tf-idf, cosine similarity, PageRank),
keeps the highest ones until the word budget is full, and puts them back in order. No model, no training.

**BART** is `facebook/bart-large-cnn`, a pretrained model used as published. A long transcript is cut into
chunks, each chunk gets an equal share of the word budget, and the chunk summaries are joined. Two guards
drop a chunk whose summary drifts away from the chunk it came from. Nothing is trained here either.

## Tests

```
pytest Manna/tests -q
```

Run from the repository root. The tests need `numpy`, `rouge-score` and `pytest` only; BART is not touched.

single_file/ holds the same pipeline in one .py for reading and quick runs; the package is the version the pipeline uses.
