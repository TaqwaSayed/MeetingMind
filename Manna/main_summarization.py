"""Meeting summarization CLI. Run from inside the Manna/ folder.

python main_summarization.py                          # every transcript in shared/stage2_diarization
python main_summarization.py --only ES2004a           # one meeting
python main_summarization.py --only ES2004a ES2004b   # several meetings
python main_summarization.py --method textrank        # skip BART (fast, no model download)
python main_summarization.py --summary                # results table from existing output, nothing else
python main_summarization.py --transcripts my/transcripts --references my/ami-summaries --output-dir my/out

Defaults (relative to the repository root):
  transcripts  shared/stage2_diarization
  references   Manna/data/ami-summaries
  output       shared/stage4_summaries
"""
import argparse
from pathlib import Path

from config import ROOT, settings
from summarization import bart_summarizer, evaluate, loader, textrank, writer


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MeetingMind: meeting summarization")
    parser.add_argument("--transcripts", default=settings.transcripts_dir,
                        help="stage-2 diarization JSON folder")
    parser.add_argument("--references", default=settings.references_dir,
                        help="AMI human summary .txt folder (one file per meeting id)")
    parser.add_argument("--output-dir", default=settings.output_dir,
                        help="where the stage-4 JSON files are written")
    parser.add_argument("--only", nargs="*", metavar="MEETING_ID",
                        help="meeting ids to process, e.g. ES2004a ES2004b")
    parser.add_argument("--method", choices=("textrank", "bart", "both"), default="both",
                        help="summarization method; both = TextRank and BART")
    parser.add_argument("--max-words", type=int, default=settings.max_words,
                        help="word budget for both methods (default %d)" % settings.max_words)
    parser.add_argument("--summary", action="store_true",
                        help="print the results table from the existing output files and exit")
    return parser


def main() -> None:
    args = build_parser().parse_args()

    if args.summary:
        rows = writer.results_rows(args.output_dir)
        print(writer.format_table(rows))
        print(writer.table_caption(rows))
        return

    paths = loader.find_transcripts(args.transcripts)
    if args.only:
        wanted = list(dict.fromkeys(args.only))
        by_id = {path.stem: path for path in paths}
        paths = [by_id[meeting_id] for meeting_id in wanted if meeting_id in by_id]
        for meeting_id in wanted:
            if meeting_id not in by_id:
                print("no transcript for %s in %s" % (meeting_id, args.transcripts))
    if not paths:
        print("no transcripts found in %s" % args.transcripts)
        return

    if not any(Path(args.references).glob("*.txt")):
        print("no reference summaries in %s: ROUGE and chosen_method will be empty" % args.references)

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    # BART is only loaded (and downloaded) when it is actually used
    summarizer = bart_summarizer.BartSummarizer() if args.method in ("bart", "both") else None

    rows = []
    for path in paths:
        meeting = loader.load_meeting(path)
        meeting_id = meeting["id"]
        reference = Path(args.references) / ("%s.txt" % meeting_id)

        t_text, t_words = textrank.textrank_summary(meeting["sentences"], args.max_words)
        t_rouge = evaluate.rouge_scores(t_text, reference) if reference.exists() else {}

        # the abstractive side only runs when it was asked for
        b_text, b_rouge, b_words = "", {}, 0
        if summarizer is not None:
            b_text, _ = summarizer.summarise(loader.build_document(meeting["sentences"]), args.max_words)
            b_words = len(b_text.split())
            if reference.exists():
                b_rouge = evaluate.rouge_scores(b_text, reference)

        record = writer.build_record(meeting_id, path, ROOT, t_text, t_rouge, b_text, b_rouge)
        writer.write_record(record, args.output_dir)

        rows.append({"meeting": meeting_id, "method": "textrank", "words": t_words, **t_rouge})
        if b_text:
            rows.append({"meeting": meeting_id, "method": "bart", "words": b_words, **b_rouge})

        print("%s  textrank R1 %s  bart R1 %s" % (
            meeting_id, t_rouge.get("rouge1", "-"), b_rouge.get("rouge1", "-")))

    rows.sort(key=lambda row: (row["meeting"], row["method"]))
    print()
    print(writer.format_table(rows))
    print(writer.table_caption(rows))


if __name__ == "__main__":
    main()
