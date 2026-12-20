"""Speaker diarization CLI. Run from inside the Farha/ folder.

python main_diarization.py --only ES2004a --num-speakers 4
python main_diarization.py --num-speakers 4          # all meetings (resumable)
python main_diarization.py --summary                 # speaker time per meeting + warnings (no processing)
python main_diarization.py --repair                  # fix tiny speakers in existing output in seconds (no audio/model)
python main_diarization.py --num-speakers 4 --clustering kmeans --force   # redo using cached embeddings

Defaults (relative to the repository root):
  audio        Taqwa/data/input
  transcripts  shared/stage1_transcripts
  output       shared/stage2_diarization
"""
import argparse
from pathlib import Path

from diarization.clustering import CLUSTERING_CHOICES
from diarization.repair import repair_directory
from diarization.pipeline import MIN_SPEAKER_SECONDS, diarize_directory, summarize_directory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def main() -> None:
    parser = argparse.ArgumentParser(description="MeetingMind: speaker diarization")
    parser.add_argument("audio_dir", nargs="?", default=str(ROOT / "Taqwa" / "data" / "input"),
                        help="folder containing the WAV files (searched recursively)")
    parser.add_argument("transcripts_dir", nargs="?", default=str(ROOT / "shared" / "stage1_transcripts"),
                        help="speech-to-text transcript JSON folder")
    parser.add_argument("--output-dir", default=str(ROOT / "shared" / "stage2_diarization"))
    parser.add_argument("--num-speakers", type=int, default=None,
                        help="fixed number of speakers; default = estimate automatically")
    parser.add_argument("--min-speakers", type=int, default=2)
    parser.add_argument("--max-speakers", type=int, default=6)
    parser.add_argument("--only", nargs="*", help="meeting ids to process, e.g. ES2004a ES2004b")
    parser.add_argument("--force", action="store_true", help="redo meetings that already have output")
    parser.add_argument("--clustering", choices=CLUSTERING_CHOICES, default="auto",
                        help="clustering method; auto = try ward and kmeans, keep the more balanced result")
    parser.add_argument("--min-speaker-seconds", type=float, default=MIN_SPEAKER_SECONDS,
                        help="clusters with less speech than this are merged into the closest speaker (0 = off)")
    parser.add_argument("--cache-dir", default=str(HERE / "embeddings_cache"),
                        help="embeddings are cached here so another clustering run takes seconds")
    parser.add_argument("--no-cache", action="store_true", help="do not read or write the embedding cache")
    parser.add_argument("--repair", action="store_true",
                        help="fix speakers with < --min-speaker-seconds of speech in the existing output and exit")
    parser.add_argument("--summary", action="store_true",
                        help="print speaker speaking time per meeting for existing output and exit")
    parser.add_argument("--model-dir", default=str(HERE / "models_cache" / "spkrec-ecapa-voxceleb"))
    args = parser.parse_args()

    if args.repair:
        changes = repair_directory(args.output_dir, args.min_speaker_seconds)
        for info in changes:
            before = "  ".join(f"{k}={int(v)}s" for k, v in sorted(info["before"].items()))
            after = "  ".join(f"{k}={int(v)}s" for k, v in sorted(info["after"].items()))
            print(f"{info['meeting_id']}: removed {info['removed']} tiny speaker(s)\n    before: {before}\n    after:  {after}")
        print(f"\nRepaired {len(changes)} meeting(s). Run --summary to check.")
        return

    if args.summary:
        rows = summarize_directory(args.output_dir)
        for meeting_id, seconds, problems, merged in rows:
            times = "  ".join(f"{spk}={int(sec)}s" for spk, sec in sorted(seconds.items()))
            note = "   <-- CHECK" if problems else (f"   (merged {merged} tiny cluster(s))" if merged else "")
            print(f"{meeting_id}: {times}{note}")
        flagged = sum(1 for r in rows if r[2])
        merged_meetings = sum(1 for r in rows if r[3])
        print(f"\n{len(rows)} meetings; {flagged} with a suspicious speaker; "
              f"{merged_meetings} had tiny clusters merged (fewer than the requested speakers)")
        return

    def make_embedder():
        from diarization.embedder import SpeechBrainEmbedder
        return SpeechBrainEmbedder(savedir=args.model_dir)

    report = diarize_directory(
        args.audio_dir, args.transcripts_dir, args.output_dir, make_embedder,
        args.num_speakers, args.min_speakers, args.max_speakers, args.only, args.force,
        args.clustering, None if args.no_cache else args.cache_dir, args.min_speaker_seconds,
    )
    print(f"\nTotal: {report['total']}  Success: {report['success']}  "
          f"Skipped: {report['skipped']}  Failed: {report['failed']}")
    print(f"Report: {Path(args.output_dir) / 'diarization_report.json'}")


if __name__ == "__main__":
    main()
