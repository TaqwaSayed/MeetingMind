"""Speaker diarization CLI. Run from inside the Farha/ folder.

python main_diarization.py --only ES2004a --num-speakers 4
python main_diarization.py --num-speakers 4          # all meetings (resumable)

Defaults (relative to the repository root):
  audio        Taqwa/data/input
  transcripts  shared/stage1_transcripts
  output       shared/stage2_diarization
"""
import argparse
from pathlib import Path

from diarization.pipeline import diarize_directory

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
    parser.add_argument("--model-dir", default=str(HERE / "models_cache" / "spkrec-ecapa-voxceleb"))
    args = parser.parse_args()

    def make_embedder():
        from diarization.embedder import SpeechBrainEmbedder
        return SpeechBrainEmbedder(savedir=args.model_dir)

    report = diarize_directory(
        args.audio_dir, args.transcripts_dir, args.output_dir, make_embedder,
        args.num_speakers, args.min_speakers, args.max_speakers, args.only, args.force,
    )
    print(f"\nTotal: {report['total']}  Success: {report['success']}  "
          f"Skipped: {report['skipped']}  Failed: {report['failed']}")
    print(f"Report: {Path(args.output_dir) / 'diarization_report.json'}")


if __name__ == "__main__":
    main()
