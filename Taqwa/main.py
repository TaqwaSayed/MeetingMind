import argparse
from pathlib import Path
from audio_processing.pipeline import transcribe_file
from audio_processing.batch_processor import transcribe_directory
from audio_processing.evaluator import evaluate_transcription


def main() -> None:
    parser = argparse.ArgumentParser(prog="meetingmind-audio", description="MeetingMind audio transcription")
    parser.add_argument("input", help="Path to an MP3/WAV file or a directory containing recordings")
    parser.add_argument("--output-dir", default="data/output")
    parser.add_argument("--reference", help="Optional UTF-8 reference transcript for WER and CER evaluation")
    args = parser.parse_args()
    input_path = Path(args.input)
    if input_path.is_dir():
        if args.reference:
            parser.error("--reference can only be used when processing a single audio file.")
        report = transcribe_directory(input_path, args.output_dir)
        print(f"Total files: {report['total_files']}")
        print(f"Successful files: {report['successful_files']}")
        print(f"Failed files: {report['failed_files']}")
        print(f"Batch report: {report['report_file']}")
        return

    result = transcribe_file(input_path, args.output_dir)
    print(f"Transcript saved to: {result['text_output']}")
    print(f"Structured output saved to: {result['json_output']}")
    print(f"Audio duration: {result['audio_duration_seconds']} seconds")
    print(f"Processing time: {result['processing_time_seconds']} seconds")
    if args.reference:
        reference_text = Path(args.reference).read_text(encoding="utf-8")
        metrics = evaluate_transcription(reference_text, result["transcript"])
        print(f"WER: {metrics['wer']}")
        print(f"CER: {metrics['cer']}")


if __name__ == "__main__":
    main()
