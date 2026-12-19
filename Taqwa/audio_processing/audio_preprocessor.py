from pathlib import Path
import wave
import av


def preprocess_audio(audio_path: str | Path, output_dir: str | Path) -> tuple[Path, float]:
    source = Path(audio_path)
    destination_dir = Path(output_dir)
    destination_dir.mkdir(parents=True, exist_ok=True)
    destination = destination_dir / f"{source.stem}_16khz_mono.wav"
    container = av.open(str(source))
    audio_streams = [stream for stream in container.streams if stream.type == "audio"]
    if not audio_streams:
        container.close()
        raise ValueError("The selected file does not contain an audio stream.")
    resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
    frame_count = 0
    with wave.open(str(destination), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(16000)
        for frame in container.decode(audio=audio_streams[0].index):
            for converted in resampler.resample(frame):
                output.writeframes(converted.to_ndarray().tobytes())
                frame_count += converted.samples
        for converted in resampler.resample(None):
            output.writeframes(converted.to_ndarray().tobytes())
            frame_count += converted.samples
    container.close()
    if frame_count == 0:
        destination.unlink(missing_ok=True)
        raise ValueError("No audio samples could be decoded from the file.")
    return destination, frame_count / 16000
