from __future__ import annotations

import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

import whisper
import torch


# `tiny` is the best fit for short meeting clips where responsiveness matters.
# It remains a fully local Whisper model, with lower accuracy than `base`/`small`.
WHISPER_MODEL_NAME = "tiny"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class AudioProcessingError(Exception):
    """An upload could not be converted into audio Whisper can process."""


@lru_cache(maxsize=1)
def get_whisper_model():
    """Download the selected Whisper model once (if needed), then keep it in memory."""
    return whisper.load_model(WHISPER_MODEL_NAME, device=DEVICE)


def convert_to_wav(input_path: Path) -> Path:
    """Normalize supported uploads to a 16 kHz mono WAV using FFmpeg."""
    if shutil.which("ffmpeg") is None:
        raise AudioProcessingError(
            "FFmpeg was not found on PATH. Install FFmpeg, restart the terminal, and try again."
        )

    # Do not reuse the original path: a WAV upload would otherwise make FFmpeg
    # read from and write to the same file.
    wav_path = input_path.with_name(f"{input_path.stem}.normalized.wav")
    command = [
        "ffmpeg", "-y", "-i", str(input_path), "-ac", "1", "-ar", "16000", str(wav_path),
    ]
    try:
        completed = subprocess.run(command, capture_output=True, text=True, check=False)
    except OSError as error:
        raise AudioProcessingError("Could not start FFmpeg.") from error
    if completed.returncode != 0 or not wav_path.exists():
        raise AudioProcessingError("FFmpeg could not read this audio file. Please try another file.")
    return wav_path


def transcribe_audio(input_path: Path) -> str:
    wav_path = convert_to_wav(input_path)
    try:
        result = get_whisper_model().transcribe(
            str(wav_path),
            fp16=DEVICE == "cuda",
            # Greedy decoding is substantially quicker than Whisper's default
            # beam search and is sufficient for this simple local application.
            beam_size=1,
            best_of=1,
            temperature=0,
            verbose=False,
        )
        return result["text"].strip()
    finally:
        wav_path.unlink(missing_ok=True)
