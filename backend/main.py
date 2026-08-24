from __future__ import annotations

import shutil
import uuid
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from services.insights import extract_actionable_insights
from services.summarization import summarize_transcript
from services.transcription import AudioProcessingError, transcribe_audio


BASE_DIR = Path(__file__).resolve().parent
UPLOADS_DIR = BASE_DIR / "uploads"
UPLOADS_DIR.mkdir(exist_ok=True)

ALLOWED_EXTENSIONS = {".mp3", ".wav", ".m4a", ".ogg"}
# Accommodates roughly 15-minute uncompressed WAV recordings as well as common
# compressed meeting files, without aiming to support very long recordings.
MAX_UPLOAD_BYTES = 250 * 1024 * 1024

app = FastAPI(title="Local AI Audio Summarizer")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health_check() -> dict[str, str]:
    """A lightweight check that does not download or load either AI model."""
    return {"status": "ok"}


def save_upload(upload: UploadFile) -> Path:
    extension = Path(upload.filename or "").suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        supported = ", ".join(sorted(ALLOWED_EXTENSIONS))
        raise HTTPException(400, f"Unsupported audio type. Use one of: {supported}.")

    destination = UPLOADS_DIR / f"{uuid.uuid4()}{extension}"
    bytes_written = 0
    try:
        with destination.open("wb") as output:
            while chunk := upload.file.read(1024 * 1024):
                bytes_written += len(chunk)
                if bytes_written > MAX_UPLOAD_BYTES:
                    raise HTTPException(413, "The audio file is larger than the 250 MB limit.")
                output.write(chunk)
    except Exception:
        destination.unlink(missing_ok=True)
        raise
    return destination


@app.post("/summarize")
def summarize_audio(file: UploadFile = File(...)) -> dict:
    """Synchronously transcribe one audio upload and summarize its transcript."""
    if not file.filename:
        raise HTTPException(400, "Please select an audio file.")

    audio_path: Path | None = None
    try:
        audio_path = save_upload(file)
        transcript = transcribe_audio(audio_path)
        if not transcript.strip():
            raise HTTPException(422, "No speech was detected in this audio file.")
        summary = summarize_transcript(transcript)
        insights = extract_actionable_insights(transcript)
        return {"transcript": transcript, "summary": summary, "insights": insights}
    except HTTPException:
        raise
    except AudioProcessingError as error:
        raise HTTPException(422, str(error)) from error
    except RuntimeError as error:
        # Model loading and inference failures are actionable but should not expose a traceback.
        raise HTTPException(500, f"Local AI processing failed: {error}") from error
    finally:
        if audio_path:
            audio_path.unlink(missing_ok=True)
        file.file.close()
