"""FastAPI server for the "What's That Emotion?" voice emotion recognition app.

Run from the project root:
    uvicorn backend.main:app --reload
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.audio_utils import (
    TARGET_SAMPLE_RATE,
    compute_mel_spectrogram,
    get_metadata,
    load_audio,
    validate_audio,
)
from backend.model import MODEL_NAME, is_model_loaded, load_model, predict_emotion
from backend.schemas import (
    AudioMetadata,
    FeaturesResponse,
    HealthResponse,
    PredictionResponse,
)

# Common audio file extensions accepted by /predict.
ALLOWED_EXTENSIONS = {
    ".wav",
    ".mp3",
    ".ogg",
    ".webm",
    ".flac",
    ".m4a",
    ".aac",
    ".opus",
}

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the pretrained Wav2Vec2 model ONCE when the server starts up."""
    load_model()
    yield


app = FastAPI(
    title="What's That Emotion? API",
    description="Speech emotion recognition powered by Librosa and Wav2Vec2.",
    version="1.0.0",
    lifespan=lifespan,
)

# Enable CORS so browsers can call the API from local dev origins if needed.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _is_supported_upload(filename: str, content_type: str | None) -> bool:
    """Check whether the uploaded file looks like a supported audio file."""
    ext = Path(filename).suffix.lower()
    if ext in ALLOWED_EXTENSIONS:
        return True
    if content_type and content_type.startswith("audio/"):
        return True
    # Browser MediaRecorder blobs sometimes report video/webm for audio-only recordings.
    if content_type == "video/webm":
        return True
    return False


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check() -> HealthResponse:
    """Return server status and whether the emotion model is loaded."""
    return HealthResponse(
        status="ok",
        model_loaded=is_model_loaded(),
        model_name=MODEL_NAME,
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Inference"])
async def predict(file: UploadFile = File(...)) -> PredictionResponse:
    """Accept an audio file, validate it, run emotion recognition, and return JSON."""
    filename = file.filename or "recording.webm"
    ext = Path(filename).suffix.lower() or ".audio"

    if not _is_supported_upload(filename, file.content_type):
        raise HTTPException(
            status_code=415,
            detail=(
                f"Unsupported file type '{filename}' "
                f"(content-type: {file.content_type}). "
                f"Accepted extensions: {', '.join(sorted(ALLOWED_EXTENSIONS))}."
            ),
        )

    audio_bytes = await file.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")

    try:
        waveform, original_sr = load_audio(audio_bytes, suffix=ext)
        validate_audio(waveform, TARGET_SAMPLE_RATE)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        # Raised when ffmpeg is missing on the host system.
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Could not read audio file '{filename}': {exc}",
        ) from exc

    # Run emotion prediction and render the mel spectrogram.
    predicted_emotion, confidence_scores = predict_emotion(waveform)
    _, mel_png_base64 = compute_mel_spectrogram(waveform, TARGET_SAMPLE_RATE)
    metadata_dict = get_metadata(
        waveform=waveform,
        original_sr=original_sr,
        processed_sr=TARGET_SAMPLE_RATE,
        filename=filename,
    )

    return PredictionResponse(
        predicted_emotion=predicted_emotion,
        confidence_scores=confidence_scores,
        features=FeaturesResponse(mel_spectrogram_png_base64=mel_png_base64),
        metadata=AudioMetadata(**metadata_dict),
    )


# Serve the plain HTML/CSS/JS frontend from the same FastAPI server.
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    def serve_frontend():
        index_path = FRONTEND_DIR / "index.html"
        if not index_path.exists():
            return {"message": "Frontend not built yet. Visit /docs for the API."}
        return FileResponse(str(index_path))
