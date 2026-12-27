"""Pydantic response models for the voice emotion recognition API."""

from typing import Dict

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Response returned by GET /health."""

    status: str = Field(example="ok")
    model_loaded: bool = Field(example=True)
    model_name: str


class FeaturesResponse(BaseModel):
    """Extracted visual audio features."""

    mel_spectrogram_png_base64: str


class AudioMetadata(BaseModel):
    """Metadata describing the uploaded and processed audio clip."""

    duration_sec: float
    original_sample_rate: int
    sample_rate: int
    num_samples: int
    filename: str


class PredictionResponse(BaseModel):
    """Response returned by POST /predict."""

    predicted_emotion: str
    confidence_scores: Dict[str, float]
    features: FeaturesResponse
    metadata: AudioMetadata
