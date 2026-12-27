"""Pretrained Wav2Vec2 speech emotion recognition model wrapper.

Model: ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition
Labels (8): angry, calm, disgust, fearful, happy, neutral, sad, surprised
Expected input: 16 kHz mono float waveform.

Why a custom classification head?
    This checkpoint stores its fine-tuned head as `classifier.dense` (1024 -> 1024)
    and `classifier.output` (1024 -> 8) rather than modern transformers' `projector`
    (1024 -> 256) + `classifier` (256 -> 8). Explicitly restoring those saved tensors
    ensures we use the real trained weights instead of randomly initialized ones.
"""

from __future__ import annotations

import os
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from transformers import AutoConfig, AutoFeatureExtractor, Wav2Vec2Model

MODEL_NAME = "ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition"
EXPECTED_SAMPLE_RATE = 16000

# Module-level singletons populated once by load_model().
_feature_extractor = None
_model: "Wav2Vec2EmotionClassifier | None" = None
_id2label: Dict[int, str] = {}
# On Hugging Face ZeroGPU Spaces, CUDA must not be initialized at startup outside @spaces.GPU.
# Falling back to CPU keeps startup safe on ZeroGPU while still using CUDA locally.
if os.environ.get("SPACES_ZERO_GPU") == "true" or os.environ.get("SPACE_ID"):
    _device = torch.device("cpu")
else:
    _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Wav2Vec2EmotionClassifier(nn.Module):
    """Wraps Wav2Vec2Model with the checkpoint's trained 2-layer emotion head."""

    def __init__(self, model_name: str):
        super().__init__()
        self.config = AutoConfig.from_pretrained(model_name)
        self.wav2vec2 = Wav2Vec2Model.from_pretrained(model_name, config=self.config)

        hidden_size = self.config.hidden_size
        self.dense = nn.Linear(hidden_size, hidden_size)
        self.output = nn.Linear(hidden_size, self.config.num_labels)

        # Load the exact saved classification head weights from model.safetensors.
        weights_path = hf_hub_download(model_name, "model.safetensors")
        state_dict = load_file(weights_path)
        self.dense.weight.data.copy_(state_dict["classifier.dense.weight"])
        self.dense.bias.data.copy_(state_dict["classifier.dense.bias"])
        self.output.weight.data.copy_(state_dict["classifier.output.weight"])
        self.output.bias.data.copy_(state_dict["classifier.output.bias"])

    def forward(
        self,
        input_values: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hidden_states = self.wav2vec2(
            input_values, attention_mask=attention_mask
        ).last_hidden_state
        # Mean-pool across the time dimension (matches config.pooling_mode == "mean").
        pooled = hidden_states.mean(dim=1)
        x = torch.tanh(self.dense(pooled))
        return self.output(x)


def load_model() -> None:
    """Load the feature extractor and model once into module-level globals."""
    global _feature_extractor, _model, _id2label

    if _model is not None and _feature_extractor is not None:
        return

    print(f"Loading model '{MODEL_NAME}' on device: {_device}")
    _feature_extractor = AutoFeatureExtractor.from_pretrained(MODEL_NAME)
    model = Wav2Vec2EmotionClassifier(MODEL_NAME)
    model.to(_device)
    model.eval()

    _model = model
    _id2label = {int(k): str(v) for k, v in model.config.id2label.items()}
    print(f"Model loaded successfully with {len(_id2label)} emotion labels.")


def is_model_loaded() -> bool:
    """Return True if the model and feature extractor are ready for inference."""
    return _model is not None and _feature_extractor is not None


def predict_emotion(waveform: np.ndarray) -> Tuple[str, Dict[str, float]]:
    """Run emotion recognition on a 16 kHz mono waveform.

    Args:
        waveform: 1D numpy array sampled at 16 kHz.

    Returns:
        A tuple of (predicted_emotion, confidence_scores) where confidence_scores
        maps each emotion label to a probability in [0, 1], sorted highest-first.
    """
    if _model is None or _feature_extractor is None:
        # Safety net for standalone script usage; FastAPI calls load_model() at startup.
        load_model()

    # Preprocess raw audio into normalized PyTorch tensors expected by Wav2Vec2.
    inputs = _feature_extractor(
        waveform,
        sampling_rate=EXPECTED_SAMPLE_RATE,
        return_tensors="pt",
        padding=True,
    )
    inputs = {key: val.to(_device) for key, val in inputs.items()}

    # Disable gradient tracking during inference for speed and lower memory usage.
    with torch.no_grad():
        logits = _model(**inputs)
        probabilities = torch.softmax(logits, dim=-1).squeeze(0).cpu()

    # Map each probability to its label and sort descending by confidence.
    raw_scores = {
        _id2label[i]: round(float(probabilities[i]), 6)
        for i in range(len(probabilities))
    }
    sorted_scores = dict(
        sorted(raw_scores.items(), key=lambda item: item[1], reverse=True)
    )
    top_emotion = next(iter(sorted_scores))
    return top_emotion, sorted_scores


if __name__ == "__main__":
    # Stage 2 checkpoint: run with `python -m backend.model`.
    from pathlib import Path
    from backend.audio_utils import TARGET_SAMPLE_RATE, load_audio, validate_audio

    load_model()
    sample_dir = Path("samples")
    wav_files = sorted(sample_dir.glob("*.wav"))
    if not wav_files:
        raise SystemExit("No .wav files found in samples/")

    for path in wav_files:
        wav, _ = load_audio(path)
        validate_audio(wav, TARGET_SAMPLE_RATE)
        emotion, scores = predict_emotion(wav)
        top_3 = ", ".join(f"{k}: {v * 100:.1f}%" for k, v in list(scores.items())[:3])
        print(f"{path.name:<24} -> {emotion:<10} (top 3: {top_3})")
