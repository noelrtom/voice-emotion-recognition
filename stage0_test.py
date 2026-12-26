"""Stage 0: Standalone script to inspect and test the pretrained Wav2Vec2 SER model.

Why a custom wrapper class?
    `ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition` was saved with an older
    2-layer classification head named `classifier.dense` (1024 -> 1024) and
    `classifier.output` (1024 -> 8), with mean-pooling + tanh activation.

    Modern `transformers` `AutoModelForAudioClassification` expects `projector` (1024 -> 256)
    and `classifier` (256 -> 8). If you load this checkpoint with `AutoModelForAudioClassification`,
    the pretrained head weights are silently ignored and replaced with random weights!

    Loading `Wav2Vec2Model` and explicitly restoring the saved `classifier.dense` and
    `classifier.output` weights ensures we use the real trained emotion head.

Usage (from project root):
    .venv/bin/python stage0_test.py samples/sample.wav
"""

import sys
from pathlib import Path

import librosa
import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from transformers import AutoConfig, AutoFeatureExtractor, Wav2Vec2Model

MODEL_NAME = "ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition"
REQUIRED_EMOTIONS = {"happy", "sad", "angry", "neutral", "fearful", "surprised"}


class Wav2Vec2EmotionClassifier(nn.Module):
    """Wraps Wav2Vec2Model with the checkpoint's original trained classification head."""

    def __init__(self, model_name: str):
        super().__init__()
        self.config = AutoConfig.from_pretrained(model_name)
        self.wav2vec2 = Wav2Vec2Model.from_pretrained(model_name, config=self.config)

        # Match the exact layer names & shapes saved in model.safetensors:
        #   classifier.dense:  Linear(1024, 1024)
        #   classifier.output: Linear(1024, 8)
        hidden_size = self.config.hidden_size
        self.dense = nn.Linear(hidden_size, hidden_size)
        self.output = nn.Linear(hidden_size, self.config.num_labels)

        # Load the trained head weights from the cached Hugging Face checkpoint.
        weights_path = hf_hub_download(model_name, "model.safetensors")
        state_dict = load_file(weights_path)
        self.dense.weight.data.copy_(state_dict["classifier.dense.weight"])
        self.dense.bias.data.copy_(state_dict["classifier.dense.bias"])
        self.output.weight.data.copy_(state_dict["classifier.output.weight"])
        self.output.bias.data.copy_(state_dict["classifier.output.bias"])

    def forward(self, input_values: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        hidden_states = self.wav2vec2(
            input_values, attention_mask=attention_mask
        ).last_hidden_state
        # Mean-pool across the time dimension, matching config.pooling_mode == "mean".
        pooled = hidden_states.mean(dim=1)
        x = torch.tanh(self.dense(pooled))
        logits = self.output(x)
        return logits


def main() -> None:
    audio_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("samples/sample.wav")

    print(f"Loading model: {MODEL_NAME}")
    feature_extractor = AutoFeatureExtractor.from_pretrained(MODEL_NAME)
    model = Wav2Vec2EmotionClassifier(MODEL_NAME)
    model.eval()  # Disable dropout / training-only layers for inference.

    expected_sr = feature_extractor.sampling_rate
    id2label = model.config.id2label

    print(f"\nExpected sampling rate: {expected_sr} Hz")
    print(f"Pooling mode: {model.config.pooling_mode}")
    print(f"Number of labels: {len(id2label)}")
    print("Label mapping (id -> label):")
    for idx in sorted(id2label):
        print(f"  {idx}: {id2label[idx]}")

    # Verify the model covers all required emotions.
    model_labels = {label.lower() for label in id2label.values()}
    missing = REQUIRED_EMOTIONS - model_labels
    if missing:
        print(f"\nWARNING: Missing required emotions: {sorted(missing)}")
    else:
        print(f"\nAll required emotions are covered: {sorted(REQUIRED_EMOTIONS)}")

    if not audio_path.exists():
        print(f"\nAudio file not found: {audio_path}")
        print("Pass a valid audio file path as the first argument.")
        sys.exit(1)

    print(f"\nLoading audio: {audio_path}")
    waveform, sr = librosa.load(str(audio_path), sr=expected_sr, mono=True)
    duration = len(waveform) / sr
    print(f"Waveform shape: {waveform.shape}, sample rate: {sr} Hz, duration: {duration:.2f}s")

    # Convert raw waveform to the normalized tensor expected by Wav2Vec2.
    inputs = feature_extractor(
        waveform,
        sampling_rate=expected_sr,
        return_tensors="pt",
        padding=True,
    )

    with torch.no_grad():
        logits = model(**inputs)
        probabilities = torch.softmax(logits, dim=-1).squeeze(0)

    scores = {
        id2label[i]: float(probabilities[i])
        for i in range(len(probabilities))
    }
    sorted_scores = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    top_emotion, top_conf = sorted_scores[0]

    print(f"\nPredicted emotion: {top_emotion} ({top_conf * 100:.2f}%)")
    print("All confidence scores:")
    for emotion, score in sorted_scores:
        print(f"  {emotion:<12} {score:.4f} ({score * 100:5.2f}%)")


if __name__ == "__main__":
    main()
