"""Stage 0: Standalone script to inspect and test the pretrained Wav2Vec2 SER model.

Usage (from project root):
    .venv/bin/python stage0_test.py samples/sample.wav
"""

import sys
from pathlib import Path

import librosa
import torch
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

# Candidate pretrained Wav2Vec2 speech emotion recognition model.
MODEL_NAME = "ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition"
REQUIRED_EMOTIONS = {"happy", "sad", "angry", "neutral", "fearful", "surprised"}


def main() -> None:
    audio_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("samples/sample.wav")

    print(f"Loading model: {MODEL_NAME}")
    feature_extractor = AutoFeatureExtractor.from_pretrained(MODEL_NAME)
    model = AutoModelForAudioClassification.from_pretrained(MODEL_NAME)
    model.eval()  # Disable dropout / training-only layers for inference.

    expected_sr = feature_extractor.sampling_rate
    id2label = model.config.id2label

    print(f"\nExpected sampling rate: {expected_sr} Hz")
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

    # Check if the sample audio file exists before running inference.
    if not audio_path.exists():
        print(f"\nAudio file not found: {audio_path}")
        print("Pass a valid audio file path as the first argument.")
        sys.exit(1)

    print(f"\nLoading audio: {audio_path}")
    waveform, sr = librosa.load(str(audio_path), sr=expected_sr, mono=True)
    duration = len(waveform) / sr
    print(f"Waveform shape: {waveform.shape}, sample rate: {sr} Hz, duration: {duration:.2f}s")

    # Convert raw waveform to the tensor format expected by Wav2Vec2.
    inputs = feature_extractor(
        waveform,
        sampling_rate=expected_sr,
        return_tensors="pt",
        padding=True,
    )

    # Run forward pass without tracking gradients (faster, less memory).
    with torch.no_grad():
        logits = model(**inputs).logits
        probabilities = torch.softmax(logits, dim=-1).squeeze(0)

    # Map each probability to its emotion label and sort highest-first.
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
