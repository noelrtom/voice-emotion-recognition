"""Entrypoint for Hugging Face Spaces (Gradio + ZeroGPU).

Uses Gradio's built-in launcher (`demo.launch()`) so we don't conflict with
Hugging Face Spaces' port 7860 supervisor, and mounts our FastAPI API routes
(`/health`, `/predict`) on the same server via Gradio's underlying FastAPI app.
"""

import spaces  # Must be imported before torch/transformers on ZeroGPU Spaces.
import gradio as gr

from backend.audio_utils import TARGET_SAMPLE_RATE, load_audio, validate_audio
from backend.main import health_check, predict as fastapi_predict
from backend.model import load_model, predict_emotion

# Load the pretrained Wav2Vec2 model once at startup (on CPU; ZeroGPU handles GPU routing).
load_model()


@spaces.GPU
def analyze_audio(audio_path: str | None) -> str:
    if not audio_path:
        return "Upload or record an audio clip first."
    wav, _ = load_audio(audio_path)
    validate_audio(wav, TARGET_SAMPLE_RATE)
    emotion, scores = predict_emotion(wav)
    lines = [f"Predicted emotion: {emotion} ({scores[emotion] * 100:.1f}%)\n"]
    for label, score in scores.items():
        lines.append(f"- {label}: {score * 100:.1f}%")
    return "\n".join(lines)


with gr.Blocks(title="What's That Emotion?") as demo:
    gr.Markdown(
        "# What's That Emotion?\n"
        "Upload or record audio below, or call `/health` and `/predict` from the Vercel frontend."
    )
    audio_in = gr.Audio(type="filepath", label="Upload or Record Audio")
    analyze_btn = gr.Button("Analyze Emotion", variant="primary")
    output_box = gr.Textbox(label="Prediction", lines=10)
    analyze_btn.click(fn=analyze_audio, inputs=audio_in, outputs=output_box)

# Start Gradio on HF Spaces' managed port without a blocking duplicate uvicorn call.
fastapi_app, _, _ = demo.launch(
    prevent_thread_lock=True,
    ssr_mode=False,
)

# Register our exact FastAPI endpoints on the same server so Vercel can call /predict.
fastapi_app.add_api_route("/health", health_check, methods=["GET"])
fastapi_app.add_api_route("/predict", fastapi_predict, methods=["POST"])

# Keep the main process alive.
demo.block_thread()
