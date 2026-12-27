# What's That Emotion? — Voice Emotion Recognition Web App

An end-to-end web app where you can **upload an audio file** or **record your voice in the browser**, play it back, and view:

- The **predicted emotion** and its confidence score
- A **Chart.js bar chart** of confidence scores across all 8 emotions
- A **mel spectrogram** generated with Librosa and Matplotlib

Built with **FastAPI**, **Librosa**, **Hugging Face Transformers + PyTorch (Wav2Vec2)**, and plain **HTML/CSS/JavaScript**. No model training is required.

## Screenshot

<img width="871" height="933" alt="image" src="https://github.com/user-attachments/assets/9e3a94bd-6e12-4531-b3b8-e6a492dc273c" />


*(Add a screenshot of the running app at `docs/screenshot.png` or replace this link.)*

## Model Used

- **Model:** [`ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition`](https://huggingface.co/ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition)
- **Expected input:** 16 kHz mono audio
- **Emotions (8):** `angry`, `calm`, `disgust`, `fearful`, `happy`, `neutral`, `sad`, `surprised`
- **Implementation note:** This checkpoint stores its fine-tuned head as `classifier.dense` (`1024 → 1024`) and `classifier.output` (`1024 → 8`) rather than modern `transformers`' `projector` (`1024 → 256`) + `classifier` (`256 → 8`). `backend/model.py` wraps `Wav2Vec2Model` and loads those exact trained head weights once at server startup so predictions use the real trained classifier instead of randomly initialized weights.

## Project Structure

```text
voice-emotion-recognition/
├── README.md
├── requirements.txt
├── .gitignore
├── stage0_test.py        (standalone Stage 0 model check script)
├── backend/
│   ├── __init__.py
│   ├── main.py           (FastAPI app, CORS, endpoints, static serving)
│   ├── audio_utils.py    (Librosa: load, ffmpeg fallback, validate, mel spectrogram, metadata)
│   ├── model.py          (load model once, predict function)
│   └── schemas.py        (Pydantic response models)
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── app.js
└── samples/              (sample audio files for quick testing)
```

## Setup

### 1. Install `ffmpeg` (required for WebM/Ogg browser recordings)

- **Fedora / RHEL:** `sudo dnf install ffmpeg`
- **Ubuntu / Debian:** `sudo apt install ffmpeg`
- **macOS (Homebrew):** `brew install ffmpeg`
- **Windows (winget):** `winget install Gyan.FFmpeg`

Verify installation:

```bash
ffmpeg -version
```

### 2. Create a virtual environment and install Python packages

From the project root:

```bash
python3 -m venv .venv
source .venv/bin/activate      # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Running the App

From the project root (with `.venv` activated):

```bash
uvicorn backend.main:app --reload
```

Then open:

- **Web App:** <http://127.0.0.1:8000>
- **Interactive API Docs (Swagger UI):** <http://127.0.0.1:8000/docs>

*(The first run downloads the pretrained Wav2Vec2 weights from Hugging Face ~1.27 GB and caches them locally. Subsequent startups load from cache and reuse the model across all requests.)*

## API Format

### `GET /health`

```json
{
  "status": "ok",
  "model_loaded": true,
  "model_name": "ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition"
}
```

### `POST /predict`

Accepts a multipart form-data upload with field name `file` (`.wav`, `.mp3`, `.ogg`, `.webm`, `.flac`, `.m4a`, `.aac`, `.opus`).

```json
{
  "predicted_emotion": "happy",
  "confidence_scores": {
    "happy": 0.644333,
    "angry": 0.25009,
    "surprised": 0.040594,
    "fearful": 0.02567,
    "neutral": 0.016207,
    "disgust": 0.011543,
    "sad": 0.007675,
    "calm": 0.003888
  },
  "features": {
    "mel_spectrogram_png_base64": "<base64-encoded PNG>"
  },
  "metadata": {
    "duration_sec": 3.436,
    "original_sample_rate": 22050,
    "sample_rate": 16000,
    "num_samples": 54980,
    "filename": "happy.wav"
  }
}
```

## Sample Audio Clips

The `samples/` folder includes short synthetic clips (`happy.wav`, `sad.wav`, `angry.wav`, `neutral.wav`, `sample.wav`, plus `.mp3` and `.webm` copies of `happy`) for quick smoke testing.

For realistic results, test with **real human speech** — either by recording directly in the browser or downloading clips from the [RAVDESS Emotional Speech Audio dataset](https://zenodo.org/records/1188976) (e.g., `03-01-03-...` = happy, `03-01-04-...` = sad, `03-01-05-...` = angry, `03-01-01-...` = neutral).

## Limitations

- **Trained on acted speech:** The underlying model was fine-tuned on the RAVDESS dataset, which features actors reading scripts with exaggerated emotional expression in quiet studio conditions.
- **Lower accuracy on natural speech:** Everyday conversational speech, background noise, varied accents, and subtle emotions are harder for the model to classify accurately.
- **Synthetic TTS artifacts:** Robotic text-to-speech (like `espeak-ng`) introduces harsh harmonic artifacts that can skew predictions (for example, pushing `sad` or `neutral` clips toward `angry`).
- **Confidence scores are not ground truth:** Softmax probabilities reflect how strongly the model prefers one label over another relative to its training data — a high score does not guarantee the prediction is objectively right.
