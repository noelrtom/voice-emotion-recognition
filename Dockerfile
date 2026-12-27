FROM python:3.12-slim

# Install ffmpeg (and ffprobe) for decoding WebM/Ogg browser recordings
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Set a writable cache directory for Hugging Face and Matplotlib (needed on non-root hosts like HF Spaces)
ENV HF_HOME=/tmp/hf_cache \
    MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /app

# Install CPU-only PyTorch first to keep the Docker image much smaller than CUDA builds
COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

# Copy backend and frontend (so the backend can also serve the app at "/" on one URL if desired)
COPY backend/ ./backend/
COPY frontend/ ./frontend/

# Hugging Face Spaces uses port 7860 by default; Render/Railway pass PORT via env var
ENV PORT=7860
EXPOSE 7860

CMD ["sh", "-c", "uvicorn backend.main:app --host 0.0.0.0 --port ${PORT}"]
