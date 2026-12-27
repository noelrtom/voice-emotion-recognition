"""Audio loading, validation, mel spectrogram generation, and metadata helpers.

Uses Librosa for loading, resampling to 16 kHz mono, and computing mel spectrograms.
Falls back to ffmpeg when a format (such as browser-recorded WebM/Ogg) cannot be
decoded directly by soundfile/librosa.
"""

from __future__ import annotations

import base64
import io
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Tuple, Union

import librosa
import matplotlib

# Use the non-interactive Agg backend so matplotlib can render PNGs on a server
# without requiring a GUI display window.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Wav2Vec2 expects 16 kHz mono audio.
TARGET_SAMPLE_RATE = 16000

# Validation thresholds.
MAX_DURATION_SEC = 30.0
SILENCE_RMS_THRESHOLD = 1e-4  # Below this RMS energy, a clip is considered near-silent.


def _decode_with_ffmpeg(input_path: Path, output_path: Path) -> None:
    """Decode any ffmpeg-supported audio container (e.g. WebM, Ogg, MP3) to WAV."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError(
            "ffmpeg is not installed or not on PATH. "
            "Install ffmpeg to decode browser recordings (WebM/Ogg)."
        )

    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel", "error",
        "-y",              # Overwrite output file without prompting.
        "-i", str(input_path),
        "-ac", "1",        # Convert to mono.
        "-ar", str(TARGET_SAMPLE_RATE),
        "-f", "wav",
        str(output_path),
    ]
    result = subprocess.run(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise ValueError(
            f"ffmpeg could not decode the audio file: {result.stderr.strip()}"
        )


def _probe_sample_rate_with_ffmpeg(input_path: Path) -> int | None:
    """Read the original sample rate using ffprobe if available."""
    if shutil.which("ffprobe") is None:
        return None
    cmd = [
        "ffprobe",
        "-v", "error",
        "-select_streams", "a:0",
        "-show_entries", "stream=sample_rate",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(input_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode == 0 and result.stdout.strip().isdigit():
        return int(result.stdout.strip())
    return None


def _load_from_path(path: Path) -> Tuple[np.ndarray, int]:
    """Load an audio file from disk, resample to 16 kHz mono, and return (waveform, orig_sr)."""
    # First try loading natively with librosa at the file's original sample rate.
    try:
        raw_waveform, original_sr = librosa.load(str(path), sr=None, mono=False)
    except Exception:
        # Fallback for browser recordings (WebM/Ogg) or containers soundfile cannot read.
        original_sr = _probe_sample_rate_with_ffmpeg(path) or TARGET_SAMPLE_RATE
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp_wav:
            _decode_with_ffmpeg(path, Path(tmp_wav.name))
            waveform, _ = librosa.load(tmp_wav.name, sr=TARGET_SAMPLE_RATE, mono=True)
        return waveform.astype(np.float32), int(original_sr)

    # Convert stereo/multi-channel to mono.
    if raw_waveform.ndim > 1:
        raw_waveform = librosa.to_mono(raw_waveform)

    # Resample to 16 kHz if the file has a different original sample rate.
    if original_sr != TARGET_SAMPLE_RATE:
        waveform = librosa.resample(
            raw_waveform, orig_sr=original_sr, target_sr=TARGET_SAMPLE_RATE
        )
    else:
        waveform = raw_waveform

    return waveform.astype(np.float32), int(original_sr)


def load_audio(
    file_path_or_bytes: Union[str, Path, bytes],
    suffix: str = ".audio",
) -> Tuple[np.ndarray, int]:
    """Load audio from a file path or raw bytes, resample to 16 kHz mono.

    Args:
        file_path_or_bytes: Path to an audio file on disk, or raw file bytes.
        suffix: Optional file extension hint when passing raw bytes (e.g. ".webm", ".wav").

    Returns:
        A tuple of (waveform_16k_mono, original_sample_rate).
    """
    if isinstance(file_path_or_bytes, (bytes, bytearray)):
        if len(file_path_or_bytes) == 0:
            raise ValueError("The uploaded audio file is empty.")
        # Write bytes to a temporary file so both librosa and ffmpeg can read it cleanly.
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as tmp_in:
            tmp_in.write(file_path_or_bytes)
            tmp_in.flush()
            return _load_from_path(Path(tmp_in.name))

    path = Path(file_path_or_bytes)
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")
    if path.stat().st_size == 0:
        raise ValueError("The audio file is empty.")
    return _load_from_path(path)


def validate_audio(waveform: np.ndarray, sr: int) -> None:
    """Validate that a waveform is non-empty, <= 30 seconds, and not near-silent.

    Raises:
        ValueError: With a clear user-facing message if validation fails.
    """
    if waveform is None or waveform.size == 0:
        raise ValueError("Audio is empty (contains no samples).")

    duration_sec = waveform.size / sr
    if duration_sec > MAX_DURATION_SEC:
        raise ValueError(
            f"Audio is too long ({duration_sec:.1f}s). "
            f"Please upload or record a clip of {MAX_DURATION_SEC:.0f} seconds or less."
        )

    # RMS (root mean square) measures average signal loudness.
    rms = float(np.sqrt(np.mean(np.square(waveform))))
    if rms < SILENCE_RMS_THRESHOLD:
        raise ValueError(
            "Audio appears to be silent or too quiet to analyze. "
            "Please check your microphone or upload a clearer recording."
        )


def compute_mel_spectrogram(
    waveform: np.ndarray,
    sr: int = TARGET_SAMPLE_RATE,
    n_mels: int = 128,
) -> Tuple[np.ndarray, str]:
    """Compute a log-scaled (dB) mel spectrogram and render it as a base64 PNG.

    Args:
        waveform: 1D mono audio array.
        sr: Sample rate of the waveform.
        n_mels: Number of mel frequency bands.

    Returns:
        Tuple of (mel_spectrogram_db_array, png_base64_string).
    """
    # Compute power mel spectrogram, then convert amplitude scale to decibels (dB).
    mel_spec = librosa.feature.melspectrogram(
        y=waveform, sr=sr, n_mels=n_mels, fmax=sr // 2
    )
    mel_db = librosa.power_to_db(mel_spec, ref=np.max)

    # Render spectrogram image with matplotlib (non-interactive Agg backend).
    fig, ax = plt.subplots(figsize=(8, 3.2), dpi=120)
    img = librosa.display.specshow(
        mel_db,
        x_axis="time",
        y_axis="mel",
        sr=sr,
        fmax=sr // 2,
        ax=ax,
        cmap="magma",
    )
    cbar = fig.colorbar(img, ax=ax, format="%+2.0f dB")
    cbar.ax.tick_params(labelsize=8)
    ax.set_title("Mel Spectrogram", fontsize=11, pad=8)
    ax.set_xlabel("Time (s)", fontsize=9)
    ax.set_ylabel("Frequency (Hz)", fontsize=9)
    fig.tight_layout()

    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", bbox_inches="tight")
    plt.close(fig)  # Free memory after rendering every image.
    buffer.seek(0)

    png_base64 = base64.b64encode(buffer.read()).decode("utf-8")
    return mel_db, png_base64


def get_metadata(
    waveform: np.ndarray,
    original_sr: int,
    processed_sr: int = TARGET_SAMPLE_RATE,
    filename: str = "",
) -> dict:
    """Build a JSON-serializable dictionary of basic audio metadata."""
    num_samples = int(waveform.size)
    duration_sec = round(num_samples / processed_sr, 3)
    metadata = {
        "duration_sec": duration_sec,
        "original_sample_rate": int(original_sr),
        "sample_rate": int(processed_sr),
        "num_samples": num_samples,
    }
    if filename:
        metadata["filename"] = filename
    return metadata


if __name__ == "__main__":
    # Stage 1 checkpoint: run directly with `python -m backend.audio_utils`.
    sample_path = Path("samples/sample.wav")
    print(f"Running Stage 1 checkpoint on: {sample_path}")

    wav, orig_sr = load_audio(sample_path)
    validate_audio(wav, TARGET_SAMPLE_RATE)
    mel_db, mel_b64 = compute_mel_spectrogram(wav, TARGET_SAMPLE_RATE)
    meta = get_metadata(wav, orig_sr, TARGET_SAMPLE_RATE, filename=sample_path.name)

    print(f"Waveform shape: {wav.shape}")
    print(f"Duration: {meta['duration_sec']}s")
    print(f"Original sample rate: {meta['original_sample_rate']} Hz")
    print(f"Processed sample rate: {meta['sample_rate']} Hz")
    print(f"Number of samples: {meta['num_samples']}")
    print(f"Mel spectrogram shape: {mel_db.shape}")
    print(f"Base64 PNG length: {len(mel_b64)} characters")
