// Frontend logic for "What's That Emotion?"
// Handles file uploads, MediaRecorder microphone recording, playback,
// calling POST /predict, and rendering the emotion card, Chart.js bar chart,
// and base64 mel spectrogram image.

const EMOTION_EMOJIS = {
  angry: "😠",
  calm: "😌",
  disgust: "🤢",
  fearful: "😨",
  happy: "😄",
  neutral: "😐",
  sad: "😢",
  surprised: "😲",
};

const audioFileInput = document.getElementById("audioFile");
const recordBtn = document.getElementById("recordBtn");
const recordStatus = document.getElementById("recordStatus");
const previewArea = document.getElementById("previewArea");
const selectedFileName = document.getElementById("selectedFileName");
const audioPlayer = document.getElementById("audioPlayer");
const analyzeBtn = document.getElementById("analyzeBtn");
const loadingBox = document.getElementById("loadingBox");
const errorBox = document.getElementById("errorBox");
const resultsSection = document.getElementById("resultsSection");
const emotionEmoji = document.getElementById("emotionEmoji");
const predictedEmotionEl = document.getElementById("predictedEmotion");
const predictedConfidenceEl = document.getElementById("predictedConfidence");
const metadataBox = document.getElementById("metadataBox");
const spectrogramImg = document.getElementById("spectrogramImg");
const scoresCanvas = document.getElementById("scoresChart");

let selectedBlob = null;
let selectedName = "";
let currentObjectUrl = null;
let mediaRecorder = null;
let recordedChunks = [];
let scoresChart = null;
let recordingTimer = null;
let recordingStartTime = null;

function showError(message) {
  errorBox.textContent = message;
  errorBox.classList.remove("hidden");
}

function clearError() {
  errorBox.textContent = "";
  errorBox.classList.add("hidden");
}

function setLoading(isLoading) {
  loadingBox.classList.toggle("hidden", !isLoading);
  analyzeBtn.disabled = isLoading || !selectedBlob;
  recordBtn.disabled = isLoading;
  audioFileInput.disabled = isLoading;
}

function setSelectedAudio(blob, filename) {
  clearError();
  selectedBlob = blob;
  selectedName = filename;

  // Release the previous object URL so we don't leak browser memory.
  if (currentObjectUrl) {
    URL.revokeObjectURL(currentObjectUrl);
  }
  currentObjectUrl = URL.createObjectURL(blob);
  audioPlayer.src = currentObjectUrl;
  selectedFileName.textContent = filename;
  previewArea.classList.remove("hidden");
  analyzeBtn.disabled = false;
  resultsSection.classList.add("hidden");
}

// Handle file uploads
audioFileInput.addEventListener("change", (event) => {
  const file = event.target.files[0];
  if (!file) return;
  setSelectedAudio(file, file.name);
});

// Pick a supported MIME type for MediaRecorder across browsers.
function getSupportedMimeType() {
  const candidates = [
    "audio/webm;codecs=opus",
    "audio/webm",
    "audio/ogg;codecs=opus",
    "audio/ogg",
  ];
  return candidates.find((type) => MediaRecorder.isTypeSupported(type)) || "";
}

function stopRecordingTimer() {
  if (recordingTimer) {
    clearInterval(recordingTimer);
    recordingTimer = null;
  }
}

// Handle microphone recording start/stop
recordBtn.addEventListener("click", async () => {
  clearError();

  if (mediaRecorder && mediaRecorder.state === "recording") {
    mediaRecorder.stop();
    return;
  }

  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    showError("Your browser does not support microphone recording.");
    return;
  }

  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    const mimeType = getSupportedMimeType();
    mediaRecorder = mimeType
      ? new MediaRecorder(stream, { mimeType })
      : new MediaRecorder(stream);

    recordedChunks = [];
    mediaRecorder.ondataavailable = (event) => {
      if (event.data && event.data.size > 0) {
        recordedChunks.push(event.data);
      }
    };

    mediaRecorder.onstop = () => {
      stopRecordingTimer();
      stream.getTracks().forEach((track) => track.stop());
      recordBtn.textContent = "Start Recording";
      recordBtn.classList.remove("recording");
      recordStatus.textContent = "";

      const actualType = mediaRecorder.mimeType || "audio/webm";
      const ext = actualType.includes("ogg") ? "ogg" : "webm";
      const blob = new Blob(recordedChunks, { type: actualType });
      // Clear file input so the UI reflects the new recording.
      audioFileInput.value = "";
      setSelectedAudio(blob, `recording.${ext}`);
    };

    mediaRecorder.start();
    recordingStartTime = Date.now();
    recordBtn.textContent = "Stop Recording";
    recordBtn.classList.add("recording");
    recordStatus.textContent = "Recording... 0s";
    recordingTimer = setInterval(() => {
      const elapsed = Math.floor((Date.now() - recordingStartTime) / 1000);
      recordStatus.textContent = `Recording... ${elapsed}s`;
    }, 500);
  } catch (err) {
    showError(`Microphone access denied or unavailable: ${err.message}`);
  }
});

// Send audio to POST /predict and render results
analyzeBtn.addEventListener("click", async () => {
  if (!selectedBlob) return;

  clearError();
  setLoading(true);
  resultsSection.classList.add("hidden");

  try {
    const formData = new FormData();
    formData.append("file", selectedBlob, selectedName);

    const apiBase = (window.API_BASE_URL || "").replace(/\/+$/, "");
    const response = await fetch(`${apiBase}/predict`, {
      method: "POST",
      body: formData,
    });

    const data = await response.json().catch(() => null);
    if (!response.ok) {
      const detail = data && data.detail ? data.detail : `Request failed (${response.status}).`;
      throw new Error(detail);
    }

    renderResults(data);
  } catch (err) {
    showError(err.message || "An unexpected error occurred while analyzing the audio.");
  } finally {
    setLoading(false);
  }
});

function renderResults(data) {
  const emotion = data.predicted_emotion;
  const scores = data.confidence_scores;
  const topScore = scores[emotion] ?? 0;
  const meta = data.metadata;

  emotionEmoji.textContent = EMOTION_EMOJIS[emotion.toLowerCase()] || "🎙️";
  predictedEmotionEl.textContent = emotion;
  predictedConfidenceEl.textContent = `Confidence: ${(topScore * 100).toFixed(1)}%`;

  metadataBox.innerHTML = `
    <div><strong>File:</strong> ${escapeHtml(meta.filename)}</div>
    <div><strong>Duration:</strong> ${meta.duration_sec.toFixed(2)}s</div>
    <div><strong>Sample rate:</strong> ${meta.original_sample_rate} Hz → ${meta.sample_rate} Hz</div>
    <div><strong>Samples:</strong> ${meta.num_samples.toLocaleString()}</div>
  `;

  spectrogramImg.src = `data:image/png;base64,${data.features.mel_spectrogram_png_base64}`;
  renderChart(scores, emotion);
  resultsSection.classList.remove("hidden");
}

function renderChart(scores, topEmotion) {
  const labels = Object.keys(scores).map(
    (name) => name.charAt(0).toUpperCase() + name.slice(1)
  );
  const values = Object.values(scores).map((score) => Number((score * 100).toFixed(2)));
  const colors = Object.keys(scores).map((name) =>
    name === topEmotion ? "#4f46e5" : "#cbd5e1"
  );

  // Destroy the previous chart instance before drawing a new one.
  if (scoresChart) {
    scoresChart.destroy();
  }

  scoresChart = new Chart(scoresCanvas, {
    type: "bar",
    data: {
      labels,
      datasets: [
        {
          label: "Confidence (%)",
          data: values,
          backgroundColor: colors,
          borderRadius: 6,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { display: false },
        tooltip: {
          callbacks: {
            label: (ctx) => `${ctx.parsed.y.toFixed(1)}%`,
          },
        },
      },
      scales: {
        y: {
          beginAtZero: true,
          max: 100,
          ticks: {
            callback: (val) => `${val}%`,
          },
        },
      },
    },
  });
}

function escapeHtml(text) {
  const div = document.createElement("div");
  div.textContent = text;
  return div.innerHTML;
}
