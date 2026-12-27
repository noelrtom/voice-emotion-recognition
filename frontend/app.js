// Frontend logic for "What's That Emotion?"
// Handles drag-and-drop / file uploads, MediaRecorder microphone recording,
// playback, calling POST /predict, and rendering the emotion card,
// Chart.js bar chart, and base64 mel spectrogram image.

const EMOTION_META = {
  angry:     { emoji: "😠", color: "#e11d48", soft: "rgba(225, 29, 72, 0.12)" },
  calm:      { emoji: "😌", color: "#0d9488", soft: "rgba(13, 148, 136, 0.12)" },
  disgust:   { emoji: "🤢", color: "#16a34a", soft: "rgba(22, 163, 74, 0.12)" },
  fearful:   { emoji: "😨", color: "#7c3aed", soft: "rgba(124, 58, 237, 0.12)" },
  happy:     { emoji: "😄", color: "#d97706", soft: "rgba(217, 119, 6, 0.14)" },
  neutral:   { emoji: "😐", color: "#475569", soft: "rgba(71, 85, 105, 0.12)" },
  sad:       { emoji: "😢", color: "#2563eb", soft: "rgba(37, 99, 235, 0.12)" },
  surprised: { emoji: "😲", color: "#ea580c", soft: "rgba(234, 88, 12, 0.13)" },
};

const audioFileInput = document.getElementById("audioFile");
const dropZone = document.getElementById("dropZone");
const recordBtn = document.getElementById("recordBtn");
const recordBtnText = document.getElementById("recordBtnText");
const recordStatus = document.getElementById("recordStatus");
const previewArea = document.getElementById("previewArea");
const selectedFileName = document.getElementById("selectedFileName");
const audioPlayer = document.getElementById("audioPlayer");
const analyzeBtn = document.getElementById("analyzeBtn");
const loadingBox = document.getElementById("loadingBox");
const errorBox = document.getElementById("errorBox");
const resultsSection = document.getElementById("resultsSection");
const emotionCard = document.getElementById("emotionCard");
const emotionEmoji = document.getElementById("emotionEmoji");
const predictedEmotionEl = document.getElementById("predictedEmotion");
const predictedConfidenceEl = document.getElementById("predictedConfidence");
const confidenceFill = document.getElementById("confidenceFill");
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

// Handle file picker selection
audioFileInput.addEventListener("change", (event) => {
  const file = event.target.files[0];
  if (!file) return;
  setSelectedAudio(file, file.name);
});

// Handle drag-and-drop onto the upload zone
["dragenter", "dragover"].forEach((evtName) => {
  dropZone.addEventListener(evtName, (event) => {
    event.preventDefault();
    event.stopPropagation();
    dropZone.classList.add("drag-over");
  });
});

["dragleave", "drop"].forEach((evtName) => {
  dropZone.addEventListener(evtName, (event) => {
    event.preventDefault();
    event.stopPropagation();
    dropZone.classList.remove("drag-over");
  });
});

dropZone.addEventListener("drop", (event) => {
  const file = event.dataTransfer && event.dataTransfer.files[0];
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
      recordBtnText.textContent = "Start Recording";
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
    recordBtnText.textContent = "Stop Recording";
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
  const emotionKey = emotion.toLowerCase();
  const scores = data.confidence_scores;
  const topScore = scores[emotion] ?? 0;
  const pct = (topScore * 100).toFixed(1);
  const meta = data.metadata;
  const theme = EMOTION_META[emotionKey] || {
    emoji: "🎙️",
    color: "#4f46e5",
    soft: "rgba(79, 70, 229, 0.12)",
  };

  // Apply dynamic theme color for the predicted emotion
  emotionCard.style.setProperty("--emotion-color", theme.color);
  emotionCard.style.setProperty("--emotion-soft", theme.soft);

  emotionEmoji.textContent = theme.emoji;
  predictedEmotionEl.textContent = emotion;
  predictedConfidenceEl.textContent = `${pct}% confidence`;

  // Animate progress bar smoothly
  confidenceFill.style.width = "0%";
  requestAnimationFrame(() => {
    confidenceFill.style.width = `${Math.min(100, topScore * 100)}%`;
  });

  metadataBox.innerHTML = `
    <span class="meta-chip"><strong>File:</strong> ${escapeHtml(meta.filename)}</span>
    <span class="meta-chip"><strong>Duration:</strong> ${meta.duration_sec.toFixed(2)}s</span>
    <span class="meta-chip"><strong>Rate:</strong> ${meta.original_sample_rate} → ${meta.sample_rate} Hz</span>
    <span class="meta-chip"><strong>Samples:</strong> ${meta.num_samples.toLocaleString()}</span>
  `;

  spectrogramImg.src = `data:image/png;base64,${data.features.mel_spectrogram_png_base64}`;
  renderChart(scores, emotion, theme.color);
  resultsSection.classList.remove("hidden");
}

function renderChart(scores, topEmotion, highlightColor) {
  const labels = Object.keys(scores).map(
    (name) => name.charAt(0).toUpperCase() + name.slice(1)
  );
  const values = Object.values(scores).map((score) => Number((score * 100).toFixed(2)));
  const colors = Object.keys(scores).map((name) =>
    name === topEmotion ? highlightColor : "#dbe2ee"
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
          borderRadius: 8,
          borderSkipped: false,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { display: false },
        tooltip: {
          backgroundColor: "#0f172a",
          padding: 10,
          cornerRadius: 8,
          callbacks: {
            label: (ctx) => `${ctx.parsed.y.toFixed(1)}%`,
          },
        },
      },
      scales: {
        x: {
          grid: { display: false },
          ticks: {
            color: "#475569",
            font: { family: "Inter, system-ui, sans-serif", size: 11, weight: "600" },
          },
        },
        y: {
          beginAtZero: true,
          max: 100,
          grid: { color: "rgba(148, 163, 184, 0.2)" },
          ticks: {
            color: "#64748b",
            font: { family: "Inter, system-ui, sans-serif", size: 11 },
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
