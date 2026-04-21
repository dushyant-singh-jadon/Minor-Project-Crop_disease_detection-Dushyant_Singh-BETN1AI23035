const form = document.getElementById("predictForm");
const fileInput = document.getElementById("image");
const submitButton = document.getElementById("submitButton");
const statusBox = document.getElementById("statusBox");
const resultsSection = document.getElementById("resultsSection");
const imagePreview = document.getElementById("imagePreview");
const primaryLabel = document.getElementById("primaryLabel");
const confidenceValue = document.getElementById("confidenceValue");
const cropValue = document.getElementById("cropValue");
const conditionValue = document.getElementById("conditionValue");
const filenameText = document.getElementById("filenameText");
const topPredictions = document.getElementById("topPredictions");

let localPreviewUrl = null;

function setStatus(message, isError = false) {
  statusBox.hidden = false;
  statusBox.textContent = message;
  statusBox.classList.toggle("error", isError);
}

function clearStatus() {
  statusBox.hidden = true;
  statusBox.textContent = "";
  statusBox.classList.remove("error");
}

function setLoading(isLoading) {
  submitButton.disabled = isLoading;
  submitButton.textContent = isLoading ? "Predicting..." : "Predict Disease";
}

async function readResponsePayload(response) {
  const contentType = response.headers.get("content-type") || "";
  const rawText = await response.text();

  if (!rawText) {
    return {};
  }

  if (contentType.includes("application/json")) {
    return JSON.parse(rawText);
  }

  try {
    return JSON.parse(rawText);
  } catch (error) {
    if (rawText.includes("<html") || rawText.includes("<!doctype")) {
      return {
        error: "The server returned an HTML page instead of JSON. Start the page through Flask at http://127.0.0.1:5000.",
      };
    }
    return { error: rawText };
  }
}

function updateLocalPreview(file) {
  if (localPreviewUrl) {
    URL.revokeObjectURL(localPreviewUrl);
    localPreviewUrl = null;
  }

  if (!file) {
    imagePreview.hidden = true;
    imagePreview.removeAttribute("src");
    filenameText.textContent = "-";
    return;
  }

  localPreviewUrl = URL.createObjectURL(file);
  imagePreview.src = localPreviewUrl;
  imagePreview.hidden = false;
  filenameText.textContent = file.name;
}

function renderRankings(predictions) {
  if (!predictions || !predictions.length) {
    topPredictions.innerHTML = "<li>No ranked predictions available.</li>";
    return;
  }

  topPredictions.innerHTML = predictions
    .map(
      (item) => `
        <li class="ranking-item">
          <div>
            <span class="ranking-rank">#${item.rank}</span>
            <strong>${item.displayLabel}</strong>
          </div>
          <span class="ranking-score">${item.confidenceText}</span>
        </li>
      `
    )
    .join("");
}

function renderResult(data) {
  const prediction = data.prediction || {};

  primaryLabel.textContent = prediction.displayLabel || "Prediction unavailable";
  confidenceValue.textContent = prediction.confidenceText || "-";
  cropValue.textContent = prediction.crop || "-";
  conditionValue.textContent =
    prediction.condition && prediction.condition !== "Unknown"
      ? prediction.condition
      : prediction.displayLabel || "-";
  filenameText.textContent = data.filename || fileInput.files[0]?.name || "-";

  if (data.previewUrl) {
    imagePreview.src = data.previewUrl;
    imagePreview.hidden = false;
  }

  renderRankings(prediction.topPredictions || []);
  resultsSection.hidden = false;
}

fileInput.addEventListener("change", () => {
  updateLocalPreview(fileInput.files[0]);
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  clearStatus();
  resultsSection.hidden = true;
  setLoading(true);

  try {
    if (window.location.protocol === "file:") {
      throw new Error("Open the page through Flask at http://127.0.0.1:5000 instead of as a local HTML file.");
    }

    const formData = new FormData(form);
    const response = await fetch("/api/predict", {
      method: "POST",
      body: formData,
    });

    const data = await readResponsePayload(response);
    if (!response.ok) {
      throw new Error(data.error || "Prediction failed.");
    }

    setStatus(data.message || "Prediction completed successfully.");
    renderResult(data);
  } catch (error) {
    setStatus(error.message || "Something went wrong.", true);
  } finally {
    setLoading(false);
  }
});
