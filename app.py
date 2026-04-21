from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from flask import Flask, jsonify, render_template, request, send_from_directory, url_for
from werkzeug.exceptions import HTTPException, RequestEntityTooLarge
from werkzeug.utils import secure_filename

from plant_disease_service import InferenceSetupError, get_model_info, predict_disease

BASE_DIR = Path(__file__).resolve().parent
RUNS_DIR = BASE_DIR / "app_runs"
RUNS_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024


def _allowed_image(filename: str | None) -> bool:
    suffix = Path(filename or "").suffix.lower()
    return suffix in ALLOWED_SUFFIXES


@app.get("/")
def index():
    return render_template("index.html", model_info=get_model_info())


@app.get("/api/model-info")
def model_info():
    return jsonify(get_model_info())


@app.errorhandler(RequestEntityTooLarge)
def handle_large_upload(exc: RequestEntityTooLarge):
    message = "Uploaded image is too large. Please keep it under 10 MB."
    if request.path.startswith("/api/"):
        return jsonify({"error": message}), 413
    return message, 413


@app.errorhandler(InferenceSetupError)
def handle_setup_error(exc: InferenceSetupError):
    if request.path.startswith("/api/"):
        return jsonify({"error": str(exc), "modelInfo": get_model_info()}), 400
    return str(exc), 400


@app.errorhandler(Exception)
def handle_unexpected_error(exc: Exception):
    if request.path.startswith("/api/"):
        if isinstance(exc, HTTPException):
            return jsonify({"error": exc.description or "Request failed."}), exc.code or 500
        return jsonify({"error": str(exc) or "Unexpected server error."}), 500

    if isinstance(exc, HTTPException):
        return exc

    return str(exc) or "Unexpected server error.", 500


@app.post("/api/predict")
def predict():
    uploaded_image = request.files.get("image")
    if uploaded_image is None or not uploaded_image.filename:
        return jsonify({"error": "Please upload a plant leaf image."}), 400
    if not _allowed_image(uploaded_image.filename):
        return jsonify({"error": "Please upload a JPG, JPEG, PNG, or WEBP image."}), 400

    job_id = uuid4().hex
    input_dir = RUNS_DIR / job_id / "inputs"
    input_dir.mkdir(parents=True, exist_ok=True)

    safe_name = secure_filename(uploaded_image.filename) or "plant-leaf.jpg"
    image_path = input_dir / safe_name
    uploaded_image.save(image_path)

    prediction = predict_disease(image_path)
    return jsonify(
        {
            "message": "Prediction completed successfully.",
            "filename": safe_name,
            "previewUrl": url_for("serve_input_file", job_id=job_id, filename=safe_name),
            "prediction": prediction,
            "modelInfo": get_model_info(),
        }
    )


@app.get("/runs/<job_id>/inputs/<path:filename>")
def serve_input_file(job_id: str, filename: str):
    directory = RUNS_DIR / job_id / "inputs"
    return send_from_directory(directory, filename, as_attachment=False)


if __name__ == "__main__":
    app.run(debug=True)
