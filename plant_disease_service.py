from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
CLASS_NAMES_PATH = BASE_DIR / "class_names.json"
DATASET_DIR = BASE_DIR / "Project" / "plantvillage"
IMAGE_SIZE = (128, 128)

DEFAULT_CLASS_NAMES = (
    "Apple___Apple_scab",
    "Apple___Black_rot",
    "Apple___Cedar_apple_rust",
    "Apple___healthy",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn_(maize)___Common_rust_",
    "Corn_(maize)___Northern_Leaf_Blight",
    "Corn_(maize)___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___healthy",
)

NOTEBOOK_ANALYSIS = {
    "sourceNotebook": "Minor_Model.ipynb",
    "task": "Multi-class plant disease classification from leaf images.",
    "inputSize": "128x128 RGB",
    "datasetImages": 21221,
    "trainImages": 16983,
    "validationImages": 4238,
    "classCount": 15,
    "augmentation": "rescale=1/255, validation_split=0.2, shear_range=0.2, zoom_range=0.2, horizontal_flip=True",
    "architecture": "Final trained notebook model uses Conv2D(32) -> MaxPool -> Conv2D(64) -> MaxPool -> Flatten -> Dense(128, relu) -> Dense(15, softmax).",
    "architectureNote": "The notebook also contains an earlier binary/3-convolution experiment, but the later 15-class softmax model is the one compiled, trained, and saved.",
    "trainingRun": "10 epochs. Validation accuracy peaks at about 73.7% in the notebook output and ends around 72.5%.",
    "savedModelHint": "The notebook saves plant_disease_model.h5. Put that file, or an equivalent .keras export, in Minor/model_assets/ for inference.",
}

_MODEL = None
_MODEL_PATH: Path | None = None


class InferenceSetupError(RuntimeError):
    """Raised when the inference app is missing its runtime setup."""


def _unique_paths(paths: list[Path]) -> list[Path]:
    seen: set[str] = set()
    unique: list[Path] = []
    for path in paths:
        normalized = str(path.resolve(strict=False)).lower()
        if normalized in seen:
            continue
        seen.add(normalized)
        unique.append(path)
    return unique


def get_candidate_model_paths() -> list[Path]:
    env_path = os.environ.get("PLANT_DISEASE_MODEL_PATH", "").strip()
    paths: list[Path] = []
    if env_path:
        paths.append(Path(env_path).expanduser())

    paths.extend(
        [
            BASE_DIR / "plant_disease_model.keras",
            BASE_DIR / "plant_disease_model.h5",
            BASE_DIR / "model_assets" / "plant_disease_model.keras",
            BASE_DIR / "model_assets" / "plant_disease_model.h5",
            BASE_DIR / "model_assets" / "plant_disease_model_saved.keras",
            BASE_DIR / "model_assets" / "plant_disease_model_saved.h5",
            BASE_DIR / "Project" / "plant_disease_model.keras",
            BASE_DIR / "Project" / "plant_disease_model.h5",
        ]
    )
    return _unique_paths(paths)


def find_existing_model_path() -> Path | None:
    for path in get_candidate_model_paths():
        if path.is_file():
            return path
    return None


@lru_cache(maxsize=1)
def tensorflow_status() -> tuple[bool, str | None]:
    try:
        import tensorflow  # noqa: F401
    except Exception as exc:  # pragma: no cover - depends on local env
        return False, str(exc)
    return True, None


def _require_tensorflow():
    try:
        import tensorflow as tf
    except Exception as exc:  # pragma: no cover - depends on local env
        raise InferenceSetupError(
            "TensorFlow is not installed in the selected Python environment. "
            "Install the packages from Minor/requirements.txt before running predictions."
        ) from exc
    return tf


@lru_cache(maxsize=1)
def load_class_names() -> tuple[str, ...]:
    if DATASET_DIR.is_dir():
        dataset_classes = sorted(
            item.name.strip() for item in DATASET_DIR.iterdir() if item.is_dir() and item.name.strip()
        )
        if dataset_classes:
            return tuple(dataset_classes)

    if CLASS_NAMES_PATH.is_file():
        payload = json.loads(CLASS_NAMES_PATH.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            payload = payload.get("class_names", [])
        if isinstance(payload, list) and payload:
            names = [str(name).strip() for name in payload if str(name).strip()]
            if names:
                return tuple(names)
    return DEFAULT_CLASS_NAMES


def split_label(raw_label: str) -> tuple[str, str]:
    if "___" in raw_label:
        crop, _, condition = raw_label.partition("___")
    else:
        normalized = raw_label.replace("___", "|").replace("__", "|").replace("_", " ").strip()
        if "|" in normalized:
            crop, condition = normalized.split("|", 1)
        else:
            parts = normalized.split(" ", 1)
            if len(parts) == 2:
                crop, condition = parts[0], parts[1]
            else:
                crop, condition = normalized, ""

    crop = crop.replace("_", " ").replace("  ", " ").strip(" -")
    condition = condition.replace("_", " ").replace("  ", " ").strip(" -")
    return crop or "Plant", condition or "Unknown"


def format_label(raw_label: str) -> str:
    crop, condition = split_label(raw_label)
    return f"{crop} - {condition}"


def get_model_info() -> dict[str, Any]:
    class_names = list(load_class_names())
    model_path = find_existing_model_path()
    tf_ready, tf_error = tensorflow_status()
    label_source = str(DATASET_DIR) if DATASET_DIR.is_dir() else str(CLASS_NAMES_PATH)

    issues: list[str] = []
    if model_path is None:
        issues.append(
            "No exported model file was found yet. Place plant_disease_model.h5 or plant_disease_model.keras inside Minor/model_assets/."
        )
    if not tf_ready:
        issues.append(
            "This Python environment is missing TensorFlow and Flask dependencies, so the API cannot run until packages are installed."
        )
        if tf_error:
            issues.append(f"Import check: {tf_error}")

    return {
        "modelReady": bool(model_path and tf_ready),
        "modelPath": str(model_path) if model_path else None,
        "classCount": len(class_names),
        "classNames": class_names,
        "displayClassNames": [format_label(name) for name in class_names],
        "imageSize": {"width": IMAGE_SIZE[0], "height": IMAGE_SIZE[1]},
        "analysis": NOTEBOOK_ANALYSIS,
        "issues": issues,
        "labelConfigPath": label_source,
    }


def _coerce_prediction_vector(raw_predictions: Any) -> list[float]:
    values = raw_predictions.tolist() if hasattr(raw_predictions, "tolist") else raw_predictions
    while isinstance(values, list) and len(values) == 1:
        first = values[0]
        if isinstance(first, list):
            values = first
            continue
        break
    if not isinstance(values, list):
        values = [values]
    return [float(value) for value in values]


def _load_model():
    global _MODEL, _MODEL_PATH

    model_path = find_existing_model_path()
    if model_path is None:
        raise InferenceSetupError(
            "No exported model file was found. Add plant_disease_model.h5 or plant_disease_model.keras to Minor/model_assets/."
        )

    tf = _require_tensorflow()

    if _MODEL is None or _MODEL_PATH != model_path:
        try:
            _MODEL = tf.keras.models.load_model(model_path, compile=False)
        except Exception as exc:
            raise InferenceSetupError(
                f"Failed to load the model at {model_path}. "
                "Verify that the file was exported from the notebook and is readable by this TensorFlow version."
            ) from exc
        _MODEL_PATH = model_path

    return _MODEL


def _prepare_image(image_path: Path):
    tf = _require_tensorflow()
    image = tf.keras.utils.load_img(image_path, target_size=IMAGE_SIZE)
    image_array = tf.keras.utils.img_to_array(image) / 255.0
    return tf.expand_dims(image_array, axis=0)


def predict_disease(image_path: Path) -> dict[str, Any]:
    model = _load_model()
    class_names = list(load_class_names())

    prediction_input = _prepare_image(image_path)
    raw_predictions = model.predict(prediction_input, verbose=0)
    predictions = _coerce_prediction_vector(raw_predictions)

    if len(predictions) != len(class_names):
        raise InferenceSetupError(
            "The loaded model output size does not match class_names.json. "
            f"Model returned {len(predictions)} score(s), but the label file contains {len(class_names)} classes. "
            "This usually means the wrong model export was loaded or the class order file needs to be corrected."
        )

    ranked_indices = sorted(range(len(predictions)), key=predictions.__getitem__, reverse=True)[:3]
    top_predictions: list[dict[str, Any]] = []
    for rank, class_index in enumerate(ranked_indices, start=1):
        raw_label = class_names[class_index]
        crop, condition = split_label(raw_label)
        confidence = predictions[class_index]
        top_predictions.append(
            {
                "rank": rank,
                "classIndex": class_index,
                "rawLabel": raw_label,
                "displayLabel": format_label(raw_label),
                "crop": crop,
                "condition": condition,
                "confidence": confidence,
                "confidenceText": f"{confidence * 100:.2f}%",
            }
        )

    best_prediction = top_predictions[0]
    return {
        "rawLabel": best_prediction["rawLabel"],
        "displayLabel": best_prediction["displayLabel"],
        "crop": best_prediction["crop"],
        "condition": best_prediction["condition"],
        "confidence": best_prediction["confidence"],
        "confidenceText": best_prediction["confidenceText"],
        "topPredictions": top_predictions,
    }
