"""Local inference API for the EcoSort Mask R-CNN detector."""

import base64
import glob
import io
import os
import threading

import numpy as np
from flask import Flask, jsonify, request
from PIL import Image, ImageOps, UnidentifiedImageError

from config import Config
from model import MaskRCNN


ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.environ.get("ECOSORT_MODEL_DIR", os.path.join(ROOT_DIR, "models", "logs"))
WEIGHTS_PATH = os.environ.get("ECOSORT_WEIGHTS", "").strip()
MAX_UPLOAD_BYTES = 12 * 1024 * 1024
MAX_IMAGE_PIXELS = 16_000_000
LABELS = {1: "Cartón", 2: "Papel", 3: "Plástico"}
COLORS = {
    1: (153, 108, 58),
    2: (69, 112, 74),
    3: (49, 117, 138),
}

Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES

_model = None
_model_lock = threading.Lock()
_allowed_origins = {
    origin.strip()
    for origin in os.environ.get(
        "ECOSORT_CORS_ORIGINS",
        "http://localhost:8000,http://127.0.0.1:8000",
    ).split(",")
    if origin.strip()
}


class EcoSortInferenceConfig(Config):
    NAME = "taco"
    GPU_COUNT = 1
    IMAGES_PER_GPU = 1
    NUM_CLASSES = len(LABELS) + 1
    DETECTION_MIN_CONFIDENCE = float(os.environ.get("ECOSORT_MIN_CONFIDENCE", "0.5"))
    USE_OBJECT_ZOOM = False


def _available_weights():
    if WEIGHTS_PATH:
        return WEIGHTS_PATH if os.path.isfile(WEIGHTS_PATH) else None

    candidates = glob.glob(os.path.join(MODEL_DIR, "taco*", "mask_rcnn_taco_*.h5"))
    return sorted(candidates)[-1] if candidates else None


def _load_model():
    global _model
    if _model is not None:
        return _model

    with _model_lock:
        if _model is not None:
            return _model

        if not os.path.isdir(MODEL_DIR):
            os.makedirs(MODEL_DIR)
        model = MaskRCNN(
            mode="inference",
            config=EcoSortInferenceConfig(),
            model_dir=MODEL_DIR,
        )
        weights_path = _available_weights()
        if not weights_path:
            raise FileNotFoundError(
                "No hay pesos de EcoSort. Entrena el detector con el README y vuelve a intentar."
            )
        model.load_weights(weights_path, weights_path, by_name=True)
        _model = model
        return _model


def _encode_mask(mask, color):
    rgba = np.zeros((mask.shape[0], mask.shape[1], 4), dtype=np.uint8)
    rgba[:, :, :3] = color
    rgba[:, :, 3] = mask.astype(np.uint8) * 112
    image = Image.fromarray(rgba, mode="RGBA")
    output = io.BytesIO()
    image.save(output, format="PNG", optimize=True)
    return base64.b64encode(output.getvalue()).decode("ascii")


@app.after_request
def add_cors_headers(response):
    origin = request.headers.get("Origin")
    if origin in _allowed_origins:
        response.headers["Access-Control-Allow-Origin"] = origin
        response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
        response.headers["Access-Control-Allow-Headers"] = "Content-Type"
        response.headers["Vary"] = "Origin"
    return response


@app.route("/api/health", methods=["GET"])
def health():
    path = _available_weights()
    return jsonify({
        "available": path is not None,
        "status": "ready" if path else "weights_missing",
        "weights": os.path.basename(path) if path else None,
        "classes": list(LABELS.values()),
    })


@app.route("/api/detect", methods=["POST", "OPTIONS"])
def detect():
    if request.method == "OPTIONS":
        return ("", 204)

    uploaded = request.files.get("image")
    if uploaded is None or not uploaded.filename:
        return jsonify({"error": "Selecciona una imagen para segmentar."}), 400

    try:
        with Image.open(uploaded.stream) as source:
            if source.width * source.height > MAX_IMAGE_PIXELS:
                return jsonify({"error": "La imagen supera el límite de 16 megapíxeles."}), 413
            image = ImageOps.exif_transpose(source).convert("RGB")
    except Image.DecompressionBombError:
        return jsonify({"error": "La imagen supera el límite de 16 megapíxeles."}), 413
    except (UnidentifiedImageError, OSError):
        return jsonify({"error": "No se pudo leer la imagen. Usa JPG, PNG o WebP."}), 400

    try:
        model = _load_model()
    except FileNotFoundError as error:
        return jsonify({"error": str(error)}), 503
    except Exception as error:
        app.logger.exception("No se pudo cargar el detector")
        return jsonify({"error": "No se pudo cargar el detector. Revisa los logs del servicio."}), 503

    try:
        image_array = np.asarray(image)
        prediction = model.detect([image_array], verbose=0)[0]
        height, width = image_array.shape[:2]
        detections = []
        for index, class_id in enumerate(prediction["class_ids"]):
            class_id = int(class_id)
            if class_id not in LABELS:
                continue

            y1, x1, y2, x2 = [int(value) for value in prediction["rois"][index]]
            x1, x2 = max(0, x1), min(width, x2)
            y1, y2 = max(0, y1), min(height, y2)
            if x2 <= x1 or y2 <= y1:
                continue

            mask = prediction["masks"][y1:y2, x1:x2, index]
            if not np.any(mask):
                continue

            detections.append({
                "label": LABELS[class_id],
                "score": float(prediction["scores"][index]),
                "bbox": [x1, y1, x2 - x1, y2 - y1],
                "color": "rgb({}, {}, {})".format(*COLORS[class_id]),
                "mask_png": _encode_mask(mask, COLORS[class_id]),
            })

        return jsonify({
            "width": width,
            "height": height,
            "count": len(detections),
            "detections": detections,
        })
    except Exception as error:
        app.logger.exception("Falló la inferencia de Mask R-CNN")
        return jsonify({"error": "No se pudo segmentar la imagen: {}".format(error)}), 500


@app.errorhandler(413)
def file_too_large(_error):
    return jsonify({"error": "La imagen supera el límite de 12 MB."}), 413


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8001, threaded=True)
