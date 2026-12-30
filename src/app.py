"""Flask backend: serves frontend and performs real local PyTorch inference on /predict."""
from __future__ import annotations

import json
import time
import traceback
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory
from PIL import Image, UnidentifiedImageError
from werkzeug.exceptions import RequestEntityTooLarge

from model import BEST_MODEL_PATH, CLASS_META, CLASS_NAMES, ROOT
from predict import Predictor

FRONTEND_DIR = ROOT / "frontend"
MAX_FILE_BYTES = 10 * 1024 * 1024  # 10 MB
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024  # hard cap for multipart body

START_TIME = time.time()
PREDICTOR: Predictor | None = None
MODEL_ERROR: str | None = None

try:
    PREDICTOR = Predictor(checkpoint=BEST_MODEL_PATH)
    print(f"[app] model loaded: {PREDICTOR.arch} / {PREDICTOR.model_version} on {PREDICTOR.device}")
except Exception as exc:  # noqa: BLE001
    MODEL_ERROR = f"模型加载失败：{exc}"
    print("[app] " + MODEL_ERROR)
    traceback.print_exc()


def error(message: str, code: int, detail: str | None = None):
    payload = {"status": "error", "error": message, "code": code}
    if detail:
        payload["detail"] = detail
    return jsonify(payload), code


@app.errorhandler(RequestEntityTooLarge)
def handle_too_large(_):
    return error("文件过大，单张图片不得超过 10 MB", 413)


@app.route("/")
def index():
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.route("/<path:filename>")
def frontend_assets(filename: str):
    if filename in {"index.html", "style.css", "script.js", "samples_contact_sheet.png"}:
        return send_from_directory(FRONTEND_DIR, filename)
    return error("资源不存在", 404)


@app.route("/health")
def health():
    return jsonify({
        "status": "ok" if PREDICTOR is not None else "degraded",
        "model_loaded": PREDICTOR is not None,
        "model_error": MODEL_ERROR,
        "model_version": PREDICTOR.model_version if PREDICTOR else None,
        "device": str(PREDICTOR.device) if PREDICTOR else None,
        "uptime_sec": round(time.time() - START_TIME, 2),
    }), 200 if PREDICTOR is not None else 503


@app.route("/model-info")
def model_info():
    if PREDICTOR is None:
        return error(MODEL_ERROR or "模型未加载", 503)
    return jsonify({
        "status": "ok",
        "model_name": PREDICTOR.arch,
        "model_version": PREDICTOR.model_version,
        "checkpoint": BEST_MODEL_PATH.relative_to(ROOT).as_posix(),
        "input_size": [3, PREDICTOR.input_size, PREDICTOR.input_size],
        "num_classes": len(PREDICTOR.class_names),
        "classes": [{"id": c["class_id"], "name": c["name"], "name_zh": c["zh"],
                     "cifar100_fine_id": c["fine_id"]} for c in CLASS_META],
        "device": str(PREDICTOR.device),
        "max_file_mb": MAX_FILE_BYTES // (1024 * 1024),
        "allowed_extensions": sorted(ALLOWED_EXTENSIONS),
        "engine": "local PyTorch model inference (no external API)",
    })


@app.route("/predict", methods=["POST"])
def predict():
    if PREDICTOR is None:
        return error(MODEL_ERROR or "模型加载失败，无法执行推理", 503)

    uploaded = request.files.get("file") or request.files.get("image")
    if uploaded is None or not uploaded.filename:
        return error("未选择图片文件，请通过表单字段 file 上传图片", 400)

    ext = Path(uploaded.filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        return error(f"不支持的文件类型 {ext or '(无扩展名)'}，仅支持 JPG/PNG/WEBP/BMP", 415)

    data = uploaded.read()
    if len(data) == 0:
        return error("上传的是空文件，请选择有效图片", 400)
    if len(data) > MAX_FILE_BYTES:
        return error("文件过大，单张图片不得超过 10 MB", 413)

    try:
        with Image.open(__import__("io").BytesIO(data)) as im:
            im.verify()
        with Image.open(__import__("io").BytesIO(data)) as im:
            if im.width < 8 or im.height < 8:
                return error("图片尺寸过小（宽高均需不小于 8 像素）", 400)
        result = PREDICTOR.predict_bytes(data)
        return jsonify({"status": "ok", **result}), 200
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
        return error("图片已损坏或并非真实图像文件，无法解析", 400, str(exc))
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        return error("模型推理失败，请稍后重试", 500, str(exc))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5000)
    ns = parser.parse_args()
    app.run(host=ns.host, port=ns.port, debug=False, threaded=True)
