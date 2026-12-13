"""Flask backend for real-time flower recognition inference."""

import io
import json
import sys
import time
from pathlib import Path

import torch
from flask import Flask, jsonify, request, send_from_directory
from PIL import Image
from werkzeug.exceptions import RequestEntityTooLarge

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataset import get_transforms  # noqa: E402
from model import build_model  # noqa: E402

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB
LOW_CONFIDENCE_THRESHOLD = 0.65

app = Flask(
    __name__,
    static_folder=str(PROJECT_ROOT / "frontend"),
    static_url_path="",
)
app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_SIZE_BYTES

# Global runtime state loaded once at startup
MODEL_STATE = {
    "loaded": False,
    "error": None,
    "model": None,
    "config": None,
    "transform": None,
    "device": None,
    "test_accuracy": None,
}


def load_model_once() -> None:
    models_dir = PROJECT_ROOT / "models"
    config_path = models_dir / "model_config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing model config: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    weights_path = PROJECT_ROOT / cfg["weights_path"]
    if not weights_path.is_file():
        raise FileNotFoundError(f"Missing model weights: {weights_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(
        cfg["model_name"], num_classes=cfg["num_classes"], pretrained=False
    )
    state_dict = torch.load(weights_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    test_acc = None
    eval_path = models_dir / "eval_results.json"
    if eval_path.is_file():
        with open(eval_path, "r", encoding="utf-8") as f:
            test_acc = json.load(f).get("top1_accuracy")

    MODEL_STATE["loaded"] = True
    MODEL_STATE["model"] = model
    MODEL_STATE["config"] = cfg
    MODEL_STATE["transform"] = get_transforms(
        mode="inference", image_size=cfg["image_size"], augment=False
    )
    MODEL_STATE["device"] = device
    MODEL_STATE["test_accuracy"] = test_acc


@app.errorhandler(RequestEntityTooLarge)
def handle_file_too_large(_err):
    return jsonify({"error": "上传文件超过 10 MB 限制，请压缩或更换图片后重试。"}), 413


@app.route("/", methods=["GET"])
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.route("/health", methods=["GET"])
def health():
    if not MODEL_STATE["loaded"]:
        return jsonify({"status": "error", "model_loaded": False, "error": MODEL_STATE["error"]}), 503
    cfg = MODEL_STATE["config"]
    return jsonify(
        {
            "status": "ok",
            "model_loaded": True,
            "device": str(MODEL_STATE["device"]).upper(),
            "model_version": cfg["model_version"],
        }
    )


@app.route("/model-info", methods=["GET"])
def model_info():
    if not MODEL_STATE["loaded"]:
        return jsonify({"error": "模型未加载"}), 503
    cfg = MODEL_STATE["config"]
    return jsonify(
        {
            "model_name": cfg["model_name"],
            "model_version": cfg["model_version"],
            "total_params": cfg["total_params"],
            "image_size": cfg["image_size"],
            "classes": cfg["classes"],
            "class_zh_map": cfg["class_zh_map"],
            "best_val_acc": cfg["best_val_acc"],
            "test_accuracy": MODEL_STATE["test_accuracy"],
            "device": str(MODEL_STATE["device"]).upper(),
        }
    )


@app.route("/samples/<path:filename>", methods=["GET"])
def get_sample(filename: str):
    safe_name = Path(filename).name
    samples_dir = PROJECT_ROOT / "dataset" / "samples"
    target = samples_dir / safe_name
    if not target.is_file() or target.suffix.lower() not in ALLOWED_EXTENSIONS:
        return jsonify({"error": "样例图片不存在"}), 404
    return send_from_directory(samples_dir, safe_name)


@app.route("/predict", methods=["POST"])
def predict():
    if not MODEL_STATE["loaded"]:
        return jsonify({"error": "模型未就绪，请联系管理员检查权重文件。"}), 503

    if "file" not in request.files:
        return jsonify({"error": "请求中未包含文件字段 'file'。"}), 400

    file = request.files["file"]
    if not file or not file.filename:
        return jsonify({"error": "未选择有效图片文件。"}), 400

    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        return jsonify({"error": f"不支持的文件扩展名 '{ext}'，仅支持 JPG/PNG/WEBP。"}), 400

    raw_bytes = file.read()
    if len(raw_bytes) == 0:
        return jsonify({"error": "上传文件为空文件（0 字节）。"}), 400
    if len(raw_bytes) > MAX_FILE_SIZE_BYTES:
        return jsonify({"error": "上传文件超过 10 MB 限制。"}), 413

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img_check:
            img_check.verify()
        with Image.open(io.BytesIO(raw_bytes)) as img:
            rgb_img = img.convert("RGB")
    except Exception:
        return jsonify({"error": "图片文件内容损坏或非有效图像格式，请检查后重试。"}), 400

    cfg = MODEL_STATE["config"]
    classes = cfg["classes"]
    class_zh_map = cfg["class_zh_map"]
    care_guides = cfg["care_guides"]
    device = MODEL_STATE["device"]
    model = MODEL_STATE["model"]
    transform = MODEL_STATE["transform"]

    tensor = transform(rgb_img).unsqueeze(0).to(device)

    t0 = time.perf_counter()
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0].cpu().tolist()
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    top3_idx = sorted(range(len(classes)), key=lambda k: probs[k], reverse=True)[:3]
    pred_idx = top3_idx[0]
    pred_class = classes[pred_idx]
    confidence = round(float(probs[pred_idx]), 4)

    return jsonify(
        {
            "prediction": pred_class,
            "class_zh": class_zh_map[pred_class],
            "confidence": confidence,
            "low_confidence_warning": confidence < LOW_CONFIDENCE_THRESHOLD,
            "top3": [
                {
                    "class": classes[k],
                    "class_zh": class_zh_map[classes[k]],
                    "score": round(float(probs[k]), 4),
                }
                for k in top3_idx
            ],
            "latency_ms": latency_ms,
            "care_guide": care_guides[pred_class],
            "model_version": cfg["model_version"],
        }
    )


def init_app_or_exit() -> None:
    if MODEL_STATE["loaded"]:
        return
    try:
        load_model_once()
        print(
            f"Model loaded successfully on {MODEL_STATE['device']}: "
            f"{MODEL_STATE['config']['model_version']}"
        )
    except Exception as exc:
        MODEL_STATE["error"] = str(exc)
        print(f"FATAL: Failed to load model: {exc}", file=sys.stderr)
        sys.exit(1)


# Load model automatically for both WSGI (gunicorn src.app:app) and direct execution
init_app_or_exit()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
