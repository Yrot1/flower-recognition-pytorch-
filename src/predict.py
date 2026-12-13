"""Independent single-image CLI inference script."""

import argparse
import json
import time
from pathlib import Path

import torch
from PIL import Image

from dataset import get_transforms
from model import build_model


def predict_image(image_path: Path, project_root: Path) -> dict:
    models_dir = project_root / "models"
    with open(models_dir / "model_config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)

    classes = cfg["classes"]
    class_zh_map = cfg["class_zh_map"]
    care_guides = cfg["care_guides"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = build_model(cfg["model_name"], num_classes=len(classes), pretrained=False)
    state_dict = torch.load(project_root / cfg["weights_path"], map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    tf = get_transforms(mode="inference", image_size=cfg["image_size"], augment=False)
    with Image.open(image_path) as img:
        tensor = tf(img.convert("RGB")).unsqueeze(0).to(device)

    t0 = time.perf_counter()
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0].cpu().tolist()
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    top3_idx = sorted(range(len(classes)), key=lambda k: probs[k], reverse=True)[:3]
    pred_idx = top3_idx[0]
    pred_class = classes[pred_idx]

    return {
        "image": str(image_path),
        "prediction": pred_class,
        "class_zh": class_zh_map[pred_class],
        "confidence": round(float(probs[pred_idx]), 4),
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict flower species from a single image")
    parser.add_argument("--image", required=True, help="Path to input image")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    img_path = Path(args.image)
    if not img_path.is_file():
        raise FileNotFoundError(f"Image not found: {img_path}")

    result = predict_image(img_path, project_root)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
