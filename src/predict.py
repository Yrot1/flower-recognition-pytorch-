"""独立单张图片命令行推理脚本（加载 best_model.pth 对单图实时预测）。"""

import argparse
import json
import time
from pathlib import Path

import torch
from PIL import Image

from dataset import get_transforms
from model import build_model


def predict_image(image_path: Path, project_root: Path) -> dict:
    # 1. 读取模型配置与类别映射
    models_dir = project_root / "models"
    with open(models_dir / "model_config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)

    classes = cfg["classes"]
    class_zh_map = cfg["class_zh_map"]
    care_guides = cfg["care_guides"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 2. 构建模型并加载最佳权重（切换为 eval 推理模式）
    model = build_model(cfg["model_name"], num_classes=len(classes), pretrained=False)
    state_dict = torch.load(project_root / cfg["weights_path"], map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    # 3. 执行与训练同源的图像预处理
    tf = get_transforms(mode="inference", image_size=cfg["image_size"], augment=False)
    with Image.open(image_path) as img:
        tensor = tf(img.convert("RGB")).unsqueeze(0).to(device)

    # 4. 关闭梯度计算执行前向推理，并按置信度降序取 Top-3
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
