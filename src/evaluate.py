"""Evaluate best_model.pth on independent test set and generate evaluation figures."""

import json
import time
from pathlib import Path
from typing import Dict, List

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader

from dataset import FlowerDataset, get_transforms
from model import build_model

matplotlib.use("Agg")
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def measure_cpu_latency(
    model: torch.nn.Module,
    image_paths: List[Path],
    transform,
    device: torch.device,
) -> Dict[str, float]:
    """Measure single-image CPU inference latency on 20 images x 3 repeats (excluding warmup)."""
    model.eval()
    sample_paths = image_paths[:20]
    tensors = []
    for p in sample_paths:
        with Image.open(p) as img:
            tensors.append(transform(img.convert("RGB")).unsqueeze(0))

    # Warmup
    with torch.no_grad():
        for t in tensors[:3]:
            _ = model(t.to(device))

    latencies_ms = []
    with torch.no_grad():
        for t in tensors:
            t_dev = t.to(device)
            for _ in range(3):
                t0 = time.perf_counter()
                _ = model(t_dev)
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    return {
        "num_images": len(sample_paths),
        "repeats": 3,
        "mean_ms": round(float(np.mean(latencies_ms)), 2),
        "p95_ms": round(float(np.percentile(latencies_ms, 95)), 2),
    }


def plot_confusion_matrix(
    cm: np.ndarray, classes: List[str], class_zh_map: Dict[str, str], save_path: Path
) -> None:
    labels = [f"{class_zh_map[c]}\n({c})" for c in classes]
    fig, ax = plt.subplots(figsize=(7.5, 6.2), dpi=200)
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set(
        xticks=np.arange(len(classes)),
        yticks=np.arange(len(classes)),
        xticklabels=labels,
        yticklabels=labels,
        ylabel="真实类别",
        xlabel="预测类别",
        title="独立测试集混淆矩阵（Confusion Matrix）",
    )
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "#1f2937",
                fontsize=11,
                fontweight="bold",
            )
    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_case_grid(
    cases: List[dict],
    title: str,
    save_path: Path,
    class_zh_map: Dict[str, str],
    is_error: bool = False,
) -> None:
    if not cases:
        return
    cols = 2 if len(cases) == 4 else min(3, len(cases))
    rows = (len(cases) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4.8 * cols, 4.3 * rows), dpi=180)
    if rows == 1 and cols == 1:
        axes_list = [axes]
    else:
        axes_list = list(np.array(axes).ravel())

    for idx, ax in enumerate(axes_list):
        if idx >= len(cases):
            ax.axis("off")
            continue
        c = cases[idx]
        with Image.open(c["abs_path"]) as img:
            ax.imshow(img.convert("RGB"))
        top3_str = " / ".join(
            f"{class_zh_map[t['class']]} {t['score']*100:.1f}%" for t in c["top3"]
        )
        color = "#b91c1c" if is_error else "#166534"
        ax.set_title(
            f"真实: {class_zh_map[c['true_class']]} | 预测: {class_zh_map[c['pred_class']]} ({c['confidence']*100:.1f}%)\nTop-3: {top3_str}",
            fontsize=9.5,
            color=color,
            pad=6,
        )
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.96], h_pad=1.8, w_pad=1.0)
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    models_dir = project_root / "models"
    figures_dir = project_root / "report" / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    config_path = models_dir / "model_config.json"
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    classes = cfg["classes"]
    class_zh_map = cfg["class_zh_map"]
    device = torch.device("cpu")

    model = build_model(cfg["model_name"], num_classes=len(classes), pretrained=False)
    state_dict = torch.load(project_root / cfg["weights_path"], map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    test_tf = get_transforms(mode="test", image_size=cfg["image_size"], augment=False)
    test_ds = FlowerDataset(project_root / "dataset" / "test", transform=test_tf, classes=classes)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0)

    all_preds: List[int] = []
    all_targets: List[int] = []
    all_probs: List[List[float]] = []

    with torch.no_grad():
        for images, targets in test_loader:
            logits = model(images.to(device))
            probs = torch.softmax(logits, dim=1)
            preds = probs.argmax(dim=1)
            all_preds.extend(preds.cpu().tolist())
            all_targets.extend(targets.cpu().tolist())
            all_probs.extend(probs.cpu().tolist())

    top1_acc = float(accuracy_score(all_targets, all_preds))
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        all_targets, all_preds, average="macro", zero_division=0
    )
    per_p, per_r, per_f1, per_sup = precision_recall_fscore_support(
        all_targets, all_preds, average=None, zero_division=0
    )
    cm = confusion_matrix(all_targets, all_preds)

    per_class_metrics = {}
    for i, c in enumerate(classes):
        per_class_metrics[c] = {
            "zh_name": class_zh_map[c],
            "precision": round(float(per_p[i]), 4),
            "recall": round(float(per_r[i]), 4),
            "f1": round(float(per_f1[i]), 4),
            "support": int(per_sup[i]),
        }

    # Detailed case records
    records = []
    for idx, (img_path, true_idx) in enumerate(test_ds.samples):
        probs = all_probs[idx]
        pred_idx = all_preds[idx]
        top3_idx = sorted(range(len(classes)), key=lambda k: probs[k], reverse=True)[:3]
        records.append(
            {
                "filename": str(img_path.relative_to(project_root)).replace("\\", "/"),
                "abs_path": str(img_path),
                "true_class": classes[true_idx],
                "pred_class": classes[pred_idx],
                "confidence": round(float(probs[pred_idx]), 4),
                "correct": pred_idx == true_idx,
                "top3": [
                    {"class": classes[k], "score": round(float(probs[k]), 4)}
                    for k in top3_idx
                ],
            }
        )

    # Select 6 representative correct cases (at least 1 per class) & up to 4 error cases
    correct_cases = []
    for c in classes:
        cls_correct = [r for r in records if r["correct"] and r["true_class"] == c]
        cls_correct.sort(key=lambda x: x["confidence"], reverse=True)
        if cls_correct:
            correct_cases.append(cls_correct[0])
    remaining_correct = [
        r for r in sorted(records, key=lambda x: x["confidence"], reverse=True)
        if r["correct"] and r not in correct_cases
    ]
    if remaining_correct and len(correct_cases) < 6:
        correct_cases.append(remaining_correct[0])

    error_cases = [r for r in records if not r["correct"]]
    error_cases.sort(key=lambda x: x["confidence"], reverse=True)
    selected_errors = error_cases[:4]

    plot_confusion_matrix(cm, classes, class_zh_map, figures_dir / "confusion_matrix.png")
    plot_case_grid(
        correct_cases,
        "测试集正确预测典型案例（Top-3 置信度展示）",
        figures_dir / "correct_cases.png",
        class_zh_map,
        is_error=False,
    )
    plot_case_grid(
        selected_errors,
        "测试集典型错误预测案例分析",
        figures_dir / "error_cases.png",
        class_zh_map,
        is_error=True,
    )

    latency = measure_cpu_latency(
        model, [p for p, _ in test_ds.samples], test_tf, device
    )

    eval_payload = {
        "test_total": len(all_targets),
        "correct_total": int(sum(p == t for p, t in zip(all_preds, all_targets))),
        "error_total": int(sum(p != t for p, t in zip(all_preds, all_targets))),
        "top1_accuracy": round(top1_acc, 4),
        "macro_precision": round(float(macro_p), 4),
        "macro_recall": round(float(macro_r), 4),
        "macro_f1": round(float(macro_f1), 4),
        "cpu_latency": latency,
        "per_class": per_class_metrics,
        "confusion_matrix": cm.tolist(),
        "correct_cases": [{k: v for k, v in r.items() if k != "abs_path"} for r in correct_cases],
        "error_cases": [{k: v for k, v in r.items() if k != "abs_path"} for r in selected_errors],
    }

    eval_out_path = models_dir / "eval_results.json"
    with open(eval_out_path, "w", encoding="utf-8") as f:
        json.dump(eval_payload, f, ensure_ascii=False, indent=2)

    print("========== Test Set Evaluation Complete ==========")
    print(f"Test samples: {eval_payload['test_total']} | Correct: {eval_payload['correct_total']}")
    print(
        f"Top-1 Acc: {top1_acc*100:.2f}% | Macro-P: {macro_p*100:.2f}% | "
        f"Macro-R: {macro_r*100:.2f}% | Macro-F1: {macro_f1*100:.2f}%"
    )
    print(f"CPU single-image latency: mean={latency['mean_ms']} ms, p95={latency['p95_ms']} ms")
    print("\nClassification Report:")
    print(classification_report(all_targets, all_preds, target_names=classes, digits=4))
    print(f"Saved evaluation summary to: {eval_out_path}")


if __name__ == "__main__":
    main()
