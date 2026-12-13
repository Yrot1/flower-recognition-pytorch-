"""Generate report figures from real data, TensorBoard logs, and model config."""

import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

matplotlib.use("Agg")
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def generate_system_architecture(save_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11.5, 6.0), dpi=200)
    ax.set_xlim(0, 11.2)
    ax.set_ylim(0, 6.0)
    ax.axis("off")

    def draw_box(x, y, w, h, title, body, fc="#f0fdf4", ec="#166534"):
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.14",
            facecolor=fc, edgecolor=ec, linewidth=1.8
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center",
                fontsize=10.5, fontweight="bold", color="#111827")
        ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center",
                fontsize=8.5, color="#374151")

    def draw_arrow(x1, y1, x2, y2):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>", color="#1e3a8a", lw=1.8)
        )

    # Outer containers with clean gap y=2.60..3.45
    ax.add_patch(patches.FancyBboxPatch(
        (0.25, 3.45), 10.65, 2.25, boxstyle="round,pad=0.08,rounding_size=0.15",
        facecolor="#eff6ff", edgecolor="#93c5fd", linewidth=1.3, linestyle="--"
    ))
    ax.text(0.45, 5.48, "离线训练与评估链路（Offline Training & Evaluation）",
            fontsize=10, fontweight="bold", color="#1e40af")

    ax.add_patch(patches.FancyBboxPatch(
        (0.25, 0.25), 10.65, 2.35, boxstyle="round,pad=0.08,rounding_size=0.15",
        facecolor="#f0fdf4", edgecolor="#86efac", linewidth=1.3, linestyle="--"
    ))
    ax.text(0.45, 2.38, "在线推理与交互展示链路（Online Flask / Docker Web Service）",
            fontsize=10, fontweight="bold", color="#166534")

    # Offline boxes
    draw_box(0.5, 3.75, 2.15, 1.38, "1. 真实数据集", "flower_photos (3663张)\nMD5/dHash 去重与划分", "#ffffff", "#2563eb")
    draw_box(3.15, 3.75, 2.3, 1.38, "2. PyTorch 训练", "BaselineCNN & ResNet18\n3组对照实验 + 增强", "#ffffff", "#2563eb")
    draw_box(5.95, 3.75, 2.15, 1.38, "3. TensorBoard", "runs/ 真实事件日志\nLoss / Acc / LR 曲线", "#ffffff", "#2563eb")
    draw_box(8.60, 3.75, 2.0, 1.38, "4. 最佳模型产出", "models/best_model.pth\n独立测试集评估", "#fefce8", "#ca8a04")

    draw_arrow(2.75, 4.44, 3.05, 4.44)
    draw_arrow(5.55, 4.44, 5.85, 4.44)
    draw_arrow(8.20, 4.44, 8.50, 4.44)

    # Online boxes
    draw_box(0.5, 0.55, 2.15, 1.45, "用户浏览器", "HTML/CSS/JS 前端\n上传/拍照/预览/展示", "#ffffff", "#15803d")
    draw_box(3.15, 0.55, 2.3, 1.45, "Flask 后端接口", "/predict /health\n扩展名/大小/格式校验", "#ffffff", "#15803d")
    draw_box(5.95, 0.55, 2.15, 1.45, "统一预处理与推理", "dataset.py 同源变换\neval() + no_grad()", "#ffffff", "#15803d")
    draw_box(8.60, 0.55, 2.0, 1.45, "实时结果返回", "类别 / 置信度 / Top-3\n耗时 / 花卉养护建议", "#ffffff", "#15803d")

    draw_arrow(2.75, 1.28, 3.05, 1.28)
    draw_arrow(5.55, 1.28, 5.85, 1.28)
    draw_arrow(8.20, 1.28, 8.50, 1.28)

    # Link best_model.pth to Online Inference cleanly inside gap
    ax.annotate(
        "", xy=(7.02, 2.12), xytext=(9.52, 3.62),
        arrowprops=dict(arrowstyle="-|>", color="#ca8a04", lw=1.9, connectionstyle="arc3,rad=-0.16"),
    )
    ax.text(
        8.45, 3.02, "加载最佳权重",
        fontsize=9, fontweight="bold", color="#a16207", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.25", fc="#fffbeb", ec="#ca8a04", lw=1.0),
    )

    ax.set_title("智能花卉品种识别与养护助手系统总体架构图", fontsize=13, fontweight="bold", pad=8)
    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def generate_class_distribution(data_summary: dict, save_path: Path) -> None:
    classes = list(data_summary["classes"].keys())
    labels = [f"{data_summary['classes'][c]['zh_name']}\n({c})" for c in classes]
    train_counts = np.array([data_summary["classes"][c]["train"] for c in classes])
    val_counts = np.array([data_summary["classes"][c]["val"] for c in classes])
    test_counts = np.array([data_summary["classes"][c]["test"] for c in classes])
    totals = train_counts + val_counts + test_counts

    x = np.arange(len(classes))
    width = 0.55
    fig, ax = plt.subplots(figsize=(8.5, 5.0), dpi=200)

    ax.bar(x, train_counts, width, label=f"训练集 ({train_counts.sum()})", color="#1e40af")
    ax.bar(x, val_counts, width, bottom=train_counts, label=f"验证集 ({val_counts.sum()})", color="#3b82f6")
    ax.bar(x, test_counts, width, bottom=train_counts + val_counts, label=f"测试集 ({test_counts.sum()})", color="#93c5fd")

    for i, total in enumerate(totals):
        ax.text(i, total + 14, str(total), ha="center", va="bottom", fontsize=10, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("图像样本数量（张）", fontsize=10.5)
    ax.set_ylim(0, max(totals) * 1.26)
    ax.set_title("五类真实花卉数据集样本分布与独立划分情况", fontsize=12.5, fontweight="bold", pad=10)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(frameon=True, loc="upper center", ncol=3, fontsize=9.5)
    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def generate_sample_grid(samples_dir: Path, data_summary: dict, save_path: Path) -> None:
    classes = list(data_summary["classes"].keys())
    selected: List[Tuple[Path, str, str]] = []
    for c in classes:
        zh = data_summary["classes"][c]["zh_name"]
        for idx in (1, 2):
            p = samples_dir / f"{c}_{idx:02d}.jpg"
            if p.exists():
                selected.append((p, zh, c))

    fig, axes = plt.subplots(2, 5, figsize=(14.0, 6.8), dpi=180)
    for ax, (img_path, zh, cls_en) in zip(axes.ravel(), selected):
        with Image.open(img_path) as img:
            ax.imshow(img.convert("RGB"))
        ax.set_title(f"{zh} ({cls_en})\n{img_path.name}", fontsize=9.5, pad=8)
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle("真实数据集样例展示（五类各 2 张，共 10 张已去除 EXIF 元数据）", fontsize=13, fontweight="bold", y=0.98)
    fig.subplots_adjust(hspace=0.38, wspace=0.12, top=0.88, bottom=0.03, left=0.02, right=0.98)
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def generate_model_architecture(model_config: dict, save_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(12.8, 3.6), dpi=200)
    ax.set_xlim(0, 13.1)
    ax.set_ylim(0, 3.6)
    ax.axis("off")

    blocks = [
        (0.25, 2.0, "输入图像", f"RGB 图像\n3 × {model_config['image_size']} × {model_config['image_size']}\nImageNet 标准化", "#f8fafc", "#475569"),
        (2.85, 2.25, "ResNet18 主干", "Conv1 + 4组残差块\n(Layer1 ~ Layer4)\nImageNet-1K 预训练", "#eff6ff", "#1d4ed8"),
        (5.70, 2.0, "全局池化", "AdaptiveAvgPool2d\n输出 512 维特征向量", "#f0fdf4", "#15803d"),
        (8.30, 2.0, "正则化分类头", "Dropout (p=0.35)\nLinear (512 → 5)", "#fefce8", "#b45309"),
        (10.90, 1.95, "Softmax 输出", "5 类花卉概率分布\nTop-1 / Top-3 置信度", "#fdf2f8", "#be185d"),
    ]

    for i, (x, w, title, desc, fc, ec) in enumerate(blocks):
        rect = patches.FancyBboxPatch(
            (x, 0.75), w, 2.0, boxstyle="round,pad=0.06,rounding_size=0.14",
            facecolor=fc, edgecolor=ec, linewidth=1.8
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, 2.25, title, ha="center", va="center", fontsize=10.5, fontweight="bold", color="#111827")
        ax.text(x + w / 2, 1.35, desc, ha="center", va="center", fontsize=8.7, color="#374151")
        if i < len(blocks) - 1:
            next_x = blocks[i + 1][0]
            ax.annotate(
                "", xy=(next_x - 0.11, 1.75), xytext=(x + w + 0.11, 1.75),
                arrowprops=dict(arrowstyle="-|>", color="#334155", lw=2.0)
            )

    ax.set_title(
        f"FlowerResNet18 迁移学习网络结构示意图（总参数量：{model_config['total_params']:,}）",
        fontsize=12.5, fontweight="bold", pad=6
    )
    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def read_tb_scalars(run_dir: Path, tags: List[str]) -> Dict[str, Tuple[List[int], List[float]]]:
    ea = EventAccumulator(str(run_dir))
    ea.Reload()
    available = set(ea.Tags().get("scalars", []))
    out: Dict[str, Tuple[List[int], List[float]]] = {}
    for tag in tags:
        if tag in available:
            events = ea.Scalars(tag)
            out[tag] = ([e.step for e in events], [e.value for e in events])
    return out


def generate_tb_curves(runs_root: Path, exp_summary: dict, save_path: Path) -> None:
    tags = ["Loss/train", "Loss/val", "Accuracy/train", "Accuracy/val"]
    titles = {
        "Loss/train": "训练集 Loss 曲线 (Loss/train)",
        "Loss/val": "验证集 Loss 曲线 (Loss/val)",
        "Accuracy/train": "训练集准确率曲线 (Accuracy/train)",
        "Accuracy/val": "验证集准确率曲线 (Accuracy/val)",
    }
    colors = {"e1": "#64748b", "e2": "#2563eb", "e3": "#16a34a"}

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6), dpi=200)
    axes_map = dict(zip(tags, axes.ravel()))

    for exp_key in ("e1", "e2", "e3"):
        exp = exp_summary["experiments"][exp_key]
        run_dir = runs_root / exp["run_name"]
        scalars = read_tb_scalars(run_dir, tags)
        label = f"{exp['exp_id']}: {exp['run_name']} (Best Ep {exp['best_epoch']})"
        for tag in tags:
            if tag in scalars:
                steps, vals = scalars[tag]
                ax = axes_map[tag]
                ax.plot(
                    steps, vals, marker="o", markersize=4, linewidth=2.0,
                    color=colors[exp_key], label=label
                )
                best_ep = exp["best_epoch"]
                if best_ep in steps:
                    bidx = steps.index(best_ep)
                    bx, by = steps[bidx], vals[bidx]
                    if tag in ("Accuracy/val", "Loss/val"):
                        ax.scatter([bx], [by], marker="*", s=130, color=colors[exp_key], zorder=5, edgecolors="#111827", linewidths=0.6)
                    if tag == "Accuracy/val":
                        if exp_key == "e3":
                            offset = (-22, -16)
                        elif exp_key == "e2":
                            offset = (4, -15)
                        else:
                            offset = (-26, -16)
                        ax.annotate(f"Ep{best_ep}: {by*100:.2f}%", xy=(bx, by), xytext=offset,
                                    textcoords="offset points", fontsize=8, fontweight="bold", color=colors[exp_key])
                    elif tag == "Loss/val" and exp_key == "e3":
                        ax.annotate(f"Ep{best_ep}: {by:.3f} (含LabelSmoothing)", xy=(bx, by), xytext=(4, 10),
                                    textcoords="offset points", fontsize=7.8, fontweight="bold", color=colors[exp_key])
                if tag == "Loss/train" and exp_key == "e3" and 2 in steps:
                    idx2 = steps.index(2)
                    ax.annotate("Ep2 解冻微调", xy=(steps[idx2], vals[idx2]), xytext=(8, 8),
                                textcoords="offset points", fontsize=8, fontweight="bold", color=colors[exp_key],
                                arrowprops=dict(arrowstyle="->", color=colors[exp_key], lw=1.0))

    for tag, ax in axes_map.items():
        ax.set_title(titles[tag], fontsize=11, fontweight="bold")
        ax.set_xlabel("Epoch", fontsize=9.5)
        ax.set_ylabel("Loss" if "Loss" in tag else "Accuracy", fontsize=9.5)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=8.2, frameon=True)

    fig.suptitle("TensorBoard 三组对照实验真实训练曲线对比", fontsize=13.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    models_dir = project_root / "models"
    figures_dir = project_root / "report" / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    with open(models_dir / "data_summary.json", "r", encoding="utf-8") as f:
        data_summary = json.load(f)
    with open(models_dir / "experiments_summary.json", "r", encoding="utf-8") as f:
        exp_summary = json.load(f)
    with open(models_dir / "model_config.json", "r", encoding="utf-8") as f:
        model_config = json.load(f)

    generate_system_architecture(figures_dir / "system_architecture.png")
    generate_class_distribution(data_summary, figures_dir / "class_distribution.png")
    generate_sample_grid(project_root / "dataset" / "samples", data_summary, figures_dir / "sample_grid.png")
    generate_model_architecture(model_config, figures_dir / "model_architecture.png")
    generate_tb_curves(project_root / "runs", exp_summary, figures_dir / "tb_curves_comparison.png")

    print("All report figures generated successfully in:", figures_dir)


if __name__ == "__main__":
    main()
