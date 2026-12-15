"""运行三组 PyTorch 对照实验并自动记录 TensorBoard 训练日志。"""

import argparse
import json
import random
import shutil
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from dataset import (
    CLASS_NAMES,
    CLASS_ZH_MAP,
    IMAGENET_MEAN,
    IMAGENET_STD,
    FlowerDataset,
    get_transforms,
)
from model import build_model, count_parameters

SEED = 42

CARE_GUIDES = {
    "daisy": {
        "flower_language": "纯洁之美、天真快乐与深埋心底的爱",
        "sunlight": "喜充足阳光，每天需 4~6 小时散射光或直射光",
        "watering": "保持盆土微润即可，表土干后浇透，切忌积水烂根",
        "temperature": "适宜生长温度 15~25°C，耐寒性较好，夏季注意遮阴通风",
    },
    "dandelion": {
        "flower_language": "无法停留的爱、勇敢无畏与自由远行",
        "sunlight": "强喜光植物，全日照环境下花朵开放最饱满",
        "watering": "耐旱能力较强，土壤偏干时再浇水，避免长期涝渍",
        "temperature": "适应性强，10~28°C 均可健壮生长",
    },
    "roses": {
        "flower_language": "炽热的爱、浪漫真诚与尊重祝福",
        "sunlight": "喜阳耐半阴，每天至少 6 小时光照可促进花苞饱满",
        "watering": "遵循见干见湿原则，浇水尽量避开叶片和花瓣以防病害",
        "temperature": "最适温度 18~26°C，花谢后及时修剪残花促发新枝",
    },
    "sunflowers": {
        "flower_language": "信念、光辉、忠诚与沉默而坚定的爱",
        "sunlight": "极喜强光，全日照向阳处生长最佳，避免长期荫蔽",
        "watering": "生长期需水量较大，保持土壤湿润但排水良好",
        "temperature": "喜温暖环境，适宜温度 18~30°C，注意防风防倒伏",
    },
    "tulips": {
        "flower_language": "博爱、体贴、高雅与永恒的祝福",
        "sunlight": "生长期喜温和阳光，花期适当散射光可延长观赏期",
        "watering": "球根植物忌积水，保持土壤微潮偏干，花后减少浇水",
        "temperature": "喜凉爽环境，适宜温度 12~20°C，高温易提前凋谢",
    },
}

EXPERIMENTS: Dict[str, dict] = {
    "e1": {
        "exp_id": "E1",
        "title": "自建轻量 CNN 基线",
        "run_name": "baseline_cnn_lr1e-3",
        "model_name": "baseline_cnn",
        "pretrained": False,
        "image_size": 128,
        "augment": False,
        "epochs": 10,
        "batch_size": 32,
        "lr": 1e-3,
        "weight_decay": 0.0,
        "optimizer": "Adam",
        "scheduler": "None",
        "label_smoothing": 0.0,
        "freeze_epochs": 0,
    },
    "e2": {
        "exp_id": "E2",
        "title": "ResNet18 冻结主干迁移学习",
        "run_name": "resnet18_frozen_lr1e-3",
        "model_name": "resnet18",
        "pretrained": True,
        "image_size": 224,
        "augment": False,
        "epochs": 6,
        "batch_size": 32,
        "lr": 1e-3,
        "weight_decay": 1e-4,
        "optimizer": "AdamW",
        "scheduler": "StepLR",
        "label_smoothing": 0.0,
        "freeze_epochs": 6,
    },
    "e3": {
        "exp_id": "E3",
        "title": "ResNet18 全量微调 + 数据增强 + 余弦退火",
        "run_name": "resnet18_finetune_lr3e-4",
        "model_name": "resnet18",
        "pretrained": True,
        "image_size": 224,
        "augment": True,
        "epochs": 6,
        "batch_size": 32,
        "lr": 3e-4,
        "weight_decay": 1e-4,
        "optimizer": "AdamW",
        "scheduler": "CosineAnnealingLR",
        "label_smoothing": 0.05,
        "freeze_epochs": 1,
    },
}


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def evaluate_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_preds: List[int] = []
    all_targets: List[int] = []

    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            outputs = model(images)
            loss = criterion(outputs, targets)

            bs = targets.size(0)
            total_loss += loss.item() * bs
            total_samples += bs
            preds = outputs.argmax(dim=1)
            all_preds.extend(preds.cpu().tolist())
            all_targets.extend(targets.cpu().tolist())

    avg_loss = total_loss / max(1, total_samples)
    acc = sum(p == t for p, t in zip(all_preds, all_targets)) / max(1, total_samples)
    macro_f1 = float(f1_score(all_targets, all_preds, average="macro"))
    return {"loss": avg_loss, "acc": acc, "macro_f1": macro_f1}


def run_single_experiment(
    exp_key: str, project_root: Path, device: torch.device
) -> dict:
    cfg = EXPERIMENTS[exp_key]
    set_seed(SEED)

    dataset_dir = project_root / "dataset"
    runs_dir = project_root / "runs" / cfg["run_name"]
    models_dir = project_root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    if runs_dir.exists():
        shutil.rmtree(runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)

    # 1. 数据加载：构建训练集与验证集 DataLoader
    train_tf = get_transforms(
        mode="train", image_size=cfg["image_size"], augment=cfg["augment"]
    )
    val_tf = get_transforms(mode="val", image_size=cfg["image_size"], augment=False)

    train_ds = FlowerDataset(dataset_dir / "train", transform=train_tf)
    val_ds = FlowerDataset(dataset_dir / "val", transform=val_tf)

    num_workers = 0  # Windows 环境下保持单进程加载以确保可复现性
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["batch_size"],
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg["batch_size"],
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    # 2. 构建模型并根据配置决定是否先冻结卷积主干
    model = build_model(
        cfg["model_name"], num_classes=len(CLASS_NAMES), pretrained=cfg["pretrained"]
    ).to(device)

    if cfg["model_name"] == "resnet18" and cfg["freeze_epochs"] > 0:
        model.freeze_backbone()

    # 3. 定义交叉熵损失函数（含 Label Smoothing）与优化器/学习率调度器
    total_params, trainable_params = count_parameters(model)
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg["label_smoothing"])

    def make_optimizer(current_lr: float):
        params = [p for p in model.parameters() if p.requires_grad]
        if cfg["optimizer"] == "Adam":
            return torch.optim.Adam(params, lr=current_lr, weight_decay=cfg["weight_decay"])
        return torch.optim.AdamW(params, lr=current_lr, weight_decay=cfg["weight_decay"])

    optimizer = make_optimizer(cfg["lr"])
    scheduler = None
    if cfg["scheduler"] == "StepLR":
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.5)
    elif cfg["scheduler"] == "CosineAnnealingLR":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, cfg["epochs"] - cfg["freeze_epochs"])
        )

    writer = SummaryWriter(log_dir=str(runs_dir))
    ckpt_path = models_dir / f"{exp_key}_best.pth"

    best_f1 = -1.0
    best_acc = -1.0
    best_epoch = 0
    history = []
    start_time = time.time()

    print(f"\n========== Running {cfg['exp_id']}: {cfg['title']} ==========")
    print(
        f"Device: {device}, Model: {cfg['model_name']}, Total params: {total_params:,}, "
        f"Initial trainable: {trainable_params:,}"
    )

    for epoch in range(1, cfg["epochs"] + 1):
        # 热身轮次结束后解冻全部主干参数，以余弦退火进行全量微调
        if (
            cfg["model_name"] == "resnet18"
            and cfg["freeze_epochs"] < cfg["epochs"]
            and epoch == cfg["freeze_epochs"] + 1
        ):
            model.unfreeze_backbone()
            optimizer = make_optimizer(cfg["lr"])
            if cfg["scheduler"] == "CosineAnnealingLR":
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=max(1, cfg["epochs"] - cfg["freeze_epochs"])
                )
            _, new_trainable = count_parameters(model)
            print(f"[Epoch {epoch}] Unfroze backbone. Trainable params: {new_trainable:,}")

        model.train()
        running_loss = 0.0
        running_correct = 0
        total_train = 0

        for images, targets in train_loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            # 4. 梯度清零 → 前向传播 → 计算损失 → 反向传播 → 更新参数
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            bs = targets.size(0)
            running_loss += loss.item() * bs
            running_correct += (outputs.argmax(dim=1) == targets).sum().item()
            total_train += bs

        train_loss = running_loss / max(1, total_train)
        train_acc = running_correct / max(1, total_train)
        current_lr = optimizer.param_groups[0]["lr"]

        val_metrics = evaluate_epoch(model, val_loader, criterion, device)

        if scheduler is not None and (
            cfg["freeze_epochs"] >= cfg["epochs"] or epoch > cfg["freeze_epochs"]
        ):
            scheduler.step()

        # 5. 将训练/验证 Loss、准确率与学习率写入 TensorBoard
        writer.add_scalar("Loss/train", train_loss, epoch)
        writer.add_scalar("Loss/val", val_metrics["loss"], epoch)
        writer.add_scalar("Accuracy/train", train_acc, epoch)
        writer.add_scalar("Accuracy/val", val_metrics["acc"], epoch)
        writer.add_scalar("LearningRate", current_lr, epoch)

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 5),
                "val_loss": round(val_metrics["loss"], 5),
                "train_acc": round(train_acc, 5),
                "val_acc": round(val_metrics["acc"], 5),
                "val_macro_f1": round(val_metrics["macro_f1"], 5),
                "lr": current_lr,
            }
        )

        # 6. 按验证集 Macro-F1 择优保存最佳模型权重
        improved = (val_metrics["macro_f1"] > best_f1) or (
            abs(val_metrics["macro_f1"] - best_f1) < 1e-6 and val_metrics["acc"] > best_acc
        )
        if improved:
            best_f1 = val_metrics["macro_f1"]
            best_acc = val_metrics["acc"]
            best_epoch = epoch
            torch.save(model.state_dict(), ckpt_path)

        print(
            f"Epoch {epoch:02d}/{cfg['epochs']:02d} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['acc']:.4f} "
            f"val_f1={val_metrics['macro_f1']:.4f} | lr={current_lr:.6f}"
            + (" *BEST*" if epoch == best_epoch else "")
        )

    writer.close()
    elapsed = time.time() - start_time

    return {
        "exp_key": exp_key,
        "exp_id": cfg["exp_id"],
        "title": cfg["title"],
        "run_name": cfg["run_name"],
        "model_name": cfg["model_name"],
        "pretrained": cfg["pretrained"],
        "image_size": cfg["image_size"],
        "augment": cfg["augment"],
        "epochs": cfg["epochs"],
        "batch_size": cfg["batch_size"],
        "lr": cfg["lr"],
        "optimizer": cfg["optimizer"],
        "scheduler": cfg["scheduler"],
        "label_smoothing": cfg["label_smoothing"],
        "freeze_epochs": cfg["freeze_epochs"],
        "total_params": total_params,
        "best_epoch": best_epoch,
        "best_val_acc": round(best_acc, 5),
        "best_val_macro_f1": round(best_f1, 5),
        "elapsed_sec": round(elapsed, 2),
        "checkpoint_path": str(ckpt_path.relative_to(project_root)).replace("\\", "/"),
        "history": history,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train flower classification experiments")
    parser.add_argument(
        "--exp",
        choices=["e1", "e2", "e3", "all"],
        default="all",
        help="Experiment key to run",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    models_dir = project_root / "models"
    summary_path = models_dir / "experiments_summary.json"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    existing = {}
    if summary_path.exists():
        with open(summary_path, "r", encoding="utf-8") as f:
            existing = json.load(f).get("experiments", {})

    keys = ["e1", "e2", "e3"] if args.exp == "all" else [args.exp]
    for k in keys:
        existing[k] = run_single_experiment(k, project_root, device)

    # 从全部对照实验中选出验证集 Macro-F1 最优的模型复制为 models/best_model.pth
    best_exp_key = max(existing.keys(), key=lambda k: existing[k]["best_val_macro_f1"])
    best_exp = existing[best_exp_key]
    best_ckpt_src = project_root / best_exp["checkpoint_path"]
    best_model_dst = models_dir / "best_model.pth"
    shutil.copy2(best_ckpt_src, best_model_dst)

    summary_payload = {
        "seed": SEED,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "best_exp_key": best_exp_key,
        "experiments": existing,
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, ensure_ascii=False, indent=2)

    model_config = {
        "model_name": best_exp["model_name"],
        "model_version": f"{best_exp['exp_id']}-{best_exp['run_name']}",
        "exp_id": best_exp["exp_id"],
        "num_classes": len(CLASS_NAMES),
        "classes": CLASS_NAMES,
        "class_zh_map": CLASS_ZH_MAP,
        "care_guides": CARE_GUIDES,
        "image_size": best_exp["image_size"],
        "mean": IMAGENET_MEAN,
        "std": IMAGENET_STD,
        "total_params": best_exp["total_params"],
        "best_epoch": best_exp["best_epoch"],
        "best_val_acc": best_exp["best_val_acc"],
        "best_val_macro_f1": best_exp["best_val_macro_f1"],
        "weights_path": "models/best_model.pth",
    }
    config_path = models_dir / "model_config.json"
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(model_config, f, ensure_ascii=False, indent=2)

    print("\n========== All Requested Experiments Complete ==========")
    print(f"Best experiment: {best_exp['exp_id']} ({best_exp['title']})")
    print(f"Best val Macro-F1: {best_exp['best_val_macro_f1']:.4f}, Val Acc: {best_exp['best_val_acc']:.4f}")
    print(f"Saved best model to: {best_model_dst}")
    print(f"Saved model config to: {config_path}")


if __name__ == "__main__":
    main()
