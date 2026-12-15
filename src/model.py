"""花卉识别 PyTorch 模型结构定义（自建轻量 CNN 基线与 ResNet18 迁移学习模型）。"""

from typing import Tuple

import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import ResNet18_Weights


class BaselineCNN(nn.Module):
    """自建 4 层轻量卷积神经网络基线（用于与迁移学习模型对比）。"""

    def __init__(self, num_classes: int = 5) -> None:
        super().__init__()
        # 4 个卷积块依次提取空间特征，末尾使用全局平均池化压缩通道维度
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        # Dropout 防止过拟合，全连接层输出 5 类花卉预测得分
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


class FlowerResNet18(nn.Module):
    """基于 ImageNet 预训练 ResNet18 的五分类花卉迁移学习模型。"""

    def __init__(self, num_classes: int = 5, pretrained: bool = True) -> None:
        super().__init__()
        # 加载 ImageNet-1K 预训练权重作为特征提取主干
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = models.resnet18(weights=weights)
        # 替换原始 1000 类全连接层为带 Dropout 正则化的 5 类花卉分类头
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(0.35),
            nn.Linear(in_features, num_classes),
        )

    def freeze_backbone(self) -> None:
        """冻结卷积主干参数，仅保留分类头（fc）参与梯度更新。"""
        for name, param in self.backbone.named_parameters():
            param.requires_grad = name.startswith("fc.")

    def unfreeze_backbone(self) -> None:
        """解冻全部网络参数，用于端到端全量微调。"""
        for param in self.backbone.parameters():
            param.requires_grad = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


def build_model(
    model_name: str, num_classes: int = 5, pretrained: bool = True
) -> nn.Module:
    """工厂方法：根据模型名称构建对应的网络实例。"""
    name = model_name.lower()
    if name == "baseline_cnn":
        return BaselineCNN(num_classes=num_classes)
    if name == "resnet18":
        return FlowerResNet18(num_classes=num_classes, pretrained=pretrained)
    raise ValueError(f"Unsupported model_name: {model_name}")


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """统计模型参数量，返回（总参数量, 可训练参数量）。"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
