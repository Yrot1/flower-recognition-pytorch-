"""花卉识别数据集封装与训练/评估/推理统一图像预处理模块。"""

from pathlib import Path
from typing import Callable, List, Optional, Tuple

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

CLASS_NAMES: List[str] = ["daisy", "dandelion", "roses", "sunflowers", "tulips"]

CLASS_ZH_MAP = {
    "daisy": "雏菊",
    "dandelion": "蒲公英",
    "roses": "玫瑰",
    "sunflowers": "向日葵",
    "tulips": "郁金香",
}

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_transforms(
    mode: str = "val",
    image_size: int = 224,
    augment: bool = True,
) -> transforms.Compose:
    """返回训练、验证、测试与线上推理共用的同源图像预处理流水线。"""
    normalize = transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)

    if mode == "train":
        if augment:
            # 训练阶段启用随机裁剪、水平翻转与色彩抖动，提升泛化能力
            return transforms.Compose(
                [
                    transforms.RandomResizedCrop(image_size, scale=(0.75, 1.0)),
                    transforms.RandomHorizontalFlip(p=0.5),
                    transforms.ColorJitter(
                        brightness=0.2, contrast=0.2, saturation=0.15, hue=0.03
                    ),
                    transforms.ToTensor(),
                    normalize,
                ]
            )
        # 不使用数据增强时执行确定性缩放
        return transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                normalize,
            ]
        )

    # 验证、测试与线上推理统一执行确定性 Resize(256) + CenterCrop(224)
    if image_size == 224:
        return transforms.Compose(
            [
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                normalize,
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            normalize,
        ]
    )


class FlowerDataset(Dataset):
    """自定义 PyTorch 数据集：按 root/<类别名>/*.jpg 目录结构读取真实花卉图像。"""

    def __init__(
        self,
        root_dir: str | Path,
        transform: Optional[Callable] = None,
        classes: Optional[List[str]] = None,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.classes = classes or CLASS_NAMES
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.classes)}
        self.samples: List[Tuple[Path, int]] = []

        valid_exts = {".jpg", ".jpeg", ".png", ".webp"}
        for cls_name in self.classes:
            cls_dir = self.root_dir / cls_name
            if not cls_dir.is_dir():
                continue
            for img_path in sorted(cls_dir.iterdir()):
                if img_path.is_file() and img_path.suffix.lower() in valid_exts:
                    self.samples.append((img_path, self.class_to_idx[cls_name]))

        if not self.samples:
            raise RuntimeError(f"No valid images found in {self.root_dir}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_path, label = self.samples[idx]
        with Image.open(img_path) as img:
            img = img.convert("RGB")
            if self.transform is not None:
                img = self.transform(img)
        return img, label
