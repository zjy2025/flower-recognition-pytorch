"""模型定义：轻量 CNN 基线 + ResNet18 迁移学习。

训练与推理共同导入本文件，保证结构唯一（避免 two-version-of-model 错误）。
"""
import torch
import torch.nn as nn
from torchvision import models


CLASS_NAMES = ["daisy", "dandelion", "roses", "sunflowers", "tulips"]
CLASS_NAMES_CN = ["雏菊", "蒲公英", "玫瑰", "向日葵", "郁金香"]


class SimpleCNN(nn.Module):
    """E1 基线：三层卷积 + 全连接，用于建立对照基线。"""

    def __init__(self, num_classes: int = 5):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(),
            nn.Linear(128, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class FlowerResNet(nn.Module):
    """E2/E3：ImageNet 预训练 ResNet18，替换分类头为 5 类。"""

    def __init__(self, num_classes: int = 5, pretrained: bool = True):
        super().__init__()
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = models.resnet18(weights=weights)
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, num_classes),
        )

    def forward(self, x):
        return self.backbone(x)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_model(name: str, num_classes: int = 5, pretrained: bool = True) -> nn.Module:
    name = name.lower()
    if name == "simplecnn":
        return SimpleCNN(num_classes)
    if name in ("resnet18", "flowerresnet"):
        return FlowerResNet(num_classes, pretrained)
    raise ValueError(f"未知模型: {name}")
