"""Model definitions and checkpoint utilities shared by train/evaluate/predict/app."""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models"
BEST_MODEL_PATH = MODEL_DIR / "best_model.pth"
CONFIG_PATH = MODEL_DIR / "model_config.json"

MODEL_VERSION = "flower-classifier-v1.0"

CLASS_META = [
    {"class_id": 0, "fine_id": 54, "name": "orchid", "zh": "兰花"},
    {"class_id": 1, "fine_id": 62, "name": "poppy", "zh": "罂粟花（虞美人）"},
    {"class_id": 2, "fine_id": 70, "name": "rose", "zh": "玫瑰"},
    {"class_id": 3, "fine_id": 82, "name": "sunflower", "zh": "向日葵"},
    {"class_id": 4, "fine_id": 92, "name": "tulip", "zh": "郁金香"},
]
CLASS_NAMES = [c["name"] for c in CLASS_META]
CLASS_ZH = {c["name"]: c["zh"] for c in CLASS_META}

EXPERIMENTS = {
    "resnet18_lr001_aug": {
        "arch": "resnet18", "lr": 1e-3, "aug": True, "epochs": 15, "batch_size": 32,
        "description": "ResNet18 ImageNet pretrained, full fine-tune, lr=1e-3, augmentation ON",
    },
    "resnet18_lr001_noaug": {
        "arch": "resnet18", "lr": 1e-3, "aug": False, "epochs": 15, "batch_size": 32,
        "description": "ResNet18 ImageNet pretrained, full fine-tune, lr=1e-3, augmentation OFF",
    },
    "mobilenet_lr0005": {
        "arch": "mobilenetv2", "lr": 5e-4, "aug": True, "epochs": 15, "batch_size": 32,
        "description": "MobileNetV2 ImageNet pretrained, full fine-tune, lr=5e-4, augmentation ON",
    },
}


def build_model(arch: str = "resnet18", num_classes: int = 5, pretrained: bool = True,
                freeze_backbone: bool = False) -> nn.Module:
    if arch == "resnet18":
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        net = models.resnet18(weights=weights)
        if freeze_backbone:
            for p in net.parameters():
                p.requires_grad = False
        in_features = net.fc.in_features
        net.fc = nn.Sequential(nn.Dropout(p=0.2), nn.Linear(in_features, num_classes))
    elif arch == "mobilenetv2":
        weights = models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
        net = models.mobilenet_v2(weights=weights)
        if freeze_backbone:
            for p in net.parameters():
                p.requires_grad = False
        in_features = net.classifier[1].in_features
        net.classifier[1] = nn.Sequential(nn.Dropout(p=0.2), nn.Linear(in_features, num_classes))
    else:
        raise ValueError(f"Unsupported arch: {arch}")
    net.arch_name = arch
    return net


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_checkpoint(path: Path, model: nn.Module, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"state_dict": model.state_dict(), **meta}
    torch.save(payload, path)


def load_checkpoint(path: Path, device: torch.device | str = "cpu", pretrained: bool = False):
    """Rebuild architecture from checkpoint metadata and load weights (single source of truth)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {path}")
    try:
        ckpt = torch.load(path, map_location=device, weights_only=False)
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"Failed to load checkpoint {path}: {e}") from e
    state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    arch = ckpt.get("arch", "resnet18") if isinstance(ckpt, dict) else "resnet18"
    num_classes = ckpt.get("num_classes", len(CLASS_NAMES)) if isinstance(ckpt, dict) else len(CLASS_NAMES)
    class_names = ckpt.get("class_names", CLASS_NAMES) if isinstance(ckpt, dict) else CLASS_NAMES
    model = build_model(arch=arch, num_classes=num_classes, pretrained=pretrained)
    missing, unexpected = model.load_state_dict(state, strict=True)
    assert not missing and not unexpected
    model.to(device).eval()
    return model, ckpt if isinstance(ckpt, dict) else {}
