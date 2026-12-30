"""Dataset / DataLoader definitions shared by training, evaluation and inference."""
from __future__ import annotations

import csv
import json
from pathlib import Path

from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "dataset"
MANIFEST = DATA_DIR / "dataset_manifest.csv"
CONFIG_PATH = ROOT / "models" / "model_config.json"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
DEFAULT_INPUT_SIZE = 224


def load_config() -> dict:
    if CONFIG_PATH.exists():
        return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    return {
        "input_size": DEFAULT_INPUT_SIZE,
        "mean": list(IMAGENET_MEAN),
        "std": list(IMAGENET_STD),
        "class_names": ["orchid", "poppy", "rose", "sunflower", "tulip"],
    }


def get_transforms(split: str = "train", aug: bool = True, input_size: int = DEFAULT_INPUT_SIZE):
    """Deterministic transforms for val/test/inference; random augmentations only for training."""
    normalize = transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    if split == "train" and aug:
        return transforms.Compose([
            transforms.Resize(input_size),
            transforms.RandomCrop(input_size, padding=16),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
            transforms.ToTensor(),
            normalize,
        ])
    return transforms.Compose([
        transforms.Resize(input_size),
        transforms.ToTensor(),
        normalize,
    ])


class FlowerManifestDataset(Dataset):
    """Reads real CIFAR-100 flower PNGs listed in dataset_manifest.csv."""

    def __init__(self, split: str, transform=None, manifest_path: Path = MANIFEST):
        assert split in {"train", "val", "test"}
        self.split = split
        self.transform = transform
        with manifest_path.open("r", encoding="utf-8-sig", newline="") as f:
            rows = [r for r in csv.DictReader(f) if r["split"] == split]
        if not rows:
            raise RuntimeError(f"No manifest rows for split={split}; run src/prepare_data.py first.")
        self.samples = [(DATA_DIR / r["rel_path"], int(r["class_id"]), r["class_name"]) for r in rows]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label, class_name = self.samples[index]
        image = Image.open(path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, label, str(path.relative_to(ROOT).as_posix())


def get_dataloader(split: str, aug: bool, batch_size: int, num_workers: int = 0,
                   seed: int = 42, shuffle: bool | None = None):
    transform = get_transforms(split=split, aug=aug)
    ds = FlowerManifestDataset(split, transform=transform)
    if shuffle is None:
        shuffle = split == "train"
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=False,
        generator=None if not shuffle else __import__("torch").Generator().manual_seed(seed),
    )
    return loader
