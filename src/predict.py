"""Single-image inference with models/best_model.pth (CLI + reusable Predictor for app.py)."""
from __future__ import annotations

import argparse
import json
import time
from io import BytesIO
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image, UnidentifiedImageError

from dataset import get_transforms
from model import BEST_MODEL_PATH, CLASS_NAMES, CLASS_ZH, load_checkpoint


class Predictor:
    """Loads checkpoint once, performs the exact same preprocessing as val/test."""

    def __init__(self, checkpoint: Path = BEST_MODEL_PATH, device: str | None = None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model, self.ckpt = load_checkpoint(checkpoint, device=self.device)
        self.class_names = self.ckpt.get("class_names", CLASS_NAMES)
        self.model_version = self.ckpt.get("model_version", "flower-classifier-v1.0")
        self.arch = self.ckpt.get("arch", "resnet18")
        self.input_size = self.ckpt.get("input_size", 224)
        self.transform = get_transforms("val", aug=False, input_size=self.input_size)
        self.checkpoint_path = Path(checkpoint)

    def predict_pil(self, image: Image.Image) -> dict:
        if image.mode != "RGB":
            image = image.convert("RGB")
        tensor = self.transform(image).unsqueeze(0).to(self.device)
        t0 = time.perf_counter()
        with torch.no_grad():
            logits = self.model(tensor)
            probs = F.softmax(logits, dim=1)[0]
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - t0) * 1000.0
        scores = probs.cpu().tolist()
        order = sorted(range(len(scores)), key=lambda i: -scores[i])
        pred_idx = order[0]
        pred_name = self.class_names[pred_idx]
        return {
            "prediction": pred_name,
            "prediction_zh": CLASS_ZH.get(pred_name, pred_name),
            "confidence": round(float(scores[pred_idx]), 6),
            "top3": [
                {"class": self.class_names[i], "class_zh": CLASS_ZH.get(self.class_names[i], self.class_names[i]),
                 "score": round(float(scores[i]), 6)}
                for i in order[:3]
            ],
            "latency_ms": round(latency_ms, 3),
            "model_name": self.arch,
            "model_version": self.model_version,
            "input_size": [3, self.input_size, self.input_size],
            "device": str(self.device),
        }

    def predict_bytes(self, data: bytes) -> dict:
        try:
            image = Image.open(BytesIO(data))
            image.load()  # force full decode to catch truncated/corrupt files
        except (UnidentifiedImageError, OSError, ValueError) as e:
            raise ValueError(f"无法解析图片文件（可能已损坏或不是真实图片）: {e}") from e
        return self.predict_pil(image)


def main() -> None:
    ap = argparse.ArgumentParser(description="Predict one image using models/best_model.pth")
    ap.add_argument("--image", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, default=BEST_MODEL_PATH)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    if not args.image.exists():
        raise SystemExit(f"Image not found: {args.image}")
    predictor = Predictor(checkpoint=args.checkpoint, device=args.device)
    result = predictor.predict_bytes(args.image.read_bytes())
    result["image"] = str(args.image)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
