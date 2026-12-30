"""Evaluate best_model.pth on the independent test split; export metrics, confusion matrix and cases."""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score, recall_score,
)

from dataset import get_dataloader, get_transforms
from model import BEST_MODEL_PATH, CLASS_META, CLASS_NAMES, CLASS_ZH, ROOT, count_parameters, load_checkpoint

FIGURES_DIR = ROOT / "report" / "figures"
RUNS_DIR = ROOT / "runs"


def plot_confusion_matrix(cm: np.ndarray, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 5.2), dpi=160)
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASS_NAMES)), CLASS_NAMES, rotation=30, ha="right")
    ax.set_yticks(range(len(CLASS_NAMES)), CLASS_NAMES)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title("Test Confusion Matrix (best_model.pth)")
    thresh = cm.max() / 2.0 if cm.max() > 0 else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "#1f2937", fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_class_distribution(out: Path) -> None:
    stats = json.loads((ROOT / "dataset" / "dataset_stats.json").read_text(encoding="utf-8"))
    cc = stats["class_counts"]
    names = CLASS_NAMES
    x = np.arange(len(names))
    train = [cc[n]["train"] for n in names]
    val = [cc[n]["val"] for n in names]
    test = [cc[n]["test"] for n in names]
    fig, ax = plt.subplots(figsize=(7.6, 4.2), dpi=160)
    ax.bar(x - 0.26, train, 0.25, label="train", color="#2563eb")
    ax.bar(x, val, 0.25, label="val", color="#f59e0b")
    ax.bar(x + 0.26, test, 0.25, label="test", color="#10b981")
    for i in range(len(names)):
        ax.text(x[i] - 0.26, train[i] + 4, str(train[i]), ha="center", fontsize=8)
        ax.text(x[i], val[i] + 4, str(val[i]), ha="center", fontsize=8)
        ax.text(x[i] + 0.26, test[i] + 4, str(test[i]), ha="center", fontsize=8)
    ax.set_xticks(x, names)
    ax.set_ylabel("Number of images")
    ax.set_title("CIFAR-100 flowers subset: class distribution by split")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_training_curves(out: Path) -> None:
    """Plot real curves from runs/<exp>/history.csv produced by train.py."""
    exps = ["resnet18_lr001_aug", "resnet18_lr001_noaug", "mobilenet_lr0005"]
    colors = {"resnet18_lr001_aug": "#2563eb", "resnet18_lr001_noaug": "#dc2626",
              "mobilenet_lr0005": "#059669"}
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.1), dpi=160)
    for exp in exps:
        p = RUNS_DIR / exp / "history.csv"
        if not p.exists():
            continue
        with p.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        ep = [int(r["epoch"]) for r in rows]
        c = colors[exp]
        axes[0].plot(ep, [float(r["train_loss"]) for r in rows], color=c, label=f"{exp} train", linewidth=1.5)
        axes[0].plot(ep, [float(r["val_loss"]) for r in rows], color=c, linestyle="--", label=f"{exp} val", linewidth=1.5)
        axes[1].plot(ep, [float(r["train_acc"]) for r in rows], color=c, label=f"{exp} train", linewidth=1.5)
        axes[1].plot(ep, [float(r["val_acc"]) for r in rows], color=c, linestyle="--", label=f"{exp} val", linewidth=1.5)
        axes[2].plot(ep, [float(r["learning_rate"]) for r in rows], color=c, label=exp, linewidth=1.5)
    axes[0].set_title("Loss (train solid / val dashed)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("CrossEntropy loss")
    axes[1].set_title("Accuracy (train solid / val dashed)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[2].set_title("Learning rate (CosineAnnealingLR)")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("LR")
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend(fontsize=6.5, loc="best")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_cases(cases: list[dict], out: Path, title: str, cols: int = 4) -> None:
    scale = 5
    cell = 32 * scale
    rows = (len(cases) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.3, rows * 2.8), dpi=150)
    axes = np.atleast_1d(axes).flatten()
    tf = get_transforms("val", aug=False)
    for i, ax in enumerate(axes):
        ax.axis("off")
        if i >= len(cases):
            continue
        c = cases[i]
        img = Image.open(ROOT / c["rel_path"]).convert("RGB").resize((cell, cell), Image.Resampling.NEAREST)
        ax.imshow(img)
        mark = "OK" if c["correct"] else "ERR"
        ax.set_title(f"{mark} T:{c['true_class']} P:{c['pred_class']} {c['confidence']:.2f}", fontsize=8)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out)
    plt.close(fig)


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, default=BEST_MODEL_PATH)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    device = torch.device(args.device)
    model, ckpt = load_checkpoint(args.checkpoint, device=device)
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=0.05)
    loader = get_dataloader("test", aug=False, batch_size=args.batch_size, shuffle=False)
    model.eval()

    y_true, y_pred, all_probs, rel_paths = [], [], [], []
    total_loss, latencies = 0.0, []
    for images, labels, paths in loader:
        t0 = time.perf_counter()
        logits = model(images.to(device))
        if device.type == "cpu":
            latencies.append((time.perf_counter() - t0) * 1000.0 / images.size(0))
        else:
            torch.cuda.synchronize()
            latencies.append((time.perf_counter() - t0) * 1000.0 / images.size(0))
        total_loss += criterion(logits, labels.to(device)).item() * labels.size(0)
        probs = F.softmax(logits, dim=1).cpu().numpy()
        y_true.extend(labels.numpy().tolist())
        y_pred.extend(logits.argmax(dim=1).cpu().numpy().tolist())
        all_probs.extend(probs.tolist())
        rel_paths.extend(paths)

    n = len(y_true)
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
    rec = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASS_NAMES))))
    top3_hit = sum(int(y_true[i] in np.argsort(all_probs[i])[-3:].tolist()) for i in range(n))

    cases = []
    for i in range(n):
        order = np.argsort(all_probs[i])[::-1]
        cases.append({
            "rel_path": rel_paths[i],
            "true_class": CLASS_NAMES[y_true[i]],
            "pred_class": CLASS_NAMES[y_pred[i]],
            "confidence": float(all_probs[i][y_pred[i]]),
            "correct": bool(y_pred[i] == y_true[i]),
            "top3": [{"class": CLASS_NAMES[int(j)], "score": float(all_probs[i][int(j)])} for j in order[:3]],
        })
    correct_cases = sorted([c for c in cases if c["correct"]], key=lambda c: -c["confidence"])[:6]
    error_cases = sorted([c for c in cases if not c["correct"]], key=lambda c: -c["confidence"])[:8]

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot_confusion_matrix(cm, FIGURES_DIR / "confusion_matrix.png")
    plot_class_distribution(FIGURES_DIR / "class_distribution.png")
    plot_training_curves(FIGURES_DIR / "training_curves.png")
    plot_cases(correct_cases, FIGURES_DIR / "correct_cases.png",
               "Correct test predictions (true / predicted / confidence)")
    plot_cases(error_cases, FIGURES_DIR / "error_cases.png",
               "Incorrect test predictions (true / predicted / confidence)")

    with (FIGURES_DIR / "test_case_examples.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["rel_path", "true_class", "pred_class", "confidence", "correct", "top3"])
        w.writeheader()
        for c in correct_cases + error_cases:
            w.writerow({**c, "top3": json.dumps(c["top3"], ensure_ascii=False)})

    metrics = {
        "checkpoint": str(args.checkpoint.relative_to(ROOT).as_posix()),
        "arch": ckpt.get("arch"), "model_version": ckpt.get("model_version"),
        "experiment": ckpt.get("experiment"), "best_epoch": ckpt.get("epoch"),
        "params": count_parameters(model), "test_samples": n,
        "test_loss": total_loss / n, "top1_accuracy": acc, "top3_accuracy": top3_hit / n,
        "macro_precision": prec, "macro_recall": rec, "macro_f1": f1,
        "confusion_matrix": cm.tolist(),
        "per_class": {
            CLASS_NAMES[i]: {
                "precision": float(precision_score(y_true, y_pred, labels=[i], average="macro", zero_division=0)),
                "recall": float(recall_score(y_true, y_pred, labels=[i], average="macro", zero_division=0)),
                "f1": float(f1_score(y_true, y_pred, labels=[i], average="macro", zero_division=0)),
                "support": int(cm[i].sum()),
            } for i in range(len(CLASS_NAMES))
        },
        "cpu_batch_latency_ms_mean": float(np.mean(latencies)) if latencies else None,
        "cpu_single_latency_ms_mean": None,
        "correct_examples": correct_cases, "error_examples": error_cases,
        "device": str(device),
    }

    # Real batch_size=1 single-image inference latency (first 20 test images, after warmup)
    single_loader = get_dataloader("test", aug=False, batch_size=1, shuffle=False)
    single_lat = []
    for k, (image, _, _) in enumerate(single_loader):
        if k >= 21:
            break
        image = image.to(device)
        if k == 0:
            with torch.no_grad():
                _ = model(image)
            if device.type == "cuda":
                torch.cuda.synchronize()
            continue
        t0 = time.perf_counter()
        with torch.no_grad():
            _ = model(image)
        if device.type == "cuda":
            torch.cuda.synchronize()
        single_lat.append((time.perf_counter() - t0) * 1000.0)
    metrics["cpu_single_latency_ms_mean"] = float(np.mean(single_lat)) if single_lat else None
    (FIGURES_DIR / "test_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in metrics.items()
                      if k not in ("confusion_matrix", "per_class", "correct_examples", "error_examples")},
                     ensure_ascii=False, indent=2))
    print("[eval] confusion matrix:\n", cm)
    print("[eval] correct examples:", [(c["true_class"], round(c["confidence"], 3)) for c in correct_cases[:5]])
    print("[eval] error examples:", [(c["true_class"], c["pred_class"], round(c["confidence"], 3))
                                      for c in error_cases[:5]])


if __name__ == "__main__":
    main()
