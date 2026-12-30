"""PyTorch training: forward/backward/optimizer, validation, TensorBoard, best checkpoint."""
from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter

from dataset import IMAGENET_MEAN, IMAGENET_STD, get_dataloader
from model import (
    BEST_MODEL_PATH,
    CLASS_NAMES,
    CONFIG_PATH,
    EXPERIMENTS,
    MODEL_DIR,
    MODEL_VERSION,
    ROOT,
    build_model,
    count_parameters,
    save_checkpoint,
)

SEED = 42
RUNS_DIR = ROOT / "runs"
RESULTS_PATH = MODEL_DIR / "experiment_results.json"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@torch.no_grad()
def evaluate_loader(model, loader, criterion, device):
    model.eval()
    total_loss, total_correct, total_n = 0.0, 0, 0
    for images, labels, _ in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        loss = criterion(logits, labels)
        batch_n = labels.size(0)
        total_loss += loss.item() * batch_n
        total_correct += (logits.argmax(dim=1) == labels).sum().item()
        total_n += batch_n
    return total_loss / total_n, total_correct / total_n


def load_global_best_acc() -> float:
    if RESULTS_PATH.exists():
        data = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
        best = data.get("global_best", {})
        return float(best.get("val_acc", -1.0))
    return -1.0


def update_global_best(meta: dict) -> bool:
    """Keep the checkpoint with the best validation accuracy across all experiments."""
    data = json.loads(RESULTS_PATH.read_text(encoding="utf-8")) if RESULTS_PATH.exists() else {"experiments": {}}
    data["experiments"][meta["experiment"]] = meta
    prev = data.get("global_best", {})
    is_better = (
        meta["val_acc"] > float(prev.get("val_acc", -1.0))
        or (meta["val_acc"] == float(prev.get("val_acc", -1.0))
            and meta["val_loss"] < float(prev.get("val_loss", float("inf"))))
    )
    if is_better:
        data["global_best"] = meta
    RESULTS_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return is_better


def main() -> None:
    ap = argparse.ArgumentParser(description="Train a PyTorch flower classifier on CIFAR-100 flowers subset")
    ap.add_argument("--exp", choices=list(EXPERIMENTS), required=True)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    cfg = dict(EXPERIMENTS[args.exp])
    epochs = args.epochs or cfg["epochs"]
    batch_size = args.batch_size or cfg["batch_size"]
    lr = args.lr or cfg["lr"]
    aug = cfg["aug"]
    arch = cfg["arch"]

    set_seed(args.seed)
    device = torch.device(args.device)
    log_dir = RUNS_DIR / args.exp
    log_dir.mkdir(parents=True, exist_ok=True)

    train_loader = get_dataloader("train", aug=aug, batch_size=batch_size, seed=args.seed)
    val_loader = get_dataloader("val", aug=False, batch_size=batch_size, shuffle=False)

    model = build_model(arch=arch, num_classes=len(CLASS_NAMES), pretrained=not args.no_pretrained)
    model.to(device)
    n_params = count_parameters(model)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    writer = SummaryWriter(log_dir=str(log_dir))
    hparams = {
        "arch": arch, "pretrained": not args.no_pretrained, "lr": lr, "aug": aug,
        "epochs": epochs, "batch_size": batch_size, "seed": args.seed,
        "optimizer": "AdamW", "weight_decay": 1e-4, "loss": "CrossEntropyLoss(label_smoothing=0.05)",
        "scheduler": "CosineAnnealingLR", "input_size": 224, "num_classes": len(CLASS_NAMES),
        "params": n_params, "device": str(device),
    }
    writer.add_text("HyperParameters", json.dumps(hparams, ensure_ascii=False, indent=2), 0)
    print("[train] config:", json.dumps({**hparams, "experiment": args.exp}, ensure_ascii=False))
    print(f"[train] train={len(train_loader.dataset)} val={len(val_loader.dataset)} params={n_params}")

    history = []
    best_val_acc, best_val_loss, best_epoch = -1.0, float("inf"), -1
    prev_global_best = load_global_best_acc()
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        ep_loss, ep_correct, ep_n = 0.0, 0, 0
        for images, labels, _ in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)                # forward
            loss = criterion(logits, labels)       # loss
            loss.backward()                        # backward
            optimizer.step()                       # optimizer update
            batch_n = labels.size(0)
            ep_loss += loss.item() * batch_n
            ep_correct += (logits.argmax(dim=1) == labels).sum().item()
            ep_n += batch_n
        train_loss = ep_loss / ep_n
        train_acc = ep_correct / ep_n

        val_loss, val_acc = evaluate_loader(model, val_loader, criterion, device)
        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        writer.add_scalar("Loss/train", train_loss, epoch)
        writer.add_scalar("Loss/val", val_loss, epoch)
        writer.add_scalar("Accuracy/train", train_acc, epoch)
        writer.add_scalar("Accuracy/val", val_acc, epoch)
        writer.add_scalar("LearningRate", current_lr, epoch)
        writer.flush()

        row = {
            "epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
            "train_acc": train_acc, "val_acc": val_acc, "learning_rate": current_lr,
        }
        history.append(row)
        print(f"[train] {args.exp} ep {epoch:02d}/{epochs} "
              f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} lr={current_lr:.6f}")

        if val_acc > best_val_acc or (val_acc == best_val_acc and val_loss < best_val_loss):
            best_val_acc, best_val_loss, best_epoch = val_acc, val_loss, epoch
            ckpt_meta = {
                "arch": arch, "num_classes": len(CLASS_NAMES), "class_names": CLASS_NAMES,
                "input_size": 224, "mean": list(IMAGENET_MEAN), "std": list(IMAGENET_STD),
                "model_version": MODEL_VERSION, "experiment": args.exp, "epoch": epoch,
                "train_loss": train_loss, "val_loss": val_loss, "train_acc": train_acc,
                "val_acc": val_acc, "params": n_params, "pretrained_backbone": not args.no_pretrained,
                "hparams": hparams, "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            save_checkpoint(MODEL_DIR / f"{args.exp}_best.pth", model, ckpt_meta)

    elapsed = time.time() - t0
    # Load metadata saved with the best epoch for accurate reporting
    best_ckpt = torch.load(MODEL_DIR / f"{args.exp}_best.pth", map_location="cpu", weights_only=False)
    best_meta = {k: v for k, v in best_ckpt.items() if k != "state_dict"}
    best_meta.update({
        "experiment": args.exp, "best_epoch": best_epoch,
        "best_val_acc": best_val_acc, "best_val_loss": best_val_loss,
        "elapsed_sec": elapsed, "history": history,
    })
    is_global_best = update_global_best(best_meta)
    if is_global_best or not BEST_MODEL_PATH.exists():
        import shutil
        shutil.copy2(MODEL_DIR / f"{args.exp}_best.pth", BEST_MODEL_PATH)
        print(f"[train] NEW GLOBAL BEST -> {BEST_MODEL_PATH} "
              f"(val_acc={best_val_acc:.4f}, prev_best={prev_global_best:.4f})")

    CONFIG_PATH.write_text(json.dumps({
        "model_version": MODEL_VERSION, "arch": best_ckpt.get("arch", arch),
        "input_size": 224, "mean": list(IMAGENET_MEAN), "std": list(IMAGENET_STD),
        "class_names": CLASS_NAMES, "num_classes": len(CLASS_NAMES),
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    with (log_dir / "history.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        w.writeheader()
        w.writerows(history)
    (log_dir / "hparams.json").write_text(json.dumps(hparams, ensure_ascii=False, indent=2), encoding="utf-8")
    writer.close()
    print(f"[train] finished {args.exp} in {elapsed:.1f}s, best epoch={best_epoch}, "
          f"val_acc={best_val_acc:.4f}, global_best={is_global_best}")


if __name__ == "__main__":
    main()
