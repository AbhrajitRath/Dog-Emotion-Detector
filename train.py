"""
train.py — Dog Emotion Recognition Training Script
────────────────────────────────────────────────────
Usage:
    python train.py --data_dir ./data --epochs 30 --batch_size 32

Data folder structure expected:
    data/
      happy/    *.jpg
      sad/      *.jpg
      angry/    *.jpg
      relaxed/  *.jpg
"""

import argparse
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR

from model import DogEmotionModel
from utils import build_dataloaders, save_checkpoint, save_class_map


# ── Training / validation loops ───────────────────────────────────────────────

def train_one_epoch(model, loader, criterion, optimizer, device, scaler):
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()

        with torch.cuda.amp.autocast(enabled=scaler is not None):
            outputs = model(imgs)
            loss = criterion(outputs, labels)

        if scaler:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        total_loss += loss.item() * imgs.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += imgs.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0

    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        outputs = model(imgs)
        loss = criterion(outputs, labels)

        total_loss += loss.item() * imgs.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += imgs.size(0)

    return total_loss / total, correct / total


# ── Per-class accuracy on test set ───────────────────────────────────────────

@torch.no_grad()
def test_report(model, loader, classes, device):
    model.eval()
    num_classes = len(classes)
    correct_per_class = torch.zeros(num_classes)
    total_per_class   = torch.zeros(num_classes)

    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        preds = model(imgs).argmax(dim=1)
        for c in range(num_classes):
            mask = labels == c
            correct_per_class[c] += (preds[mask] == labels[mask]).sum().item()
            total_per_class[c]   += mask.sum().item()

    print("\n── Test Results ────────────────────────────────")
    overall = correct_per_class.sum() / total_per_class.sum()
    print(f"  Overall accuracy : {overall:.4f} ({overall*100:.1f}%)")
    print("  Per-class accuracy:")
    for c, name in enumerate(classes):
        acc = correct_per_class[c] / max(total_per_class[c], 1)
        print(f"    {name:<10}  {acc:.4f}  ({int(total_per_class[c])} samples)")
    print("────────────────────────────────────────────────\n")


# ── Main ──────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="Train dog emotion classifier")
    parser.add_argument("--data_dir",    type=str, default="./data",       help="Root data directory")
    parser.add_argument("--output_dir",  type=str, default="./checkpoints", help="Where to save models")
    parser.add_argument("--epochs",      type=int, default=30)
    parser.add_argument("--batch_size",  type=int, default=32)
    parser.add_argument("--lr",          type=float, default=1e-3)
    parser.add_argument("--dropout",     type=float, default=0.3)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--val_split",   type=float, default=0.15)
    parser.add_argument("--test_split",  type=float, default=0.10)
    parser.add_argument("--seed",        type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n🐶 Dog Emotion Recognition — Training")
    print(f"   Device    : {device}")
    print(f"   Data dir  : {args.data_dir}")
    print(f"   Epochs    : {args.epochs}\n")

    # ── Data ──────────────────────────────────────────────────────────────────
    train_loader, val_loader, test_loader, class_to_idx, classes = build_dataloaders(
        data_dir    = args.data_dir,
        batch_size  = args.batch_size,
        val_split   = args.val_split,
        test_split  = args.test_split,
        num_workers = args.num_workers,
        seed        = args.seed,
    )
    num_classes = len(classes)
    print(f"   Classes   : {classes}")
    print(f"   Train / Val / Test: {len(train_loader.dataset)} / {len(val_loader.dataset)} / {len(test_loader.dataset)}\n")

    # Save class map alongside checkpoints
    save_class_map(class_to_idx, Path(args.output_dir) / "class_map.json")

    # ── Model / optimiser ─────────────────────────────────────────────────────
    model     = DogEmotionModel(num_classes=num_classes, dropout=args.dropout).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr, weight_decay=1e-4
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler    = torch.cuda.amp.GradScaler() if device.type == "cuda" else None

    # ── Training loop ─────────────────────────────────────────────────────────
    best_val_acc = 0.0
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device, scaler)
        val_loss,   val_acc   = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        elapsed = time.time() - t0
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        marker = " ★" if val_acc > best_val_acc else ""
        print(
            f"Epoch {epoch:03d}/{args.epochs}  "
            f"train_loss={train_loss:.4f}  train_acc={train_acc:.4f}  "
            f"val_loss={val_loss:.4f}  val_acc={val_acc:.4f}  "
            f"({elapsed:.1f}s){marker}"
        )

        # Save best checkpoint
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_checkpoint(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_acc": val_acc,
                    "classes": classes,
                    "class_to_idx": class_to_idx,
                },
                Path(args.output_dir) / "best_model.pt",
            )

    # Save final checkpoint
    save_checkpoint(
        {"epoch": args.epochs, "model_state_dict": model.state_dict(), "classes": classes, "class_to_idx": class_to_idx},
        Path(args.output_dir) / "last_model.pt",
    )

    # ── Test evaluation ───────────────────────────────────────────────────────
    print("\nLoading best model for test evaluation …")
    best_ckpt = torch.load(Path(args.output_dir) / "best_model.pt", map_location=device)
    model.load_state_dict(best_ckpt["model_state_dict"])
    test_report(model, test_loader, classes, device)

    print(f"✅ Training complete! Best val acc: {best_val_acc:.4f}")


if __name__ == "__main__":
    main()
