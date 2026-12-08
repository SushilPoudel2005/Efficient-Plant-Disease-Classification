# src/train_resnet.py
# Full fine-tuning training pipeline for ResNet-18 with mixed precision,
# cosine LR decay, validation Macro-F1 checkpointing, VRAM/time logging,
# and Google Drive resume support.

import argparse
import json
import os
import random
import time

import numpy as np
import sklearn
from sklearn.metrics import accuracy_score, f1_score
import timm
import torch
import torch.nn as nn
from tqdm import tqdm

from src.dataset import build_dataloaders
from src.models import build_resnet18, get_model_stats


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@torch.no_grad()
def evaluate_loader(model: nn.Module, loader, criterion, device: torch.device) -> dict:
    model.eval()
    total_loss = 0.0
    all_preds, all_labels = [], []

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            outputs = model(images)
            loss = criterion(outputs, labels)

        total_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        all_preds.append(preds.cpu().numpy())
        all_labels.append(labels.cpu().numpy())

    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_labels)

    return {
        "loss": total_loss / len(y_true),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def train(args) -> None:
    set_seed(args.seed)
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Running on device: {gpu_name} | Seed: {args.seed} | LR: {args.lr}")

    # 1. DataLoaders (ResNet-18 ImageNet normalization + shared augmentations)
    train_loader, val_loader, _ = build_dataloaders(
        split_dir=args.split_dir,
        base_dir=args.base_dir,
        model_type="resnet18",
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
    )

    # 2. Model, Loss, Optimizer, Cosine LR Scheduler, AMP Scaler
    model = build_resnet18(num_classes=38, pretrained=True).to(device)
    model_stats = get_model_stats(model, save_trainable_only=False)
    print("Model stats:", model_stats)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    run_tag = f"resnet18_lr{args.lr}_seed{args.seed}"
    last_ckpt_path = os.path.join(args.checkpoint_dir, f"{run_tag}_last.pt")
    best_ckpt_path = os.path.join(args.checkpoint_dir, f"{run_tag}_best.pt")
    log_path = os.path.join(args.log_dir, f"{run_tag}_history.json")

    start_epoch = 1
    best_val_f1 = -1.0
    history = []
    cumulative_train_sec = 0.0

    # 3. Optional Resume from Drive Checkpoint
    if args.resume and os.path.exists(last_ckpt_path):
        ckpt = torch.load(last_ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch = ckpt["epoch"] + 1
        best_val_f1 = ckpt["best_val_f1"]
        history = ckpt["history"]
        cumulative_train_sec = ckpt.get("cumulative_train_sec", 0.0)
        print(f"Resumed {run_tag} from epoch {start_epoch} (best_val_f1={best_val_f1:.4f})")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    # 4. Training Loop
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        epoch_start = time.perf_counter()
        running_loss = 0.0
        correct = 0
        total = 0

        optimizer.zero_grad(set_to_none=True)
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")

        for step, (images, labels) in enumerate(pbar, start=1):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                outputs = model(images)
                loss = criterion(outputs, labels) / args.grad_accum_steps

            scaler.scale(loss).backward()

            if step % args.grad_accum_steps == 0 or step == len(train_loader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            batch_size_actual = images.size(0)
            running_loss += (loss.item() * args.grad_accum_steps) * batch_size_actual
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            total += batch_size_actual
            pbar.set_postfix(loss=f"{running_loss / total:.4f}")

        scheduler.step()
        epoch_sec = time.perf_counter() - epoch_start
        cumulative_train_sec += epoch_sec

        train_loss = running_loss / total
        train_acc = correct / total
        val_metrics = evaluate_loader(model, val_loader, criterion, device)

        peak_vram_mb = (
            torch.cuda.max_memory_allocated(device) / (1024 ** 2)
            if device.type == "cuda"
            else 0.0
        )

        epoch_record = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            "train_loss": round(train_loss, 5),
            "train_acc": round(train_acc, 5),
            "val_loss": round(val_metrics["loss"], 5),
            "val_acc": round(val_metrics["accuracy"], 5),
            "val_macro_f1": round(val_metrics["macro_f1"], 5),
            "epoch_time_sec": round(epoch_sec, 2),
            "peak_vram_mb": round(peak_vram_mb, 1),
        }
        history.append(epoch_record)

        print(
            f"[Epoch {epoch}/{args.epochs}] "
            f"Train Loss: {train_loss:.4f} | Val Acc: {val_metrics['accuracy']:.4f} | "
            f"Val Macro-F1: {val_metrics['macro_f1']:.4f} | "
            f"Time: {epoch_sec:.1f}s | Peak VRAM: {peak_vram_mb:.0f} MB"
        )

        # Save best checkpoint based on validation Macro-F1
        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = val_metrics["macro_f1"]
            torch.save(
                {
                    "epoch": epoch,
                    "model_name": "resnet18",
                    "seed": args.seed,
                    "lr": args.lr,
                    "best_val_f1": best_val_f1,
                    "model_state_dict": model.state_dict(),
                },
                best_ckpt_path,
            )
            print(f"  --> Saved new best checkpoint (val_macro_f1={best_val_f1:.4f})")

        # Save resumable checkpoint after every epoch
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "best_val_f1": best_val_f1,
                "history": history,
                "cumulative_train_sec": cumulative_train_sec,
            },
            last_ckpt_path,
        )

        # Write reproducible run log JSON
        summary = {
            "run_tag": run_tag,
            "model": "resnet18",
            "seed": args.seed,
            "lr": args.lr,
            "batch_size": args.batch_size * args.grad_accum_steps,
            "epochs": args.epochs,
            "gpu": gpu_name,
            "versions": {
                "torch": torch.__version__,
                "timm": timm.__version__,
                "sklearn": sklearn.__version__,
            },
            "model_stats": model_stats,
            "best_val_macro_f1": round(best_val_f1, 5),
            "total_train_time_sec": round(cumulative_train_sec, 2),
            "peak_vram_mb": round(peak_vram_mb, 1),
            "history": history,
        }
        with open(log_path, "w") as f:
            json.dump(summary, f, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train ResNet-18 Baseline")
    parser.add_argument("--split_dir", type=str, required=True)
    parser.add_argument("--base_dir", type=str, required=True)
    parser.add_argument("--checkpoint_dir", type=str, required=True)
    parser.add_argument("--log_dir", type=str, default="results/logs")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--grad_accum_steps", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    train(parser.parse_args())
