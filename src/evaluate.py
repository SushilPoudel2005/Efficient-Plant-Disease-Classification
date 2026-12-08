# src/evaluate.py
# Final held-out test evaluation, 1,000-sample paired bootstrap 95% CIs,
# per-class F1 & confusion matrices, and warmed-up single-image GPU latency.

import argparse
import glob
import json
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.dataset import PlantDiseaseDataset, get_transforms
from src.models import build_resnet18, build_vit_lora, get_model_stats


def load_checkpoint_model(
    ckpt_path: str,
    model_type: str,
    device: torch.device,
    num_classes: int = 38,
    lora_r: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.05,
):
    """Instantiate architecture, load saved weights, and return (model, metadata)."""
    ckpt = torch.load(ckpt_path, map_location=device)
    state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt

    if model_type == "resnet18":
        model = build_resnet18(num_classes=num_classes, pretrained=False)
        model.load_state_dict(state_dict, strict=True)
        stats = get_model_stats(model, save_trainable_only=False)
    elif model_type == "vit_lora":
        model = build_vit_lora(
            num_classes=num_classes,
            pretrained=False,
            r=ckpt.get("lora_r", lora_r),
            alpha=ckpt.get("lora_alpha", lora_alpha),
            dropout=ckpt.get("lora_dropout", lora_dropout),
        )
        # Support either full state_dict or adapter/head-only state_dict
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if unexpected:
            raise RuntimeError(f"Unexpected keys loading {ckpt_path}: {unexpected}")
        stats = get_model_stats(model, save_trainable_only=True)
    else:
        raise ValueError(f"Unsupported model_type: {model_type}")

    model.to(device)
    model.eval()
    meta = {
        "checkpoint": os.path.basename(ckpt_path),
        "seed": ckpt.get("seed", "unknown"),
        "lr": ckpt.get("lr", "unknown"),
        "best_val_f1": ckpt.get("best_val_f1", None),
        **stats,
    }
    return model, meta


@torch.no_grad()
def predict_test_set(
    model: torch.nn.Module,
    test_csv: str,
    base_dir: str,
    model_type: str,
    device: torch.device,
    batch_size: int = 64,
    num_workers: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Run deterministic inference on test.csv and return (y_true, y_pred)."""
    test_ds = PlantDiseaseDataset(
        csv_path=test_csv,
        base_dir=base_dir,
        transform=get_transforms(model_type=model_type, is_train=False),
    )
    loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    all_preds, all_labels = [], []
    for images, labels in tqdm(loader, desc=f"Evaluating {model_type}", leave=False):
        images = images.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            logits = model(images)
        all_preds.append(logits.argmax(dim=1).cpu().numpy())
        all_labels.append(labels.numpy())

    return np.concatenate(all_labels), np.concatenate(all_preds)


def paired_bootstrap_ci(
    y_true: np.ndarray,
    preds_vit: np.ndarray,
    preds_res: np.ndarray,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict:
    """
    Resample test indices with replacement `n_bootstrap` times, applying the
    EXACT same resampled indices to both models' predictions so test-set sampling
    uncertainty is properly paired.
    """
    rng = np.random.default_rng(seed)
    n = len(y_true)

    vit_accs, res_accs, diff_accs = [], [], []
    vit_f1s, res_f1s, diff_f1s = [], [], []

    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        pv = preds_vit[idx]
        pr = preds_res[idx]

        acc_v = accuracy_score(yt, pv)
        acc_r = accuracy_score(yt, pr)
        f1_v = f1_score(yt, pv, average="macro", zero_division=0)
        f1_r = f1_score(yt, pr, average="macro", zero_division=0)

        vit_accs.append(acc_v)
        res_accs.append(acc_r)
        diff_accs.append(acc_v - acc_r)

        vit_f1s.append(f1_v)
        res_f1s.append(f1_r)
        diff_f1s.append(f1_v - f1_r)

    def _ci(arr):
        lo, hi = np.percentile(arr, [2.5, 97.5])
        return [round(float(lo), 5), round(float(hi), 5)]

    return {
        "n_bootstrap": n_bootstrap,
        "vit_accuracy_ci95": _ci(vit_accs),
        "resnet_accuracy_ci95": _ci(res_accs),
        "diff_accuracy_vit_minus_resnet": round(
            float(accuracy_score(y_true, preds_vit) - accuracy_score(y_true, preds_res)), 5
        ),
        "diff_accuracy_ci95": _ci(diff_accs),
        "vit_macro_f1_ci95": _ci(vit_f1s),
        "resnet_macro_f1_ci95": _ci(res_f1s),
        "diff_macro_f1_vit_minus_resnet": round(
            float(
                f1_score(y_true, preds_vit, average="macro", zero_division=0)
                - f1_score(y_true, preds_res, average="macro", zero_division=0)
            ),
            5,
        ),
        "diff_macro_f1_ci95": _ci(diff_f1s),
    }


@torch.no_grad()
def benchmark_single_image_latency(
    model: torch.nn.Module,
    device: torch.device,
    warmup_iters: int = 50,
    timed_iters: int = 500,
    use_amp: bool = True,
) -> dict:
    """
    Measure single-image (batch_size=1) forward-pass latency on GPU with
    standardized warm-up and torch.cuda.synchronize().
    """
    model.eval()
    dummy_input = torch.randn(1, 3, 224, 224, device=device)

    # Warm-up protocol
    for _ in range(warmup_iters):
        with torch.amp.autocast("cuda", enabled=(use_amp and device.type == "cuda")):
            _ = model(dummy_input)
    if device.type == "cuda":
        torch.cuda.synchronize()

    latencies_ms = []
    for _ in range(timed_iters):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        with torch.amp.autocast("cuda", enabled=(use_amp and device.type == "cuda")):
            _ = model(dummy_input)

        if device.type == "cuda":
            torch.cuda.synchronize()
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(latencies_ms)
    return {
        "batch_size": 1,
        "warmup_iters": warmup_iters,
        "timed_iters": timed_iters,
        "mean_latency_ms": round(float(arr.mean()), 3),
        "std_latency_ms": round(float(arr.std()), 3),
        "p50_latency_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_latency_ms": round(float(np.percentile(arr, 95)), 3),
        "throughput_img_per_sec": round(float(1000.0 / arr.mean()), 1),
    }


def save_confusion_matrices(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    model_label: str,
    fig_dir: str,
) -> None:
    """Save full 38x38 row-normalized confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred, normalize="true")
    plt.figure(figsize=(16, 14))
    sns.heatmap(
        cm,
        xticklabels=class_names,
        yticklabels=class_names,
        cmap="Blues",
        vmin=0.0,
        vmax=1.0,
        cbar_kws={"label": "Row-Normalized Recall"},
    )
    plt.title(f"Normalized Confusion Matrix — {model_label}", fontsize=14)
    plt.xlabel("Predicted Class", fontsize=11)
    plt.ylabel("True Class", fontsize=11)
    plt.xticks(rotation=90, fontsize=7)
    plt.yticks(rotation=0, fontsize=7)
    plt.tight_layout()
    out_path = os.path.join(fig_dir, f"confusion_matrix_{model_label.lower()}.png")
    plt.savefig(out_path, dpi=250)
    plt.close()


def main(args) -> None:
    os.makedirs(args.out_dir, exist_ok=True)
    fig_dir = os.path.join(args.out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Running held-out test evaluation on: {gpu_name}")

    test_df = pd.read_csv(args.test_csv)
    class_map = (
        test_df[["label_id", "class_name"]]
        .drop_duplicates()
        .sort_values("label_id")
    )
    class_names = class_map["class_name"].tolist()

    resnet_ckpts = sorted(glob.glob(args.resnet_glob))
    vit_ckpts = sorted(glob.glob(args.vit_glob))
    if not resnet_ckpts:
        raise FileNotFoundError(f"No ResNet checkpoints matched: {args.resnet_glob}")

    # 1. Evaluate all ResNet-18 seed checkpoints
    resnet_runs = []
    for ckpt_path in resnet_ckpts:
        model, meta = load_checkpoint_model(ckpt_path, "resnet18", device)
        y_true, y_pred = predict_test_set(
            model, args.test_csv, args.base_dir, "resnet18", device, args.batch_size
        )
        acc = float(accuracy_score(y_true, y_pred))
        macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        per_class_f1 = f1_score(y_true, y_pred, average=None, zero_division=0)
        resnet_runs.append(
            {
                **meta,
                "test_accuracy": round(acc, 5),
                "test_macro_f1": round(macro_f1, 5),
                "y_true": y_true,
                "y_pred": y_pred,
                "per_class_f1": per_class_f1,
            }
        )
        print(
            f"[ResNet-18 | {meta['checkpoint']}] "
            f"Test Acc: {acc:.4f} | Test Macro-F1: {macro_f1:.4f}"
        )

    # Benchmark latency once on ResNet-18
    res_model_lat, _ = load_checkpoint_model(resnet_ckpts[0], "resnet18", device)
    resnet_latency = benchmark_single_image_latency(res_model_lat, device)
    print("ResNet-18 single-image latency:", resnet_latency)

    # Save confusion matrix for first/median ResNet-18 seed
    save_confusion_matrices(
        resnet_runs[0]["y_true"],
        resnet_runs[0]["y_pred"],
        class_names,
        "ResNet18",
        fig_dir,
    )

    # 2. Evaluate ViT-Tiny + LoRA checkpoints (if provided) & run Paired Bootstrap
    vit_runs = []
    paired_bootstrap_results = []
    vit_latency = None

    if vit_ckpts:
        for ckpt_path in vit_ckpts:
            model, meta = load_checkpoint_model(ckpt_path, "vit_lora", device)
            y_true, y_pred = predict_test_set(
                model, args.test_csv, args.base_dir, "vit_lora", device, args.batch_size
            )
            acc = float(accuracy_score(y_true, y_pred))
            macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
            per_class_f1 = f1_score(y_true, y_pred, average=None, zero_division=0)
            vit_runs.append(
                {
                    **meta,
                    "test_accuracy": round(acc, 5),
                    "test_macro_f1": round(macro_f1, 5),
                    "y_true": y_true,
                    "y_pred": y_pred,
                    "per_class_f1": per_class_f1,
                }
            )
            print(
                f"[ViT-LoRA  | {meta['checkpoint']}] "
                f"Test Acc: {acc:.4f} | Test Macro-F1: {macro_f1:.4f}"
            )

        vit_model_lat, _ = load_checkpoint_model(vit_ckpts[0], "vit_lora", device)
        vit_latency = benchmark_single_image_latency(vit_model_lat, device)
        print("ViT-Tiny + LoRA single-image latency:", vit_latency)

        save_confusion_matrices(
            vit_runs[0]["y_true"],
            vit_runs[0]["y_pred"],
            class_names,
            "ViT_Tiny_LoRA",
            fig_dir,
        )

        # Pair each seed checkpoint (matched by seed if possible, else index order)
        n_pairs = min(len(resnet_runs), len(vit_runs))
        for i in range(n_pairs):
            r_run = resnet_runs[i]
            v_run = vit_runs[i]
            assert np.array_equal(r_run["y_true"], v_run["y_true"]), "Test label mismatch!"
            boot = paired_bootstrap_ci(
                y_true=r_run["y_true"],
                preds_vit=v_run["y_pred"],
                preds_res=r_run["y_pred"],
                n_bootstrap=args.n_bootstrap,
                seed=42 + i,
            )
            paired_bootstrap_results.append(
                {
                    "pair_index": i,
                    "resnet_ckpt": r_run["checkpoint"],
                    "vit_ckpt": v_run["checkpoint"],
                    **boot,
                }
            )

    # 3. Build Per-Class F1 Comparison Table (averaged across seeds)
    per_class_df = pd.DataFrame(
        {
            "label_id": range(len(class_names)),
            "class_name": class_names,
            "resnet18_mean_f1": np.mean([r["per_class_f1"] for r in resnet_runs], axis=0),
            "resnet18_std_f1": np.std([r["per_class_f1"] for r in resnet_runs], axis=0),
        }
    )
    if vit_runs:
        per_class_df["vit_lora_mean_f1"] = np.mean(
            [v["per_class_f1"] for v in vit_runs], axis=0
        )
        per_class_df["vit_lora_std_f1"] = np.std(
            [v["per_class_f1"] for v in vit_runs], axis=0
        )
        per_class_df["diff_vit_minus_resnet"] = (
            per_class_df["vit_lora_mean_f1"] - per_class_df["resnet18_mean_f1"]
        )

    per_class_csv_path = os.path.join(args.out_dir, "per_class_f1.csv")
    per_class_df.round(5).to_csv(per_class_csv_path, index=False)

    # 4. Aggregate Across-Seed Summary JSON
    def _summarize_runs(runs):
        accs = [r["test_accuracy"] for r in runs]
        f1s = [r["test_macro_f1"] for r in runs]
        clean_runs = [
            {k: v for k, v in r.items() if k not in {"y_true", "y_pred", "per_class_f1"}}
            for r in runs
        ]
        return {
            "num_seeds": len(runs),
            "mean_test_accuracy": round(float(np.mean(accs)), 5),
            "std_test_accuracy": round(float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0, 5),
            "mean_test_macro_f1": round(float(np.mean(f1s)), 5),
            "std_test_macro_f1": round(float(np.std(f1s, ddof=1)) if len(f1s) > 1 else 0.0, 5),
            "seed_runs": clean_runs,
        }

    report = {
        "device": gpu_name,
        "test_set_size": len(test_df),
        "resnet18": {
            **_summarize_runs(resnet_runs),
            "latency": resnet_latency,
        },
        "vit_tiny_lora": (
            {
                **_summarize_runs(vit_runs),
                "latency": vit_latency,
            }
            if vit_runs
            else None
        ),
        "paired_bootstrap_95ci": paired_bootstrap_results,
    }

    report_path = os.path.join(args.out_dir, "final_evaluation_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\nSaved evaluation report to: {report_path}")
    print(f"Saved per-class F1 table to: {per_class_csv_path}")
    print(f"Saved confusion matrices to: {fig_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Held-out Test Evaluation & Paired Bootstrap")
    parser.add_argument("--test_csv", type=str, default="splits/test.csv")
    parser.add_argument("--base_dir", type=str, required=True)
    parser.add_argument(
        "--resnet_glob",
        type=str,
        required=True,
        help="Glob pattern for ResNet-18 best checkpoints (e.g. '.../resnet18_lr0.0003_seed*_best.pt')",
    )
    parser.add_argument(
        "--vit_glob",
        type=str,
        default="",
        help="Glob pattern for ViT-Tiny LoRA best checkpoints (optional until Pramil's runs finish)",
    )
    parser.add_argument("--n_bootstrap", type=int, default=1000)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--out_dir", type=str, default="results")
    main(parser.parse_args())
