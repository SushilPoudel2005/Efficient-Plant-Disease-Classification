# src/dataset.py
# Dataset loading, perceptual deduplication, stratified 70/15/15 splitting, and transforms.

import hashlib
import os
from pathlib import Path

import imagehash
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm


VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
EXCLUDED_CLASSES = {"Background_without_leaves"}


def collect_raw_images(raw_dir: str) -> pd.DataFrame:
    """
    Scan raw dataset directory, exclude background class, and return a DataFrame
    with filepath, class_name, and label_id (0..37).
    """
    raw_path = Path(raw_dir)
    class_dirs = sorted(
        [
            d for d in raw_path.iterdir()
            if d.is_dir() and d.name not in EXCLUDED_CLASSES
        ]
    )

    class_to_idx = {d.name: idx for idx, d in enumerate(class_dirs)}
    records = []

    for class_dir in class_dirs:
        for img_path in sorted(class_dir.rglob("*")):
            if img_path.suffix.lower() in VALID_EXTENSIONS:
                records.append(
                    {
                        "filepath": str(img_path),
                        "class_name": class_dir.name,
                        "label_id": class_to_idx[class_dir.name],
                    }
                )

    df = pd.DataFrame(records)
    print(f"Found {len(df)} images across {len(class_dirs)} classes.")
    return df


def _sha256_file(filepath: str) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def deduplicate_images(df: pd.DataFrame, hash_threshold: int = 5) -> pd.DataFrame:
    """
    Assign a shared `cluster_id` to exact (SHA256) and perceptual (pHash)
    duplicate images so they stay together during train/val/test splitting.
    """
    n = len(df)
    uf = UnionFind(n)

    sha_list = []
    phash_bits = np.zeros((n, 64), dtype=np.uint8)

    for i, filepath in enumerate(tqdm(df["filepath"], desc="Hashing images")):
        sha_list.append(_sha256_file(filepath))
        with Image.open(filepath) as img:
            ph = imagehash.phash(img.convert("RGB"))  # 8x8 = 64 bits
            phash_bits[i] = ph.hash.flatten().astype(np.uint8)

    df = df.copy()
    df["sha256"] = sha_list

    # 1. Merge exact byte-for-byte duplicates
    seen_sha = {}
    for idx, sha in enumerate(sha_list):
        if sha in seen_sha:
            uf.union(idx, seen_sha[sha])
        else:
            seen_sha[sha] = idx

    # 2. Merge perceptual near-duplicates within each class (fast vectorized Hamming distance)
    for _, group in tqdm(df.groupby("label_id"), desc="Clustering near-duplicates"):
        idxs = group.index.to_numpy()
        bits = phash_bits[idxs]  # shape: (M, 64)
        m = len(idxs)
        for i in range(m):
            if i + 1 >= m:
                break
            # Hamming distance from image i to all subsequent images in the same class
            dists = np.count_nonzero(bits[i + 1 :] != bits[i], axis=1)
            matches = np.where(dists <= hash_threshold)[0]
            for offset in matches:
                uf.union(int(idxs[i]), int(idxs[i + 1 + offset]))

    # Assign clean 0..K-1 cluster IDs
    roots = [uf.find(i) for i in range(n)]
    unique_roots = {r: cid for cid, r in enumerate(sorted(set(roots)))}
    df["cluster_id"] = [unique_roots[r] for r in roots]

    num_clusters = df["cluster_id"].nunique()
    print(
        f"Grouped {n} images into {num_clusters} unique clusters "
        f"({n - num_clusters} duplicate/near-duplicate links found)."
    )
    return df


def create_splits(
    df: pd.DataFrame,
    out_dir: str,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Create a stratified 70% train / 15% val / 15% test split grouped by `cluster_id`
    so exact and perceptual duplicates never leak across partitions.
    """
    os.makedirs(out_dir, exist_ok=True)

    # 1. Split 70% train vs 30% temp (val + test) using 10-fold StratifiedGroupKFold (7 folds = 70%)
    sgkf_outer = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=seed)
    train_idx_parts, temp_idx_parts = [], []

    for fold, (_, fold_idx) in enumerate(
        sgkf_outer.split(df, y=df["label_id"], groups=df["cluster_id"])
    ):
        if fold < 7:
            train_idx_parts.append(fold_idx)
        else:
            temp_idx_parts.append(fold_idx)

    train_df = df.iloc[np.concatenate(train_idx_parts)].reset_index(drop=True)
    temp_df = df.iloc[np.concatenate(temp_idx_parts)].reset_index(drop=True)

    # 2. Split the 30% temp evenly in half -> 15% val and 15% test
    sgkf_inner = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=seed)
    val_idx, test_idx = next(
        sgkf_inner.split(temp_df, y=temp_df["label_id"], groups=temp_df["cluster_id"])
    )

    val_df = temp_df.iloc[val_idx].reset_index(drop=True)
    test_df = temp_df.iloc[test_idx].reset_index(drop=True)

    # 3. Leakage sanity check: verify zero shared cluster_ids across splits
    train_clusters = set(train_df["cluster_id"])
    val_clusters = set(val_df["cluster_id"])
    test_clusters = set(test_df["cluster_id"])
    assert train_clusters.isdisjoint(val_clusters), "Leakage between train and val!"
    assert train_clusters.isdisjoint(test_clusters), "Leakage between train and test!"
    assert val_clusters.isdisjoint(test_clusters), "Leakage between val and test!"

    # 4. Save manifests
    train_df.to_csv(os.path.join(out_dir, "train.csv"), index=False)
    val_df.to_csv(os.path.join(out_dir, "val.csv"), index=False)
    test_df.to_csv(os.path.join(out_dir, "test.csv"), index=False)

    total = len(df)
    print(
        f"Splits saved to {out_dir} (zero cluster leakage verified):\n"
        f"  Train: {len(train_df)} ({len(train_df)/total:.1%})\n"
        f"  Val:   {len(val_df)} ({len(val_df)/total:.1%})\n"
        f"  Test:  {len(test_df)} ({len(test_df)/total:.1%})"
    )
    return train_df, val_df, test_df


def get_transforms(model_type: str = "resnet18", is_train: bool = True):
    """
    Return 224x224 transforms with identical training augmentations
    and model-specific ImageNet normalization:
      - ResNet-18: mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)
      - ViT-Tiny (timm default): mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)
    """
    model_type = model_type.lower()
    if "vit" in model_type:
        mean, std = (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)
    else:
        mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

    if is_train:
        return transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.RandomRotation(degrees=15),
                transforms.ColorJitter(
                    brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05
                ),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


class PlantDiseaseDataset(Dataset):
    """PyTorch Dataset backed by a split CSV manifest and a root image directory."""

    def __init__(self, csv_path: str, base_dir: str, transform=None):
        self.df = pd.read_csv(csv_path)
        self.base_dir = base_dir
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        if "rel_path" in self.df.columns and self.base_dir:
            img_path = os.path.join(self.base_dir, row["rel_path"])
        else:
            img_path = row["filepath"]

        with Image.open(img_path) as img:
            image = img.convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        label = int(row["label_id"])
        return image, label


def build_dataloaders(
    split_dir: str,
    base_dir: str,
    model_type: str = "resnet18",
    batch_size: int = 64,
    num_workers: int = 2,
    seed: int = 42,
):
    """Create reproducible train, val, and test DataLoaders for either architecture."""
    g = torch.Generator()
    g.manual_seed(seed)

    train_ds = PlantDiseaseDataset(
        os.path.join(split_dir, "train.csv"),
        base_dir=base_dir,
        transform=get_transforms(model_type=model_type, is_train=True),
    )
    val_ds = PlantDiseaseDataset(
        os.path.join(split_dir, "val.csv"),
        base_dir=base_dir,
        transform=get_transforms(model_type=model_type, is_train=False),
    )
    test_ds = PlantDiseaseDataset(
        os.path.join(split_dir, "test.csv"),
        base_dir=base_dir,
        transform=get_transforms(model_type=model_type, is_train=False),
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        generator=g,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    return train_loader, val_loader, test_loader

