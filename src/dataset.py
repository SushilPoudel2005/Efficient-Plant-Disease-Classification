# src/dataset.py
# Dataset loading, perceptual deduplication, stratified 70/15/15 splitting, and transforms.

import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import imagehash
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

