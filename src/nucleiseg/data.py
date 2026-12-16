"""Data loading, normalisation, splitting and the training Dataset.

Dataset: DSB2018 subset (stage1_train of the 2018 Data Science Bowl, BBBC038),
as redistributed by the StarDist authors: 447 train + 50 test fluorescence images,
every nucleus has its own integer label in the mask (instance annotation).
We derive the *semantic* mask  (label > 0)  for U-Net and keep the instance
labels for counting experiments.
"""
from __future__ import annotations

import glob
import os
from pathlib import Path

import cv2
import numpy as np
from skimage import io

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "dsb2018"
CACHE = ROOT / "data" / "cache"

P_LO, P_HI = 1.0, 99.8          # percentile normalisation (same in training and in the web app)


# ----------------------------------------------------------------------------- loading
def load_split(split: str) -> list[dict]:
    """Return a list of dicts {name, image(uint8 HxW), labels(int32 HxW), mask(uint8 HxW)}."""
    cache = CACHE / f"{split}.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        return list(z["items"])
    files = sorted(glob.glob(str(RAW / split / "images" / "*.tif")))
    if not files:
        raise FileNotFoundError(f"No images in {RAW / split}. Run  python scripts/download_data.py")
    items = []
    for f in files:
        img = io.imread(f)
        if img.ndim == 3:                       # safety: collapse colour to luminance
            img = cv2.cvtColor(img[..., :3], cv2.COLOR_RGB2GRAY)
        lab = io.imread(f.replace("images", "masks")).astype(np.int32)
        items.append(dict(name=os.path.basename(f)[:-4], image=img.astype(np.uint8),
                          labels=lab, mask=(lab > 0).astype(np.uint8)))
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, items=np.array(items, dtype=object))
    return items


def normalize(img: np.ndarray, lo_p: float = P_LO, hi_p: float = P_HI) -> np.ndarray:
    """Robust per-image contrast stretch to [0, 1].

    The raw images are very dark (median grey level ~12/255) and the brightness differs a lot
    between images, so a global /255 would be a bad choice. Percentile stretching removes this.
    """
    x = img.astype(np.float32)
    lo, hi = np.percentile(x, [lo_p, hi_p])
    return np.clip((x - lo) / max(hi - lo, 1e-3), 0.0, 1.0).astype(np.float32)


def pad_to_multiple(x: np.ndarray, m: int = 16) -> tuple[np.ndarray, tuple[int, int]]:
    """Reflect-pad (H, W) up to a multiple of m (needed by the 4 pooling layers). Returns (padded, (H, W))."""
    h, w = x.shape[:2]
    ph, pw = (-h) % m, (-w) % m
    if ph or pw:
        x = np.pad(x, ((0, ph), (0, pw)), mode="reflect")
    return x, (h, w)


# ----------------------------------------------------------------------------- splits
def size_group(shape: tuple[int, int]) -> str:
    return f"{shape[0]}x{shape[1]}"


def make_splits(items: list[dict], val_frac: float = 0.15, seed: int = 42) -> tuple[list[int], list[int]]:
    """Stratified (by image size = acquisition set) random train/val split of the 447 training images."""
    rng = np.random.RandomState(seed)
    groups: dict[str, list[int]] = {}
    for i, it in enumerate(items):
        groups.setdefault(size_group(it["image"].shape), []).append(i)
    tr, va = [], []
    for g, idx in sorted(groups.items()):
        idx = list(rng.permutation(idx))
        n_val = max(1, int(round(len(idx) * val_frac))) if len(idx) >= 4 else 0
        va += idx[:n_val]
        tr += idx[n_val:]
    return sorted(tr), sorted(va)


# ----------------------------------------------------------------------------- training dataset
class CropDataset:
    """Random-crop + augmentation dataset (works with torch DataLoader; returns float32 tensors)."""

    def __init__(self, items: list[dict], indices: list[int], crop: int = 128,
                 samples_per_image: int = 2, augment: bool = True, seed: int = 0):
        self.items, self.indices, self.crop = items, indices, crop
        self.spi, self.augment = samples_per_image, augment
        self.norm = {i: normalize(items[i]["image"]) for i in indices}
        self.rng = np.random.RandomState(seed)

    def __len__(self):
        return len(self.indices) * self.spi

    def __getitem__(self, k):
        import torch
        i = self.indices[k % len(self.indices)]
        x, y = self.norm[i], self.items[i]["mask"]
        r = self.rng
        c = self.crop
        if self.augment:
            s = float(np.exp(r.uniform(np.log(0.75), np.log(1.33))))       # random zoom
            cs = int(min(round(c * s), min(x.shape)))
        else:
            cs = min(c, *x.shape)
        top = r.randint(0, x.shape[0] - cs + 1)
        left = r.randint(0, x.shape[1] - cs + 1)
        xc, yc = x[top:top + cs, left:left + cs], y[top:top + cs, left:left + cs]
        if cs != c:
            xc = cv2.resize(xc, (c, c), interpolation=cv2.INTER_LINEAR)
            yc = cv2.resize(yc, (c, c), interpolation=cv2.INTER_NEAREST)
        if self.augment:
            if r.rand() < 0.5:
                xc, yc = xc[:, ::-1], yc[:, ::-1]
            if r.rand() < 0.5:
                xc, yc = xc[::-1], yc[::-1]
            kk = r.randint(4)
            xc, yc = np.rot90(xc, kk), np.rot90(yc, kk)
            xc = xc ** float(np.exp(r.uniform(np.log(0.7), np.log(1.5))))   # gamma
            xc = xc * r.uniform(0.85, 1.15) + r.uniform(-0.05, 0.05)       # contrast / brightness
            xc = xc + r.normal(0, r.uniform(0, 0.03), xc.shape)            # sensor noise
            xc = np.clip(xc, 0, 1)
        xt = torch.from_numpy(np.ascontiguousarray(xc, dtype=np.float32))[None]
        yt = torch.from_numpy(np.ascontiguousarray(yc, dtype=np.float32))[None]
        return xt, yt
