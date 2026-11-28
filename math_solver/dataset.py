"""
v3 training dataset: MNIST digits (0-9), HASYv2 operators (+,-,/), synthetic
dots (*), and EMNIST variables (x,y). See math_solver/labels.py for why each
symbol is sourced the way it is.
"""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import datasets as tv_datasets

from math_solver.labels import EMNIST_VARIABLE_LABELS, OPERATOR_SYMBOL_IDS, TOKEN_TO_CLASS_INDEX

SYNTHETIC_CLASSES = ["*"]  # trained on generated shapes, not a real dataset -- see _make_synthetic_dot_seeds

ROOT = Path(__file__).resolve().parent.parent
HASY_DIR = ROOT / "data" / "hasyv2"
FOLD_DIR = HASY_DIR / "classification-task" / "fold-1"
MNIST_DIR = ROOT / "data" / "mnist"
EMNIST_DIR = ROOT / "data" / "emnist"

# HASYv2 gives each operator class only ~80-150 training samples, versus
# MNIST's ~6000 per digit -- left alone, that imbalance means the model
# barely learns the scarce classes ('+' had 81) and confuses them with
# whichever digit dominates. Oversample each such class up to this count
# (train split only) with light augmentation, not bare duplication, so it
# isn't just memorizing ~100 identical images. EMNIST's x/y already have
# ~2400-2800 samples, close enough to this target that they barely need it.
TARGET_SCARCE_CLASS_TRAIN_COUNT = 3000


def augment_crop(arr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Small rotation + translation + stroke-thickness jitter, white-bg/black-ink convention."""
    img = (arr * 255).astype(np.uint8)
    h, w = img.shape

    angle = rng.uniform(-8, 8)
    rot = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    img = cv2.warpAffine(img, rot, (w, h), borderValue=255)

    tx, ty = int(rng.integers(-2, 3)), int(rng.integers(-2, 3))
    shift = np.float32([[1, 0, tx], [0, 1, ty]])
    img = cv2.warpAffine(img, shift, (w, h), borderValue=255)

    if rng.random() < 0.6:
        ink = (img < 200).astype(np.uint8) * 255
        kernel = np.ones((2, 2), np.uint8)
        ink = cv2.dilate(ink, kernel) if rng.random() < 0.5 else cv2.erode(ink, kernel)
        img = np.where(ink > 0, 0, 255).astype(np.uint8)

    return img.astype(np.float32) / 255.0


def _make_synthetic_dot_seeds(n: int, rng: np.random.Generator) -> list:
    """
    '*' (multiplication) is trained on synthetic filled-circle 'dot' shapes
    instead of any real dataset -- HASYv2's \\times is a plain cross
    (indistinguishable from how people draw 'x'), and its \\cdot is noisy,
    inconsistent blobs. A clean dot is unambiguous and trivial to generate
    reliably; augment_crop() adds the size/position/thickness variety a
    handful of real samples would otherwise provide.

    Critical detail: crop_to_square_32() (common/image_utils.py) always
    scales a symbol's TIGHT ink bounding box to fill ~77% of the 32x32 frame
    (pad_ratio=0.15 on each side), regardless of how small that symbol was
    in the original drawing -- a tiny real dot therefore arrives at the CNN
    looking like a LARGE blob nearly filling the frame, not a small dot with
    lots of surrounding whitespace. Earlier seeds used a small radius (3-6px)
    in a mostly-empty 32x32 canvas, which doesn't match that real input
    distribution at all -- confirmed via real captured drawings, where the
    dot was consistently misclassified as something else. Generate seeds at
    the same ~77%-fill scale instead.
    """
    seeds = []
    for _ in range(n):
        img = np.full((32, 32), 255, dtype=np.uint8)
        r = int(rng.integers(10, 14))
        cx, cy = int(rng.integers(14, 19)), int(rng.integers(14, 19))
        cv2.circle(img, (cx, cy), r, 0, -1)
        seeds.append(img.astype(np.float32) / 255.0)
    return seeds


def _mnist_batch_to_hasy_convention(data: torch.Tensor) -> torch.Tensor:
    """
    MNIST is white-digit(255)-on-black(0), 28x28. HASYv2 (and our inference
    pipeline's to_cnn_crop) is white-background(255)/black-ink(0), 32x32.
    Flip polarity and resize the WHOLE batch at once (vectorized), not one
    image at a time -- a per-sample PIL resize in __getitem__ redone on
    every access, every epoch, is the difference between seconds and hours
    for 60k images.
    """
    imgs = (255 - data).float().unsqueeze(1) / 255.0  # (N,1,28,28)
    resized = torch.nn.functional.interpolate(imgs, size=(32, 32), mode="bilinear", align_corners=False)
    return resized.squeeze(1)  # (N,32,32), values 0..1


def _emnist_batch_to_hasy_convention(data: torch.Tensor) -> torch.Tensor:
    """
    EMNIST's raw tensors come out rotated/transposed relative to how the
    glyphs actually look (a well-known quirk of the dataset's byte layout) --
    confirmed empirically here by checking unambiguous shapes (uppercase 'Y'
    only looks like a 'Y' after rot90(k=3)). Otherwise the same white-digit/
    black-bg -> white-bg/black-ink conversion and resize as MNIST.
    """
    rotated = torch.rot90(data, k=3, dims=(1, 2))
    imgs = (255 - rotated).float().unsqueeze(1) / 255.0
    resized = torch.nn.functional.interpolate(imgs, size=(32, 32), mode="bilinear", align_corners=False)
    return resized.squeeze(1)


class MathV1Dataset(Dataset):
    def __init__(self, split: str):
        assert split in ("train", "test")
        mnist = tv_datasets.MNIST(root=str(MNIST_DIR), train=(split == "train"), download=True)
        self.mnist_tensors = _mnist_batch_to_hasy_convention(mnist.data)  # precomputed once
        self.mnist_labels = mnist.targets

        # --- HASYv2: operators only (+, -, /) ---
        df = pd.read_csv(FOLD_DIR / f"{split}.csv")
        hasy_df = df[df["symbol_id"].isin(OPERATOR_SYMBOL_IDS.keys())].reset_index(drop=True)
        extra_tensors, extra_labels = [], []
        for _, row in hasy_df.iterrows():
            img_path = (FOLD_DIR / row["path"]).resolve()
            arr = np.asarray(Image.open(img_path).convert("L"), dtype=np.float32) / 255.0
            extra_tensors.append(torch.from_numpy(arr))
            extra_labels.append(TOKEN_TO_CLASS_INDEX[OPERATOR_SYMBOL_IDS[int(row["symbol_id"])]])
        self.extra_tensors = torch.stack(extra_tensors) if extra_tensors else torch.empty(0, 32, 32)
        self.extra_labels = torch.tensor(extra_labels, dtype=torch.long)

        # --- EMNIST: variables x, y ---
        emnist = tv_datasets.EMNIST(root=str(EMNIST_DIR), split="byclass",
                                     train=(split == "train"), download=True)
        emnist_targets = emnist.targets
        mask = torch.zeros_like(emnist_targets, dtype=torch.bool)
        for label_idx in EMNIST_VARIABLE_LABELS:
            mask |= emnist_targets == label_idx
        emnist_data = emnist.data[mask]
        emnist_raw_labels = emnist_targets[mask]
        if len(emnist_data) > 0:
            emnist_tensors = _emnist_batch_to_hasy_convention(emnist_data)
            emnist_labels = torch.tensor(
                [TOKEN_TO_CLASS_INDEX[EMNIST_VARIABLE_LABELS[int(t)]] for t in emnist_raw_labels],
                dtype=torch.long,
            )
            self.extra_tensors = torch.cat([self.extra_tensors, emnist_tensors])
            self.extra_labels = torch.cat([self.extra_labels, emnist_labels])

        # --- synthetic: multiplication dots ---
        # distinct seeds for train vs test so test isn't literally evaluating
        # on (unaugmented copies of) the train seeds it's meant to hold out from
        seed_rng = np.random.default_rng(7 if split == "train" else 70)
        n_seeds = 20 if split == "train" else 10
        for token in SYNTHETIC_CLASSES:
            seeds = _make_synthetic_dot_seeds(n_seeds, seed_rng)
            seed_tensors = torch.stack([torch.from_numpy(s) for s in seeds])
            seed_labels = torch.full((len(seeds),), TOKEN_TO_CLASS_INDEX[token], dtype=torch.long)
            self.extra_tensors = torch.cat([self.extra_tensors, seed_tensors])
            self.extra_labels = torch.cat([self.extra_labels, seed_labels])

        if split == "train" and len(self.extra_labels) > 0:
            self._oversample_scarce_classes()

    def _oversample_scarce_classes(self):
        rng = np.random.default_rng(42)
        balanced_tensors, balanced_labels = [self.extra_tensors], [self.extra_labels]
        for lbl in torch.unique(self.extra_labels).tolist():
            originals = self.extra_tensors[self.extra_labels == lbl]
            n_needed = TARGET_SCARCE_CLASS_TRAIN_COUNT - originals.shape[0]
            if n_needed <= 0:
                continue
            idxs = rng.integers(0, originals.shape[0], size=n_needed)
            aug = np.stack([augment_crop(originals[i].numpy(), rng) for i in idxs])
            balanced_tensors.append(torch.from_numpy(aug).float())
            balanced_labels.append(torch.full((n_needed,), lbl, dtype=torch.long))
        self.extra_tensors = torch.cat(balanced_tensors)
        self.extra_labels = torch.cat(balanced_labels)

    def __len__(self):
        return len(self.mnist_labels) + len(self.extra_labels)

    def __getitem__(self, idx):
        if idx < len(self.mnist_labels):
            return self.mnist_tensors[idx].unsqueeze(0), int(self.mnist_labels[idx])
        j = idx - len(self.mnist_labels)
        return self.extra_tensors[j].unsqueeze(0), int(self.extra_labels[j])


if __name__ == "__main__":
    train_ds = MathV1Dataset("train")
    test_ds = MathV1Dataset("test")
    print(f"train: {len(train_ds)} samples, test: {len(test_ds)} samples")
    x, y = train_ds[0]
    print("sample tensor shape:", x.shape, "label idx:", y)
