"""PyTorch datasets for hand crops (training, degraded testing, and your real set)."""
import os
import sys

# Run from the repository root (e.g. python cnn/train.py); make the shared modules importable.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.append(ROOT)

import glob

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

from common import CLASSES, CROPS_DIR, IMAGENET_MEAN, IMAGENET_STD, REAL_DIR, row_to_info
from degrade import degrade, random_training_degradation

NORMALIZE = T.Normalize(IMAGENET_MEAN, IMAGENET_STD)


def train_transform(aug):
    steps = [
        T.RandomResizedCrop(224, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
        T.RandomHorizontalFlip(),
        T.RandomRotation(10),
        T.ColorJitter(0.2, 0.2, 0.2),
        T.ToTensor(),
        NORMALIZE,
    ]
    if aug == "erasing":
        steps.append(T.RandomErasing(p=0.5, scale=(0.05, 0.4), value="random"))
    return T.Compose(steps)


EVAL_TRANSFORM = T.Compose([T.ToTensor(), NORMALIZE])


class HandCrops(Dataset):
    """Hand crops listed in data/meta.csv.

    train=True : random augmentation (aug = none | erasing | objects | combined)
    train=False: a fixed test condition (kind, level, region), identical on every
                 run because each image gets its own fixed random seed.
    """

    def __init__(self, df, train=False, aug="none", kind="clean", level=0, region=None, seed=0):
        self.df = df.reset_index(drop=True)
        self.train, self.aug = train, aug
        self.kind, self.level, self.region, self.seed = kind, level, region, seed
        self.transform = train_transform(aug) if train else EVAL_TRANSFORM

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = Image.open(os.path.join(CROPS_DIR, row["path"])).convert("RGB")
        info = row_to_info(row)
        if self.train:
            if self.aug in ("objects", "combined"):
                rng = np.random.default_rng(int(torch.randint(0, 2**31 - 1, (1,))))
                img = random_training_degradation(img, info, rng, self.aug)
        else:
            rng = np.random.default_rng([self.seed, i])
            img = degrade(img, self.kind, self.level, info, rng, region=self.region)
        return self.transform(img), int(row["label_idx"])


class RealSet(Dataset):
    """Your own recorded images: data/real/<class>/*.jpg (already cropped)."""

    def __init__(self, root=REAL_DIR):
        self.items = []
        for c in CLASSES:
            for p in sorted(glob.glob(os.path.join(root, c, "*"))):
                if p.lower().endswith((".jpg", ".jpeg", ".png")):
                    self.items.append((p, CLASSES.index(c)))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, y = self.items[i]
        img = Image.open(p).convert("RGB").resize((224, 224), Image.BILINEAR)
        return EVAL_TRANSFORM(img), y
