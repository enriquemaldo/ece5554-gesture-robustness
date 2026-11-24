"""Shared settings and helpers used by every script."""
import json
import os
import random

import numpy as np

# ---------------------------------------------------------------------------
# Project settings (edit these if you want different classes or paths)
# ---------------------------------------------------------------------------
CLASSES = ["call", "dislike", "fist", "four", "like",
           "ok", "one", "palm", "peace", "rock"]
CROP_SIZE = 224          # every hand crop is stored as CROP_SIZE x CROP_SIZE
CROP_MARGIN = 0.15       # extra space around the hand box (15% each side)
DATA_DIR = "data"
CROPS_DIR = os.path.join(DATA_DIR, "crops")
META_CSV = os.path.join(DATA_DIR, "meta.csv")
OBJECTS_DIR = os.path.join(DATA_DIR, "objects")     # transparent PNG cutouts
REAL_DIR = os.path.join(DATA_DIR, "real")           # your recorded test set
RESULTS_DIR = "results"
CHECKPOINT_DIR = "checkpoints"

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def seed_everything(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def get_device():
    """Use an NVIDIA GPU, an Apple-silicon GPU, or the CPU, in that order."""
    import torch
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_meta(split=None):
    import pandas as pd
    df = pd.read_csv(META_CSV)
    if split is not None:
        df = df[df["split"] == split].reset_index(drop=True)
    return df


def row_to_info(row):
    """Hand box and landmarks (in crop pixel coordinates) for one meta row."""
    box = (row["hx"], row["hy"], row["hw"], row["hh"])
    lm = row.get("landmarks", "")
    landmarks = json.loads(lm) if isinstance(lm, str) and lm else None
    return {"box": box, "landmarks": landmarks, "label_name": row["label"]}
