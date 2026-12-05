"""Shared-crop HOG features for the traditional classifier."""
import csv
import importlib.util
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common import CLASSES, CROP_SIZE, CROPS_DIR, META_CSV, row_to_info

# Load the shared code separately so HOG can locate cutouts from any folder
# without changing the working directory or another method's object cache.
spec = importlib.util.spec_from_file_location("hog_degrade", ROOT / "degrade.py")
degradations = importlib.util.module_from_spec(spec)
spec.loader.exec_module(degradations)
degradations.OBJECTS_DIR = ROOT / degradations.OBJECTS_DIR
degrade = degradations.degrade
test_conditions = degradations.test_conditions

MODEL_NAME = "hog_gbt"
MODEL_PATH = ROOT / "hog" / "hog_gbt.joblib"
HOG_SETTINGS = dict(window=96, cell=8, block=24, stride=8, bins=12)
MODEL_SETTINGS = dict(
    max_iter=200,
    learning_rate=0.1,
    max_leaf_nodes=15,
    l2_regularization=0.0,
    max_features=1.0,
    early_stopping=True,
    validation_fraction=0.1,
    random_state=42,
    min_samples_leaf=20,
)


def shared_rows(split):
    """Retain the shared manifest's row order, including the test seed index."""
    with (ROOT / META_CSV).open(newline="") as file:
        return [row for row in csv.DictReader(file) if row["split"] == split]


def create_hog():
    settings = HOG_SETTINGS
    return cv2.HOGDescriptor(
        (settings["window"],) * 2,
        (settings["block"],) * 2,
        (settings["stride"],) * 2,
        (settings["cell"],) * 2,
        settings["bins"],
    )


def hog_feature(image, hog):
    gray = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2GRAY)
    resized = cv2.resize(gray, hog.winSize)
    return hog.compute(resized).ravel()


def load_crops(rows):
    crops = []
    for row in rows:
        path = ROOT / CROPS_DIR / row["path"]
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Run prepare_data.py first.")
        with Image.open(path) as src:
            image = src.convert("RGB")
        if image.size != (CROP_SIZE, CROP_SIZE):
            raise ValueError(f"Unexpected shared crop size: {path}")
        crops.append(image)
    return crops


def extract_features(rows, crops, kind="clean", level=0, region=None):
    """Apply the same shared degradation and seed as the CNN evaluation."""
    hog = create_hog()
    features = np.empty((len(rows), hog.getDescriptorSize()), dtype=np.float32)
    for index, (row, image) in enumerate(zip(rows, crops)):
        hand_box = {key: float(row[key]) for key in ("hx", "hy", "hw", "hh")}
        info = row_to_info({**row, **hand_box})
        # Keep the same per-image random seed as the other group methods.
        rng = np.random.default_rng([0, index])
        degraded = degrade(image, kind, level, info, rng, region=region)
        features[index] = hog_feature(degraded, hog)
    labels = np.array([int(row["label_idx"]) for row in rows])
    return features, labels


def conditions(regions=False):
    if regions:
        return [(kind, level, region) for kind in ("occlusion_rect", "occlusion_object")
                for level in (0.25, 0.40) for region in ("fingers", "palm")]
    return [(kind, level, None) for kind, level in test_conditions()]
