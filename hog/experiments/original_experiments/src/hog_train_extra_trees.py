"""Refit the selected Extra Trees model and save it for later evaluation.

Uses the existing image-based split and recomputes the winning HOG features.
No test images are loaded, and earlier experiments are left unchanged.
"""

import json
from datetime import datetime
from pathlib import Path
from time import perf_counter

import cv2
import joblib
import numpy as np
import sklearn
from sklearn.ensemble import ExtraTreesClassifier


PROJECT_DIR = Path(__file__).resolve().parents[1]
DATASET_DIR = PROJECT_DIR / "data/hagrid-sample-30k-384p"
IMAGE_ROOT = DATASET_DIR / "hagrid_30k"
ANNOTATION_ROOT = DATASET_DIR / "ann_train_val"
SPLIT_PATH = PROJECT_DIR / "results/hog_svm_sweep/split_image_ids.json"
PARAMETERS_PATH = PROJECT_DIR / "results/hog_extra_trees_sweep/best_parameters.json"
MODEL_DIR = PROJECT_DIR / "results/trained_models"
HOG_SETTINGS = dict(window=64, cell=8, block=32, stride=8, bins=6)


def create_hog_descriptor():
    return cv2.HOGDescriptor(
        (HOG_SETTINGS["window"],) * 2,
        (HOG_SETTINGS["block"],) * 2,
        (HOG_SETTINGS["stride"],) * 2,
        (HOG_SETTINGS["cell"],) * 2,
        HOG_SETTINGS["bins"],
    )


def extract_hog_for_image(image_path, annotation, hog):
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    height, width = image.shape[:2]
    x, y, box_width, box_height = annotation["bboxes"][0]
    x1, y1 = round(x * width), round(y * height)
    x2, y2 = round((x + box_width) * width), round((y + box_height) * height)
    hand_crop = image[y1:y2, x1:x2]
    if hand_crop.size == 0:
        raise ValueError(f"Empty hand crop: {image_path}")
    hand_gray = cv2.cvtColor(hand_crop, cv2.COLOR_BGR2GRAY)
    hand_gray = cv2.resize(hand_gray, hog.winSize)
    return hog.compute(hand_gray).ravel()


def load_training_data():
    """Read training + validation images and compute HOG for the final fit."""
    split = json.loads(SPLIT_PATH.read_text())
    all_ids = split["train"] + split["validation"] + split["test"]
    if len(all_ids) != len(set(all_ids)):
        raise ValueError("Duplicate image IDs within or across partitions.")
    training_ids = split["train"] + split["validation"]
    hog = create_hog_descriptor()
    annotations = {}
    vectors, labels = [], []
    for index, image_id in enumerate(training_ids, start=1):
        class_name, filename = image_id.split("/")
        if class_name not in annotations:
            annotations[class_name] = json.loads(
                (ANNOTATION_ROOT / f"{class_name}.json").read_text())
        image_path = IMAGE_ROOT / f"train_val_{class_name}" / filename
        annotation = annotations[class_name][image_path.stem]
        vectors.append(extract_hog_for_image(image_path, annotation, hog))
        labels.append(class_name)
        if index % 1000 == 0 or index == len(training_ids):
            print(f"Computed HOG: {index}/{len(training_ids)} images", flush=True)
    return np.stack(vectors), np.asarray(labels), split


def train_and_save_model():
    print("Reading images and computing HOG features...", flush=True)
    extraction_started = perf_counter()
    x, y, split = load_training_data()
    extraction_seconds = perf_counter() - extraction_started
    parameters = json.loads(PARAMETERS_PATH.read_text())
    model = ExtraTreesClassifier(**parameters)
    print(f"Training selected Extra Trees on {len(y)} images; {x.shape[1]} HOG features.", flush=True)
    started = perf_counter()
    model.fit(x, y)
    metadata = {
        "hog_settings": HOG_SETTINGS,
        "model_parameters": parameters,
        "classes": model.classes_.tolist(),
        "feature_count": x.shape[1],
        "training_images": len(y),
        "training_seconds": perf_counter() - started,
        "sklearn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "split_type": "image-based; not subject-disjoint",
        "preprocessing": "first annotated bbox, rounded normalized coordinates, no margin; BGR to gray; cv2.resize default linear; OpenCV HOG defaults",
        "feature_source": "recomputed from original training and validation images",
        "feature_extraction_seconds": extraction_seconds,
        "opencv_version": cv2.__version__,
    }
    # A new folder on every run preserves previously saved models.
    output = MODEL_DIR / datetime.now().strftime("extra_trees_%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True, exist_ok=False)
    joblib.dump({"model": model, "metadata": metadata, "split_image_ids": split},
                output / "model.joblib", compress=3)
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2))
    (output / "split_image_ids.json").write_text(json.dumps(split, indent=2))
    print(f"Saved model and evaluation settings to: {output}")
    print("Test evaluation has not been run. Load model.joblib to reuse this fitted model.")


if __name__ == "__main__":
    train_and_save_model()
