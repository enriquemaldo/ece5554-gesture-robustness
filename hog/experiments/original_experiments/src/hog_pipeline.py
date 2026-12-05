"""Small, configurable HaGRID HOG feature-extraction pilot."""

import json
import random
from pathlib import Path

import cv2
import numpy as np
from sklearn.metrics import classification_report
from sklearn.svm import LinearSVC


# Pilot defaults only: confirm the classes and split with the group before
# using these settings for a shared evaluation.
CLASS_NAMES = (
    "call",
    "dislike",
    "fist",
    "four",
    "like",
    "mute",
    "ok",
    "one",
    "palm",
    "peace",
    "peace_inverted",
    "rock",
    "stop",
    "stop_inverted",
    "three",
    "three2",
    "two_up",
    "two_up_inverted",
)
TEST_FRACTION = 0.20
RANDOM_SEED = 42
MAX_IMAGES_PER_CLASS = None  # Use every available image in each gesture class.

HOG_WINDOW_SIZE = (64, 64)
HOG_BLOCK_SIZE = (16, 16)
HOG_BLOCK_STRIDE = (8, 8)
HOG_CELL_SIZE = (8, 8)
HOG_ORIENTATION_BINS = 9

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATASET_DIR = PROJECT_DIR / "data" / "hagrid-sample-30k-384p"
IMAGE_ROOT = DATASET_DIR / "hagrid_30k"
ANNOTATION_ROOT = DATASET_DIR / "ann_train_val"
OUTPUT_PATH = PROJECT_DIR / "results" / "hog_pilot_features.npz"


def load_annotations(class_name):
    """Load the annotation dictionary for one gesture class."""
    annotation_path = ANNOTATION_ROOT / f"{class_name}.json"
    with annotation_path.open() as file:
        return json.load(file)


def list_class_images(class_name):
    """Return image paths for one gesture class in a stable order."""
    image_dir = IMAGE_ROOT / f"train_val_{class_name}"
    if not image_dir.is_dir():
        raise FileNotFoundError(f"No image folder found for class: {class_name}")
    return sorted(image_dir.glob("*.jpg"))


def split_image_paths(class_names, test_fraction, random_seed, max_per_class=None):
    """Make a repeatable, per-class train/test split before feature extraction."""
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1")

    rng = random.Random(random_seed)
    train_samples = []
    test_samples = []

    for class_name in class_names:
        paths = list_class_images(class_name)
        rng.shuffle(paths)
        if max_per_class is not None:
            paths = paths[:max_per_class]
        if len(paths) < 2:
            raise ValueError(f"Need at least two images for class: {class_name}")

        test_count = max(1, round(len(paths) * test_fraction))
        test_count = min(test_count, len(paths) - 1)
        test_samples.extend((class_name, path) for path in paths[:test_count])
        train_samples.extend((class_name, path) for path in paths[test_count:])

    return train_samples, test_samples


def create_hog_descriptor():
    """Create the OpenCV HOG descriptor used for every image."""
    return cv2.HOGDescriptor(
        HOG_WINDOW_SIZE,
        HOG_BLOCK_SIZE,
        HOG_BLOCK_STRIDE,
        HOG_CELL_SIZE,
        HOG_ORIENTATION_BINS,
    )


def extract_hog_for_image(image_path, class_name, annotations, hog):
    """Read one image, crop its annotated hand, and return its HOG vector."""
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    annotation = annotations[image_path.stem]
    image_height, image_width = image.shape[:2]

    # HaGRID bounding boxes are normalized [x, y, width, height] values.
    x, y, box_width, box_height = annotation["bboxes"][0]
    x1 = round(x * image_width)
    y1 = round(y * image_height)
    x2 = round((x + box_width) * image_width)
    y2 = round((y + box_height) * image_height)
    hand_crop = image[y1:y2, x1:x2]
    if hand_crop.size == 0:
        raise ValueError(f"Empty hand crop for image: {image_path}")

    hand_gray = cv2.cvtColor(hand_crop, cv2.COLOR_BGR2GRAY)
    hand_gray = cv2.resize(hand_gray, HOG_WINDOW_SIZE)
    features = hog.compute(hand_gray).ravel()
    image_id = f"{class_name}/{image_path.name}"
    return image_id, class_name, features


def extract_split(samples, annotations_by_class, hog):
    """Extract vectors and labels for a list of (class_name, image_path)."""
    image_ids = []
    labels = []
    feature_vectors = []

    for class_name, image_path in samples:
        image_id, label, features = extract_hog_for_image(
            image_path,
            class_name,
            annotations_by_class[class_name],
            hog,
        )
        image_ids.append(image_id)
        labels.append(label)
        feature_vectors.append(features)

    return np.stack(feature_vectors), np.asarray(labels), np.asarray(image_ids)


def build_feature_splits():
    """Build train/test HOG matrices for the configured pilot classes."""
    train_samples, test_samples = split_image_paths(
        CLASS_NAMES,
        TEST_FRACTION,
        RANDOM_SEED,
        MAX_IMAGES_PER_CLASS,
    )
    annotations_by_class = {
        class_name: load_annotations(class_name) for class_name in CLASS_NAMES
    }
    hog = create_hog_descriptor()

    x_train, y_train, train_image_ids = extract_split(
        train_samples, annotations_by_class, hog
    )
    x_test, y_test, test_image_ids = extract_split(
        test_samples, annotations_by_class, hog
    )
    return x_train, y_train, train_image_ids, x_test, y_test, test_image_ids


def save_feature_splits():
    """Extract the configured sample and save vectors, labels, and image IDs."""
    x_train, y_train, train_ids, x_test, y_test, test_ids = build_feature_splits()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUTPUT_PATH,
        x_train=x_train,
        y_train=y_train,
        train_image_ids=train_ids,
        x_test=x_test,
        y_test=y_test,
        test_image_ids=test_ids,
    )
    print(f"Training features: {x_train.shape}")
    print(f"Test features: {x_test.shape}")
    print(f"Saved to: {OUTPUT_PATH}")


def train_and_evaluate_svm():
    """Train a linear SVM from the saved HOG arrays and report test accuracy."""
    with np.load(OUTPUT_PATH) as features:
        # X contains one HOG feature vector per row; y contains that row's class.
        x_train = features["x_train"]
        y_train = features["y_train"]
        x_test = features["x_test"]
        y_test = features["y_test"]

    model = LinearSVC(random_state=RANDOM_SEED, max_iter=10_000)
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    accuracy = model.score(x_test, y_test)
    print(f"Test accuracy: {accuracy:.1%}")
    print("\nPer-class results:")
    print(
        classification_report(
            y_test,
            predictions,
            labels=CLASS_NAMES,
            target_names=CLASS_NAMES,
            zero_division=0,
            digits=3,
        )
    )


if __name__ == "__main__":
    save_feature_splits()
    train_and_evaluate_svm()
