"""Standalone copy of the HOG pipeline with a descriptor sweep and SVM comparison."""

import csv
import json
import random
from pathlib import Path
from itertools import product
from time import perf_counter

import cv2
import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC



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

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATASET_DIR = PROJECT_DIR / "data" / "hagrid-sample-30k-384p"
IMAGE_ROOT = DATASET_DIR / "hagrid_30k"
ANNOTATION_ROOT = DATASET_DIR / "ann_train_val"


WINDOW_SIZES = [32, 64, 96, 128]
CELL_SIZES = [4, 8, 16, 32]
BLOCK_SIZES_IN_CELLS = [2, 3, 4]
STRIDES_IN_CELLS = [1, 2]
ORIENTATION_BINS = [6, 9, 12, 18]
VALIDATION_FRACTION = 0.20  # Fraction of the original training pool.
OUTPUT_DIR = PROJECT_DIR / "results" / "hog_svm_sweep"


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


def valid_hog_settings(settings):
    """Check square-window geometry before constructing an OpenCV descriptor."""
    if any(not isinstance(value, int) or value <= 0 for value in settings.values()):
        return False
    window = settings["window"]
    cell = settings["cell"]
    block = settings["block"]
    stride = settings["stride"]
    return (
        window >= block
        and block % cell == 0
        and stride % cell == 0
        and (window - block) % stride == 0
    )


def generate_hog_settings():
    for window, cell, block_cells, stride_cells, bins in product(
        WINDOW_SIZES, CELL_SIZES, BLOCK_SIZES_IN_CELLS, STRIDES_IN_CELLS,
        ORIENTATION_BINS
    ):
        settings = dict(
            window=window, cell=cell, block=block_cells * cell,
            stride=stride_cells * cell, bins=bins,
        )
        # A window containing just one block has no movement: skip duplicate strides.
        if window == settings["block"] and stride_cells != STRIDES_IN_CELLS[0]:
            continue
        if valid_hog_settings(settings):
            yield settings


def create_hog_descriptor(settings):
    """Create a descriptor for this run's window, cells, blocks, stride, and bins."""
    return cv2.HOGDescriptor(
        (settings["window"],) * 2,
        (settings["block"],) * 2,
        (settings["stride"],) * 2,
        (settings["cell"],) * 2,
        settings["bins"],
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
    hand_gray = cv2.resize(hand_gray, hog.winSize)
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


def build_feature_splits(settings, train_samples, validation_samples, annotations):
    hog = create_hog_descriptor(settings)
    training = extract_split(train_samples, annotations, hog)
    validation = extract_split(validation_samples, annotations, hog)
    return training, validation


def save_feature_splits(training, validation, settings, output_path):
    x_train, y_train, train_ids = training
    x_validation, y_validation, validation_ids = validation
    np.savez_compressed(
        output_path,
        x_train=x_train, y_train=y_train, train_image_ids=train_ids,
        x_validation=x_validation, y_validation=y_validation,
        validation_image_ids=validation_ids,
        settings_json=json.dumps(settings),
    )


def train_and_evaluate_svm(training, validation):
    x_train, y_train, _ = training
    x_validation, y_validation, _ = validation
    model = LinearSVC(C=1.0, random_state=RANDOM_SEED, max_iter=10_000)
    model.fit(x_train, y_train)
    predictions = model.predict(x_validation)
    return {
        "validation_accuracy": accuracy_score(y_validation, predictions),
        "iterations": int(model.n_iter_),
    }


def configuration_key(settings):
    return tuple(int(settings[key]) for key in ("window", "cell", "block", "stride", "bins"))


def load_results(path):
    if not path.exists():
        return []
    with path.open(newline="") as file:
        return [
            {key: float(value) if key in ("validation_accuracy", "seconds") else int(value)
             for key, value in row.items()}
            for row in csv.DictReader(file)
        ]


def save_results(results, path):
    # Replace the score file only after the new copy has finished writing.
    temporary_path = path.with_suffix(".tmp")
    with temporary_path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    temporary_path.replace(path)


def solver_size_reason(settings, sample_count):
    feature_count = create_hog_descriptor(settings).getDescriptorSize()
    # Installed liblinear uses int32 for nonzero entries, including two extra
    # nodes per row (bias and terminator). Use the dense upper bound before
    # allocating features. This conservatively skips some sparse matrices too.
    entries = sample_count * (feature_count + 2)
    if entries > np.iinfo(np.int32).max:
        return f"dense size {entries:,} exceeds liblinear's int32 entry limit"
    return None


def run_sweep():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    # Split once, before cycling. The original 20% test partition is reserved.
    training_pool, test_samples = split_image_paths(
        CLASS_NAMES, TEST_FRACTION,
        RANDOM_SEED, MAX_IMAGES_PER_CLASS,
    )
    train_samples, validation_samples = train_test_split(
        training_pool, test_size=VALIDATION_FRACTION,
        random_state=RANDOM_SEED,
        stratify=[class_name for class_name, path in training_pool],
    )
    manifest = {
        name: [f"{class_name}/{path.name}" for class_name, path in samples]
        for name, samples in (
            ("train", train_samples), ("validation", validation_samples),
            ("test", test_samples),
        )
    }
    manifest_path = OUTPUT_DIR / "split_image_ids.json"
    scores_path = OUTPUT_DIR / "scores.csv"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != manifest:
            raise ValueError("Saved image split differs. Use a new OUTPUT_DIR for this experiment.")
    elif scores_path.exists():
        raise ValueError("Cannot resume scores without their saved image split. Use a new OUTPUT_DIR.")
    else:
        manifest_path.write_text(json.dumps(manifest, indent=2))
    annotations = {
        name: load_annotations(name) for name in CLASS_NAMES
    }
    settings_list = list(generate_hog_settings())
    print(f"{len(settings_list)} configurations; {len(train_samples)} training, "
          f"{len(validation_samples)} validation, {len(test_samples)} reserved test images.", flush=True)
    results = load_results(scores_path)
    completed = {configuration_key(row) for row in results}
    if not completed.issubset({configuration_key(settings) for settings in settings_list}):
        raise ValueError("Saved scores use a different grid. Use a new OUTPUT_DIR.")
    print(f"Resuming with {len(completed)} completed configurations.", flush=True)
    skipped = []
    for index, settings in enumerate(settings_list, start=1):
        if configuration_key(settings) in completed:
            continue
        print(f"Configuration {index}/{len(settings_list)}: {settings}", flush=True)
        reason = solver_size_reason(settings, len(train_samples))
        if reason:
            skipped.append({**settings, "reason": reason})
            (OUTPUT_DIR / "skipped_configurations.json").write_text(json.dumps(skipped, indent=2))
            print(f"Skipped: {reason}", flush=True)
            continue
        started = perf_counter()
        training, validation = build_feature_splits(
            settings, train_samples, validation_samples, annotations,
        )
        name = "_".join(f"{key}-{value}" for key, value in settings.items())
        save_feature_splits(training, validation, settings, OUTPUT_DIR / f"{name}.npz")
        scores = train_and_evaluate_svm(training, validation)
        results.append({
            **settings, "feature_count": training[0].shape[1],
            **scores, "seconds": round(perf_counter() - started, 2),
        })
        save_results(results, scores_path)
        print(f"Validation accuracy: {scores['validation_accuracy']:.2%}", flush=True)
        del training, validation

    if results:
        print(f"Completed scores: {len(results)}; size-limit skips this run: {len(skipped)}")
        print("\nTop 5 configurations by validation accuracy:")
        ranked = sorted(results, key=lambda row: row["validation_accuracy"], reverse=True)
        for rank, row in enumerate(ranked[:5], start=1):
            settings = {key: row[key] for key in ("window", "cell", "block", "stride", "bins")}
            print(f"{rank}. {row['validation_accuracy']:.2%} | {settings}")



if __name__ == "__main__":
    run_sweep()
