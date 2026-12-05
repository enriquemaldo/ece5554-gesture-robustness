"""Evaluate a saved Extra Trees model on clean and degraded held-out images; no training."""

import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path
from time import perf_counter

import cv2
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATASET_DIR = PROJECT_DIR / "data/hagrid-sample-30k-384p"
MODEL_ROOT = PROJECT_DIR / "results/trained_models"
# Set to a specific model.joblib path, or leave None for the latest completed run.
MODEL_PATH = None
TEST_RESOLUTION = True
RESOLUTION_SCALES = [0.5, 0.25, 0.125]  # Fractions of original crop width and height.
TEST_NOISE = True
NOISE_SIGMAS = [15, 30, 50]  # Standard deviation on the 0-255 intensity scale.
NOISE_SEED = 42
TEST_BLUR = True
BLUR_SIGMAS = [1.5, 3, 5]  # Pixels in the original hand crop, before HOG resize.

TEST_OCCLUSION = True
OCCLUSION_FRACTIONS = [0.10, 0.25, 0.40, 0.60]
TEST_TOP_OCCLUSION = True  # Top 25% as a proxy for the finger region, not anatomical localization.
OCCLUSION_FILLS = ["solid", "noise"]
OCCLUSION_SEED = 42
SOLID_FILL = 0  # Black.


def load_model():
    if MODEL_PATH is None:
        candidates = sorted(p for p in MODEL_ROOT.glob("*/model.joblib")
                            if (p.parent / "metadata.json").exists())
        if not candidates:
            raise FileNotFoundError("No completed saved model found. Run training first.")
        path = candidates[-1]
    else:
        path = Path(MODEL_PATH)
    print(f"Loading: {path}", flush=True)
    return path, joblib.load(path)


def reduce_resolution(crop, scale):
    if not 0 < scale <= 1:
        raise ValueError("Resolution scale must be greater than zero and at most one.")
    if scale == 1:
        return crop
    height, width = crop.shape[:2]
    small = cv2.resize(crop, (max(1, round(width * scale)),
                              max(1, round(height * scale))), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (width, height), interpolation=cv2.INTER_LINEAR)


def add_gaussian_noise(crop, sigma, image_id):
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError("Noise sigma must be finite and nonnegative.")
    if sigma == 0:
        return crop
    # Stable per-image seed: independent of image order and shared across strengths.
    seed = int.from_bytes(hashlib.sha256(
        f"{NOISE_SEED}:{image_id}".encode()).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, sigma, crop.shape)
    noisy = crop.astype(np.float32) + noise
    return np.clip(np.rint(noisy), 0, 255).astype(np.uint8)


def apply_gaussian_blur(crop, sigma):
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError("Blur sigma must be finite and nonnegative.")
    if sigma == 0:
        return crop
    return cv2.GaussianBlur(crop, (0, 0), sigmaX=sigma, sigmaY=sigma,
                            borderType=cv2.BORDER_REFLECT_101)


def apply_occlusion(crop, fraction, placement, fill, image_id):
    if not 0 < fraction <= 1:
        raise ValueError("Occlusion fraction must be between zero and one.")
    height, width = crop.shape[:2]
    if placement == "center":
        # Preserve the crop aspect ratio; area is approximately fraction * crop area.
        patch_w = max(1, round(width * np.sqrt(fraction)))
        patch_h = max(1, round(height * np.sqrt(fraction)))
        left, top = (width - patch_w) // 2, (height - patch_h) // 2
    elif placement == "top":
        patch_w, patch_h = width, max(1, round(height * fraction))
        left, top = 0, 0
    else:
        raise ValueError("Unknown occlusion placement.")
    result = crop.copy()
    patch_shape = (patch_h, patch_w) + crop.shape[2:]
    if fill == "solid":
        patch = np.full(patch_shape, SOLID_FILL, dtype=np.uint8)
    elif fill == "noise":
        seed = int.from_bytes(hashlib.sha256(
            f"{OCCLUSION_SEED}:{image_id}:{placement}:{fraction}".encode()).digest()[:8], "little")
        patch = np.random.default_rng(seed).integers(0, 256, patch_shape, dtype=np.uint8)
    else:
        raise ValueError("Unknown occlusion fill.")
    result[top:top + patch_h, left:left + patch_w] = patch
    return result


def evaluation_conditions():
    conditions = [("clean", 1.0, 0, 0, None)]
    if TEST_RESOLUTION:
        if any(not 0 < s < 1 for s in RESOLUTION_SCALES) or len(set(RESOLUTION_SCALES)) != len(RESOLUTION_SCALES):
            raise ValueError("Resolution scales must be unique and between zero and one.")
        conditions.extend((f"resolution_{s:g}", s, 0, 0, None) for s in RESOLUTION_SCALES)
    if TEST_NOISE:
        if any(not np.isfinite(s) or s <= 0 for s in NOISE_SIGMAS) or len(set(NOISE_SIGMAS)) != len(NOISE_SIGMAS):
            raise ValueError("Noise sigmas must be unique, finite, and positive.")
        conditions.extend((f"noise_{s:g}", 1.0, s, 0, None) for s in NOISE_SIGMAS)
    if TEST_BLUR:
        if any(not np.isfinite(s) or s <= 0 for s in BLUR_SIGMAS) or len(set(BLUR_SIGMAS)) != len(BLUR_SIGMAS):
            raise ValueError("Blur sigmas must be unique, finite, and positive.")
        conditions.extend((f"blur_{s:g}", 1.0, 0, s, None) for s in BLUR_SIGMAS)
    if TEST_OCCLUSION or TEST_TOP_OCCLUSION:
        if len(set(OCCLUSION_FILLS)) != len(OCCLUSION_FILLS) or any(f not in ("solid", "noise") for f in OCCLUSION_FILLS):
            raise ValueError("Choose unique solid/noise occlusion fills.")
    if TEST_OCCLUSION:
        if len(set(OCCLUSION_FRACTIONS)) != len(OCCLUSION_FRACTIONS) or any(not 0 < f <= 1 for f in OCCLUSION_FRACTIONS):
            raise ValueError("Choose unique occlusion fractions between zero and one.")
        for fraction in OCCLUSION_FRACTIONS:
            for fill in OCCLUSION_FILLS:
                conditions.append((f"center_{fill}_{fraction:g}", 1.0, 0, 0,
                                   (fraction, "center", fill)))
    if TEST_TOP_OCCLUSION:
        for fill in OCCLUSION_FILLS:
            conditions.append((f"top_{fill}_0.25", 1.0, 0, 0, (0.25, "top", fill)))
    return conditions


def extract_test_features(image_ids, settings, resolution_scale=1.0, noise_sigma=0, blur_sigma=0, occlusion=None):
    hog = cv2.HOGDescriptor((settings["window"],) * 2,
                            (settings["block"],) * 2,
                            (settings["stride"],) * 2,
                            (settings["cell"],) * 2, settings["bins"])
    annotations, vectors, labels = {}, [], []
    for index, image_id in enumerate(image_ids, 1):
        class_name, filename = image_id.split("/")
        if class_name not in annotations:
            annotations[class_name] = json.loads(
                (DATASET_DIR / "ann_train_val" / f"{class_name}.json").read_text())
        path = DATASET_DIR / "hagrid_30k" / f"train_val_{class_name}" / filename
        image = cv2.imread(str(path))
        if image is None:
            raise FileNotFoundError(f"Could not read image: {path}")
        height, width = image.shape[:2]
        x, y, w, h = annotations[class_name][path.stem]["bboxes"][0]
        crop = image[round(y * height):round((y + h) * height),
                     round(x * width):round((x + w) * width)]
        if crop.size == 0:
            raise ValueError(f"Empty hand crop: {path}")
        crop = reduce_resolution(crop, resolution_scale)
        crop = add_gaussian_noise(crop, noise_sigma, image_id)
        crop = apply_gaussian_blur(crop, blur_sigma)
        if occlusion is not None:
            crop = apply_occlusion(crop, *occlusion, image_id)
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray, hog.winSize)
        vectors.append(hog.compute(resized).ravel())
        labels.append(class_name)
        if index % 1000 == 0 or index == len(image_ids):
            print(f"Test HOG: {index}/{len(image_ids)}", flush=True)
    return np.stack(vectors), np.asarray(labels)


def save_results(output, y, predictions, classes, image_ids, metadata):
    output.mkdir(parents=True, exist_ok=False)
    report = classification_report(y, predictions, labels=classes, digits=4, zero_division=0)
    accuracy = accuracy_score(y, predictions)
    text = (f"{metadata['condition']} test accuracy: {accuracy:.4%}\nTest images: {len(y)}\n"
            f"Model: {metadata['model_path']}\n"
            f"Split: {metadata['split_type']}\n\n{report}\n"
            f"Image loading + crop + HOG: {metadata['extraction_seconds']:.3f} seconds\n"
            f"Batch prediction: {metadata['prediction_seconds']:.3f} seconds\n"
            f"Combined throughput: {metadata['images_per_second']:.2f} images/second\n")
    (output / "report.txt").write_text(text)
    metadata["classification_report"] = classification_report(
        y, predictions, labels=classes, output_dict=True, zero_division=0)
    metadata["accuracy"] = accuracy
    (output / "metrics.json").write_text(json.dumps(metadata, indent=2))
    with (output / "predictions.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["image_id", "true_class", "predicted_class"])
        writer.writerows(zip(image_ids, y, predictions))
    counts = confusion_matrix(y, predictions, labels=classes)
    with (output / "confusion_matrix.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["true / predicted", *classes])
        writer.writerows([label, *row] for label, row in zip(classes, counts))
    for normalize, filename, title in (
        (None, "confusion_matrix.png", f"{metadata['condition']}: counts"),
        ("true", "confusion_matrix_normalized.png", f"{metadata['condition']}: fraction of each true class"),
    ):
        matrix = confusion_matrix(y, predictions, labels=classes, normalize=normalize)
        fig, ax = plt.subplots(figsize=(15, 13))
        ConfusionMatrixDisplay(matrix, display_labels=classes).plot(
            ax=ax, cmap="Blues", xticks_rotation=90,
            values_format="d" if normalize is None else ".2f", colorbar=False)
        ax.set_title(title)
        fig.tight_layout()
        fig.savefig(output / filename, dpi=160)
        plt.close(fig)
    print(f"{metadata['condition']} test accuracy: {accuracy:.2%}")
    print(f"Saved report and confusion matrices: {output}")


def evaluate_model():
    path, bundle = load_model()
    model, split = bundle["model"], bundle["split_image_ids"]
    ids = split["test"]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Test image list is empty or contains duplicates.")
    if set(ids) & set(split["train"] + split["validation"]):
        raise ValueError("Test images overlap the fitting data.")
    conditions = evaluation_conditions()
    output = path.parent / datetime.now().strftime("evaluation_%Y%m%d_%H%M%S_%f")
    results = []
    clean_accuracy = None
    for condition, scale, sigma, blur_sigma, occlusion in conditions:
        print(f"Evaluating {condition}", flush=True)
        started = perf_counter()
        x, y = extract_test_features(ids, bundle["metadata"]["hog_settings"], scale, sigma, blur_sigma, occlusion)
        extraction_seconds = perf_counter() - started
        if x.shape[1] != model.n_features_in_ or not np.isfinite(x).all():
            raise ValueError("Test features do not match the fitted model.")
        started = perf_counter()
        predictions = model.predict(x)
        prediction_seconds = perf_counter() - started
        accuracy = accuracy_score(y, predictions)
        if condition == "clean":
            clean_accuracy = accuracy
        metadata = {
            "model_path": str(path), "condition": condition,
            "resolution_scale": scale,
            "noise_sigma": sigma, "noise_seed": NOISE_SEED,
            "blur_sigma": blur_sigma,
            "occlusion": None if occlusion is None else {
                "requested_area_fraction": occlusion[0], "placement": occlusion[1],
                "fill": occlusion[2], "seed": OCCLUSION_SEED, "solid_fill": SOLID_FILL,
                "noise_distribution": "independent uniform uint8 values per BGR channel",
                "geometry": "center: crop aspect ratio preserved; top: full-width strip; dimensions rounded to pixels",
                "region_note": "Top is a positional proxy, not detected fingers; center is not detected palm",
            },
            "blur_method": "Gaussian blur on original BGR hand crop; automatic kernel size; reflected border; before grayscale and HOG resize",
            "noise_method": "independent zero-mean Gaussian noise per BGR channel on original crop; round and clip to uint8 before grayscale and HOG resize",
            "resolution_method": "original hand crop: area downsampling, linear upsampling; then grayscale and HOG resize",
            "accuracy_retention": accuracy / clean_accuracy if clean_accuracy else None,
            "hog_settings": bundle["metadata"]["hog_settings"],
            "split_type": bundle["metadata"]["split_type"],
            "extraction_seconds": extraction_seconds,
            "prediction_seconds": prediction_seconds,
            "images_per_second": len(y) / (extraction_seconds + prediction_seconds),
        }
        save_results(output / condition, y, predictions, model.classes_.tolist(), ids, metadata)
        results.append({"condition": condition, "scale": scale, "noise_sigma": sigma, "blur_sigma": blur_sigma, "accuracy": accuracy,
                        "macro_f1": metadata["classification_report"]["macro avg"]["f1-score"],
                        "accuracy_retention": metadata["accuracy_retention"]})
        with (output / "summary.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)
        del x
    print(f"Comparison summary: {output / 'summary.csv'}")


if __name__ == "__main__":
    evaluate_model()
