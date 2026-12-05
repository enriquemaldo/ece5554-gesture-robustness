"""Tune Extra Trees on the saved winning HOG descriptor.

Standalone script: no imports from either of the earlier pipeline scripts.
Settings: window=64, cell=8, block=32, stride=8, bins=6.
"""

import csv
import hashlib
import json
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import sklearn
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score


RANDOM_SEED = 42
PROJECT_DIR = Path(__file__).resolve().parents[1]
FEATURE_PATH = PROJECT_DIR / "results" / "hog_svm_sweep" / "window-64_cell-8_block-32_stride-8_bins-6.npz"
OUTPUT_DIR = PROJECT_DIR / "results" / "hog_extra_trees_sweep"
HOG_SETTINGS = dict(window=64, cell=8, block=32, stride=8, bins=6)

# The first combination reproduces the 83.33% validation baseline.
TREE_COUNTS = [300, 100, 200, 600, 1000]
MAX_FEATURES_OPTIONS = ["sqrt", 0.10, 0.25]
MAX_DEPTH_OPTIONS = [None, 10, 20, 30, 50]
MIN_SAMPLES_LEAF_OPTIONS = [1, 2, 4]
TREE_JOBS = 2  # Models run sequentially; two trees may build concurrently.


def create_models():
    models = {}
    for trees, features, depth, leaf in product(
        TREE_COUNTS, MAX_FEATURES_OPTIONS, MAX_DEPTH_OPTIONS,
        MIN_SAMPLES_LEAF_OPTIONS,
    ):
        name = f"trees_{trees}_features_{features}_depth_{depth}_leaf_{leaf}"
        models[name] = ExtraTreesClassifier(
            n_estimators=trees,
            max_features=features,
            max_depth=depth,
            min_samples_leaf=leaf,
            criterion="gini",
            bootstrap=False,
            random_state=RANDOM_SEED,
            n_jobs=TREE_JOBS,
        )
    return models


def load_feature_splits():
    with np.load(FEATURE_PATH, allow_pickle=False) as features:
        if json.loads(str(features["settings_json"].item())) != HOG_SETTINGS:
            raise ValueError("Feature file does not contain the winning HOG settings.")
        x_train = features["x_train"]
        y_train = features["y_train"]
        x_validation = features["x_validation"]
        y_validation = features["y_validation"]
        train_ids = features["train_image_ids"]
        validation_ids = features["validation_image_ids"]
    if x_train.ndim != 2 or x_validation.ndim != 2:
        raise ValueError("Feature arrays must be matrices.")
    if x_train.shape[1] != x_validation.shape[1]:
        raise ValueError("Training and validation feature lengths differ.")
    if len(x_train) != len(y_train) or len(x_validation) != len(y_validation):
        raise ValueError("Feature and label counts differ.")
    if len(train_ids) != len(y_train) or len(validation_ids) != len(y_validation):
        raise ValueError("Image ID and label counts differ.")
    if set(train_ids) & set(validation_ids):
        raise ValueError("Training and validation image IDs overlap.")
    return x_train, y_train, x_validation, y_validation


def prepare_results(models):
    """Resume only when features, model settings, and sklearn version match."""
    fingerprint = hashlib.sha256()
    with FEATURE_PATH.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            fingerprint.update(chunk)
    experiment = {
        "feature_sha256": fingerprint.hexdigest(),
        "hog_settings": HOG_SETTINGS,
        "sklearn_version": sklearn.__version__,
        "models": {name: model.get_params() for name, model in models.items()},
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = OUTPUT_DIR / "experiment.json"
    scores_path = OUTPUT_DIR / "scores.csv"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != experiment:
            raise ValueError("Experiment settings changed. Set OUTPUT_DIR to a new folder.")
    elif scores_path.exists():
        raise ValueError("Saved scores have no experiment manifest. Use a new OUTPUT_DIR.")
    else:
        manifest_path.write_text(json.dumps(experiment, indent=2))
    if not scores_path.exists():
        return []
    with scores_path.open(newline="") as file:
        return [
            {"model": row["model"], **{key: float(row[key]) for key in
             ("validation_accuracy", "training_seconds", "prediction_seconds")}}
            for row in csv.DictReader(file)
        ]


def train_and_evaluate_model(model, x_train, y_train, x_validation, y_validation):
    started = perf_counter()
    model.fit(x_train, y_train)
    training_seconds = perf_counter() - started
    started = perf_counter()
    predictions = model.predict(x_validation)
    prediction_seconds = perf_counter() - started
    return {
        "validation_accuracy": accuracy_score(y_validation, predictions),
        "training_seconds": round(training_seconds, 3),
        "prediction_seconds": round(prediction_seconds, 3),
    }


def save_results(results):
    temporary_path = OUTPUT_DIR / "scores.tmp"
    with temporary_path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    temporary_path.replace(OUTPUT_DIR / "scores.csv")


def run_extra_trees_sweep():
    models = create_models()
    results = prepare_results(models)
    completed = {row["model"] for row in results}
    arrays = load_feature_splits()
    print(f"{len(models)} model configurations; {len(completed)} already completed.", flush=True)
    print(f"Training: {arrays[0].shape}; validation: {arrays[2].shape}", flush=True)
    for index, (name, model) in enumerate(models.items(), start=1):
        if name in completed:
            continue
        print(f"Model {index}/{len(models)}: {name}", flush=True)
        scores = train_and_evaluate_model(model, *arrays)
        results.append({"model": name, **scores})
        save_results(results)
        print(f"Validation accuracy: {scores['validation_accuracy']:.2%}", flush=True)
        # Keep the untrained configurations, but release this fitted model.
        models[name] = None
        del model

    print("\nExtra Trees configurations ranked by validation accuracy:")
    ranked = sorted(results, key=lambda row: row["validation_accuracy"], reverse=True)
    if ranked:
        best_parameters = create_models()[ranked[0]["model"]].get_params()
        (OUTPUT_DIR / "best_parameters.json").write_text(json.dumps(best_parameters, indent=2))
    for rank, row in enumerate(ranked, 1):
        print(f"{rank}. {row['model']}: {row['validation_accuracy']:.2%}")
    print("Choose model settings using validation; refit on training + validation before final test evaluation.")


if __name__ == "__main__":
    run_extra_trees_sweep()
