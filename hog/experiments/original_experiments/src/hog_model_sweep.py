"""Compare classifiers on the saved winning HOG descriptor.

Standalone script: no imports from either of the earlier pipeline scripts.
Settings: window=64, cell=8, block=32, stride=8, bins=6.
"""

import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import sklearn
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.svm import LinearSVC


RANDOM_SEED = 42
PROJECT_DIR = Path(__file__).resolve().parents[1]
FEATURE_PATH = PROJECT_DIR / "results" / "hog_svm_sweep" / "window-64_cell-8_block-32_stride-8_bins-6.npz"
OUTPUT_DIR = PROJECT_DIR / "results" / "hog_model_sweep"
HOG_SETTINGS = dict(window=64, cell=8, block=32, stride=8, bins=6)

# HOG values are already normalized within blocks. Every model receives the
# same saved feature values here; preprocessing changes can be a later study.
SVM_C_VALUES = [1.0, 0.1, 10.0]  # Run the original baseline first.
TREE_COUNT = 300
TREE_JOBS = 2  # Limit simultaneous tree construction to control memory use.
BOOSTING_ROUNDS = 100


def create_models():
    models = {}
    for c in SVM_C_VALUES:
        models[f"linear_svm_C_{c:g}"] = LinearSVC(
            C=c, random_state=RANDOM_SEED, max_iter=10_000,
        )
    models["logistic_regression"] = LogisticRegression(
        C=1.0, solver="lbfgs", max_iter=2_000,
    )
    models["random_forest"] = RandomForestClassifier(
        n_estimators=TREE_COUNT, max_features="sqrt",
        random_state=RANDOM_SEED, n_jobs=TREE_JOBS,
    )
    models["extra_trees"] = ExtraTreesClassifier(
        n_estimators=TREE_COUNT, max_features="sqrt",
        random_state=RANDOM_SEED, n_jobs=TREE_JOBS,
    )
    models["gradient_boosted_trees"] = HistGradientBoostingClassifier(
        max_iter=BOOSTING_ROUNDS, max_leaf_nodes=15, learning_rate=0.1,
        l2_regularization=1.0, early_stopping=True,
        validation_fraction=0.1, random_state=RANDOM_SEED,
    )
    # Boosting's early-stopping subset comes only from the training partition.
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


def run_model_sweep():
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

    print("\nModels ranked by validation accuracy:")
    for rank, row in enumerate(sorted(results, key=lambda row: row["validation_accuracy"], reverse=True), 1):
        print(f"{rank}. {row['model']}: {row['validation_accuracy']:.2%}")
    print("Choose model settings using validation; refit on training + validation before final test evaluation.")


if __name__ == "__main__":
    run_model_sweep()
