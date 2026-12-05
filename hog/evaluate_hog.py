"""Evaluate the trained HOG classifier using the shared test conditions."""
import argparse
import csv
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, ConfusionMatrixDisplay
from threadpoolctl import threadpool_limits

from hog_features import (CLASSES, ROOT, MODEL_NAME, MODEL_PATH, conditions,
                          extract_features, load_crops, shared_rows)


def save_confusion(matrix, key, output):
    normalized_matrix = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay(normalized_matrix, display_labels=CLASSES).plot(
        ax=ax, cmap="Blues", xticks_rotation=90, values_format=".2f", colorbar=False)
    ax.set_title(f"HOG + gradient-boosted trees: {key}")
    fig.tight_layout()
    fig.savefig(output / f"{MODEL_NAME}_confusion_{key}.png", dpi=160)
    plt.close(fig)


def evaluate(model, rows, crops, output, regions):
    tag = "regions" if regions else "degradations"
    records = []
    matrices = {}
    for kind, level, region in conditions(regions):
        x_test, y_test = extract_features(rows, crops, kind, level, region)
        with threadpool_limits(limits=4):
            predictions = model.predict(x_test)
        accuracy = accuracy_score(y_test, predictions)
        macro_f1 = f1_score(y_test, predictions, average="macro", labels=range(len(CLASSES)), zero_division=0)
        key = f"{kind}_{level}" + (f"_{region}" if region else "")
        matrix = confusion_matrix(y_test, predictions, labels=range(len(CLASSES)))
        matrices[key] = matrix
        records.append(dict(
            model=MODEL_NAME,
            kind=kind,
            level=level,
            region=region or "",
            accuracy=accuracy,
            macro_f1=macro_f1,
            n=len(y_test),
        ))
        if key in ("clean_0", "occlusion_rect_0.4"):
            save_confusion(matrix, key, output)
        print(f"{key}: accuracy {accuracy:.4%}, macro F1 {macro_f1:.4%}", flush=True)
    with (output / f"{MODEL_NAME}_{tag}.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    np.savez(output / f"{MODEL_NAME}_{tag}_confusion.npz", **matrices)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=str(MODEL_PATH))
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--regions", action="store_true", help="Only evaluate fingers versus palm occlusion")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    model = joblib.load(args.model)
    rows = shared_rows("test")
    crops = load_crops(rows)
    evaluate(model, rows, crops, output, args.regions)


if __name__ == "__main__":
    main()
