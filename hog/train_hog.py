"""Train the selected HOG + histogram gradient-boosted tree classifier."""
import argparse
from time import perf_counter

import joblib
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score
from threadpoolctl import threadpool_limits

from hog_features import MODEL_PATH, MODEL_SETTINGS, shared_rows, load_crops, extract_features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=str(MODEL_PATH), help="Trained model destination")
    args = parser.parse_args()

    training_rows = shared_rows("train")
    validation_rows = shared_rows("val")
    x_train, y_train = extract_features(training_rows, load_crops(training_rows))
    x_validation, y_validation = extract_features(validation_rows, load_crops(validation_rows))
    # Fit on training images only; the shared validation partition measures performance.
    model = HistGradientBoostingClassifier(**MODEL_SETTINGS)
    with threadpool_limits(limits=4):
        start = perf_counter()
        model.fit(x_train, y_train)
        training_seconds = perf_counter() - start
        validation_predictions = model.predict(x_validation)
    validation_accuracy = accuracy_score(y_validation, validation_predictions)
    validation_macro_f1 = f1_score(y_validation, validation_predictions, average="macro")
    print(f"Training: {training_seconds:.2f} seconds; {model.n_iter_} iterations")
    print(f"Validation accuracy: {validation_accuracy:.4%}")
    print(f"Validation macro F1: {validation_macro_f1:.4%}")
    joblib.dump(model, args.output, compress=3)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
