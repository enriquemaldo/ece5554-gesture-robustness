"""Compare classifiers using the selected HOG descriptor."""
import argparse
from time import perf_counter

from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

import hog_sweep_utils as sweep_utils


def create_models():
    models = {f'linear_svm_C_{c:g}': LinearSVC(C=c, random_state=42, max_iter=10000)
              for c in (1.0, 0.1, 10.0)}
    models['logistic_regression'] = LogisticRegression(C=1.0, solver='lbfgs', max_iter=2000, n_jobs=sweep_utils.JOBS)
    models['random_forest'] = RandomForestClassifier(n_estimators=300, max_features='sqrt', random_state=42, n_jobs=sweep_utils.JOBS)
    models['extra_trees'] = ExtraTreesClassifier(n_estimators=300, max_features='sqrt', random_state=42, n_jobs=sweep_utils.JOBS)
    models['gradient_boosted_trees'] = HistGradientBoostingClassifier(
        max_iter=100, max_leaf_nodes=15, learning_rate=0.1, l2_regularization=1.0,
        early_stopping=True, validation_fraction=0.1, random_state=42)
    return models


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    sweep_utils.OUT.mkdir(parents=True, exist_ok=True)
    output = sweep_utils.OUT/'classifier_comparison.csv'
    gray_images, y_train, y_validation, training_count = sweep_utils.training_data()
    features = sweep_utils.make_features(sweep_utils.selected_hog(), gray_images)
    del gray_images
    x_train = features[:training_count]
    x_validation = features[training_count:]
    done = {r['model'] for r in sweep_utils.load_csv(output)}
    with threadpool_limits(limits=sweep_utils.JOBS):
        for name, model in create_models().items():
            if name in done:
                continue
            start = perf_counter()
            model.fit(x_train, y_train)
            training_seconds = perf_counter() - start
            start = perf_counter()
            predictions = model.predict(x_validation)
            prediction_seconds = perf_counter() - start
            row = dict(model=name, **sweep_utils.scores(y_validation, predictions),
                       training_seconds=training_seconds, prediction_seconds=prediction_seconds)
            sweep_utils.append(output, row)
            print(row, flush=True)


if __name__ == '__main__':
    main()
