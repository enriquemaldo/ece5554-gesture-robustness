"""Explore Extra Trees hyperparameters on the shared training and validation split."""
import argparse
from itertools import product
from time import perf_counter

from sklearn.ensemble import ExtraTreesClassifier
from threadpoolctl import threadpool_limits

import hog_sweep_utils as sweep_utils


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    sweep_utils.OUT.mkdir(parents=True, exist_ok=True)
    output = sweep_utils.OUT/'extra_trees_sweep.csv'
    gray_images, y_train, y_validation, training_count = sweep_utils.training_data()
    features = sweep_utils.make_features(sweep_utils.selected_hog(), gray_images)
    del gray_images
    x_train = features[:training_count]
    x_validation = features[training_count:]
    fields = ('n_estimators', 'max_features', 'max_depth', 'min_samples_leaf')
    done = {tuple(r[f] for f in fields) for r in sweep_utils.load_csv(output)}
    with threadpool_limits(limits=sweep_utils.JOBS):
        for features, depth, leaf in product(['sqrt', .10, .25], [None, 10, 20, 30, 50], [1, 2, 4]):
            model = ExtraTreesClassifier(n_estimators=100, max_features=features, max_depth=depth,
                                         min_samples_leaf=leaf, random_state=42, n_jobs=sweep_utils.JOBS, warm_start=True)
            configs = [(str(n), str(features), str(depth), str(leaf)) for n in (100, 200, 300, 600, 1000)]
            if all(c in done for c in configs):
                continue
            # Add trees incrementally instead of rebuilding the previous trees.
            cumulative_training_seconds = 0
            for n, config in zip((100, 200, 300, 600, 1000), configs):
                model.set_params(n_estimators=n)
                start = perf_counter()
                model.fit(x_train, y_train)
                cumulative_training_seconds += perf_counter() - start
                if config in done:
                    continue
                start = perf_counter()
                predictions = model.predict(x_validation)
                prediction_seconds = perf_counter() - start
                row = dict(n_estimators=n, max_features=features, max_depth=str(depth), min_samples_leaf=leaf,
                           **sweep_utils.scores(y_validation, predictions), training_seconds=cumulative_training_seconds,
                           prediction_seconds=prediction_seconds)
                sweep_utils.append(output, row)
                print(row, flush=True)


if __name__ == '__main__':
    main()
