"""Tune histogram gradient-boosted trees on the shared validation split."""
import argparse
import json
from itertools import product
from time import perf_counter

from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

import hog_sweep_utils as sweep_utils

BASE = dict(max_iter=100, learning_rate=.1, max_leaf_nodes=15, l2_regularization=1., max_features=1.)
GRID = dict(max_iter=[200], learning_rate=[.05, .1, .2], max_leaf_nodes=[15, 31],
            l2_regularization=[0., 1.], max_features=[.5, 1.])
FIXED = dict(early_stopping=True, validation_fraction=.1, random_state=42, min_samples_leaf=20)


def key(params):
    return tuple(float(params[k]) for k in BASE)


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    sweep_utils.OUT.mkdir(parents=True, exist_ok=True)
    output = sweep_utils.OUT/'gradient_boosted_trees_sweep.csv'
    new = sweep_utils.OUT/'classifier_comparison.csv'
    comparison = sweep_utils.load_csv(new if new.exists() else sweep_utils.ARCHIVED/'classifier_comparison.csv')
    if len(comparison) != 7:
        raise ValueError('Complete the classifier comparison first.')
    winner = max(comparison, key=lambda r: float(r['validation_accuracy']))
    if winner['model'] != 'gradient_boosted_trees':
        raise ValueError('Gradient-boosted trees did not win the classifier comparison.')
    hog = sweep_utils.selected_hog()
    gray_images, y_train, y_validation, training_count = sweep_utils.training_data()
    features = sweep_utils.make_features(hog, gray_images)
    del gray_images
    x_train = features[:training_count]
    x_validation = features[training_count:]
    candidates = [BASE]+[dict(zip(GRID, values)) for values in product(*GRID.values())]
    done = {key(r) for r in sweep_utils.load_csv(output)}
    with threadpool_limits(limits=sweep_utils.JOBS):
        for index, parameters in enumerate(candidates, 1):
            if key(parameters) in done:
                continue
            model = HistGradientBoostingClassifier(**parameters, **FIXED)
            start = perf_counter()
            model.fit(x_train, y_train)
            training_seconds = perf_counter() - start
            start = perf_counter()
            predictions = model.predict(x_validation)
            prediction_seconds = perf_counter() - start
            row = {**parameters, **sweep_utils.scores(y_validation, predictions), 'iterations': model.n_iter_,
                   'training_seconds': training_seconds, 'prediction_seconds': prediction_seconds}
            sweep_utils.append(output, row)
            print(f'Boosting {index}/{len(candidates)}: {row}', flush=True)
    best = max(sweep_utils.load_csv(output), key=lambda r: float(r['validation_accuracy']))
    params = {k: (int(best[k]) if k in ('max_iter', 'max_leaf_nodes') else float(best[k])) for k in BASE}
    selection = dict(hog=hog, parameters={**params, **FIXED}, validation_accuracy=float(best['validation_accuracy']),
                     validation_macro_f1=float(best['validation_macro_f1']), actual_iterations=int(best['iterations']))
    (sweep_utils.OUT/'selection.json').write_text(json.dumps(selection, indent=2))
    print('Selected:', selection)


if __name__ == '__main__':
    main()
