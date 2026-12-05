"""Sweep HOG descriptor geometry using a fixed linear SVM."""
import argparse
from itertools import product
from time import perf_counter

import numpy as np
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

import hog_sweep_utils as sweep_utils

BASELINE = dict(window=64, cell=8, block=16, stride=8, bins=9)
PREVIOUS = dict(window=64, cell=8, block=32, stride=8, bins=6)


def generate_hog_settings():
    for window, cell, block_cells, stride_cells, bins in product(
            [32, 64, 96, 128], [4, 8, 16, 32], [2, 3, 4], [1, 2], [6, 9, 12, 18]):
        block, stride = block_cells * cell, stride_cells * cell
        if window == block and stride_cells != 1:
            continue
        if window >= block and (window - block) % stride == 0:
            yield dict(window=window, cell=cell, block=block, stride=stride, bins=bins)


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    sweep_utils.OUT.mkdir(parents=True, exist_ok=True)
    output = sweep_utils.OUT/'hog_sweep.csv'
    gray_images, y_train, y_validation, training_count = sweep_utils.training_data()
    candidates = list(generate_hog_settings())
    priority = {sweep_utils.key(BASELINE): 0, sweep_utils.key(PREVIOUS): 1}
    candidates.sort(key=lambda s: (priority.get(sweep_utils.key(s), 2), sweep_utils.create_hog_descriptor(s).getDescriptorSize()))
    done = {sweep_utils.key(r) for r in sweep_utils.load_csv(output)}
    with threadpool_limits(limits=sweep_utils.JOBS):
        for index, settings in enumerate(candidates, 1):
            if sweep_utils.key(settings) in done:
                continue
            feature_count = sweep_utils.create_hog_descriptor(settings).getDescriptorSize()
            # Bound the estimated dense liblinear working memory to 18 GB.
            if training_count * (feature_count + 2) > min(np.iinfo(np.int32).max, 18_000_000_000 // 28):
                row = {**settings, 'feature_count': feature_count, 'validation_accuracy': '',
                       'validation_macro_f1': '', 'feature_seconds': '', 'training_seconds': '',
                       'status': 'skipped: conservative memory bound'}
            else:
                start = perf_counter()
                features = sweep_utils.make_features(settings, gray_images)
                feature_time = perf_counter() - start
                x_train = features[:training_count]
                x_validation = features[training_count:]
                model = LinearSVC(C=1, random_state=42, max_iter=10000)
                start = perf_counter()
                model.fit(x_train, y_train)
                predictions = model.predict(x_validation)
                training_seconds = perf_counter() - start
                row = {**settings, 'feature_count': feature_count, **sweep_utils.scores(y_validation, predictions),
                       'feature_seconds': feature_time, 'training_seconds': training_seconds,
                       'status': 'completed'}
                del features, x_train, x_validation, model
            sweep_utils.append(output, row)
            print(f'HOG {index}/{len(candidates)}: {row}', flush=True)
    print('Selected HOG:', sweep_utils.selected_hog())


if __name__ == '__main__':
    main()
