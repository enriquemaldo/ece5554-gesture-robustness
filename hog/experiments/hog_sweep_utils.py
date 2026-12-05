"""Common feature extraction and scoring for the shared-split experiments."""
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import hog_features as shared

ARCHIVED = Path(__file__).resolve().parent / 'results'
OUT = ARCHIVED / 'reproduced'
FIELDS = ['window', 'cell', 'block', 'stride', 'bins']
JOBS = 4


def load_csv(path):
    if not path.exists():
        return []
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def append(path, row):
    new = not path.exists()
    with path.open('a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if new:
            writer.writeheader()
        writer.writerow(row)


def scores(y_validation, predictions):
    return dict(
        validation_accuracy=accuracy_score(y_validation, predictions),
        validation_macro_f1=f1_score(y_validation, predictions, average='macro'),
    )


def key(settings):
    return tuple(int(settings[f]) for f in FIELDS)


def create_hog_descriptor(settings):
    return cv2.HOGDescriptor(
        (settings['window'],) * 2,
        (settings['block'],) * 2,
        (settings['stride'],) * 2,
        (settings['cell'],) * 2,
        settings['bins'],
    )


def make_features(settings, gray_images):
    hog = create_hog_descriptor(settings)
    features = np.empty((len(gray_images), hog.getDescriptorSize()), dtype=np.float32)
    for index, image in enumerate(gray_images):
        resized = cv2.resize(image, hog.winSize)
        features[index] = hog.compute(resized).ravel()
    return features


def training_data():
    training_rows = shared.shared_rows('train')
    validation_rows = shared.shared_rows('val')
    if {r['user_id'] for r in training_rows} & {r['user_id'] for r in validation_rows}:
        raise ValueError('Training and validation subjects overlap.')
    # Keep the training rows first so each candidate uses the same partitions.
    gray_images = np.stack([
        cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)
        for image in shared.load_crops(training_rows + validation_rows)
    ])
    y_train = np.array([int(row['label_idx']) for row in training_rows])
    y_validation = np.array([int(row['label_idx']) for row in validation_rows])
    return gray_images, y_train, y_validation, len(training_rows)


def selected_hog():
    new = OUT / 'hog_sweep.csv'
    rows = load_csv(new if new.exists() else ARCHIVED/'hog_sweep.csv')
    if len(rows) != 244:
        raise ValueError('Complete HOG sweep before selecting the best configuration.')
    best = max((r for r in rows if r['status'] == 'completed'),
               key=lambda r: float(r['validation_accuracy']))
    return {f: int(best[f]) for f in FIELDS}
