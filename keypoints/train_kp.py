"""Step 2 of the keypoint method: train the gesture classifier on the landmark features.

    python keypoints/train_kp.py

Uses the clean training landmarks (plus left-right mirrored copies as augmentation),
like the CNN, which also never sees degraded images during training. Images where
MediaPipe found no hand cannot be used for training and are skipped.
"""
import pickle
import time

import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import kp_common as K


def build_xy(split, augment=False):
    lms, det, _, labels = K.load_cache(split, K.condition_key("clean", 0))[:4]
    X, y = [], []
    for lm, ok, lab in zip(lms, det, labels):
        if not ok:
            continue
        X.append(K.features(lm)); y.append(lab)
        if augment:
            X.append(K.features(K.mirror(lm))); y.append(lab)
    return np.array(X), np.array(y), det


def main():
    t0 = time.time()
    Xtr, ytr, det_tr = build_xy("train", augment=True)
    Xva, yva, det_va = build_xy("val")
    print(f"Hand found: train {det_tr.mean():.1%}, val {det_va.mean():.1%}")
    print(f"Training on {len(ytr)} feature vectors ({Xtr.shape[1]} features each, incl. mirrored copies)")

    clf = make_pipeline(StandardScaler(), MLPClassifier(
        hidden_layer_sizes=(256, 128), alpha=1e-3, batch_size=128, learning_rate_init=1e-3,
        max_iter=300, early_stopping=True, validation_fraction=0.1, n_iter_no_change=15,
        random_state=0))
    clf.fit(Xtr, ytr)
    train_time = time.time() - t0

    acc_det = accuracy_score(yva, clf.predict(Xva))
    acc_all = acc_det * det_va.mean()          # images with no hand detected count as wrong
    mlp = clf[-1]
    n_params = sum(w.size for w in mlp.coefs_) + sum(b.size for b in mlp.intercepts_)
    print(f"Validation accuracy on detected hands: {acc_det:.3f}")
    print(f"Validation accuracy overall (missed hands = wrong): {acc_all:.3f}")
    with open(K.CLASSIFIER_PATH, "wb") as fh:
        pickle.dump({"model": clf, "train_time_s": train_time, "mlp_params": int(n_params),
                     "val_acc_detected": acc_det, "val_acc_overall": acc_all}, fh)
    print(f"Saved {K.CLASSIFIER_PATH} ({train_time:.0f}s)")


if __name__ == "__main__":
    main()
