"""Step 3 of the keypoint method: test on every clean and degraded condition.

    python keypoints/evaluate_kp.py

An image where MediaPipe finds no hand counts as a wrong prediction, so accuracy is
comparable with the CNN and HOG + SVM. Detection rate and accuracy on the detected
hands are also saved, to show whether failures come from the landmark step or the
classifier. Results go to results/ in the same format as the CNN, so
`python plot_results.py` puts all methods on the same charts.
"""
import json
import os
import pickle
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import confusion_matrix, f1_score

import kp_common as K
from common import load_meta
from degrade import TEST_LEVELS, test_conditions

LABELS = list(range(len(K.CLASSES)))


def predict(clf, split, key):
    lms, det, _, y = K.load_cache(split, key)[:4]
    pred = np.full(len(y), -1)                         # -1 = no hand detected
    if det.any():
        pred[det] = clf.predict(np.array([K.features(lm) for lm in lms[det]]))
    return y, pred, det


def row_for(clf, kind, level, region=None):
    key = K.condition_key(kind, level, region)
    y, pred, det = predict(clf, "test", key)
    acc = float((pred == y).mean())
    f1 = f1_score(y, pred, labels=LABELS, average="macro", zero_division=0)
    acc_det = float((pred[det] == y[det]).mean()) if det.any() else float("nan")
    print(f"  {key:30s} acc {acc:.3f}  macro-F1 {f1:.3f}  hand found {det.mean():6.1%}  acc|found {acc_det:.3f}")
    return {"model": K.MODEL_NAME, "kind": kind, "level": level, "region": region or "",
            "accuracy": acc, "macro_f1": f1, "n": len(y),
            "detection_rate": float(det.mean()), "acc_detected": acc_det}, (y, pred)


def save_confusion(y, pred, title, path):
    names = K.CLASSES + ["no hand"]
    cm = confusion_matrix(y, np.where(pred < 0, len(K.CLASSES), pred), labels=list(range(len(names))))
    cm = cm[:len(K.CLASSES)]
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(names)), names, rotation=45, ha="right")
    ax.set_yticks(range(len(K.CLASSES)), K.CLASSES)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title)
    for i in range(cmn.shape[0]):
        for j in range(cmn.shape[1]):
            if cmn[i, j] >= 0.01:
                ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=6,
                        color="white" if cmn[i, j] > 0.5 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def detection_plot(df):
    kinds = list(TEST_LEVELS)
    clean = df[df.kind == "clean"]["detection_rate"].iloc[0]
    fig, axes = plt.subplots(2, 3, figsize=(12.6, 7.2))
    for ax, kind in zip(axes.flat, kinds):
        levels = TEST_LEVELS[kind]
        g = df[df.kind == kind]
        det = [clean] + [g[np.isclose(g.level.astype(float), l)]["detection_rate"].iloc[0] for l in levels]
        acc = [df[df.kind == "clean"]["acc_detected"].iloc[0]] + \
              [g[np.isclose(g.level.astype(float), l)]["acc_detected"].iloc[0] for l in levels]
        x = [0] + levels if kind.startswith("occ") else list(range(len(levels) + 1))
        ax.plot(x, det, marker="o", label="hand found by MediaPipe")
        ax.plot(x, acc, marker="s", label="accuracy when hand found")
        if not kind.startswith("occ"):
            ax.set_xticks(x, ["clean"] + [str(l) for l in levels])
        ax.set_title(kind); ax.set_ylim(0, 1.02); ax.grid(alpha=0.3)
    axes.flat[0].legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    out = os.path.join(K.RESULTS_DIR, "keypoints_detection_vs_classification.png")
    fig.savefig(out, dpi=130); plt.close(fig)
    print(f"Saved {out}")


def measure_fps(clf, n=100):
    det = K.Detector()
    df = load_meta("test").head(n)
    imgs = [Image.open(os.path.join(K.CROPS_DIR, p)).convert("RGB") for p in df["path"]]
    for im in imgs[:5]:
        det(im)
    t0 = time.perf_counter()
    for im in imgs:
        lm, _ = det(im)
        if lm is not None:
            clf.predict(K.features(lm)[None])
    return len(imgs) / (time.perf_counter() - t0)


def main():
    with open(K.CLASSIFIER_PATH, "rb") as fh:
        saved = pickle.load(fh)
    clf = saved["model"]
    os.makedirs(K.RESULTS_DIR, exist_ok=True)
    print(f"=== {K.MODEL_NAME} ===")

    rows, keep = [], {}
    for kind, level in test_conditions():
        r, yp = row_for(clf, kind, level)
        rows.append(r); keep[K.condition_key(kind, level)] = yp
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(K.RESULTS_DIR, f"{K.MODEL_NAME}_degradations.csv"), index=False)

    reg = [row_for(clf, k, l, r)[0] for k, l, r in K.region_conditions()]
    pd.DataFrame(reg).to_csv(os.path.join(K.RESULTS_DIR, f"{K.MODEL_NAME}_regions.csv"), index=False)

    for key in ("clean_0", "occlusion_rect_0.4"):
        y, pred = keep[key]
        save_confusion(y, pred, f"{K.MODEL_NAME}: {key}",
                       os.path.join(K.RESULTS_DIR, f"{K.MODEL_NAME}_confusion_{key}.png"))
    detection_plot(df)

    fps = measure_fps(clf)
    summary = {"model": K.MODEL_NAME, "fps": fps, "params_millions": saved["mlp_params"] / 1e6,
               "train_time_min": saved["train_time_s"] / 60,
               "note": "params and training time are for the MLP classifier only; MediaPipe is pre-trained"}
    with open(os.path.join(K.RESULTS_DIR, f"{K.MODEL_NAME}_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"  speed: {fps:.0f} images/s (MediaPipe + classifier, CPU)")
    print("Now run:  python plot_results.py")


if __name__ == "__main__":
    main()
