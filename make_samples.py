"""Create the sample input and output files submitted with the code.

    python make_samples.py

Writes to samples/:
    inputs/<gesture>_clean.jpg            one test hand crop per gesture
    inputs/<gesture>_occlusion40.jpg      the same crop with 40% of the hand occluded
    inputs/<gesture>_noise30.jpg          the same crop with pixel noise (sigma = 30)
    outputs/predictions.csv               each method's prediction for every sample input
    outputs/sample_predictions.png        the sample inputs with the predictions printed on them

The degraded inputs are produced exactly as in the experiments (same degrade.py and seeds).
CNN predictions are included only if PyTorch and the CNN checkpoints are available;
keypoint predictions need MediaPipe and keypoints/keypoint_mlp.pkl.
"""
import argparse
import glob
import os
import pickle
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from common import CLASSES, CROPS_DIR, load_meta, row_to_info
from degrade import degrade

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "keypoints"))
sys.path.insert(0, os.path.join(ROOT, "cnn"))

CONDITIONS = [("clean", "clean", 0), ("occlusion40", "occlusion_rect", 0.4), ("noise30", "noise", 30)]
OUT_IN = os.path.join("samples", "inputs")
OUT_OUT = os.path.join("samples", "outputs")


def keypoint_predictor():
    try:
        import kp_common as K
        with open(K.CLASSIFIER_PATH, "rb") as fh:
            clf = pickle.load(fh)["model"]
        det = K.SafeDetector()
    except Exception as e:                       # noqa: BLE001
        print(f"Keypoint predictions skipped ({e})")
        return None

    import atexit
    atexit.register(det.close)

    def predict(img):
        lm, _ = det(img)
        if lm is None:
            return "no hand"
        return CLASSES[int(clf.predict(K.features(lm)[None])[0])]
    return predict


def cnn_predictors(patterns):
    try:
        import torch
        from common import get_device
        from data import EVAL_TRANSFORM
        from models import load_checkpoint
    except Exception as e:                       # noqa: BLE001
        print(f"CNN predictions skipped ({e})")
        return {}
    device = get_device()
    preds = {}
    for path in sorted(p for pat in patterns for p in glob.glob(pat)):
        try:
            model, ckpt = load_checkpoint(path, device)
        except Exception as e:                   # noqa: BLE001
            print(f"  could not load {path}: {e}")
            continue

        def predict(img, model=model):
            with torch.no_grad():
                x = EVAL_TRANSFORM(img).unsqueeze(0).to(device)
                return CLASSES[int(model(x).argmax(1))]
        preds[ckpt["name"]] = predict
        print(f"  using CNN checkpoint {path}")
    if not preds:
        print("CNN predictions skipped (no checkpoints found)")
    return preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cnn-checkpoints", nargs="*", default=["checkpoints/*_partial_none.pt"])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(OUT_IN, exist_ok=True)
    os.makedirs(OUT_OUT, exist_ok=True)

    test = load_meta("test")
    picks = [test[test.label == c].sample(1, random_state=args.seed).index[0] for c in CLASSES]
    kp = keypoint_predictor()
    cnns = cnn_predictors(args.cnn_checkpoints)

    rows, images = [], []
    for i in picks:
        row = test.iloc[i]
        clean = Image.open(os.path.join(CROPS_DIR, row["path"])).convert("RGB")
        for tag, kind, level in CONDITIONS:
            img = degrade(clean, kind, level, row_to_info(row), np.random.default_rng([0, i]))
            name = f"{row['label']}_{tag}.jpg"
            img.save(os.path.join(OUT_IN, name), quality=95)
            r = {"image": f"inputs/{name}", "condition": tag, "true_gesture": row["label"]}
            for model_name, f in cnns.items():
                r[model_name] = f(img)
            if kp:
                r["keypoints_mediapipe"] = kp(img)
            rows.append(r)
            images.append((img, r))
        print(f"  {row['label']}: done")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT_OUT, "predictions.csv"), index=False)

    methods = [c for c in df.columns if c not in ("image", "condition", "true_gesture")]
    short = {m: ("MobileNet" if "mobilenet" in m else "ResNet-18" if "resnet" in m
                 else "Keypoints" if "keypoint" in m else m) for m in methods}
    fig, axes = plt.subplots(len(picks), len(CONDITIONS), figsize=(3.2 * len(CONDITIONS), 3.6 * len(picks)))
    for ax, (img, r) in zip(axes.flat, images):
        ax.imshow(img); ax.axis("off")
        lines = [f"{r['true_gesture']} | {r['condition']}"]
        lines += [f"{short[m]}: {r[m]}" + (" ✓" if r[m] == r["true_gesture"] else " ✗") for m in methods]
        ax.set_title("\n".join(lines), fontsize=8, loc="left")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_OUT, "sample_predictions.png"), dpi=110)
    plt.close(fig)

    if methods:
        print("\nAccuracy on these samples:")
        for m in methods:
            acc = df.groupby("condition").apply(lambda g: (g[m] == g["true_gesture"]).mean())
            print(f"  {short[m]:10s} " + "  ".join(f"{c}: {acc[c]:.0%}" for c, _, _ in CONDITIONS if c in acc))
    print(f"\nWrote {len(df)} sample inputs to {OUT_IN}/ and predictions to {OUT_OUT}/")


if __name__ == "__main__":
    main()
