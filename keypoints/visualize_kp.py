"""Failure analysis for the keypoint method: draw the detected landmarks.

    python keypoints/visualize_kp.py                               # 40% rectangle occlusion
    python keypoints/visualize_kp.py --kind noise --level 50
    python keypoints/visualize_kp.py --kind occlusion_object --level 0.4 --n 10

Each row: clean image with landmarks, then the degraded image with landmarks.
Titles show the true gesture and the prediction ("no hand" when MediaPipe found none).
"""
import argparse
import os
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

import kp_common as K
from common import load_meta, row_to_info
from degrade import degrade


def draw(ax, img, lm, title, ok):
    ax.imshow(img)
    if lm is not None:
        for a, b in K.SKELETON:
            ax.plot([lm[a, 0], lm[b, 0]], [lm[a, 1], lm[b, 1]], color="#ffb000", lw=1.3)
        ax.scatter(lm[:, 0], lm[:, 1], s=9, c="white", edgecolors="#b85c00", linewidths=0.8, zorder=3)
    ax.set_title(title, fontsize=8, color="green" if ok else "red")
    ax.set_xlim(0, 224); ax.set_ylim(224, 0); ax.axis("off")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="occlusion_rect")
    ap.add_argument("--level", type=float, default=0.4)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    with open(K.CLASSIFIER_PATH, "rb") as fh:
        clf = pickle.load(fh)["model"]
    level = int(args.level) if args.kind in ("noise", "lowres") else args.level
    clean = K.load_cache("test", K.condition_key("clean", 0))
    degr = K.load_cache("test", K.condition_key(args.kind, level))
    df = load_meta("test")
    index = clean[4] if len(clean) > 4 else np.arange(len(df))     # rows that were extracted
    picks = np.random.default_rng(args.seed).choice(len(index), args.n, replace=False)

    fig, axes = plt.subplots(args.n, 2, figsize=(4.6, 2.4 * args.n))
    axes = np.atleast_2d(axes)
    for r, j in enumerate(picks):
        i = int(index[j])
        row = df.iloc[i]
        img = Image.open(os.path.join(K.CROPS_DIR, row["path"])).convert("RGB")
        deg_img = degrade(img, args.kind, level, row_to_info(row), np.random.default_rng([0, i]))
        for c, (im, (lms, det, _, y)) in enumerate(((img, clean[:4]), (deg_img, degr[:4]))):
            lm = lms[j] if det[j] else None
            pred = K.CLASSES[int(clf.predict(K.features(lm)[None])[0])] if lm is not None else "no hand"
            ok = pred == K.CLASSES[y[j]]
            draw(axes[r, c], im, lm, f"true: {K.CLASSES[y[j]]} | pred: {pred}", ok)
    fig.suptitle(f"Keypoints: clean vs {args.kind} {level}", fontsize=9, y=0.999)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    out = os.path.join(K.RESULTS_DIR, f"keypoints_landmarks_{args.kind}_{level}.png")
    fig.savefig(out, dpi=130); plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
