"""Make the gesture-list figure for the report: one example crop per gesture class.

    python gesture_examples.py            # saves results/gesture_examples.png
    python gesture_examples.py --seed 3   # pick different examples
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from common import CLASSES, CROPS_DIR, RESULTS_DIR, load_meta

DESCRIPTIONS = {
    "call": "thumb and little finger out", "dislike": "thumb pointing down",
    "fist": "closed hand", "four": "four fingers up, thumb folded",
    "like": "thumb pointing up", "ok": "thumb–index circle, three fingers up",
    "one": "index finger up", "palm": "open hand, five fingers",
    "peace": "index and middle fingers up", "rock": "index and little finger up",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    df = load_meta("test")
    fig, axes = plt.subplots(2, 5, figsize=(12, 5.6))
    for ax, c in zip(axes.flat, CLASSES):
        row = df[df.label == c].sample(1, random_state=args.seed).iloc[0]
        ax.imshow(Image.open(os.path.join(CROPS_DIR, row["path"])).convert("RGB"))
        ax.set_title(f"{c}\n{DESCRIPTIONS.get(c, '')}", fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out = os.path.join(RESULTS_DIR, "gesture_examples.png")
    fig.savefig(out, dpi=140); plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
