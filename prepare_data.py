"""Step 1: crop the hands out of HaGRID images and split by subject.

Usage:
    python prepare_data.py --hagrid path/to/hagrid-sample-30k-384p

The script searches the folder you give it for the annotation .json files and
the images, so it works with the Kaggle HaGRID samples whatever their exact
folder layout. It writes:
    data/crops/<split>/<class>/<image_id>.jpg   224x224 hand crops
    data/meta.csv                               one row per crop
"""
import argparse
import glob
import json
import os
import random
from collections import defaultdict

import pandas as pd
from PIL import Image

from common import CLASSES, CROP_MARGIN, CROP_SIZE, CROPS_DIR, META_CSV

IMAGE_EXTS = (".jpg", ".jpeg", ".png")


def find_images(root):
    index = {}
    for dirpath, _, files in os.walk(root):
        for f in files:
            if f.lower().endswith(IMAGE_EXTS):
                index[os.path.splitext(f)[0]] = os.path.join(dirpath, f)
    return index


def find_annotations(root):
    """Yield (image_id, annotation) from every HaGRID-style json under root."""
    for path in glob.glob(os.path.join(root, "**", "*.json"), recursive=True):
        try:
            with open(path) as fh:
                data = json.load(fh)
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        if not isinstance(data, dict):
            continue
        for image_id, ann in data.items():
            if isinstance(ann, dict) and "bboxes" in ann and "labels" in ann:
                yield image_id, ann


def get_landmarks(ann, hand_idx):
    """Return 21 (x, y) normalized points for one hand, or None."""
    lms = ann.get("hand_landmarks") or ann.get("landmarks")
    if not isinstance(lms, list) or hand_idx >= len(lms):
        return None
    pts = lms[hand_idx]
    if not isinstance(pts, list) or len(pts) != 21:
        return None
    try:
        return [(float(p[0]), float(p[1])) for p in pts]
    except (TypeError, IndexError, ValueError):
        return None


def crop_hand(img, box_norm, landmarks_norm):
    """Square crop around the hand. Returns crop, hand box and landmarks in crop px."""
    W, H = img.size
    bx, by, bw, bh = box_norm[0] * W, box_norm[1] * H, box_norm[2] * W, box_norm[3] * H
    side = max(bw, bh) * (1 + 2 * CROP_MARGIN)
    cx, cy = bx + bw / 2, by + bh / 2
    x0, y0 = cx - side / 2, cy - side / 2
    crop = img.crop((round(x0), round(y0), round(x0 + side), round(y0 + side)))
    crop = crop.resize((CROP_SIZE, CROP_SIZE), Image.BILINEAR)
    s = CROP_SIZE / side
    hand_box = ((bx - x0) * s, (by - y0) * s, bw * s, bh * s)
    lm = None
    if landmarks_norm is not None:
        lm = [[round((x * W - x0) * s, 1), round((y * H - y0) * s, 1)]
              for x, y in landmarks_norm]
    return crop, hand_box, lm


def split_by_user(rows, seed=0, fractions=(0.70, 0.15, 0.15)):
    """Assign whole subjects to train/val/test so no person is in two splits."""
    by_user = defaultdict(list)
    for r in rows:
        by_user[r["user_id"]].append(r)
    users = sorted(by_user)
    random.Random(seed).shuffle(users)
    total = len(rows)
    cut1, cut2 = fractions[0] * total, (fractions[0] + fractions[1]) * total
    count = 0
    for u in users:
        split = "train" if count < cut1 else "val" if count < cut2 else "test"
        for r in by_user[u]:
            r["split"] = split
        count += len(by_user[u])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hagrid", required=True, help="folder containing the HaGRID download")
    ap.add_argument("--max-per-class", type=int, default=0, help="0 = use all images")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    print("Indexing images...")
    images = find_images(args.hagrid)
    print(f"  found {len(images)} images")

    rows, per_class = [], defaultdict(int)
    missing = 0
    for image_id, ann in find_annotations(args.hagrid):
        for hand_idx, (box, label) in enumerate(zip(ann["bboxes"], ann["labels"])):
            if label not in CLASSES:
                continue          # skips "no_gesture" hands and unused classes
            if args.max_per_class and per_class[label] >= args.max_per_class:
                continue
            if image_id not in images:
                missing += 1
                continue
            rows.append({"image_id": image_id, "src": images[image_id], "label": label,
                         "box": box, "landmarks": get_landmarks(ann, hand_idx),
                         "user_id": ann.get("user_id") or image_id})
            per_class[label] += 1
            break                 # one gesture hand per image

    if not rows:
        raise SystemExit("No usable annotations found. Check the --hagrid path.")
    if missing:
        print(f"  {missing} annotations had no matching image (skipped)")
    split_by_user(rows, args.seed)

    print(f"Cropping {len(rows)} hands...")
    out = []
    for i, r in enumerate(rows):
        img = Image.open(r["src"]).convert("RGB")
        crop, (hx, hy, hw, hh), lm = crop_hand(img, r["box"], r["landmarks"])
        rel = os.path.join(r["split"], r["label"], f"{r['image_id']}.jpg")
        dst = os.path.join(CROPS_DIR, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        crop.save(dst, quality=95)
        out.append({"path": rel, "label": r["label"], "label_idx": CLASSES.index(r["label"]),
                    "split": r["split"], "user_id": r["user_id"],
                    "hx": round(hx, 1), "hy": round(hy, 1), "hw": round(hw, 1), "hh": round(hh, 1),
                    "landmarks": json.dumps(lm) if lm else ""})
        if (i + 1) % 2000 == 0:
            print(f"  {i + 1}/{len(rows)}")

    df = pd.DataFrame(out)
    df.to_csv(META_CSV, index=False)
    print("\nImages per split and class:")
    print(df.pivot_table(index="label", columns="split", values="path", aggfunc="count", fill_value=0))
    print(f"\nSubjects per split: {df.groupby('split')['user_id'].nunique().to_dict()}")
    print(f"Crops with landmarks: {(df['landmarks'] != '').mean():.0%}")
    print(f"Wrote {META_CSV}")


if __name__ == "__main__":
    main()
