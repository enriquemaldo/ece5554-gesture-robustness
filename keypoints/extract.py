"""Step 1 of the keypoint method: run MediaPipe on every crop and cache the landmarks.

Run from the project's top folder:
    python keypoints/extract.py                 # train + val (clean) and test (all conditions)
    python keypoints/extract.py --splits test   # only the test conditions
    python keypoints/extract.py --limit 200     # quick test: 200 training images, nothing saved
    python keypoints/extract.py --workers 0     # one process, no worker pool (default)
    python keypoints/extract.py --workers 4     # several processes, faster if it works on your Mac

Test images are degraded with the shared degrade.py and the same seeds as the CNN,
so every method sees identical images. Results are cached in keypoints/cache/ and
skipped if already there (delete the folder to recompute).
"""
import argparse
import os
import time
from multiprocessing import Pool

import numpy as np
from PIL import Image

import kp_common as K
from common import load_meta, row_to_info
from degrade import degrade, test_conditions

_det = None


def _init(pad, min_conf, timeout=10.0):
    global _det
    _det = K.SafeDetector(pad=pad, min_conf=min_conf, timeout=timeout)


def _work(task):
    i, path, info, kind, level, region = task
    img = Image.open(os.path.join(K.CROPS_DIR, path)).convert("RGB")
    if kind != "clean":
        img = degrade(img, kind, level, info, np.random.default_rng([0, i]), region=region)
    lm, score = _det(img, tag=f"{kind}_{level} row {i} ({path})")
    return i, lm, score


def run_condition(pool, df, split, kind, level, region=None, save=True):
    key = K.condition_key(kind, level, region)
    out = K.cache_path(split, key)
    if save and os.path.exists(out):
        print(f"  {split:5s} {key:30s} cached", flush=True)
        return
    t0 = time.time()
    # i = row position in the full split (keeps the same degradation seeds as the CNN);
    # j = position in this (possibly reduced) set
    pos = {i: j for j, i in enumerate(df.index)}
    tasks = [(i, row["path"], row_to_info(row), kind, level, region) for i, row in df.iterrows()]
    lms = np.zeros((len(df), 21, 3), np.float32)
    detected = np.zeros(len(df), bool)
    scores = np.zeros(len(df), np.float32)
    results = pool.imap_unordered(_work, tasks, chunksize=8) if pool else map(_work, tasks)
    step = 100 if not save else 1000
    for n, (i, lm, score) in enumerate(results, 1):
        j = pos[i]
        if lm is not None:
            lms[j], detected[j], scores[j] = lm, True, score
        if n % step == 0:
            rate = n / (time.time() - t0)
            print(f"    {split} {key}: {n}/{len(tasks)}  hand found {detected.sum() / n:.1%}  "
                  f"({rate:.0f} img/s, ~{(len(tasks) - n) / rate / 60:.0f} min left)", flush=True)
    if not save:
        print(f"Quick test: hand found in {detected.mean():.1%} of {len(df)} images, "
              f"{len(df) / (time.time() - t0):.1f} images/s", flush=True)
        return
    np.savez_compressed(out, landmarks=lms, detected=detected, score=scores,
                        labels=df["label_idx"].to_numpy(), index=df.index.to_numpy())
    print(f"  {split:5s} {key:30s} hand found in {detected.mean():6.1%}  ({time.time() - t0:.0f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--workers", type=int, default=0, help="0 = single process")
    ap.add_argument("--limit", type=int, default=0, help="quick test on this many training images; saves nothing")
    ap.add_argument("--max-test", type=int, default=0,
                    help="use this many test images per class (0 = all); same images in every condition")
    ap.add_argument("--pad", type=float, default=0.25, help="padding around the crop before MediaPipe")
    ap.add_argument("--min-conf", type=float, default=0.3)
    ap.add_argument("--timeout", type=float, default=10.0, help="seconds before a frozen image is skipped")
    args = ap.parse_args()

    K.ensure_model()
    os.makedirs(K.CACHE_DIR, exist_ok=True)
    if args.limit:
        _init(args.pad, args.min_conf, args.timeout)
        run_condition(None, load_meta("train").head(args.limit), "train", "clean", 0, save=False)
        return
    if args.workers > 0:
        pool = Pool(args.workers, initializer=_init, initargs=(args.pad, args.min_conf, args.timeout))
    else:
        _init(args.pad, args.min_conf, args.timeout)
        pool = None
    try:
        for split in args.splits:
            df = load_meta(split)
            if split == "test" and args.max_test:
                df = df.groupby("label", sort=False).head(args.max_test)
            print(f"{split}: {len(df)} images", flush=True)
            if split != "test":
                run_condition(pool, df, split, "clean", 0)
                continue
            for kind, level in test_conditions():
                run_condition(pool, df, split, kind, level)
            for kind, level, region in K.region_conditions():
                run_condition(pool, df, split, kind, level, region)
    finally:
        if pool:
            pool.terminate()
        elif _det is not None:
            if _det.hangs:
                print(f"{len(_det.hangs)} image(s) froze MediaPipe and were counted as 'no hand'.")
            _det.close()


if __name__ == "__main__":
    main()
