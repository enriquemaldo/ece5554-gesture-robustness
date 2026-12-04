"""Step 3: test trained models on clean, degraded, region-occluded, and real images.

Examples:
    python cnn/evaluate.py checkpoints/mobilenet_v3_small_partial_none.pt            # clean + all degradations
    python cnn/evaluate.py checkpoints/*.pt                                          # every model
    python cnn/evaluate.py checkpoints/X.pt --tta                                    # with test-time augmentation
    python cnn/evaluate.py checkpoints/*.pt --regions                                # fingers vs palm (Exp. 4)
    python cnn/evaluate.py checkpoints/*.pt --real                                   # your recorded set (Exp. 6)

Writes results/<model>[_tta]_<set>.csv, a summary json, and confusion matrices.
"""
import os
import sys

# Run from the repository root (e.g. python cnn/train.py); make the shared modules importable.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.append(ROOT)

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch.utils.data import DataLoader

from common import CLASSES, RESULTS_DIR, get_device, load_meta
from data import HandCrops, RealSet
from degrade import test_conditions
from models import load_checkpoint


def tta_views(x):
    """Original, mirrored, slightly zoomed, and zoomed+mirrored copies of a batch."""
    s = x.shape[-1]
    c = int(round(s * 0.05))
    zoom = F.interpolate(x[..., c:s - c, c:s - c], size=(s, s), mode="bilinear", align_corners=False)
    return [x, torch.flip(x, dims=[3]), zoom, torch.flip(zoom, dims=[3])]


@torch.no_grad()
def predict(model, loader, device, tta=False):
    ys, preds = [], []
    for x, y in loader:
        x = x.to(device)
        if tta:
            probs = torch.stack([F.softmax(model(v), 1) for v in tta_views(x)]).mean(0)
        else:
            probs = F.softmax(model(x), 1)
        preds.append(probs.argmax(1).cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(ys), np.concatenate(preds)


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


@torch.no_grad()
def measure_fps(model, device, tta=False, runs=100):
    x = torch.randn(1, 3, 224, 224, device=device)
    fn = (lambda: [model(v) for v in tta_views(x)]) if tta else (lambda: model(x))
    for _ in range(20):
        fn()
    _sync(device)
    t0 = time.perf_counter()
    for _ in range(runs):
        fn()
    _sync(device)
    return runs / (time.perf_counter() - t0)


def save_confusion_png(cm, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            if cmn[i, j] >= 0.01:
                ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=6,
                        color="white" if cmn[i, j] > 0.5 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def evaluate_model(path, args, device):
    model, ckpt = load_checkpoint(path, device)
    name = ckpt["name"] + ("_tta" if args.tta else "")
    print(f"\n=== {name} ===")
    os.makedirs(RESULTS_DIR, exist_ok=True)
    loader_kw = dict(batch_size=args.batch_size, num_workers=args.workers)

    if args.real:
        jobs = [("real", None, None, DataLoader(RealSet(), **loader_kw))]
        tag = "real"
    else:
        test_df = load_meta("test")
        if args.max_test:
            test_df = test_df.sample(min(args.max_test, len(test_df)), random_state=0)
        if args.regions:
            conds = [(k, lvl, r) for k in ("occlusion_rect", "occlusion_object")
                     for lvl in (0.25, 0.40) for r in ("fingers", "palm")]
            tag = "regions"
        else:
            conds = [(k, lvl, None) for k, lvl in test_conditions()]
            tag = "degradations"
        jobs = [(k, lvl, r, DataLoader(HandCrops(test_df, kind=k, level=lvl, region=r), **loader_kw))
                for k, lvl, r in conds]

    rows, confusions = [], {}
    for kind, level, region, loader in jobs:
        if len(loader.dataset) == 0:
            print("  no images found, skipping")
            continue
        y, p = predict(model, loader, device, tta=args.tta)
        acc = accuracy_score(y, p)
        f1 = f1_score(y, p, average="macro", labels=list(range(len(CLASSES))), zero_division=0)
        key = f"{kind}_{level}" + (f"_{region}" if region else "")
        confusions[key] = confusion_matrix(y, p, labels=list(range(len(CLASSES))))
        rows.append({"model": name, "kind": kind, "level": level, "region": region or "",
                     "accuracy": acc, "macro_f1": f1, "n": len(y)})
        print(f"  {key:28s} acc {acc:.3f}  macro-F1 {f1:.3f}")

    if not rows:
        return
    pd.DataFrame(rows).to_csv(os.path.join(RESULTS_DIR, f"{name}_{tag}.csv"), index=False)
    np.savez(os.path.join(RESULTS_DIR, f"{name}_{tag}_confusion.npz"), **confusions)
    for key in ("clean_0", "occlusion_rect_0.4", "real_None"):
        if key in confusions:
            save_confusion_png(confusions[key], f"{name}: {key}",
                               os.path.join(RESULTS_DIR, f"{name}_confusion_{key}.png"))

    if tag == "degradations":
        n_params = sum(p.numel() for p in model.parameters())
        summary = {"model": name, "backbone": ckpt["backbone"],
                   "finetune": ckpt["args"]["finetune"], "aug": ckpt["args"]["aug"], "tta": args.tta,
                   "params_millions": n_params / 1e6, "train_time_min": ckpt["train_time_s"] / 60,
                   "fps": measure_fps(model, device, tta=args.tta), "device": str(device)}
        with open(os.path.join(RESULTS_DIR, f"{name}_summary.json"), "w") as fh:
            json.dump(summary, fh, indent=2)
        print(f"  speed: {summary['fps']:.0f} images/s on {device}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoints", nargs="+")
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--regions", action="store_true", help="fingers vs palm occlusion (Exp. 4)")
    ap.add_argument("--real", action="store_true", help="evaluate on data/real (Exp. 6)")
    ap.add_argument("--max-test", type=int, default=0, help="subset of the test set (0 = all)")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    device = get_device()
    for path in args.checkpoints:
        evaluate_model(path, args, device)


if __name__ == "__main__":
    main()
