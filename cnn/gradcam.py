"""Grad-CAM heatmaps: where does each model look, on clean vs occluded hands?

Examples:
    python cnn/gradcam.py checkpoints/mobilenet_v3_small_partial_none.pt
    python cnn/gradcam.py checkpoints/mobilenet_v3_small_partial_none.pt checkpoints/mobilenet_v3_small_partial_combined.pt
    python cnn/gradcam.py checkpoints/X.pt --kind occlusion_object --level 0.4 --n 10

Each model gets one figure: rows = test images; columns = clean image, clean
heatmap, degraded image, degraded heatmap (titles show true/predicted labels).
"""
import os
import sys

# Run from the repository root (e.g. python cnn/train.py); make the shared modules importable.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.append(ROOT)

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from common import CLASSES, IMAGENET_MEAN, IMAGENET_STD, RESULTS_DIR, get_device, load_meta
from data import HandCrops
from models import gradcam_layer, load_checkpoint


class GradCAM:
    def __init__(self, model, layer):
        self.model, self.acts, self.grads = model, None, None
        layer.register_forward_hook(self._save)

    def _save(self, module, inputs, output):
        self.acts = output
        output.register_hook(lambda g: setattr(self, "grads", g))

    def __call__(self, x):
        """Returns (heatmap HxW in [0,1], predicted class) for a single image tensor."""
        self.model.zero_grad()
        out = self.model(x.unsqueeze(0))
        pred = int(out.argmax(1))
        out[0, pred].backward()
        weights = self.grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.acts).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam - cam.min()
        return (cam / (cam.max() + 1e-8)).detach().cpu().numpy(), pred


def to_image(t):
    img = t.cpu().numpy().transpose(1, 2, 0) * IMAGENET_STD + IMAGENET_MEAN
    return np.clip(img, 0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoints", nargs="+")
    ap.add_argument("--kind", default="occlusion_rect")
    ap.add_argument("--level", type=float, default=0.4)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    device = get_device()
    test_df = load_meta("test").sample(args.n, random_state=args.seed)
    clean_ds = HandCrops(test_df)
    degraded_ds = HandCrops(test_df, kind=args.kind, level=args.level)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    for path in args.checkpoints:
        model, ckpt = load_checkpoint(path, device)
        for p in model.parameters():      # gradients are needed for Grad-CAM
            p.requires_grad = True
        cam = GradCAM(model, gradcam_layer(model, ckpt["backbone"]))
        fig, axes = plt.subplots(args.n, 4, figsize=(8, 2.1 * args.n))
        axes = np.atleast_2d(axes)
        for r in range(args.n):
            for c, ds in enumerate((clean_ds, degraded_ds)):
                x, y = ds[r]
                heat, pred = cam(x.to(device))
                img = to_image(x)
                ok = "✓" if pred == y else "✗"
                axes[r, 2 * c].imshow(img)
                axes[r, 2 * c].set_title(f"true: {CLASSES[y]}", fontsize=7)
                axes[r, 2 * c + 1].imshow(img)
                axes[r, 2 * c + 1].imshow(heat, cmap="jet", alpha=0.45)
                axes[r, 2 * c + 1].set_title(f"pred: {CLASSES[pred]} {ok}", fontsize=7,
                                             color="green" if pred == y else "red")
        for ax in axes.flat:
            ax.axis("off")
        fig.suptitle(f"{ckpt['name']}  |  clean vs {args.kind} {args.level}", fontsize=9, y=0.999)
        fig.tight_layout(rect=(0, 0, 1, 0.985))
        out = os.path.join(RESULTS_DIR, f"gradcam_{ckpt['name']}_{args.kind}_{args.level}.png")
        fig.savefig(out, dpi=130)
        plt.close(fig)
        print(f"Saved {out}")


if __name__ == "__main__":
    main()
