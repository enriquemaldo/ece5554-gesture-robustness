"""Occlusions and image degradations, used for testing and for training augmentation.

Every function takes and returns a 224x224 RGB PIL image. `info` holds the hand
box (and landmarks, when available) in crop pixel coordinates, so occlusion
percentages are always measured relative to the hand, not the whole crop.

Preview every condition on one test image:
    python degrade.py --preview
"""
import argparse
import glob
import os

import cv2
import numpy as np
from PIL import Image

from common import OBJECTS_DIR, RESULTS_DIR, load_meta, row_to_info, CROPS_DIR

# Test conditions: degradation type -> severity levels
TEST_LEVELS = {
    "occlusion_rect":   [0.10, 0.25, 0.40, 0.60],   # fraction of hand box covered
    "occlusion_noise":  [0.10, 0.25, 0.40, 0.60],
    "occlusion_object": [0.10, 0.25, 0.40, 0.60],
    "blur":             [1.5, 3.0, 5.0],             # Gaussian sigma (px)
    "noise":            [15, 30, 50],                # Gaussian noise std (0-255)
    "lowres":           [2, 4, 8],                   # downscale factor
}
# Optional extra degradations (not in the proposal). To test them too, copy
# these into TEST_LEVELS above:
#   "lowlight": [0.5, 0.3, 0.15],   # brightness multiplier
#   "jpeg":     [30, 15, 5],        # JPEG quality

# Hand landmark indices (MediaPipe / HaGRID order)
FINGER_POINTS = [3, 4, 7, 8, 11, 12, 15, 16, 19, 20]
PALM_POINTS = [0, 1, 5, 9, 13, 17]

_objects = None


def _load_objects():
    """Load transparent PNG cutouts from data/objects (once)."""
    global _objects
    if _objects is None:
        _objects = []
        for p in sorted(glob.glob(os.path.join(OBJECTS_DIR, "*.png"))):
            im = Image.open(p).convert("RGBA")
            if np.asarray(im)[..., 3].mean() > 10:     # skip images with no transparency info
                _objects.append(im)
        if not _objects:
            print(f"[degrade] No PNG cutouts in {OBJECTS_DIR}; using synthetic shapes instead.")
    return _objects


def _synthetic_object(w, h, rng):
    """Random textured blob, used when no real cutouts are available."""
    canvas = np.zeros((h, w, 4), np.uint8)
    color = rng.integers(0, 256, 3)
    texture = np.clip(color + rng.normal(0, 25, (h, w, 3)), 0, 255).astype(np.uint8)
    canvas[..., :3] = texture
    mask = np.zeros((h, w), np.uint8)
    if rng.random() < 0.5:
        cv2.ellipse(mask, (w // 2, h // 2), (w // 2, h // 2), float(rng.uniform(0, 180)), 0, 360, 255, -1)
    else:
        n = int(rng.integers(5, 9))
        ang = np.sort(rng.uniform(0, 2 * np.pi, n))
        r = rng.uniform(0.6, 1.0, n)
        pts = np.stack([w / 2 + r * w / 2 * np.cos(ang), h / 2 + r * h / 2 * np.sin(ang)], 1)
        cv2.fillPoly(mask, [pts.astype(np.int32)], 255)
    canvas[..., 3] = mask
    return Image.fromarray(canvas, "RGBA")


def _region_center(info, region):
    """Center of the fingers or palm region, from landmarks or the hand box."""
    bx, by, bw, bh = info["box"]
    lm = info.get("landmarks")
    if lm:
        idx = FINGER_POINTS if region == "fingers" else PALM_POINTS
        pts = np.array([lm[i] for i in idx])
        return float(pts[:, 0].mean()), float(pts[:, 1].mean())
    # Fallback: fingers are in the top half of the box (bottom half for "inverted" gestures)
    label = info.get("label_name", "")
    fingers_top = "inverted" not in label and label != "dislike"   # dislike: thumb points down
    top = (bx + bw / 2, by + bh * 0.25)
    bottom = (bx + bw / 2, by + bh * 0.75)
    if region == "fingers":
        return top if fingers_top else bottom
    return bottom if fingers_top else top


def _occluder_rect(info, frac, rng, region=None, fill_ratio=1.0):
    """Choose an (x, y, w, h) rectangle covering `frac` of the hand box."""
    bx, by, bw, bh = info["box"]
    area = frac * bw * bh / fill_ratio
    # Objects are not solid rectangles, so their box may be a bit larger than the hand box
    max_w, max_h = bw / np.sqrt(fill_ratio), bh / np.sqrt(fill_ratio)
    ar = rng.uniform(0.5, 2.0)
    w, h = np.sqrt(area * ar), np.sqrt(area / ar)
    if w > max_w:
        w = max_w; h = area / w
    if h > max_h:
        h = max_h; w = min(max_w, area / h)
    if region is None:
        x = bx + rng.uniform(0.0, max(0.0, bw - w)) if w <= bw else bx - (w - bw) / 2
        y = by + rng.uniform(0.0, max(0.0, bh - h)) if h <= bh else by - (h - bh) / 2
    else:
        cx, cy = _region_center(info, region)
        x, y = cx - w / 2, cy - h / 2
    size = 224
    x = float(np.clip(x, 0, max(0, size - w)))
    y = float(np.clip(y, 0, max(0, size - h)))
    return int(round(x)), int(round(y)), max(1, int(round(w))), max(1, int(round(h)))


def occlude(img, info, frac, rng, style="rect", region=None):
    arr = np.asarray(img).copy()
    if style == "object":
        objs = _load_objects()
        obj = objs[int(rng.integers(len(objs)))] if objs else None
        fill = (np.asarray(obj)[..., 3] > 127).mean() if obj is not None else 0.75
        x, y, w, h = _occluder_rect(info, frac, rng, region, fill_ratio=max(fill, 0.3))
        if obj is None:
            obj = _synthetic_object(w, h, rng)
        else:
            obj = obj.resize((w, h), Image.BILINEAR)
            if rng.random() < 0.5:
                obj = obj.transpose(Image.FLIP_LEFT_RIGHT)
        out = img.copy()
        out.paste(obj, (x, y), obj)
        return out
    x, y, w, h = _occluder_rect(info, frac, rng, region)
    if style == "rect":
        arr[y:y + h, x:x + w] = rng.integers(0, 256, 3)
    elif style == "noise":
        patch = arr[y:y + h, x:x + w]
        arr[y:y + h, x:x + w] = rng.integers(0, 256, patch.shape)
    else:
        raise ValueError(style)
    return Image.fromarray(arr)


def blur(img, sigma):
    return Image.fromarray(cv2.GaussianBlur(np.asarray(img), (0, 0), sigma))


def noise(img, std, rng):
    arr = np.asarray(img).astype(np.float32) + rng.normal(0, std, (224, 224, 3))
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def lowlight(img, factor):
    arr = np.asarray(img).astype(np.float32) * factor
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def lowres(img, factor):
    arr = np.asarray(img)
    small = cv2.resize(arr, (224 // factor, 224 // factor), interpolation=cv2.INTER_AREA)
    return Image.fromarray(cv2.resize(small, (224, 224), interpolation=cv2.INTER_LINEAR))


def jpeg(img, quality):
    ok, buf = cv2.imencode(".jpg", np.asarray(img)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    return Image.fromarray(cv2.imdecode(buf, cv2.IMREAD_COLOR)[..., ::-1])


def degrade(img, kind, level, info, rng, region=None):
    """Apply one test condition. kind='clean' returns the image unchanged."""
    if kind == "clean":
        return img
    if kind.startswith("occlusion_"):
        return occlude(img, info, level, rng, style=kind.split("_", 1)[1], region=region)
    if kind == "blur":
        return blur(img, level)
    if kind == "noise":
        return noise(img, level, rng)
    if kind == "lowlight":
        return lowlight(img, level)
    if kind == "lowres":
        return lowres(img, int(level))
    if kind == "jpeg":
        return jpeg(img, level)
    raise ValueError(kind)


def test_conditions(include_clean=True):
    conds = [("clean", 0)] if include_clean else []
    for kind, levels in TEST_LEVELS.items():
        conds += [(kind, lvl) for lvl in levels]
    return conds


def random_training_degradation(img, info, rng, mode):
    """Training-time augmentation for the 'objects' and 'combined' modes."""
    if mode == "objects":
        if rng.random() < 0.5:
            return occlude(img, info, rng.uniform(0.1, 0.6), rng, style="object")
        return img
    if mode == "combined":
        if rng.random() > 0.7:
            return img
        kind = rng.choice(list(TEST_LEVELS))
        if kind.startswith("occlusion_"):
            return occlude(img, info, rng.uniform(0.1, 0.6), rng, style=kind.split("_", 1)[1])
        if kind == "blur":
            return blur(img, rng.uniform(0.5, 5.0))
        if kind == "noise":
            return noise(img, rng.uniform(5, 50), rng)
        if kind == "lowlight":
            return lowlight(img, rng.uniform(0.15, 0.9))
        if kind == "lowres":
            return lowres(img, int(rng.choice([2, 3, 4, 6, 8])))
        return jpeg(img, rng.uniform(5, 60))
    return img


def preview(n_images=1, seed=0):
    """Save a grid showing every test condition on a few test images."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    df = load_meta("test").sample(n_images, random_state=seed)
    conds = test_conditions() + [("occlusion_rect", 0.4, "fingers"), ("occlusion_rect", 0.4, "palm")]
    for k, (_, row) in enumerate(df.iterrows()):
        img = Image.open(os.path.join(CROPS_DIR, row["path"])).convert("RGB")
        info = row_to_info(row)
        cols = 6
        rows = int(np.ceil(len(conds) / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.2, rows * 2.4))
        for ax, c in zip(axes.flat, conds):
            kind, level = c[0], c[1]
            region = c[2] if len(c) > 2 else None
            out = degrade(img, kind, level, info, np.random.default_rng(seed), region=region)
            ax.imshow(out)
            title = kind if kind == "clean" else f"{kind}\n{level}" + (f" {region}" if region else "")
            ax.set_title(title, fontsize=7)
        for ax in axes.flat:
            ax.axis("off")
        bx, by, bw, bh = info["box"]
        axes.flat[0].add_patch(plt.Rectangle((bx, by), bw, bh, fill=False, color="lime", lw=1))
        os.makedirs(RESULTS_DIR, exist_ok=True)
        out_path = os.path.join(RESULTS_DIR, f"degradation_preview_{k}.png")
        fig.tight_layout()
        fig.savefig(out_path, dpi=120)
        plt.close(fig)
        print(f"Saved {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--n", type=int, default=2)
    args = ap.parse_args()
    if args.preview:
        preview(args.n)
