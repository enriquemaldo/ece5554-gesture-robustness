"""Shared pieces of the keypoint method: MediaPipe detector, geometric features, paths.

Method: 21 hand landmarks from Google's MediaPipe Hand Landmarker (pre-trained),
normalized and turned into geometric features, then classified by a small MLP.
"""
import os
import sys
import urllib.request

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from common import CLASSES, CROPS_DIR, RESULTS_DIR  # noqa: E402

KP_DIR = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(KP_DIR, "cache")
MODEL_PATH = os.path.join(KP_DIR, "hand_landmarker.task")
CLASSIFIER_PATH = os.path.join(KP_DIR, "keypoint_mlp.pkl")
MODEL_NAME = "keypoints_mediapipe"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/latest/hand_landmarker.task")

# Landmark index groups (MediaPipe order)
FINGER_CHAINS = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20]]
TIPS = [4, 8, 12, 16, 20]
PALM = [0, 5, 9, 13, 17]
BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (0, 9), (9, 10),
         (10, 11), (11, 12), (0, 13), (13, 14), (14, 15), (15, 16), (0, 17), (17, 18), (18, 19), (19, 20)]
SKELETON = BONES + [(5, 9), (9, 13), (13, 17)]


def ensure_model():
    """Download MediaPipe's hand landmark model the first time (about 8 MB)."""
    if not os.path.exists(MODEL_PATH) or os.path.getsize(MODEL_PATH) < 100_000:
        print(f"Downloading MediaPipe hand model to {MODEL_PATH} ...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    return MODEL_PATH


class Detector:
    """MediaPipe Hand Landmarker on one hand crop at a time.

    The crop is padded first (pad = fraction of the crop size on each side): MediaPipe's
    palm detector finds hands more reliably when the hand does not fill the whole image.
    Returns (landmarks, score): landmarks is a (21, 3) array in crop pixel coordinates
    (x, y, z), or None when no hand is found; score is MediaPipe's hand confidence.
    """

    def __init__(self, pad=0.25, min_conf=0.3):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        self.mp, self.pad = mp, pad
        opts = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=ensure_model()),
            running_mode=vision.RunningMode.IMAGE, num_hands=1,
            min_hand_detection_confidence=min_conf, min_hand_presence_confidence=min_conf,
            min_tracking_confidence=min_conf)
        self.landmarker = vision.HandLandmarker.create_from_options(opts)

    def __call__(self, img):
        arr = np.ascontiguousarray(np.asarray(img.convert("RGB")))
        h, w = arr.shape[:2]
        p = int(round(self.pad * w))
        if p:
            arr = cv2.copyMakeBorder(arr, p, p, p, p, cv2.BORDER_CONSTANT, value=(114, 114, 114))
        H, W = arr.shape[:2]
        res = self.landmarker.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=arr))
        if not res.hand_landmarks:
            return None, 0.0
        lm = np.array([[q.x * W - p, q.y * H - p, q.z * W] for q in res.hand_landmarks[0]], np.float32)
        score = float(res.handedness[0][0].score) if res.handedness else 1.0
        return lm, score


def condition_key(kind, level, region=None):
    return f"{kind}_{level}" + (f"_{region}" if region else "")


def cache_path(split, key):
    return os.path.join(CACHE_DIR, f"{split}__{key}.npz")


def region_conditions():
    return [("occlusion_rect", 0.25, "fingers"), ("occlusion_rect", 0.25, "palm"),
            ("occlusion_rect", 0.4, "fingers"), ("occlusion_rect", 0.4, "palm"),
            ("occlusion_object", 0.25, "fingers"), ("occlusion_object", 0.25, "palm"),
            ("occlusion_object", 0.4, "fingers"), ("occlusion_object", 0.4, "palm")]


def mirror(lm, width=224):
    """Left-right mirror of landmarks, used as training augmentation."""
    out = lm.copy()
    out[:, 0] = width - out[:, 0]
    out[:, 2] = out[:, 2]
    return out


def _unit(v):
    return v / (np.linalg.norm(v) + 1e-6)


def features(lm):
    """Geometric features of one hand (21 landmarks in pixel coordinates).

    1. Normalize: wrist at the origin, divided by the wrist-to-middle-MCP length, and
       rotated so the wrist-to-middle-MCP axis points straight up.
    2. Compute: normalized coordinates, joint flexion angles, fingertip-to-palm and
       fingertip-to-fingertip distances, bone-length ratios, plus the hand's original
       orientation in the image (needed to tell 'like' from 'dislike').
    """
    lm = np.asarray(lm, np.float64)
    xy = lm[:, :2]
    v = xy[9] - xy[0]
    scale = np.linalg.norm(v) + 1e-6
    theta = np.arctan2(v[1], v[0])
    phi = -np.pi / 2 - theta                       # rotate v onto "up" (0, -1)
    R = np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]])
    q2 = (xy - xy[0]) @ R.T / scale
    qz = (lm[:, 2] - lm[0, 2]) / scale
    q = np.column_stack([q2, qz])                  # (21, 3) normalized hand

    angles = []
    for chain in FINGER_CHAINS:
        pts = [0] + chain
        for a, b, c in zip(pts[:-2], pts[1:-1], pts[2:]):
            angles.append(np.dot(_unit(q[a] - q[b]), _unit(q[c] - q[b])))  # cos of joint angle
    palm_c = q[PALM].mean(0)
    tip_palm = [np.linalg.norm(q[t] - palm_c) for t in TIPS]
    tip_tip = [np.linalg.norm(q[TIPS[i]] - q[TIPS[j]]) for i in range(5) for j in range(i + 1, 5)]
    bones = [np.linalg.norm(q[a] - q[b]) for a, b in BONES]
    orient = list(_unit(v)) + list(_unit(xy[4] - xy[2]))
    return np.concatenate([q.ravel(), angles, tip_palm, tip_tip, bones, orient]).astype(np.float32)


def load_cache(split, key):
    d = np.load(cache_path(split, key))
    out = (d["landmarks"], d["detected"].astype(bool), d["score"], d["labels"])
    return out + ((d["index"],) if "index" in d.files else ())


# ---------------------------------------------------------------------------
# Hang protection: MediaPipe occasionally freezes on an image. SafeDetector runs the
# Detector in a helper process; if one image takes longer than `timeout` seconds,
# the helper is restarted and that image counts as "no hand found".
# ---------------------------------------------------------------------------
def _detector_loop(conn, pad, min_conf):
    from PIL import Image
    det = Detector(pad=pad, min_conf=min_conf)
    while True:
        try:
            arr = conn.recv()
        except (EOFError, OSError, KeyboardInterrupt):
            break                               # main script finished or was stopped
        if arr is None:
            break
        conn.send(det(Image.fromarray(arr)))


class SafeDetector:
    def __init__(self, pad=0.25, min_conf=0.3, timeout=10.0):
        self.args, self.timeout, self.hangs = (pad, min_conf), timeout, []
        self._start()

    def _start(self):
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        self.conn, child = ctx.Pipe()
        self.proc = ctx.Process(target=_detector_loop, args=(child, *self.args), daemon=True)
        self.proc.start()
        self._first = True                      # allow extra time while the model loads

    def __call__(self, img, tag=None):
        self.conn.send(np.ascontiguousarray(np.asarray(img.convert("RGB"))))
        wait = self.timeout + (60 if self._first else 0)
        if self.conn.poll(wait):
            self._first = False
            return self.conn.recv()
        print(f"    MediaPipe froze on image {tag}; restarting it and counting the image as 'no hand'",
              flush=True)
        self.hangs.append(tag)
        self.proc.kill(); self.proc.join()
        self._start()
        return None, 0.0

    def close(self):
        try:
            self.conn.send(None)
            self.proc.join(timeout=5)
        except Exception:
            pass
        if self.proc.is_alive():
            self.proc.kill()
