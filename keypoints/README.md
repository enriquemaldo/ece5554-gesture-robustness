# Keypoint-based method (MediaPipe landmarks + MLP)

Two phases:
1. **Landmarks:** Google's pre-trained MediaPipe Hand Landmarker finds the 21 hand joints in each crop.
2. **Classification:** the joints are normalized (wrist at the origin, scaled by the
   wrist-to-middle-knuckle length, rotated upright) and turned into geometric features
   (joint angles, fingertip distances, bone-length ratios, hand orientation).
   A small neural network (MLP, 256-128 units) classifies the gesture.

It uses the same hand crops, the same train/val/test split (`data/meta.csv`) and the
same degraded test images (`degrade.py`, same seeds) as the CNN and HOG + SVM.
When MediaPipe finds no hand, the prediction counts as wrong.

## Setup (once)

```bash
pip install mediapipe
```

The first run downloads MediaPipe's hand model (about 8 MB) into `keypoints/`.

## Run (from the project's top folder, not from inside keypoints/)

```bash
python keypoints/extract.py            # 1. landmarks for train, val and every test condition
python keypoints/train_kp.py           # 2. train the classifier (seconds)
python keypoints/evaluate_kp.py        # 3. accuracy, F1, detection rate, confusion matrices, speed
python keypoints/visualize_kp.py       # 4. landmark drawings, clean vs 40% occlusion
python keypoints/visualize_kp.py --kind noise --level 50
python plot_results.py                 # 5. all methods together on the same charts
```

Before the full run, do a quick test on 200 training images (a minute or two):

```bash
python keypoints/extract.py --limit 200
```

It prints the speed (images per second) and the share of hands MediaPipe finds.
Step 1 then processes about 15,000 clean images plus 30 test conditions of the test
set, and prints its progress every 1,000 images with an estimate of the time left.
Each finished condition is saved in `keypoints/cache/`, so if it stops, run it again
and it continues where it left off.

If it is too slow, use part of the test set (the same images in every condition):

```bash
python keypoints/extract.py --max-test 100     # 100 test images per gesture = 1,000 images
```

`--workers 4` runs several processes in parallel; it is off by default because it
can freeze silently if one process crashes.

## Outputs (in results/)

| File | What it shows |
|---|---|
| `keypoints_mediapipe_degradations.csv` | accuracy, macro F1, detection rate and accuracy-when-found for all 22 conditions |
| `keypoints_mediapipe_regions.csv` | fingers vs palm occlusion |
| `keypoints_mediapipe_confusion_*.png` | confusion matrices, with an extra "no hand" column |
| `keypoints_detection_vs_classification.png` | whether failures come from MediaPipe missing the hand or from the classifier |
| `keypoints_landmarks_*.png` | detected landmarks on clean vs degraded images (failure analysis) |
| `keypoints_mediapipe_summary.json` | speed; parameter count and training time are for the MLP only |

## Differences from the proposal

Following the instructor's feedback, and because the team member who planned this
method left the course, the custom YOLO detector and DexYCB-trained ResNet-18 keypoint
network were replaced by Google's pre-trained MediaPipe Hand Landmarker, applied to the
shared hand crops. PCK / joint-error metrics are not reported, because the HaGRID
sample used has no ground-truth landmarks.
