# Robustness of Hand Gesture Recognition Under Occlusion and Image Degradation

ECE 5554 Computer Vision, Fall 2026 · Curtis Zgoda, Enrique Maldonado

We compare three ways of recognizing 10 hand gestures from the HaGRID dataset (a fine-tuned
CNN, HOG features with gradient-boosted trees, and a keypoint-based method using Google's
MediaPipe) on clean images and under controlled occlusion, blur, pixel noise and reduced resolution. All methods use the same hand
crops, the same subject-independent split, and identical degraded test images.

The full report is in `report/index.html` (open it in a web browser).

## Folder layout

| Path | Contents |
|---|---|
| `common.py`, `prepare_data.py` | Shared settings; hand cropping and the subject-based train/val/test split |
| `degrade.py` | Shared occlusions and degradations (fixed seeds, identical for every method) |
| `data/meta.csv` | The shared split: one row per hand crop (path, gesture, split, subject, hand box) |
| `cnn/` | Method 1: CNN with transfer learning (MobileNetV3-Small, ResNet-18) |
| `hog/` | Method 2: HOG features + gradient-boosted trees (parameter searches in `hog/experiments/`) |
| `keypoints/` | Method 3: MediaPipe hand landmarks + MLP classifier (see `keypoints/README.md`) |
| `plot_results.py` | Combined charts and summary table for all methods |
| `gesture_examples.py`, `make_samples.py` | Report figure of the 10 gestures; sample inputs/outputs |
| `results/` | All result tables (CSV) and figures |
| `samples/` | Example input images and each method's predictions on them |
| `report/` | Final report web page |

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Tested with Python 3.11 on macOS (Apple M1). The CNN uses an NVIDIA or Apple GPU if available,
otherwise the CPU.

## 1. Data

The dataset is not included because of its size. Download **HaGRID Sample 30k 384p** from Kaggle:
https://www.kaggle.com/datasets/innominate817/hagrid-sample-30k-384p , unzip it, then run:

```bash
python prepare_data.py --hagrid /path/to/hagrid-sample-30k-384p
```

This writes the 224 × 224 hand crops to `data/crops/` and recreates `data/meta.csv`
(17,620 crops: 12,338 train / 2,660 val / 2,622 test, split by subject; the split is deterministic).

To preview every degradation on a test image: `python degrade.py --preview`

## 2. Method 1: CNN with transfer learning

Run these from the main repository folder (not from inside `cnn/`).

```bash
python cnn/train.py                               # MobileNetV3-Small (about 12 min on an M1 GPU)
python cnn/train.py --backbone resnet18           # ResNet-18 (about 21 min)
python cnn/evaluate.py checkpoints/*.pt           # clean + all degradations, confusion matrices, speed
python cnn/evaluate.py checkpoints/*.pt --regions # fingers vs palm occlusion
python cnn/gradcam.py checkpoints/mobilenet_v3_small_partial_none.pt checkpoints/resnet18_partial_none.pt
```

Model checkpoints are not included in the repository (they can be recreated with `cnn/train.py`).

## 3. Method 2: HOG + gradient-boosted trees

The HOG method uses its own requirements file in a separate virtual environment, because the
saved model `hog/hog_gbt.joblib` was created with scikit-learn 1.6.1:

```bash
python3 -m venv .venv-hog && source .venv-hog/bin/activate
pip install -r hog/requirements.txt
python hog/train_hog.py               # extract HOG features and train the classifier (about 3 min on a CPU)
python hog/evaluate_hog.py            # clean + all degradations, confusion matrices
python hog/evaluate_hog.py --regions  # fingers vs palm occlusion
```

The scripts in `hog/experiments/` are the validation-set searches used to choose the HOG
settings, the classifier, and its parameters; their results are in `hog/experiments/results/`.
Results are saved as `results/hog_gbt_degradations.csv` and `results/hog_gbt_regions.csv`
in the shared format (`model, kind, level, region, accuracy, macro_f1, n`).

## 4. Method 3: Keypoints (MediaPipe + MLP)

As with the CNN, run these from the main repository folder.

```bash
python keypoints/extract.py       # MediaPipe landmarks for every image and test condition (about 45 min)
python keypoints/train_kp.py      # train the classifier (seconds)
python keypoints/evaluate_kp.py   # accuracy, detection rate, confusion matrices, speed
python keypoints/visualize_kp.py  # landmark drawings, clean vs degraded
```

The MediaPipe hand model (about 8 MB) is downloaded automatically on the first run.

## 5. Combined results and samples

```bash
python plot_results.py      # results/robustness_curves.png, regions.png, summary.csv for all methods
python gesture_examples.py  # results/gesture_examples.png
python make_samples.py      # samples/inputs/ and samples/outputs/
```

`samples/inputs/` has one test hand per gesture, clean, with 40% occlusion, and with pixel noise
(σ = 30), produced exactly as in the experiments. `samples/outputs/predictions.csv` and
`sample_predictions.png` show each method's prediction for every sample input.

## Code we did not write

PyTorch and torchvision (network architectures and ImageNet weights), Google MediaPipe Hand
Landmarker (pre-trained hand landmark model, used unmodified), scikit-learn, OpenCV, Pillow,
NumPy, pandas and Matplotlib. All other code in this repository was developed for this project.
