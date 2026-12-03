# CNN with Transfer Learning — Hand Gesture Recognition Under Degradation

Code for the CNN part of the project, matching the submitted proposal: a
pretrained CNN (MobileNetV3-Small, with ResNet-18 for comparison) fine-tuned on
HaGRID hand crops, then tested on clean images and on occlusion, blur, noise
and reduced resolution.

| File | What it does |
|---|---|
| `common.py` | Settings: gesture classes, paths, crop size |
| `prepare_data.py` | Crops hands from HaGRID and makes the subject-based train/val/test split |
| `degrade.py` | The degradations and their severity levels; `--preview` shows them |
| `data.py`, `models.py` | PyTorch dataset, backbones, freezing |
| `train.py` | Two-phase fine-tuning (head first, then the last blocks) |
| `evaluate.py` | Accuracy, macro F1, confusion matrices and speed for every condition |
| `gradcam.py` | Grad-CAM heatmaps, clean vs degraded |
| `plot_results.py` | Robustness curves, summary table, fingers-vs-palm plot |

---

## 0. Setup (once)

```bash
cd gesture-cnn
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -c "from common import get_device; print(get_device())"   # should print "mps" on an M1 Mac
```

In VS Code: open the folder, Cmd+Shift+P → "Python: Select Interpreter" →
choose `.venv`, and run the commands in VS Code's terminal.

## 1. Data and the shared split

1. Download **HaGRID Sample 30k 384p** from Kaggle and unzip it.
2. Agree on the gesture classes with your team and set them in `common.py` (`CLASSES`).
3. Run:

```bash
python prepare_data.py --hagrid /path/to/hagrid-sample-30k-384p
```

This writes the hand crops to `data/crops/` and the split to `data/meta.csv`.
**Share `data/meta.csv` with your teammates.** It lists every image, its class,
its split (train/val/test) and the hand box, so all three methods use exactly
the same split, as the proposal promises.

## 2. Check the degradations

```bash
python degrade.py --preview
```

Open `results/degradation_preview_*.png` to see every condition. For more
realistic occlusions, put 20–50 transparent PNG images of objects (cups,
phones, pens...) in `data/objects/`; otherwise random shapes are used.

**Share `degrade.py` with your teammates too.** It is the shared degradation
generator. Calling `degrade(img, kind, level, info, np.random.default_rng([0, i]))`
for test image number `i` gives exactly the same degraded image for every method.

## 3. Train

Quick test first (a few minutes), then the real models:

```bash
python train.py --max-train 2000 --head-epochs 1 --ft-epochs 1 --name smoke_test
python train.py                          # MobileNetV3-Small (main model)
python train.py --backbone resnet18      # ResNet-18 (comparison backbone)
```

Checkpoints are saved in `checkpoints/`.

## 4. Evaluate (clean baseline, degradation robustness, per-gesture, speed)

```bash
python evaluate.py checkpoints/mobilenet_v3_small_partial_none.pt checkpoints/resnet18_partial_none.pt
```

For every condition this records accuracy and macro F1 in
`results/<model>_degradations.csv`, confusion matrices in
`results/<model>_degradations_confusion.npz` (PNG images for clean and 40%
occlusion), and the inference speed in `results/<model>_summary.json`.

## 5. Occlusion location (fingers vs palm)

```bash
python evaluate.py checkpoints/mobilenet_v3_small_partial_none.pt --regions
```

## 6. Failure analysis (Grad-CAM)

```bash
python gradcam.py checkpoints/mobilenet_v3_small_partial_none.pt
python gradcam.py checkpoints/mobilenet_v3_small_partial_none.pt --kind blur --level 5
python gradcam.py checkpoints/mobilenet_v3_small_partial_none.pt --kind noise --level 50
python gradcam.py checkpoints/mobilenet_v3_small_partial_none.pt --kind lowres --level 8
```

## 7. Plots and summary table

```bash
python plot_results.py
```

* `results/robustness_curves.png`: accuracy vs severity for each degradation
* `results/summary.csv`: clean accuracy, macro F1, accuracy retention at 40% occlusion, speed
* `results/regions.png`: fingers vs palm
* `results/training_curves.png`: validation accuracy per epoch

To put your teammates' methods on the same robustness chart, have them save
their results in the same CSV format (`model, kind, level, region, accuracy,
macro_f1, n`) as `results/<method>_degradations.csv`, then rerun `plot_results.py`.

---

## Tips

* **Slow training:** use `--max-train 5000`, fewer classes, or `--finetune head`.
* **Out of memory:** `--batch-size 32`.
* **DataLoader errors:** add `--workers 0`.
* **"operator not implemented for MPS":** run `export PYTORCH_ENABLE_MPS_FALLBACK=1` first.
* `train.py` also has `--finetune head|full` and `--aug erasing|objects|combined`,
  and `evaluate.py` has `--tta` and `--real`. They aren't part of the proposal,
  but they're there if you want extra experiments for the final report.
