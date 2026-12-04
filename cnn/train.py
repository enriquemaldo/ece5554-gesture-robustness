"""Step 2: fine-tune a pretrained CNN on the hand crops.

Examples:
    python cnn/train.py                                   # baseline: MobileNetV3-Small, partial fine-tune, no extra aug
    python cnn/train.py --aug erasing                     # random erasing
    python cnn/train.py --aug objects                     # pasted object cutouts
    python cnn/train.py --aug combined                    # all degradations
    python cnn/train.py --finetune head                   # frozen backbone
    python cnn/train.py --finetune full
    python cnn/train.py --backbone resnet18

Saves checkpoints/<name>.pt and checkpoints/<name>_history.json
"""
import os
import sys

# Run from the repository root (e.g. python cnn/train.py); make the shared modules importable.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.append(ROOT)

import argparse
import copy
import json
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from common import CHECKPOINT_DIR, CLASSES, get_device, load_meta, seed_everything
from data import HandCrops
from models import BACKBONES, build_model, freeze_frozen_batchnorm, set_trainable


def run_epoch(model, loader, device, criterion, optimizer=None):
    training = optimizer is not None
    if training:
        model.train()
        freeze_frozen_batchnorm(model)
    else:
        model.eval()
    total, correct, loss_sum = 0, 0, 0.0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = criterion(out, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            loss_sum += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            total += len(y)
    return loss_sum / total, correct / total


def train_phase(model, name, epochs, lr, loaders, device, history, best, patience, args):
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    criterion = nn.CrossEntropyLoss()
    stale = 0
    for ep in range(1, epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = run_epoch(model, loaders["train"], device, criterion, optimizer)
        va_loss, va_acc = run_epoch(model, loaders["val"], device, criterion)
        scheduler.step()
        history.append({"phase": name, "epoch": ep, "train_loss": tr_loss, "train_acc": tr_acc,
                        "val_loss": va_loss, "val_acc": va_acc, "seconds": time.time() - t0})
        flag = ""
        if va_acc > best["acc"]:
            best.update(acc=va_acc, state=copy.deepcopy(model.state_dict()))
            stale, flag = 0, " *best*"
        else:
            stale += 1
        print(f"[{name}] epoch {ep}/{epochs}  train {tr_acc:.3f}  val {va_acc:.3f}  "
              f"({time.time() - t0:.0f}s){flag}")
        if stale >= patience:
            print(f"[{name}] early stopping")
            break


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="mobilenet_v3_small", choices=BACKBONES)
    ap.add_argument("--finetune", default="partial", choices=["head", "partial", "full"])
    ap.add_argument("--aug", default="none", choices=["none", "erasing", "objects", "combined"])
    ap.add_argument("--head-epochs", type=int, default=3)
    ap.add_argument("--ft-epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--lr-ft", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--max-train", type=int, default=0, help="use a subset for quick tests (0 = all)")
    ap.add_argument("--no-pretrained", action="store_true", help="only for debugging")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default=None)
    args = ap.parse_args()

    seed_everything(args.seed)
    name = args.name or f"{args.backbone}_{args.finetune}_{args.aug}"
    device = get_device()
    print(f"Training {name} on {device}")

    train_df, val_df = load_meta("train"), load_meta("val")
    if args.max_train:
        train_df = train_df.sample(min(args.max_train, len(train_df)), random_state=args.seed)
    loaders = {
        "train": DataLoader(HandCrops(train_df, train=True, aug=args.aug), batch_size=args.batch_size,
                            shuffle=True, num_workers=args.workers, persistent_workers=args.workers > 0),
        "val": DataLoader(HandCrops(val_df), batch_size=args.batch_size, num_workers=args.workers),
    }
    print(f"  train {len(train_df)} images, val {len(val_df)} images")

    model = build_model(args.backbone, len(CLASSES), pretrained=not args.no_pretrained).to(device)
    history, best = [], {"acc": -1.0, "state": None}
    t_start = time.time()

    # Phase 1: train only the new classification head
    set_trainable(model, args.backbone, "head")
    train_phase(model, "head", args.head_epochs, args.lr_head, loaders, device, history, best,
                patience=args.head_epochs, args=args)

    # Phase 2: unfreeze more of the network at a lower learning rate
    if args.finetune != "head":
        model.load_state_dict(best["state"])
        set_trainable(model, args.backbone, args.finetune)
        train_phase(model, "finetune", args.ft_epochs, args.lr_ft, loaders, device, history, best,
                    patience=args.patience, args=args)

    train_time = time.time() - t_start
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    torch.save({"model": best["state"], "backbone": args.backbone, "classes": CLASSES,
                "name": name, "args": vars(args), "best_val_acc": best["acc"],
                "train_time_s": train_time, "trainable_params": n_trainable},
               os.path.join(CHECKPOINT_DIR, f"{name}.pt"))
    with open(os.path.join(CHECKPOINT_DIR, f"{name}_history.json"), "w") as fh:
        json.dump({"history": history, "best_val_acc": best["acc"], "train_time_s": train_time,
                   "trainable_params": n_trainable}, fh, indent=2)
    print(f"Best val accuracy {best['acc']:.3f}; training took {train_time / 60:.1f} min")
    print(f"Saved {CHECKPOINT_DIR}/{name}.pt")


if __name__ == "__main__":
    main()
