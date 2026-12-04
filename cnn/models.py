"""Pretrained backbones, freezing for the fine-tuning modes, and checkpoint loading."""
import os
import sys

# Run from the repository root (e.g. python cnn/train.py); make the shared modules importable.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.append(ROOT)

import torch
import torch.nn as nn
from torchvision import models

BACKBONES = ["mobilenet_v3_small", "resnet18"]


def build_model(backbone, num_classes, pretrained=True):
    if backbone == "mobilenet_v3_small":
        weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        m = models.mobilenet_v3_small(weights=weights)
        m.classifier[3] = nn.Linear(m.classifier[3].in_features, num_classes)
    elif backbone == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        m = models.resnet18(weights=weights)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
    else:
        raise ValueError(f"unknown backbone {backbone}")
    return m


def head_and_last_blocks(model, backbone):
    if backbone == "mobilenet_v3_small":
        return model.classifier, model.features[-4:]
    return model.fc, model.layer4


def set_trainable(model, backbone, mode):
    """mode: 'head' (classifier only), 'partial' (+ last blocks), 'full' (everything)."""
    head, last = head_and_last_blocks(model, backbone)
    for p in model.parameters():
        p.requires_grad = mode == "full"
    for p in head.parameters():
        p.requires_grad = True
    if mode == "partial":
        for p in last.parameters():
            p.requires_grad = True


def freeze_frozen_batchnorm(model):
    """Keep BatchNorm statistics fixed in layers that are not being trained."""
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            if not any(p.requires_grad for p in m.parameters()):
                m.eval()


def gradcam_layer(model, backbone):
    return model.features[-1] if backbone == "mobilenet_v3_small" else model.layer4[-1]


def load_checkpoint(path, device):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(ckpt["backbone"], len(ckpt["classes"]), pretrained=False)
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), ckpt
