"""Step 4: turn the evaluation CSVs into figures and one summary table.

    python plot_results.py
    python plot_results.py --models mobilenet_v3_small_partial_none mobilenet_v3_small_partial_combined

Outputs (in results/):
    robustness_curves.png   accuracy vs severity for every degradation type
    summary.csv             clean accuracy, retention, occlusion AUC, speed, ...
    regions.png             fingers vs palm occlusion (if evaluated)
    real.png                real-occlusion accuracy (if evaluated)
    training_curves.png     validation accuracy per epoch
"""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import CHECKPOINT_DIR, RESULTS_DIR
from degrade import TEST_LEVELS

OCCLUSION_KINDS = ["occlusion_rect", "occlusion_noise", "occlusion_object"]


def load(tag, models):
    files = glob.glob(os.path.join(RESULTS_DIR, f"*_{tag}.csv"))
    if not files:
        return None
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df["region"] = df["region"].fillna("")
    if models:
        df = df[df["model"].isin(models)]
    return df if len(df) else None


def robustness_curves(df):
    kinds = list(TEST_LEVELS)
    ncols = 3
    nrows = int(np.ceil(len(kinds) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.8 * nrows))
    for ax in axes.flat[len(kinds):]:
        ax.set_visible(False)
    for ax, kind in zip(axes.flat, kinds):
        levels = TEST_LEVELS[kind]
        for model, g in df.groupby("model"):
            clean = g[g.kind == "clean"]["accuracy"].mean()
            acc = [clean] + [g[(g.kind == kind) & np.isclose(g.level, l)]["accuracy"].mean() for l in levels]
            if kind in OCCLUSION_KINDS:
                ax.plot([0] + levels, acc, marker="o", label=model)
            else:
                ax.plot(range(len(levels) + 1), acc, marker="o", label=model)
        if kind in OCCLUSION_KINDS:
            ax.set_xlabel("fraction of hand covered")
        else:
            ax.set_xticks(range(len(levels) + 1), ["clean"] + [str(l) for l in levels])
            ax.set_xlabel("severity")
        ax.set_title(kind)
        ax.set_ylim(0, 1)
        ax.set_ylabel("accuracy")
        ax.grid(alpha=0.3)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(4, len(labels)), fontsize=8)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    out = os.path.join(RESULTS_DIR, "robustness_curves.png")
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"Saved {out}")


def summary_table(df):
    rows = []
    for model, g in df.groupby("model"):
        clean = g[g.kind == "clean"]["accuracy"].mean()
        occ40 = g[g.kind.isin(OCCLUSION_KINDS) & np.isclose(g.level, 0.4)]["accuracy"].mean()
        aucs = []
        for kind in OCCLUSION_KINDS:
            xs = [0] + TEST_LEVELS[kind]
            ys = [clean] + [g[(g.kind == kind) & np.isclose(g.level, l)]["accuracy"].mean() for l in TEST_LEVELS[kind]]
            trapz = getattr(np, "trapezoid", None) or np.trapz
            aucs.append(trapz(ys, xs) / xs[-1])
        other = g[~g.kind.isin(OCCLUSION_KINDS + ["clean"])]
        row = {"model": model, "clean_acc": clean,
               "clean_macro_f1": g[g.kind == "clean"]["macro_f1"].mean(),
               "occlusion40_acc": occ40, "retention40": occ40 / clean,
               "occlusion_auc": float(np.nanmean(aucs)),
               "other_degradations_acc": other["accuracy"].mean()}
        sfile = os.path.join(RESULTS_DIR, f"{model}_summary.json")
        if os.path.exists(sfile):
            with open(sfile) as fh:
                s = json.load(fh)
            row.update(fps=s["fps"], params_millions=s["params_millions"], train_time_min=s["train_time_min"])
        rows.append(row)
    out_df = pd.DataFrame(rows).sort_values("occlusion_auc", ascending=False)
    out = os.path.join(RESULTS_DIR, "summary.csv")
    out_df.to_csv(out, index=False)
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print(out_df.to_string(index=False))
    print(f"Saved {out}")


def regions_plot(df):
    df = df.copy()
    df["condition"] = df["kind"].str.replace("occlusion_", "") + " " + df["level"].astype(str)
    piv = df.pivot_table(index=["model", "condition"], columns="region", values="accuracy").reset_index()
    labels = piv["model"] + "\n" + piv["condition"]
    x = np.arange(len(piv))
    fig, ax = plt.subplots(figsize=(max(6, len(piv) * 0.9), 4.5))
    ax.bar(x - 0.2, piv.get("fingers", 0), 0.4, label="fingers covered")
    ax.bar(x + 0.2, piv.get("palm", 0), 0.4, label="palm covered")
    ax.set_xticks(x, labels, rotation=60, ha="right", fontsize=7)
    ax.set_ylabel("accuracy"); ax.set_ylim(0, 1); ax.legend(); ax.grid(axis="y", alpha=0.3)
    ax.set_title("Occlusion location: fingers vs palm (equal covered area)")
    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, "regions.png")
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"Saved {out}")


def real_plot(real, deg):
    real = real.groupby("model")["accuracy"].mean()
    clean = deg[deg.kind == "clean"].groupby("model")["accuracy"].mean() if deg is not None else None
    models = list(real.index)
    x = np.arange(len(models))
    fig, ax = plt.subplots(figsize=(max(6, len(models) * 1.2), 4.5))
    if clean is not None:
        ax.bar(x - 0.2, [clean.get(m, np.nan) for m in models], 0.4, label="clean test set")
    ax.bar(x + 0.2, real.values, 0.4, label="real occlusion set")
    ax.set_xticks(x, models, rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("accuracy"); ax.set_ylim(0, 1); ax.legend(); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, "real.png")
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"Saved {out}")


def training_curves(models):
    files = sorted(glob.glob(os.path.join(CHECKPOINT_DIR, "*_history.json")))
    if not files:
        return
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for f in files:
        name = os.path.basename(f).replace("_history.json", "")
        if models and name not in models:
            continue
        with open(f) as fh:
            hist = json.load(fh)["history"]
        ax.plot(range(1, len(hist) + 1), [h["val_acc"] for h in hist], marker=".", label=name)
    ax.set_xlabel("epoch (head phase, then fine-tuning)"); ax.set_ylabel("validation accuracy")
    ax.grid(alpha=0.3); ax.legend(fontsize=7)
    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, "training_curves.png")
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"Saved {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=None, help="only include these model names")
    args = ap.parse_args()
    deg = load("degradations", args.models)
    if deg is not None:
        robustness_curves(deg)
        summary_table(deg)
    regions = load("regions", args.models)
    if regions is not None:
        regions_plot(regions)
    real = load("real", args.models)
    if real is not None:
        real_plot(real, deg)
    training_curves(args.models)


if __name__ == "__main__":
    main()
