#!/usr/bin/env python
"""Plots for a PQuantML quantization run of an ACORN edge classifier."""
import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

QAT = "#257de0"
PTQ = "#f47230"
REF = "#666666"
INK = "#191919"
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#999999",
        "axes.grid": True,
        "grid.color": "#e6e6e6",
        "grid.linewidth": 0.8,
        "axes.titlesize": 11,
        "axes.labelcolor": INK,
        "text.color": INK,
        "font.size": 10,
    }
)

METRICS = [
    ("target_eff", "Target edge efficiency (pT>1)"),
    ("target_pur", "Target edge purity"),
    ("auc", "Target AUC"),
    ("target_eff_pt5", "Target efficiency, pT>5 GeV"),
    ("target_eff_pt10", "Target efficiency, pT>10 GeV"),
    ("val_loss", "Validation loss"),
]


def load(stage_dir):
    files = sorted(glob.glob(os.path.join(stage_dir, "csv", "version_*", "metrics.csv")))
    if not files:
        sys.exit(f"no metrics.csv under {stage_dir}/csv")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    ref = {}
    for tag in ("fp32", "ptq"):
        p = os.path.join(stage_dir, f"{tag}_metrics.json")
        ref[tag] = json.load(open(p)) if os.path.exists(p) else {}
    return df, ref


def epoch_table(df):
    """One row per QAT epoch (validation rows after training started, i.e. step > 0)."""
    val = df[df["target_eff"].notna() & (df["step"] > 0)].groupby("epoch").last()
    tr = df[df.get("train_loss", pd.Series(dtype=float)).notna()].groupby("epoch").last() if "train_loss" in df else None
    q = df[[c for c in df.columns if c.startswith(("qerr/", "qbits/", "qsat/"))] + ["step"]]
    q = q[q["step"] > 0].dropna(how="all", subset=[c for c in q.columns if c != "step"])
    q = q.assign(epoch=np.arange(len(q))).set_index("epoch") if len(q) else q
    return val, tr, q


def plot_metrics(val, ref, out, title):
    present = [(k, t) for k, t in METRICS if k in val.columns]
    n = len(present)
    cols = 3
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.2 * rows), squeeze=False)
    for ax, (k, t) in zip(axes.flat, present):
        ax.plot(val.index, val[k], color=QAT, lw=2, marker="o", ms=4, label="INT8 QAT")
        if k in ref["fp32"]:
            ax.axhline(ref["fp32"][k], color=REF, lw=1.5, ls="--", label="FP32")
        if k in ref["ptq"]:
            ax.axhline(ref["ptq"][k], color=PTQ, lw=1.5, ls=":", label="INT8 PTQ")
        ax.set_title(t)
        ax.set_xlabel("QAT epoch")
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    axes.flat[0].legend(frameon=False, fontsize=9)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def plot_loss(val, tr, out, title):
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.3))
    if tr is not None and "train_loss" in tr:
        ax[0].plot(tr.index, tr["train_loss"], color=QAT, lw=2, marker="o", ms=4)
    ax[0].set_title("Train loss")
    ax[1].plot(val.index, val["val_loss"], color=QAT, lw=2, marker="o", ms=4)
    ax[1].set_title("Validation loss")
    for a in ax:
        a.set_xlabel("QAT epoch")
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def short(name):
    return name.split("/", 1)[1]


def plot_heatmap(q, out, title):
    cols = [c for c in q.columns if c.startswith("qerr/")]
    if not cols or not len(q):
        return
    m = q[cols].T.values
    fig, ax = plt.subplots(figsize=(max(5, 0.35 * m.shape[1] + 4), 0.18 * len(cols) + 1.5))
    im = ax.imshow(m, aspect="auto", cmap="Blues", interpolation="nearest")
    ax.set_yticks(range(len(cols)))
    ax.set_yticklabels([short(c) for c in cols], fontsize=6)
    ax.set_xticks(range(m.shape[1]))
    ax.set_xticklabels(q.index, fontsize=7)
    ax.set_xlabel("validation pass (0 = first QAT epoch)")
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="relative RMS quantization error of layer input")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def plot_layer_summary(q, out, title):
    if not len(q):
        return
    last = q.iloc[-1]
    names = [short(c) for c in q.columns if c.startswith("qerr/")]
    if not names:
        return
    y = np.arange(len(names))
    fig, ax = plt.subplots(1, 3, figsize=(13, 0.17 * len(names) + 1.6), sharey=True)
    for a, pre, lab in zip(
        ax,
        ("qerr/", "qsat/", "qbits/"),
        ("relative RMS error", "fraction saturated", "integer bits (range 2^i)"),
    ):
        v = [last.get(pre + n, np.nan) for n in names]
        a.barh(y, v, color=QAT, height=0.7)
        a.set_xlabel(lab)
        a.grid(axis="y", visible=False)
    ax[0].set_yticks(y)
    ax[0].set_yticklabels(names, fontsize=6)
    ax[0].invert_yaxis()
    fig.suptitle(title + " - per-layer activation quantization, last epoch", fontsize=12)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def main():
    for stage_dir in sys.argv[1:]:
        df, ref = load(stage_dir)
        val, tr, q = epoch_table(df)
        title = os.path.basename(os.path.normpath(stage_dir))
        od = os.path.join(stage_dir, "plots")
        os.makedirs(od, exist_ok=True)
        plot_metrics(val, ref, os.path.join(od, "metrics_vs_epoch.png"), title)
        plot_loss(val, tr, os.path.join(od, "loss_vs_epoch.png"), title)
        plot_heatmap(q, os.path.join(od, "layer_qerr_heatmap.png"), title)
        plot_layer_summary(q, os.path.join(od, "layer_summary.png"), title)
        keys = [k for k, _ in METRICS if k in val.columns]
        summ = pd.DataFrame(
            {"FP32": {k: ref["fp32"].get(k) for k in keys}, "INT8 PTQ": {k: ref["ptq"].get(k) for k in keys}}
        )
        if len(val):
            summ["QAT last"] = val[keys].iloc[-1]
            best = val["val_loss"].idxmin()
            summ[f"QAT best (ep {best})"] = val.loc[best, keys]
        print(f"== {stage_dir}\n{summ.to_string(float_format=lambda x: f'{x:.5f}')}\nplots in {od}")


if __name__ == "__main__":
    main()
