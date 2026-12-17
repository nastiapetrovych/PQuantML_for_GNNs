import argparse
import csv
import json
import os
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

STAGE = Path(os.environ.get("RUN_DIR", "runs")) / "pt800"
WANDB = next(iter(sorted((STAGE / "ignn2_pt800/wandb").glob("offline-run-*/run-*.wandb"))), None)
QAT_RUNS = ["ignn2_pt800_qat_int8", "ignn2_pt800_qat_int8_resume", "ignn2_pt800_qat_int8_v2"]
BLUE, RED, PURPLE, ORANGE, GREY = "#3f90da", "#bd1f01", "#832db6", "#ffa90e", "#94a4a2"

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["TeX Gyre Heros", "Nimbus Sans", "Nimbus Sans L", "Helvetica", "Arial", "DejaVu Sans"], "font.size": 14, "axes.linewidth": 2.0, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True, "xtick.major.size": 8, "ytick.major.size": 8, "ytick.minor.size": 4, "xtick.major.width": 1.0, "ytick.major.width": 1.0, "ytick.minor.visible": True, "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight"})


def wandb_series(blob, key):
    vals = [float(v) for v in re.findall(rb"\x12." + re.escape(key.encode()) + rb"\x82\x01.(-?\d+(?:\.\d+)?(?:e-?\d+)?)", blob, re.S)]
    return vals[::2] if len(vals) == 40 else vals


def extract():
    blob = WANDB.read_bytes()
    fp32 = {k: wandb_series(blob, k) for k in ["train_loss", "val_loss", "target_eff", "total_pur", "auc"]}
    assert all(len(v) == 20 for v in fp32.values()), {k: len(v) for k, v in fp32.items()}
    qat = {}
    for run in QAT_RUNS:
        rows = list(csv.DictReader(open(STAGE / run / "csv/version_0/metrics.csv")))
        val = [r for r in rows if r["val_loss"]]
        train = [r for r in rows if r["train_loss"]]
        first = 1 if run == "ignn2_pt800_qat_int8" else 0
        qat[run] = {"pre": {k: float(val[first][k]) for k in ["val_loss", "target_eff", "target_eff_pt10", "total_pur"]}, "epochs": [{k: float(r[k]) for k in ["val_loss", "target_eff", "target_eff_pt10", "total_pur"]} for r in val[first + 1:]], "train_loss": [float(r["train_loss"]) for r in train]}
    ref = json.load(open(STAGE / "ignn2_pt800_qat_int8/fp32_metrics.json"))
    return {"fp32": fp32, "qat": qat, "fp32_on_2k": {k: ref[k] for k in ["val_loss", "target_eff", "target_eff_pt10", "total_pur"]}}


def label(ax, sub):
    ax.text(0.04, 0.95, "ColliderML simulation", transform=ax.transAxes, fontsize=13, fontweight="bold", fontstyle="italic", va="top")
    ax.text(0.04, 0.87, sub, transform=ax.transAxes, fontsize=11, va="top")


def qat_xy(d, key):
    b, r, v = (d["qat"][k] for k in QAT_RUNS)
    seg = [("QAT, per-event ranges", [0] + list(range(1, 7)), [b["pre"][key]] + [e[key] for e in b["epochs"]], PURPLE), ("QAT resume", [6] + list(range(7, 13)), [r["pre"][key]] + [e[key] for e in r["epochs"]], ORANGE), ("QAT v2: fixed MSE ranges", [11] + list(range(12, 15)), [v["pre"][key]] + [e[key] for e in v["epochs"]], RED)]
    best = [(6, b["epochs"][5][key]), (11, r["epochs"][4][key]), (14, v["epochs"][2][key])]
    return seg, best


def plot(d, out):
    fig, axs = plt.subplots(2, 2, figsize=(13, 9.5))
    ep = list(range(20))
    f = d["fp32"]
    ax = axs[0, 0]
    ax.plot(ep, f["train_loss"], "o-", color=BLUE, label="train (epoch mean)")
    ax.plot(ep, f["val_loss"], "s-", color=RED, label="validation (10k events)")
    for x in (4, 8, 12, 16):
        ax.axvline(x - 0.5, color=GREY, linestyle=":", linewidth=1.0)
    ax.set_yscale("log")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Weighted BCE loss")
    ax.set_ylim(top=0.04)
    ax.legend(loc="center right", fontsize=12)
    label(ax, "(a) FP32 IGNN2, lr halved every 4 epochs (dotted)")
    ax = axs[0, 1]
    ax.plot(ep, f["target_eff"], "o-", color=BLUE, label="target efficiency")
    ax.plot(ep, f["total_pur"], "s-", color=RED, label="total purity")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation metric (score cut 0.5)")
    ax.set_ylim(0.990, 1.0005)
    ax.legend(loc="lower right", fontsize=12)
    label(ax, "(b) FP32 IGNN2, 10k validation events")
    for ax, key, ylab, ylim, sub in [(axs[1, 0], "val_loss", "Validation loss (2k events)", None, "(c) INT8 QAT fine-tuning from FP32 epoch 19"), (axs[1, 1], "target_eff_pt10", "Target efficiency, $p_\\mathrm{T}>10$ GeV (2k events)", (0.984, 0.9965), "(d) INT8 QAT fine-tuning from FP32 epoch 19")]:
        seg, best = qat_xy(d, key)
        for name, xs, ys, c in seg:
            ax.plot(xs[1:], ys[1:], "o-", color=c, label=name)
            ax.plot(xs[:2], ys[:2], ":", color=c)
            ax.plot(xs[0], ys[0], "o", markerfacecolor="white", markeredgecolor=c, markersize=8)
        ax.plot(*zip(*best), "*", color="black", markersize=14, linestyle="none", label="checkpoint carried forward")
        ax.axhline(d["fp32_on_2k"][key], color=BLUE, linestyle="--", linewidth=1.5, label="FP32 (same 2k events)")
        ax.set_xlabel("Cumulative QAT epochs (80k events each)")
        ax.set_ylabel(ylab)
        ax.set_xlim(-0.5, 14.5)
        if key == "val_loss":
            ax.set_yscale("log")
            ax.set_ylim(0.003, 0.15)
            ax.annotate("PTQ", (0, d["qat"][QAT_RUNS[0]]["pre"][key]), xytext=(0.5, 0.045), fontsize=11, va="center", arrowprops={"arrowstyle": "->", "color": PURPLE})
            ax.legend(loc="center right", fontsize=10.5)
        else:
            ax.set_ylim(*ylim)
            ax.annotate(f"PTQ: {d['qat'][QAT_RUNS[0]]['pre'][key]:.3f}", xy=(0, ylim[0]), xytext=(0.4, ylim[0] + 0.0012), fontsize=11, arrowprops={"arrowstyle": "->", "color": PURPLE})
        label(ax, sub)
    for ax in axs.flat:
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    fig.text(0.5, -0.01, "Open circles: model re-validated on the new quantization grid before training (resume: re-calibrated; v2: fixed MSE-calibrated ranges, half-even rounding, float encoder inputs).", ha="center", fontsize=11)
    fig.tight_layout()
    out = Path(out)
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--extract", action="store_true", help="read wandb/CSV sources and (re)write --data")
    p.add_argument("--data", default="report/figures/data/training_curves.json")
    p.add_argument("--out", default="report/figures/training_curves.pdf")
    a = p.parse_args()
    if a.extract:
        Path(a.data).parent.mkdir(parents=True, exist_ok=True)
        json.dump(extract(), open(a.data, "w"), indent=1)
    plot(json.load(open(a.data)), a.out)
