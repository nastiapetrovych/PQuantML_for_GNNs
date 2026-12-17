#!/usr/bin/env python
"""Summary bar plots for the INT8 study (ColliderML-simulation style)."""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import AutoMinorLocator  # noqa: E402

BLUE, ORANGE, PURPLE, RED, CYAN, GREY = "#3f90da", "#ffa90e", "#832db6", "#bd1f01", "#92dadd", "#94a4a2"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["TeX Gyre Heros", "Nimbus Sans", "Nimbus Sans L", "Helvetica", "Arial", "DejaVu Sans"], "font.size": 16, "axes.linewidth": 2.0, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True, "xtick.major.size": 10, "ytick.major.size": 10, "ytick.minor.size": 5, "xtick.major.width": 1.0, "ytick.major.width": 1.0, "ytick.minor.visible": True, "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight"})


def tag(ax, sub, x=0.04, y=0.94, ha="left", size=20):
    ax.text(x, y, "ColliderML simulation", transform=ax.transAxes, fontsize=size, fontweight="bold", fontstyle="italic", ha=ha, va="top")
    ax.text(x, y - 0.08 * size / 20, sub, transform=ax.transAxes, fontsize=size * 0.8, ha=ha, va="top")


def value_labels(ax, xs, ys, errs=None, fmt="{:.1f}", size=16):
    top = ax.get_ylim()[1]
    for i, (x, y) in enumerate(zip(xs, ys)):
        e = errs[i] if errs is not None else 0.0
        ax.text(x, y + e + 0.015 * top, fmt.format(y), ha="center", va="bottom", fontsize=size)


def plot_counts(summary, split, label, out, with_ptq=False):
    d = summary[split]
    n = d["n_events"]
    ms, names, colors = (("fp32", "ptq", "qat"), ["FP32", "INT8 PTQ", "INT8 QAT"], [BLUE, RED, PURPLE]) if with_ptq else (("fp32", "qat"), ["FP32", "INT8 QAT"], [BLUE, PURPLE])
    panels = [("Missed target edges / event", [(d["target_in"] - d[f"{m}_target_pass"]) / n for m in ms]), ("Fake edges kept / event", [d[f"{m}_fake_pass"] / n for m in ms]), ("Broken target tracks / event", [d[f"{m}_tracks_broken"] / n for m in ms])]
    fig, axes = plt.subplots(1, 3, figsize=(19 if with_ptq else 15, 6.5))
    for k, (ax, (ylab, vals)) in enumerate(zip(axes, panels)):
        xs = range(len(vals))
        ax.bar(xs, vals, width=0.6, color=colors, edgecolor="black", linewidth=1.0)
        ax.set_xlim(-0.6, len(vals) - 0.4)
        ax.set_ylim(0, max(vals) * (1.45 if k == 0 else 1.42))
        ax.set_xticks(list(xs), names)
        ax.tick_params(axis="x", which="both", top=False, bottom=False, labelsize=14)
        ax.tick_params(axis="y", labelsize=14)
        ax.yaxis.set_minor_locator(AutoMinorLocator())
        ax.set_ylabel(ylab, fontsize=16)
        value_labels(ax, xs, vals, size=13)
        if k == 0:
            tag(ax, f"{label}, {n} {split.replace('set', '')} events", size=15)
    fig.tight_layout(w_pad=2.5)
    fig.savefig(out)
    plt.close(fig)


BENCH_MODELS = [("torch_fp32", "PyTorch\nFP32", BLUE, True), ("torch_fp16", "PyTorch\nFP16", ORANGE, True), ("trt_fp32", "TensorRT\nFP32", BLUE, False), ("trt_fp16", "TensorRT\nFP16", ORANGE, False), ("trt_int8_qat", "TensorRT\nINT8 QAT", PURPLE, False), ("trt_fp16_split", "TRT FP16\nsplit", CYAN, False), ("trt_int8_qat_qgather", "TRT INT8\nqgather", RED, False), ("trt_int8_qat_split", "TRT INT8\nsplit", GREY, False)]
BENCH_X = [0, 1, 2.35, 3.35, 4.35, 5.7, 6.7, 7.7]


def bench_bars(ax, bench, key, err_key=None, scale=1.0):
    models = [(m, lab, c, h, x) for (m, lab, c, h), x in zip(BENCH_MODELS, BENCH_X) if m in bench]
    gather = any(m.endswith(("_split", "_qgather")) for m, *_ in models)
    ys = [bench[m][key] * scale for m, *_ in models]
    errs = [bench[m][err_key] * scale for m, *_ in models] if err_key else None
    for i, (m, lab, c, hatched, x) in enumerate(models):
        if hatched:
            ax.bar(x, ys[i], width=0.72, facecolor="none", edgecolor=c, hatch="/", linewidth=2.0)
        else:
            ax.bar(x, ys[i], width=0.72, color=c)
        if errs:
            ax.errorbar(x, ys[i], yerr=errs[i], fmt="none", ecolor="black", capsize=5, elinewidth=1.3)
    xs = [x for *_, x in models]
    ax.set_xticks(xs, [lab for _, lab, *_ in models])
    ax.tick_params(axis="x", which="both", top=True, bottom=True, labelsize=15)
    ax.axvline(1.67, color="grey", linestyle="--", linewidth=1.0)
    if gather:
        ax.axvline(5.02, color="grey", linestyle="--", linewidth=1.0)
    ax.set_xlim(-0.6, 8.3 if gather else 4.95)
    return xs, ys, errs


def figsize(bench):
    return (15, 7.5) if any(m.endswith(("_split", "_qgather")) for m in bench) else (10, 7.5)


def plot_latency(bench, edges, out):
    fig, ax = plt.subplots(figsize=figsize(bench))
    xs, ys, errs = bench_bars(ax, bench, "latency_ms", "latency_std_ms")
    wide = figsize(bench)[0] > 10
    ax.set_ylim(0, max(y + e for y, e in zip(ys, errs)) * (1.45 if wide else 1.3))
    ax.set_ylabel("Inference time per event [ms]", fontsize=20)
    value_labels(ax, xs, ys, errs)
    tag(ax, f"H100, {edges} edges / event, mean ± std", x=0.97 if wide else 0.445, y=0.95 if wide else 0.93, ha="right" if wide else "left")
    fig.savefig(out)
    plt.close(fig)


def plot_memory(bench, edges, out):
    fig, ax = plt.subplots(figsize=figsize(bench))
    xs, ys, _ = bench_bars(ax, bench, "peak_extra_gpu_mem_MB", scale=1e-3)
    ax.set_ylim(0, max(ys) * 1.4)
    ax.set_ylabel("Peak GPU memory [GB]", fontsize=20)
    value_labels(ax, xs, ys)
    tag(ax, f"H100, {edges} edges / event", x=0.04, y=0.95)
    fig.savefig(out)
    plt.close(fig)


PROFILE_CATS = [("dense_ms", "Dense layers", BLUE), ("gather+concat_ms", "Gather + concat", ORANGE), ("aggregation_ms", "Aggregation", PURPLE), ("reformat_ms", "Format conversion", CYAN), ("other_ms", "Other", GREY)]


def plot_profile(profile, edges, out):
    names = [(k, lab) for k, lab in (("fp32", "FP32"), ("fp16", "FP16"), ("int8", "INT8 QAT"), ("fp16_split", "FP16\nsplit"), ("int8_qat_qgather", "INT8\nqgather"), ("int8_qat_split", "INT8\nsplit")) if k in profile]
    fig, ax = plt.subplots(figsize=(10, 7.5) if len(names) <= 3 else (14, 7.5))
    xs = range(len(names))
    bottom = [0.0] * len(names)
    for key, lab, c in PROFILE_CATS:
        vals = [profile[k][key] for k, _ in names]
        ax.bar(xs, vals, bottom=bottom, width=0.55, color=c, edgecolor="black", linewidth=1.0, label=lab)
        bottom = [b + v for b, v in zip(bottom, vals)]
    ax.set_xticks(list(xs), [lab for _, lab in names])
    ax.tick_params(axis="x", which="both", labelsize=16)
    ax.set_ylim(0, max(bottom) * 1.5)
    ax.set_ylabel("TensorRT time per event [ms]", fontsize=20)
    value_labels(ax, xs, bottom)
    ax.legend(loc="upper right", fontsize=16, handlelength=1.6, handleheight=1.0)
    tag(ax, f"H100, {edges} edges / event", x=0.04, y=0.95)
    fig.savefig(out)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--counts")
    ap.add_argument("--split", default="testset")
    ap.add_argument("--with-ptq", action="store_true", help="add the INT8 PTQ bar to counts.png")
    ap.add_argument("--bench")
    ap.add_argument("--profile")
    ap.add_argument("--edges", default="0.41M")
    ap.add_argument("--label", default=r"t$\bar{\rm t}$, $p_{\rm T}$ > 0.8 GeV")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.counts:
        plot_counts(json.load(open(a.counts)), a.split, a.label, os.path.join(a.out, "counts.png"), a.with_ptq)
    if a.bench:
        bench = json.load(open(a.bench))
        plot_latency(bench, a.edges, os.path.join(a.out, "latency.png"))
        plot_memory(bench, a.edges, os.path.join(a.out, "memory.png"))
    if a.profile:
        plot_profile(json.load(open(a.profile)), a.edges, os.path.join(a.out, "profile.png"))
    print("wrote", sorted(os.listdir(a.out)))


if __name__ == "__main__":
    main()
