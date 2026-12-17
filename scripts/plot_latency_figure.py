import argparse
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, PURPLE, GREY = "#3f90da", "#e76300", "#832db6", "#717581"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["TeX Gyre Heros", "Nimbus Sans", "Nimbus Sans L", "Helvetica", "Arial", "DejaVu Sans"], "font.size": 7, "axes.linewidth": 0.8, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "xtick.major.size": 3.5, "xtick.minor.size": 1.8, "ytick.major.size": 0, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.frameon": False, "pdf.fonttype": 42, "savefig.bbox": "tight"})
ENGINES = [("fp32", "trt_fp32", "FP32"), ("fp16", "trt_fp16", "FP16"), ("int8", "trt_int8_qat", "INT8 QAT"), ("int8_qat_qgather", "trt_int8_qat_qgather", "INT8 QAT, qgather"), ("fp16_split", "trt_fp16_split", "FP16 split"), ("int8_qat_split", "trt_int8_qat_split", "INT8 QAT split")]
CATS = [("Gather + concat", ORANGE, ["gather+concat"]), ("Dense layers", BLUE, ["dense"]), ("Aggregation", PURPLE, ["aggregation"]), ("Other (reformat, quantize, misc.)", GREY, ["reformat", "quantize", "other"])]


def load(prefix):
    prof = json.load(open(prefix + "_profile_summary.json"))
    bench = json.load(open(prefix + "_bench.json"))
    seg = np.array([[sum(prof[p].get(c + "_ms", 0.0) for c in cs) for _, _, cs in CATS] for p, _, _ in ENGINES])
    lat = np.array([bench[b]["latency_ms"] for _, b, _ in ENGINES])
    return seg, lat


def panel(ax, seg, lat, xmax, label_segments):
    y = np.arange(len(ENGINES))[::-1].astype(float)
    y[-2:] -= 0.35
    left = np.zeros(len(ENGINES))
    for j, (lab, col, _) in enumerate(CATS):
        ax.barh(y, seg[:, j], left=left, height=0.62, color=col, edgecolor="white", linewidth=0.8, label=lab, zorder=2)
        if label_segments and j == 0:
            for yi, l0, w in zip(y, left, seg[:, j]):
                ax.text(l0 + w / 2, yi, f"{w:.0f}", fontsize=5.8, color="white", ha="center", va="center", weight="bold", zorder=3)
        left += seg[:, j]
    ax.plot(lat, y, "D", color="black", ms=3.2, mfc="white", mew=0.9, zorder=4, label="Measured end-to-end latency")
    for yi, l, s in zip(y, lat, left):
        ax.text(max(l, s) + xmax * 0.015, yi, f"{l:.1f}" if l < 20 else f"{l:.0f}", fontsize=6, color="#222222", ha="left", va="center")
    ax.set_yticks(y)
    ax.set_yticklabels([e[2] for e in ENGINES])
    ax.set_ylim(y.min() - 0.6, y.max() + 0.6)
    ax.set_xlim(0, xmax)
    ax.minorticks_on()
    ax.tick_params(axis="y", which="minor", left=False, right=False)
    ax.grid(axis="x", color="#e6e6e6", lw=0.5, zorder=0)
    ax.set_xlabel("Time per event [ms]", fontsize=7)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pt800", required=True)
    ap.add_argument("--nocut", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    s1, l1 = load(a.pt800)
    s2, l2 = load(a.nocut)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 2.3), gridspec_kw={"wspace": 0.06})
    panel(ax, s1, l1, 8.6, False)
    panel(bx, s2, l2, 222, True)
    bx.tick_params(labelleft=False)
    for x, lab, t in ((ax, "(a)", r"$p_\mathrm{T}>0.8$ GeV graphs, 40.7k edges/event (50 events)"), (bx, "(b)", r"Full events, $1.44\times10^{6}$ edges/event (20 events)")):
        x.text(0.0, 1.03, lab, transform=x.transAxes, fontsize=9, weight="bold", ha="left", va="bottom")
        x.text(0.07, 1.035, t, transform=x.transAxes, fontsize=7, ha="left", va="bottom")
    bx.text(0.98, 0.04, "ColliderML simulation", transform=bx.transAxes, fontsize=7, weight="bold", style="italic", ha="right", va="bottom")
    bx.text(0.98, 0.135, r"$t\bar{t}$, $\langle\mu\rangle=200$, TensorRT, H100 NVL", transform=bx.transAxes, fontsize=6, ha="right", va="bottom")
    h, lab = ax.get_legend_handles_labels()
    h, lab = h[1:] + h[:1], lab[1:] + lab[:1]
    fig.legend(h, lab, loc="upper center", ncol=5, fontsize=6.3, bbox_to_anchor=(0.5, -0.02), handlelength=1.2, columnspacing=1.2, handletextpad=0.4)
    fig.savefig(a.out)
    if a.out.endswith(".pdf"):
        fig.savefig(a.out[:-4] + ".png", dpi=300)
    print("wrote", a.out)
    for name, s, l in (("pt800", s1, l1), ("nocut", s2, l2)):
        for (p, _, _), row, li in zip(ENGINES, s, l):
            print(f"{name:6s} {p:18s} " + " ".join(f"{v:7.2f}" for v in row) + f"  sum {row.sum():7.2f}  e2e {li:7.2f}")


if __name__ == "__main__":
    main()
