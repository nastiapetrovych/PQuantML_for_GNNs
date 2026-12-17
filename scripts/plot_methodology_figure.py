import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib.collections import LineCollection

BLUE, ORANGE, PURPLE, RED, CYAN, GREY = "#3f90da", "#ffa90e", "#832db6", "#bd1f01", "#92dadd", "#94a4a2"
LIGHT = "#e8ecec"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["TeX Gyre Heros", "Nimbus Sans", "Nimbus Sans L", "Helvetica", "Arial", "DejaVu Sans"], "font.size": 7, "axes.linewidth": 0.8, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True, "xtick.major.size": 3, "ytick.major.size": 3, "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.frameon": False, "pdf.fonttype": 42, "savefig.bbox": "tight"})


def box(ax, x, y, w, h, text, fc="white", ec="black", lw=0.8, fs=6.2, hatch=None, color="black", weight="normal", r=0.012):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, hatch=hatch, transform=ax.transAxes, clip_on=False)
    ax.add_patch(p)
    bb = dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9) if hatch else None
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=color, weight=weight, transform=ax.transAxes, linespacing=1.15, bbox=bb)
    return p


def arrow(ax, x0, y0, x1, y1, color="black", lw=0.8, style="-|>", ls="-", rad=0.0):
    a = FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=6, color=color, lw=lw, linestyle=ls, connectionstyle=f"arc3,rad={rad}", transform=ax.transAxes, clip_on=False, shrinkA=0, shrinkB=0)
    ax.add_patch(a)


def panel_label(ax, s, x=-0.02, y=1.0):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=9, weight="bold", ha="left", va="bottom")


def panel_event(ax, ev, phi_lo=0.25, phi_hi=0.85, cut=0.5):
    x, y = ev["hit_x"], ev["hit_y"]
    phi = np.arctan2(y, x)
    sel = (phi > phi_lo) & (phi < phi_hi)
    src, dst = ev["edge_index"]
    esel = sel[src] & sel[dst]
    seg = lambda m: np.stack([np.stack([x[src[m]], y[src[m]]], 1), np.stack([x[dst[m]], y[dst[m]]], 1)], 1)
    s, t = ev["edge_scores"], ev["edge_y"].astype(bool)
    rej, kept_true, kept_fake = esel & (s <= cut), esel & (s > cut) & t, esel & (s > cut) & ~t
    ax.add_collection(LineCollection(seg(rej), colors=GREY, linewidths=0.3, alpha=0.6, zorder=1))
    ax.add_collection(LineCollection(seg(kept_true), colors=BLUE, linewidths=0.45, zorder=2))
    ax.add_collection(LineCollection(seg(kept_fake), colors=RED, linewidths=1.0, zorder=3))
    ax.scatter(x[sel], y[sel], s=0.5, c="black", lw=0, zorder=4)
    ax.set_aspect("equal")
    ax.set_xlim(-30, 1080); ax.set_ylim(-30, 1080)
    ax.set_xticks([0, 500, 1000]); ax.set_yticks([0, 500, 1000])
    ax.set_xlabel("$x$ [mm]", fontsize=6.5, labelpad=1); ax.set_ylabel("$y$ [mm]", fontsize=6.5, labelpad=0)
    ax.text(0.04, 0.96, "ColliderML simulation", transform=ax.transAxes, fontsize=6.3, weight="bold", style="italic", va="top")
    ax.text(0.04, 0.885, r"$t\bar{t}$, $\langle\mu\rangle=200$, module map" + "\n" + r"$p_\mathrm{T}>0.8$ GeV, one $\phi$ wedge", transform=ax.transAxes, fontsize=5.4, va="top", linespacing=1.25)
    ax.plot([], [], color=GREY, lw=1.0, label=f"rejected, score$\\leq${cut} ({rej.sum():,})")
    ax.plot([], [], color=BLUE, lw=1.0, label=f"kept, true ({kept_true.sum():,})")
    ax.plot([], [], color=RED, lw=1.0, label=f"kept, fake ({kept_fake.sum():,})")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.78), fontsize=5.2, handlelength=1.1, borderaxespad=0.3, labelspacing=0.3)


def panel_gnn(ax):
    ax.set_axis_off(); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    INT8 = dict(fc="#e6d5f0", ec=PURPLE)
    FLT = dict(fc=LIGHT, ec=GREY)
    fs = 5.4
    box(ax, 0.00, 0.72, 0.16, 0.14, "hits\n$(r,\\phi,z,\\eta)$", fs=5.1)
    box(ax, 0.00, 0.46, 0.16, 0.14, "edges\n$(\\Delta r,\\Delta\\phi..)$", fs=4.9)
    box(ax, 0.195, 0.72, 0.15, 0.14, "node\nencoder", hatch="////", fs=5.2, **INT8)
    box(ax, 0.195, 0.46, 0.15, 0.14, "edge\nencoder", hatch="////", fs=5.2, **INT8)
    arrow(ax, 0.16, 0.79, 0.195, 0.79); arrow(ax, 0.16, 0.53, 0.195, 0.53)
    X0, X1 = 0.38, 0.825
    ax.add_patch(FancyBboxPatch((X0, 0.03), X1 - X0, 0.87, boxstyle="round,pad=0,rounding_size=0.02", fc="none", ec="black", lw=0.7, ls=(0, (3, 2)), transform=ax.transAxes))
    ax.text((X0 + X1) / 2, 0.925, "message passing $\\times 8$", ha="center", va="bottom", fontsize=6.0, weight="bold", transform=ax.transAxes)
    bx, bw = 0.405, 0.345
    rows = [(0.74, 0.10, "gather node features", FLT), (0.575, 0.12, "concat edge + end nodes\n(768 values per edge)", FLT), (0.42, 0.10, "edge network (MLP)", INT8), (0.245, 0.12, "mean-aggregate\nincoming / outgoing", FLT), (0.08, 0.11, "node network (MLP)", INT8)]
    for y, h, t, st in rows:
        box(ax, bx, y, bw, h, t, fs=fs, **st)
    for (y0, h0, *_), (y1, h1, *_) in zip(rows[:-1], rows[1:]):
        arrow(ax, bx + bw / 2, y0, bx + bw / 2, y1 + h1)
    arrow(ax, 0.345, 0.79, bx, 0.79); arrow(ax, 0.345, 0.53, 0.375, 0.53); ax.plot([0.375, 0.375], [0.53, 0.635], color="black", lw=0.8, transform=ax.transAxes); arrow(ax, 0.375, 0.635, bx, 0.635)
    xr = 0.795
    ax.plot([bx + bw, xr, xr], [0.135, 0.135, 0.79], color=GREY, lw=0.8, ls=(0, (2, 1.5)), transform=ax.transAxes)
    arrow(ax, xr, 0.79, bx + bw, 0.79, color=GREY, ls=(0, (2, 1.5)))
    ax.text(xr - 0.008, 0.30, "next iteration", fontsize=4.8, color=GREY, rotation=90, va="center", ha="right", transform=ax.transAxes)
    box(ax, 0.86, 0.42, 0.14, 0.12, "edge\ndecoder", fs=fs, **INT8)
    arrow(ax, X1, 0.48, 0.86, 0.48)
    box(ax, 0.86, 0.22, 0.14, 0.11, "edge\nscore", fs=fs)
    arrow(ax, 0.93, 0.42, 0.93, 0.33)
    ly = -0.05
    for (lx, yy, st, h, t) in [(0.00, ly, INT8, None, "INT8 linear layer (8-bit weights per channel, 8-bit input per tensor)"), (0.00, ly - 0.075, INT8, "////", "first encoder layer: INT8 weights, float input"), (0.00, ly - 0.15, FLT, None, "floating point (FP16 / FP32)")]:
        ax.add_patch(Rectangle((lx, yy - 0.022), 0.035, 0.045, transform=ax.transAxes, clip_on=False, hatch=h, lw=0.7, **st))
        ax.text(lx + 0.05, yy, t, fontsize=5.2, va="center", transform=ax.transAxes)


def panel_flow(ax):
    ax.set_axis_off(); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    fs = 5.4
    box(ax, 0.12, 0.84, 0.76, 0.12, "FP32 training\n80k events, 20 epochs", fs=fs, fc="#d7e8f8", ec=BLUE)
    box(ax, 0.00, 0.60, 0.47, 0.16, "PTQ\nno retraining\n20-event calibration", fs=fs, fc="#f6d6cf", ec=RED)
    box(ax, 0.53, 0.60, 0.47, 0.16, "QAT (PQuantML)\nfake quant + STE\n14 epochs", fs=fs, fc="#e6d5f0", ec=PURPLE)
    arrow(ax, 0.35, 0.84, 0.235, 0.76); arrow(ax, 0.65, 0.84, 0.765, 0.76)
    box(ax, 0.06, 0.39, 0.88, 0.13, "ONNX with Q/DQ nodes, scales $2^{-f}$\n(exact map to symmetric INT8)", fs=fs)
    arrow(ax, 0.765, 0.60, 0.70, 0.52)
    arrow(ax, 0.50, 0.84, 0.50, 0.52, color=BLUE, ls=(0, (2, 1.5)))
    ax.text(0.235, 0.555, "physics only", fontsize=5.0, color=RED, ha="center", va="center", style="italic", transform=ax.transAxes)
    engines = [(0.00, "FP32", "#d7e8f8", BLUE), (0.35, "FP16", "#fde9c4", ORANGE), (0.70, "INT8", "#e6d5f0", PURPLE)]
    for x0, t, fc, ec in engines:
        box(ax, x0, 0.17, 0.30, 0.13, "TensorRT\n" + t, fs=fs, fc=fc, ec=ec)
        arrow(ax, 0.30 + 0.20 * (x0 / 0.35), 0.39, x0 + 0.15, 0.30)
    ax.text(0.50, 0.135, "+ split / qgather", ha="center", va="top", fontsize=5.0, style="italic", transform=ax.transAxes)
    arrow(ax, 0.15, 0.17, 0.15, 0.04); arrow(ax, 0.85, 0.17, 0.85, 0.04)
    box(ax, 0.00, -0.10, 1.00, 0.14, "H100 NVL: latency, memory, profile\nphysics: efficiency, purity, fakes", fs=fs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--event", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--phi", type=float, nargs=2, default=[0.25, 0.85])
    a = ap.parse_args()
    ev = dict(np.load(a.event))
    fig = plt.figure(figsize=(7.2, 2.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.5, 1.0], wspace=0.10)
    ax_a, ax_b, ax_c = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2])
    panel_event(ax_a, ev, *a.phi)
    panel_gnn(ax_b)
    panel_flow(ax_c)
    panel_label(ax_a, "(a)", x=-0.25, y=1.0); panel_label(ax_b, "(b)", x=-0.01, y=1.01); panel_label(ax_c, "(c)", x=-0.01, y=1.01)
    fig.savefig(a.out)
    if a.out.endswith(".pdf"):
        fig.savefig(a.out[:-4] + ".png", dpi=300)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
