import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

BLUE, ORANGE, PURPLE, GREY = "#3f90da", "#e76300", "#832db6", "#717581"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["TeX Gyre Heros", "Nimbus Sans", "Nimbus Sans L", "Helvetica", "Arial", "DejaVu Sans"], "font.size": 7, "axes.linewidth": 0.8, "xtick.direction": "in", "ytick.direction": "in", "ytick.right": True, "xtick.major.size": 0, "ytick.major.size": 3.5, "ytick.minor.size": 1.8, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.frameon": False, "pdf.fonttype": 42, "savefig.bbox": "tight"})
MODES = [("w", "W4 (weights)", BLUE, "o"), ("a", "A4 (inputs)", ORANGE, "s"), ("wa", "W4A4", PURPLE, "D")]
FLOOR, TOP = 1e-5, 3.0
N_IT = 8


def layer_order():
    order = [(f"{n}_encoder.{j}", "enc") for n in ("node", "edge") for j in (0, 3, 6)]
    for k in range(N_IT):
        order += [(f"edge_network.{k}.{j}", f"e{k}") for j in (0, 3, 6)] + [(f"node_network.{k}.{j}", f"n{k}") for j in (0, 3, 6)]
    order += [(f"edge_decoder.{j}", "dec") for j in (0, 3, 6)] + [(f"edge_output_transform.{j}", "dec") for j in (0, 3)]
    return order


def set_yticks(ax):
    t = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1]
    ax.set_yticks(t); ax.set_yticklabels([r"$<10^{-5}$", r"$10^{-4}$", r"$10^{-3}$", r"$10^{-2}$", r"$10^{-1}$", "1"])
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())


def loss(d):
    return np.clip(-np.asarray(d, float), FLOOR, None)


def panel_layers(ax, df):
    order = layer_order()
    x = np.arange(len(order))
    for k in range(N_IT):
        x0 = 6 + 6 * k
        ax.axvspan(x0 - 0.5, x0 + 5.5, color="#f2f2f2" if k % 2 == 0 else "white", zorder=0, lw=0)
        ax.axvline(x0 + 2.5, color="#cfcfcf", lw=0.5, ls=":", zorder=0)
    for xb in (5.5, 6 + 6 * N_IT - 0.5):
        ax.axvline(xb, color="#9a9a9a", lw=0.7, zorder=0)
    for m, lab, c, mk in MODES:
        s = df[df["mode"] == m].set_index("target")["d_target_eff"]
        y = loss([s[n] for n, _ in order])
        ax.plot(x, y, mk, color=c, ms=3.0 if mk != "D" else 2.7, mfc="none" if m == "wa" else c, mew=0.8, label=lab, zorder=3)
    ax.set_yscale("log"); ax.set_ylim(FLOOR * 0.7, TOP)
    ax.set_xlim(-0.8, len(order) - 0.2)
    centers = [2.5] + [6 + 6 * k + 2.5 for k in range(N_IT)] + [6 + 6 * N_IT + 2]
    ax.set_xticks(centers); ax.set_xticklabels(["Enc."] + [str(k) for k in range(N_IT)] + ["Dec."])
    ax.set_xlabel("Linear layer, grouped by message-passing iteration (left half: edge network, right half: node network)", fontsize=7)
    ax.set_ylabel(r"Loss of target efficiency, $-\Delta\varepsilon$", fontsize=7.5)
    ax.axhspan(FLOOR * 0.7, FLOOR * 1.15, color="#e6e6e6", zorder=0, lw=0)
    set_yticks(ax)
    s = df[df["mode"] == "wa"].set_index("target")["d_target_eff"]
    idx = {n: i for i, (n, _) in enumerate(order)}
    for n, txt, dx, dy, ha in [("node_network.6.0", "node network 6, layer 1", -3.0, 1.0, "right"), ("edge_network.7.0", "edge network 7, layer 1", -6.0, 0.35, "right"), ("edge_encoder.3", "edge encoder", 2.0, 1.0, "left")]:
        xi, yi = idx[n], -s[n]
        ax.annotate(txt, (xi, yi), xytext=(xi + dx, yi * dy), fontsize=5.5, color="#333333", ha=ha, va="center", arrowprops=dict(arrowstyle="-", color="#777777", lw=0.5, shrinkA=0.5, shrinkB=2))
    ax.legend(loc="upper left", fontsize=6.3, handletextpad=0.2, borderaxespad=0.4, ncol=3, columnspacing=1.0, bbox_to_anchor=(0.14, 1.0))


def panel_aggr(ax, df):
    a = df[df["mode"].astype(str).str.startswith("aggr")].set_index(["mode", "target"])["d_target_eff"]
    labels = [str(k) for k in range(N_IT)] + ["4-bit", "8-bit", "FP16"]
    vals = [a[("aggr4", f"aggregation.{k}")] for k in range(N_IT)] + [a[("aggr4", "aggregation")], a[("aggr8", "aggregation")], a[("aggrfp16", "aggregation")]]
    x = np.r_[np.arange(N_IT), N_IT + 1.0 + 1.6 * np.arange(3)]
    y = loss(vals)
    ax.vlines(x, FLOOR * 0.7, y, color="#b5b5b5", lw=0.8, zorder=1)
    colors = [PURPLE] * (N_IT + 1) + [GREY, GREY]
    ax.scatter(x, y, s=12, c=colors, zorder=3, edgecolors="none")
    ax.axvline(N_IT, color="#9a9a9a", lw=0.7, zorder=0)
    ax.text((N_IT - 1) / 2, 1.6, "4-bit, one iteration", fontsize=6, ha="center", va="center", color="#333333")
    ax.text(x[-2], 1.3, "all\niterations", fontsize=6, ha="center", va="center", color="#333333")
    ax.axhspan(FLOOR * 0.7, FLOOR * 1.15, color="#e6e6e6", zorder=0, lw=0)
    ax.set_yscale("log"); ax.set_ylim(FLOOR * 0.7, TOP)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=6)
    for t in ax.get_xticklabels()[N_IT:]:
        t.set_rotation(90)
    ax.set_xlim(-0.7, x[-1] + 0.7)
    ax.set_xlabel("Messages into mean aggregation", fontsize=7)
    ax.tick_params(labelleft=False)
    for xi, yi, v in zip(x, y, vals):
        if -v > 1e-3:
            ax.text(xi, yi * 1.5, f"{-v:.3f}", fontsize=5.5, ha="center", va="bottom", color="#333333")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    df = pd.read_csv(a.csv)
    ref = df[df["config"].str.startswith("uniform")].iloc[0]
    fig = plt.figure(figsize=(7.2, 2.5))
    gs = fig.add_gridspec(1, 2, width_ratios=[3.1, 1], wspace=0.05)
    ax, bx = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    bx.sharey(ax)
    panel_layers(ax, df)
    panel_aggr(bx, df)
    set_yticks(ax)
    ax.text(0.13, 0.58, "ColliderML simulation", transform=ax.transAxes, fontsize=7, weight="bold", style="italic", ha="left", va="top")
    ax.text(0.13, 0.50, r"$t\bar{t}$, $\langle\mu\rangle=200$, 1000 events" + "\n" + r"$p_\mathrm{T}>0.8$ GeV graphs" + "\n" + f"INT8 QAT base, $\\varepsilon$ = {ref['target_eff']:.4f}", transform=ax.transAxes, fontsize=6, ha="left", va="top", linespacing=1.3)
    ax.text(-0.075, 1.02, "(a)", transform=ax.transAxes, fontsize=9, weight="bold")
    bx.text(-0.02, 1.02, "(b)", transform=bx.transAxes, fontsize=9, weight="bold")
    fig.savefig(a.out)
    if a.out.endswith(".pdf"):
        fig.savefig(a.out[:-4] + ".png", dpi=300)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
