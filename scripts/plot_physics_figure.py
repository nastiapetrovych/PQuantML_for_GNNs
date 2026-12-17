import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, PURPLE, RED = "#3f90da", "#832db6", "#bd1f01"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["TeX Gyre Heros", "Nimbus Sans", "Nimbus Sans L", "Helvetica", "Arial", "DejaVu Sans"], "font.size": 7, "axes.linewidth": 0.8, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True, "xtick.major.size": 3.5, "ytick.major.size": 3.5, "xtick.minor.size": 1.8, "ytick.minor.size": 1.8, "ytick.minor.visible": True, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.frameon": False, "pdf.fonttype": 42, "savefig.bbox": "tight"})
MODELS = [("ptq", "INT8 PTQ", RED, "s"), ("qat", "INT8 QAT", PURPLE, "D"), ("fp32", "FP32", BLUE, "o")]
BINS = {"pt": np.logspace(0, np.log10(50), 10), "eta": np.linspace(-4, 4, 33)}


def load(path, splits):
    h = np.load(path)
    out = {"nev": sum(int(h[f"{s}__nev"]) for s in splits)}
    for var in ("pt", "eta"):
        out[f"n_{var}"] = sum(h[f"{s}__n_in_graph_{var}"].astype(float) for s in splits)
        for m, *_ in MODELS:
            out[f"{m}_{var}"] = sum(h[f"{s}__{m}__tp_{var}"].astype(float) for s in splits)
    return out


def panel(ax, rax, d, var):
    edges = BINS[var]
    x = np.sqrt(edges[:-1] * edges[1:]) if var == "pt" else 0.5 * (edges[:-1] + edges[1:])
    xerr = np.abs(np.stack([x - edges[:-1], edges[1:] - x]))
    n = d[f"n_{var}"]
    ok = n > 0
    eff_ref = d[f"fp32_{var}"][ok] / n[ok]
    for m, lab, c, mk in MODELS:
        e = d[f"{m}_{var}"][ok] / n[ok]
        err = np.sqrt(e * (1 - e) / n[ok])
        kw = dict(fmt=mk, color=c, ms=4.0 if m == "qat" else 2.4, lw=0.9, capsize=0, mfc="none" if m == "qat" else c, mew=0.9, zorder={"ptq": 2, "qat": 3, "fp32": 4}[m])
        ax.errorbar(x[ok], e, xerr=xerr[:, ok], yerr=err, label=lab, **kw)
        rax.errorbar(x[ok], e / eff_ref, xerr=xerr[:, ok], yerr=err / eff_ref, **kw)
    rax.axhline(1.0, color="grey", lw=0.7, ls="--", zorder=0)
    if var == "pt":
        for a in (ax, rax):
            a.set_xscale("log"); a.set_xlim(1, 50)
        rax.set_xticks([1, 2, 5, 10, 20, 50]); rax.set_xticklabels(["1", "2", "5", "10", "20", "50"])
        rax.set_xlabel(r"Particle $p_\mathrm{T}$ [GeV]", fontsize=7.5)
    else:
        for a in (ax, rax):
            a.set_xlim(-4, 4)
        rax.set_xlabel(r"Particle $\eta$", fontsize=7.5)
    ax.tick_params(labelbottom=False)
    ax.set_ylabel("Edge-wise target efficiency", fontsize=7.5)
    rax.set_ylabel("Ratio to FP32", fontsize=7)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hists", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", nargs="+", default=["valset", "testset"])
    a = ap.parse_args()
    d = load(a.hists, a.splits)
    fig = plt.figure(figsize=(7.2, 2.7))
    gs = fig.add_gridspec(2, 2, height_ratios=[2.3, 1], hspace=0.06, wspace=0.26)
    for col, var in enumerate(("pt", "eta")):
        ax, rax = fig.add_subplot(gs[0, col]), fig.add_subplot(gs[1, col])
        rax.sharex(ax)
        panel(ax, rax, d, var)
        ax.set_ylim(0.88, 1.012); rax.set_ylim(0.88, 1.012)
        tx, ha = 0.97, "right"
        if col == 0:
          ax.text(tx, 0.235, "ColliderML simulation", transform=ax.transAxes, fontsize=7, weight="bold", style="italic", va="bottom", ha=ha)
          ax.text(tx, 0.21, r"$t\bar{t}$, $\langle\mu\rangle=200$, module map" + "\n" + r"$p_\mathrm{T}>0.8$ GeV graphs, " + f"{d['nev']:,} events", transform=ax.transAxes, fontsize=6, va="top", ha=ha, linespacing=1.3)
        if col == 0:
            hs, ls = ax.get_legend_handles_labels()
            order = [ls.index(x) for x in ("FP32", "INT8 PTQ", "INT8 QAT")]
            ax.legend([hs[i] for i in order], [ls[i] for i in order], loc="lower left", fontsize=6.5, handletextpad=0.3, borderaxespad=0.4)
        ax.text(-0.13, 1.02, "(a)" if col == 0 else "(b)", transform=ax.transAxes, fontsize=9, weight="bold")
    fig.savefig(a.out)
    if a.out.endswith(".pdf"):
        fig.savefig(a.out[:-4] + ".png", dpi=300)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
