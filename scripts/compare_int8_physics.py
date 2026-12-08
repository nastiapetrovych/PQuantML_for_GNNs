#!/usr/bin/env python
"""FP32 vs PTQ vs QAT INT8: differential edge efficiency (vs pT, eta), purity vs eta, ROC — overlaid."""
import argparse
import json
import logging
import os
import sys

os.environ.setdefault("KERAS_BACKEND", "torch")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from sklearn.metrics import auc, roc_curve  # noqa: E402

from acorn.core import quantization_utils as qu  # noqa: E402
from compare_int8_counts import load  # noqa: E402
from sensitivity_scan import calibrate  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
log = logging.getLogger("physics")

MODELS = ("fp32", "ptq", "qat")
COLORS = {"fp32": "#1f1f1f", "ptq": "#d1495b", "qat": "#2e86ab"}
LABELS = {"fp32": "FP32", "ptq": "INT8 PTQ", "qat": "INT8 QAT"}


@torch.no_grad()
def scores(model, ev, device):
    model.eval()
    return torch.sigmoid(model._forward_from_batch(ev.clone().to(device))).float().cpu()


def event_arrays(module, ev, s, score_cut, target_tracks):
    """Per-event arrays for one model's scores s (CPU), following graph_scoring_efficiency / graph_roc_curve."""
    ev = ev.clone().cpu()
    ev.edge_scores = s
    module.apply_score_cut(ev, score_cut)
    module.apply_target_conditions(ev, target_tracks)
    m = ev.track_target_mask.bool()
    tp = (ev.track_to_passing_edge_map[m] > -1)
    in_graph = (ev.track_to_edge_map[m] > -1)
    y = ev.edge_y.bool()
    w = ev.edge_weights > 0 if "edge_weights" in ev.keys() else torch.ones_like(y)
    pred = s >= score_cut
    return dict(
        tp=tp.numpy(), in_graph=in_graph.numpy(),
        pt=ev.track_particle_pt[m].numpy(), eta=ev.hit_eta[ev.track_edges[0, m]].numpy(),
        score=s.numpy(), y_target=(y & w).numpy(), mask=w.numpy(), y=y.numpy(), pred=pred.numpy(),
        edge_eta=ev.hit_eta[ev.edge_index[0]].numpy(),
    )


def cat(list_of_dicts):
    return {k: np.concatenate([d[k] for d in list_of_dicts]) for k in list_of_dicts[0]}


def binom(k, n):
    with np.errstate(divide="ignore", invalid="ignore"):
        e = np.where(n > 0, k / n, np.nan)
        err = np.where(n > 0, np.sqrt(np.clip(e * (1 - e), 0, None) / n), np.nan)
    return e, err


def ratio_plot(path, title, xlabel, bins, curves, ylabel, logx=False, ylim=None):
    """curves: {model: (k, n)} per bin; top: value +- binomial error, bottom: model / FP32."""
    fig, (ax, rx) = plt.subplots(2, 1, figsize=(7, 6), sharex=True, gridspec_kw=dict(height_ratios=[3, 1], hspace=0.05))
    x = np.sqrt(bins[:-1] * bins[1:]) if logx else 0.5 * (bins[:-1] + bins[1:])
    xerr = [x - bins[:-1], bins[1:] - x]
    ref, _ = binom(*curves["fp32"])
    for n, (k, tot) in curves.items():
        e, err = binom(k, tot)
        ax.errorbar(x, e, yerr=err, xerr=xerr, fmt="o", ms=3.5, lw=1.2, color=COLORS[n], label=LABELS[n])
        if n != "fp32":
            with np.errstate(divide="ignore", invalid="ignore"):
                rx.errorbar(x, e / ref, yerr=err / ref, xerr=xerr, fmt="o", ms=3.5, lw=1.2, color=COLORS[n])
    rx.axhline(1, color=COLORS["fp32"], lw=1, ls="--")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10)
    ax.legend(loc="lower right" if ylim is None or ylim[0] > 0.5 else "best", frameon=False)
    ax.grid(alpha=0.3)
    rx.grid(alpha=0.3)
    if ylim:
        ax.set_ylim(ylim)
    rx.set_ylabel("ratio to FP32")
    rx.set_xlabel(xlabel)
    if logx:
        rx.set_xscale("log")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def make_plots(out, tag, arr, nev, score_cut, pt_units):
    a0 = arr["fp32"]
    g = a0["in_graph"]
    pt_min, pt_max = (1, 50) if pt_units == "GeV" else (1000, 50000)
    pt_bins = np.logspace(np.log10(pt_min), np.log10(pt_max), 10)
    eta_bins = np.linspace(-4, 4, 33)
    sub = f"ColliderML ttbar PU200, IGNN2 pT>0.8, {tag} ({nev} events), score cut {score_cut}"
    metrics = {}

    def hist(v, sel, bins):
        return np.histogram(v[sel], bins=bins)[0]

    ratio_plot(os.path.join(out, f"{tag}_eff_pt.png"), "Edge-wise target efficiency vs pT\n" + sub, f"pT [{pt_units}]", pt_bins,
               {n: (hist(a0["pt"], arr[n]["tp"], pt_bins), hist(a0["pt"], g, pt_bins)) for n in MODELS}, "efficiency", logx=True)
    ratio_plot(os.path.join(out, f"{tag}_eff_eta.png"), "Edge-wise target efficiency vs eta\n" + sub, "eta", eta_bins,
               {n: (hist(a0["eta"], arr[n]["tp"], eta_bins), hist(a0["eta"], g, eta_bins)) for n in MODELS}, "efficiency")
    ratio_plot(os.path.join(out, f"{tag}_pur_eta.png"), "Edge-wise total purity vs eta (edge source hit)\n" + sub, "eta", eta_bins,
               {n: (hist(a0["edge_eta"], arr[n]["pred"] & a0["y"], eta_bins), hist(a0["edge_eta"], arr[n]["pred"], eta_bins)) for n in MODELS},
               "purity")

    fig, (ax, zx) = plt.subplots(1, 2, figsize=(13, 5.5))
    for n in MODELS:
        a = arr[n]
        m = a["mask"]
        fpr, tpr, _ = roc_curve(a["y_target"][m], a["score"][m])
        auc_m = auc(fpr, tpr)
        fpr_f, tpr_f, _ = roc_curve(a["y_target"], a["score"])
        auc_f = auc(fpr_f, tpr_f)
        for x_ in (ax, zx):
            x_.plot(fpr, tpr, color=COLORS[n], lw=1.6, label=f"{LABELS[n]}  masked AUC {auc_m:.6f} (full {auc_f:.6f})")
        tp_ = a["tp"][g].sum()
        metrics[n] = dict(masked_auc=float(auc_m), full_auc=float(auc_f),
                          target_eff=float(tp_ / g.sum()),
                          cumulative_eff=float(a["tp"].sum() / len(g)),
                          total_pur=float((a["pred"] & a["y"]).sum() / a["pred"].sum()),
                          target_eff_pt10=float(a["tp"][g & (a0["pt"] > (10 if pt_units == "GeV" else 1e4))].mean()),
                          fakes_per_event=float((a["pred"] & ~a["y"]).sum() / nev))
    for x_, (xl, yl) in ((ax, ([1e-7, 1], [0.5, 1])), (zx, ([1e-5, 1e-2], [0.95, 1.0]))):
        x_.set_xscale("log")
        x_.set_xlim(xl)
        x_.set_ylim(yl)
        x_.set_xlabel("false positive rate")
        x_.set_ylabel("true positive rate (target edges)")
        x_.grid(alpha=0.3, which="both")
    ax.plot([1e-7, 1], [1e-7, 1], color="grey", ls="--", lw=1)
    ax.set_title("ROC (edge_weights > 0)\n" + sub, fontsize=9)
    zx.set_title("zoom", fontsize=9)
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    fig.savefig(os.path.join(out, f"{tag}_roc.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="QAT yaml (has the quantization: block)")
    ap.add_argument("--eval-config", required=True, help="gnn_eval yaml (target_tracks, score_cut, pt_units)")
    ap.add_argument("--fp32-ckpt", required=True)
    ap.add_argument("--qat-ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", nargs="+", default=["valset", "testset"])
    ap.add_argument("--n-events", type=int, default=50)
    ap.add_argument("--n-calib", type=int, default=20)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))

    ecfg = yaml.safe_load(open(args.eval_config))
    score_cut = ecfg.get("score_cut", 0.5)
    target_tracks = ecfg["target_tracks"]
    pt_units = ecfg.get("plots", {}).get("graph_scoring_efficiency", {}).get("pt_units", "GeV")
    log.info(f"score_cut {score_cut}, target_tracks {target_tracks}, pt_units {pt_units}")

    fp32 = load(args.config, args.fp32_ckpt)
    assert not qu.is_quantized(fp32)
    cfg = dict(fp32.hparams)
    n_val = args.n_events if "valset" in args.splits else 0
    n_test = args.n_events if "testset" in args.splits else 0
    fp32.hparams["data_split"] = [args.n_calib, n_val, n_test]
    fp32.setup("fit")
    calib = [fp32.trainset[i] for i in range(len(fp32.trainset))]
    events = {s: [getattr(fp32, s)[i] for i in range(len(getattr(fp32, s)))] for s in args.splits}
    log.info({k: len(v) for k, v in events.items()})

    ptq = load(args.config, args.fp32_ckpt)
    ptq.hparams["data_split"] = [0, 0, 0]
    assert cfg.get("quantization"), "config has no `quantization:` block -> PTQ would silently be FP32"
    qu.apply_quantization(ptq, cfg)
    assert qu.is_quantized(ptq)
    ptq.to(device)
    calibrate(ptq, calib, device)
    ptq.cpu()
    del calib
    qat = load(args.config, args.qat_ckpt)
    assert qu.is_quantized(qat), "QAT checkpoint did not load as quantized"

    sc = {s: [{} for _ in evs] for s, evs in events.items()}
    for n, m in zip(MODELS, (fp32, ptq, qat)):
        m.to(device)
        for s, evs in events.items():
            for k, ev in enumerate(evs):
                sc[s][k][n] = scores(m, ev, device)
            log.info(f"{n} scored {s}")
        m.cpu()
        torch.cuda.empty_cache()
    fp32.to("cpu")

    ev0 = events[args.splits[0]][0]
    if "edge_scores" in ev0.keys() and ev0.edge_scores.shape == sc[args.splits[0]][0]["fp32"].shape:
        log.info(f"sanity: max |FP32 recomputed - stored edge_scores| = "
                 f"{(ev0.edge_scores.float() - sc[args.splits[0]][0]['fp32']).abs().max().item():.2e}")

    per_split = {}
    for s, evs in events.items():
        per_split[s] = {n: cat([event_arrays(fp32, ev, sc[s][k][n], score_cut, target_tracks) for k, ev in enumerate(evs)])
                        for n in MODELS}
        np.savez_compressed(os.path.join(args.out, f"{s}_arrays.npz"),
                            **{f"{n}__{k}": v for n, d in per_split[s].items() for k, v in d.items()})
    metrics = {}
    for s in args.splits:
        metrics[s] = make_plots(args.out, s, per_split[s], len(events[s]), score_cut, pt_units)
    if len(args.splits) > 1:
        allarr = {n: {k: np.concatenate([per_split[s][n][k] for s in args.splits]) for k in per_split[args.splits[0]][n]} for n in MODELS}
        metrics["all"] = make_plots(args.out, "all", allarr, sum(len(v) for v in events.values()), score_cut, pt_units)
    json.dump(metrics, open(os.path.join(args.out, "metrics.json"), "w"), indent=1)
    print(json.dumps(metrics, indent=1))


if __name__ == "__main__":
    main()
