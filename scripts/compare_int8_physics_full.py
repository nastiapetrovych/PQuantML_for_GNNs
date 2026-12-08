#!/usr/bin/env python
"""Streaming FP32 vs PTQ vs QAT INT8 physics comparison for FULL val/test sets (10k+ events)."""
import argparse
import json
import logging
import os
import sys
import time

os.environ.setdefault("KERAS_BACKEND", "torch")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from acorn.core import quantization_utils as qu  # noqa: E402
from acorn.utils import get_condition_lambda  # noqa: E402
from compare_int8_counts import load  # noqa: E402
from compare_int8_physics import COLORS, LABELS, MODELS, binom, ratio_plot  # noqa: E402
from sensitivity_scan import calibrate  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
log = logging.getLogger("physics-full")

LOGIT_BINS = np.linspace(-30, 30, 60001)


def new_acc(pt_bins, eta_bins):
    nb = len(LOGIT_BINS) - 1
    z = lambda n: np.zeros(n, dtype=np.int64)  # noqa: E731
    acc = dict(nev=0, n_in_graph_pt=z(len(pt_bins) - 1), n_in_graph_eta=z(len(eta_bins) - 1))
    for n in MODELS:
        acc[n] = dict(tp_pt=z(len(pt_bins) - 1), tp_eta=z(len(eta_bins) - 1),
                      predy_eta=z(len(eta_bins) - 1), pred_eta=z(len(eta_bins) - 1),
                      pos_m=z(nb), neg_m=z(nb), pos_f=z(nb), neg_f=z(nb),
                      tp=0, n_in_graph=0, n_target=0, tp_pt10=0, n_pt10=0, pred_y=0, pred=0, fakes=0)
    return acc


def add_acc(a, b):
    out = {}
    for k, v in a.items():
        out[k] = add_acc(v, b[k]) if isinstance(v, dict) else v + b[k]
    return out


def hist(v, bins):
    return np.histogram(v, bins=bins)[0]


def lhist(logits):
    return hist(np.clip(logits, LOGIT_BINS[0] + 1e-6, LOGIT_BINS[-1] - 1e-6), LOGIT_BINS)


def accumulate(acc, module, ev, logits, score_cut, target_tracks, pt_bins, eta_bins, pt10):
    """ev on CPU; logits {model: CPU float tensor}. Follows compare_int8_physics.event_arrays."""
    ev.edge_scores = torch.sigmoid(logits["fp32"])
    module.apply_score_cut(ev, score_cut)
    m = torch.ones(ev.track_to_passing_edge_map.shape[0], dtype=torch.bool)
    for key, val in target_tracks.items():
        m = m & get_condition_lambda(key, val)(ev).bool()
    ev.track_target_mask = m
    in_graph = (ev.track_to_edge_map[m] > -1).numpy()
    pt = ev.track_particle_pt[m].numpy()
    eta = ev.hit_eta[ev.track_edges[0, m]].numpy()
    y = ev.edge_y.bool()
    w = ev.edge_weights > 0 if "edge_weights" in ev.keys() else torch.ones_like(y)
    y_t = (y & w).numpy()
    w = w.numpy()
    y = y.numpy()
    edge_eta = ev.hit_eta[ev.edge_index[0]].numpy()
    acc["nev"] += 1
    acc["n_in_graph_pt"] += hist(pt[in_graph], pt_bins)
    acc["n_in_graph_eta"] += hist(eta[in_graph], eta_bins)
    for n in MODELS:
        e = ev.clone()
        e.edge_scores = torch.sigmoid(logits[n])
        module.apply_score_cut(e, score_cut)
        tp = (e.track_to_passing_edge_map[m] > -1).numpy()
        lg = logits[n].numpy()
        pred = e.edge_scores.numpy() >= score_cut
        a = acc[n]
        a["tp_pt"] += hist(pt[tp], pt_bins)
        a["tp_eta"] += hist(eta[tp], eta_bins)
        a["predy_eta"] += hist(edge_eta[pred & y], eta_bins)
        a["pred_eta"] += hist(edge_eta[pred], eta_bins)
        a["pos_m"] += lhist(lg[w & y_t])
        a["neg_m"] += lhist(lg[w & ~y_t])
        a["pos_f"] += lhist(lg[y_t])
        a["neg_f"] += lhist(lg[~y_t])
        a["tp"] += int(tp.sum())
        a["n_in_graph"] += int(in_graph.sum())
        a["n_target"] += len(tp)
        a["tp_pt10"] += int(tp[in_graph & (pt > pt10)].sum())
        a["n_pt10"] += int((in_graph & (pt > pt10)).sum())
        a["pred_y"] += int((pred & y).sum())
        a["pred"] += int(pred.sum())
        a["fakes"] += int((pred & ~y).sum())


def roc_from_hist(pos, neg):
    """ROC from logit histograms, threshold sweeping high -> low. Returns fpr, tpr, auc."""
    tpr = np.concatenate([[0.], np.cumsum(pos[::-1]) / max(pos.sum(), 1)])
    fpr = np.concatenate([[0.], np.cumsum(neg[::-1]) / max(neg.sum(), 1)])
    return fpr, tpr, float(np.trapz(tpr, fpr))


def make_plots(out, tag, acc, score_cut, pt_units, pt_bins, eta_bins, label):
    nev = acc["nev"]
    sub = f"{label}, {tag} ({nev} events), score cut {score_cut}"
    ratio_plot(os.path.join(out, f"{tag}_eff_pt.png"), "Edge-wise target efficiency vs pT\n" + sub, f"pT [{pt_units}]",
               pt_bins, {n: (acc[n]["tp_pt"], acc["n_in_graph_pt"]) for n in MODELS}, "efficiency", logx=True)
    ratio_plot(os.path.join(out, f"{tag}_eff_eta.png"), "Edge-wise target efficiency vs eta\n" + sub, "eta",
               eta_bins, {n: (acc[n]["tp_eta"], acc["n_in_graph_eta"]) for n in MODELS}, "efficiency")
    ratio_plot(os.path.join(out, f"{tag}_pur_eta.png"), "Edge-wise total purity vs eta (edge source hit)\n" + sub, "eta",
               eta_bins, {n: (acc[n]["predy_eta"], acc[n]["pred_eta"]) for n in MODELS}, "purity")

    metrics = {}
    fig, (ax, zx) = plt.subplots(1, 2, figsize=(13, 5.5))
    for n in MODELS:
        a = acc[n]
        fpr, tpr, auc_m = roc_from_hist(a["pos_m"], a["neg_m"])
        _, _, auc_f = roc_from_hist(a["pos_f"], a["neg_f"])
        for x_ in (ax, zx):
            x_.plot(fpr, tpr, color=COLORS[n], lw=1.6, label=f"{LABELS[n]}  masked AUC {auc_m:.6f} (full {auc_f:.6f})")
        e, err = binom(np.array(a["tp"]), np.array(a["n_in_graph"]))
        e10, err10 = binom(np.array(a["tp_pt10"]), np.array(a["n_pt10"]))
        metrics[n] = dict(masked_auc=auc_m, full_auc=auc_f,
                          target_eff=float(e), target_eff_err=float(err),
                          cumulative_eff=a["tp"] / max(a["n_target"], 1),
                          total_pur=a["pred_y"] / max(a["pred"], 1),
                          target_eff_pt10=float(e10), target_eff_pt10_err=float(err10),
                          fakes_per_event=a["fakes"] / max(nev, 1),
                          n_events=nev, n_target_segments_in_graph=a["n_in_graph"])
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


def save_hists(path, accs):
    flat = {}
    for s, acc in accs.items():
        for k, v in acc.items():
            if isinstance(v, dict):
                for kk, vv in v.items():
                    flat[f"{s}__{k}__{kk}"] = np.asarray(vv)
            else:
                flat[f"{s}__{k}"] = np.asarray(v)
    np.savez_compressed(path, logit_bins=LOGIT_BINS, **flat)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="QAT yaml (has the quantization: block)")
    ap.add_argument("--eval-config", required=True, help="gnn_eval yaml (target_tracks, score_cut, pt_units)")
    ap.add_argument("--fp32-ckpt", required=True)
    ap.add_argument("--qat-ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", nargs="+", default=["valset", "testset"])
    ap.add_argument("--n-events", type=int, default=10000, help="per split (must exist: ACORN asserts the count)")
    ap.add_argument("--n-calib", type=int, default=20)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--label", default="ColliderML ttbar PU200 module map, IGNN2 pT>0.8")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))

    ecfg = yaml.safe_load(open(args.eval_config))
    score_cut = ecfg.get("score_cut", 0.5)
    target_tracks = ecfg["target_tracks"]
    pt_units = ecfg.get("plots", {}).get("graph_scoring_efficiency", {}).get("pt_units", "GeV")
    pt_bins = np.logspace(0, np.log10(50), 10) if pt_units == "GeV" else np.logspace(3, np.log10(5e4), 10)
    pt10 = 10 if pt_units == "GeV" else 1e4
    eta_bins = np.linspace(-4, 4, 33)
    log.info(f"score_cut {score_cut}, target_tracks {target_tracks}, pt_units {pt_units}")

    fp32 = load(args.config, args.fp32_ckpt)
    assert not qu.is_quantized(fp32)
    cfg = dict(fp32.hparams)
    full = list(cfg["data_split"])
    n_val = args.n_events if "valset" in args.splits else 0
    n_test = args.n_events if "testset" in args.splits else 0
    fp32.hparams["data_split"] = [args.n_calib, n_val, n_test]
    fp32.setup("fit")
    log.info(f"dataset sizes: train(calib) {len(fp32.trainset)}, val {len(fp32.valset) if fp32.valset else 0}, "
             f"test {len(fp32.testset) if fp32.testset else 0} (config split was {full})")
    calib = [fp32.trainset[i] for i in range(len(fp32.trainset))]

    ptq = load(args.config, args.fp32_ckpt)
    ptq.hparams["data_split"] = [0, 0, 0]
    assert cfg.get("quantization"), "config has no `quantization:` block -> PTQ would silently be FP32"
    qu.apply_quantization(ptq, cfg)
    assert qu.is_quantized(ptq)
    ptq.to(device)
    calibrate(ptq, calib, device)
    del calib
    qat = load(args.config, args.qat_ckpt)
    assert qu.is_quantized(qat), "QAT checkpoint did not load as quantized"
    models = dict(zip(MODELS, (fp32, ptq, qat)))
    for m in models.values():
        m.to(device).eval()

    accs = {}
    for s in args.splits:
        ds = getattr(fp32, s)
        dl = torch.utils.data.DataLoader(ds, batch_size=None, shuffle=False, num_workers=args.workers,
                                         collate_fn=lambda x: x, persistent_workers=False, prefetch_factor=4)
        acc = new_acc(pt_bins, eta_bins)
        t0 = time.time()
        for k, ev in enumerate(dl):
            ev_gpu = ev.to(device)
            with torch.no_grad():
                logits = {n: m._forward_from_batch(ev_gpu.clone()).float().cpu() for n, m in models.items()}
            accumulate(acc, fp32, ev.cpu(), logits, score_cut, target_tracks, pt_bins, eta_bins, pt10)
            if (k + 1) % 500 == 0 or k + 1 == len(ds):
                rate = (k + 1) / (time.time() - t0)
                f = acc["fp32"]
                q = acc["qat"]
                log.info(f"{s} {k + 1}/{len(ds)} ({rate:.1f} ev/s, ETA {(len(ds) - k - 1) / rate / 60:.1f} min) "
                         f"running eff fp32 {f['tp'] / max(f['n_in_graph'], 1):.5f} "
                         f"qat {q['tp'] / max(q['n_in_graph'], 1):.5f}")
        accs[s] = acc
        save_hists(os.path.join(args.out, "hists.npz"), accs)

    metrics = {s: make_plots(args.out, s, accs[s], score_cut, pt_units, pt_bins, eta_bins, args.label) for s in args.splits}
    if len(args.splits) > 1:
        allacc = accs[args.splits[0]]
        for s in args.splits[1:]:
            allacc = add_acc(allacc, accs[s])
        metrics["all"] = make_plots(args.out, "all", allacc, score_cut, pt_units, pt_bins, eta_bins, args.label)
    json.dump(metrics, open(os.path.join(args.out, "metrics.json"), "w"), indent=1)
    print(json.dumps(metrics, indent=1))


if __name__ == "__main__":
    main()
