#!/usr/bin/env python
"""Per-layer quantization sensitivity scan for an ACORN edge classifier (PQuantML fake quant)."""
import argparse
import copy
import json
import logging
import os
import re
import sys
import time

os.environ.setdefault("KERAS_BACKEND", "torch")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from acorn.core import quantization_utils as qu  # noqa: E402
from acorn.core.core_utils import load_module, str_to_class  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
log = logging.getLogger("scan")


def group_of(name):
    m = re.match(r"(edge_network|node_network)\.(\d+)\.", name)
    if m:
        return f"{m.group(1)}.{m.group(2)}"
    return name.split(".")[0]


def set_bits(model, layers, mode, bits):
    """Lower weight ('w') and/or input-activation ('a') bits of the given PQDense layers."""
    mods = dict(model.named_modules())
    for n in layers:
        m = mods[n]
        if bits is None:
            m.enable_quantization = False
            continue
        if "w" in mode:
            qz = m.weight_quantizer
            qz.b.data.fill_(float(bits))
        if "a" in mode and m.quantize_input:
            qz = m.input_quantizer
            qz.b.data.fill_(float(bits))


@torch.no_grad()
def evaluate(model, events, edge_cut, device):
    model.eval()
    scores, y_all, y_tgt, losses = [], [], [], []
    for ev in events:
        ev = ev.to(device)
        out = model._forward_from_batch(ev)
        loss, _, _ = model.loss_function(out, ev)
        losses.append(float(loss))
        scores.append(torch.sigmoid(out).float().cpu())
        y = ev.edge_y.bool().cpu()
        y_all.append(y)
        y_tgt.append(((ev.edge_weights > 0).cpu() & y))
    s, y, t = torch.cat(scores), torch.cat(y_all), torch.cat(y_tgt)
    p = s > edge_cut
    mask = t | ~y
    return {
        "target_eff": float((p & t).sum() / t.sum()),
        "target_pur": float((p & t).sum() / max(1, int(p.sum()))),
        "pur": float((p & t).sum() / max(1, int((p & (t | ~y)).sum()))),
        "total_pur": float((p & y).sum() / max(1, int(p.sum()))),
        "fake_rate": float((p & ~y).sum() / max(1, int((~y).sum()))),
        "auc": float(roc_auc_score(y[mask].numpy(), s[mask].numpy())),
        "total_auc": float(roc_auc_score(y.numpy(), s.numpy())),
        "val_loss": float(np.mean(losses)),
    }


def calibrate(model, calib_events, device):
    mon = qu.QuantizationMonitor({"eval_bits": "epoch_max"}, None)
    mon.attach(model)
    mon.absmax = {}
    model.train()
    with torch.no_grad():
        for ev in calib_events:
            model._forward_from_batch(ev.to(device))
    mon.apply_epoch_ranges()
    mon.detach()
    qu.set_bias_ranges(model)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--modes", nargs="+", default=["w", "a", "wa"])
    ap.add_argument("--granularity", choices=["layer", "group"], default="layer")
    ap.add_argument("--base-bits", type=int, default=8)
    ap.add_argument("--low-bits", type=int, default=4)
    ap.add_argument("--float-scan", action="store_true", help="also: one layer back to float")
    ap.add_argument("--n-val", type=int, default=50)
    ap.add_argument("--n-calib", type=int, default=20)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    json.dump(vars(args), open(os.path.join(args.out, "scan_config.json"), "w"), indent=1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))

    import yaml

    cfg = yaml.safe_load(open(args.config))
    cls = str_to_class(cfg["stage"], cfg["model"])
    model, cfg = load_module(args.ckpt, cls, args.config)
    cfg = dict(model.hparams)
    q = dict(cfg.get("quantization") or {})
    q.update({"weight_bits": args.base_bits, "data_bits": args.base_bits})
    cfg["quantization"] = q
    model.hparams["data_split"] = [args.n_calib, args.n_val, 0]
    model.setup("fit")
    log.info("loading events")
    calib = [model.trainset[i] for i in range(len(model.trainset))]
    val = [model.valset[i] for i in range(len(model.valset))]
    log.info(f"{len(calib)} calibration / {len(val)} validation events")

    model.to(device)
    rows = []
    t0 = time.time()
    fp32 = None
    if not qu.is_quantized(model):
        fp32 = evaluate(model, val, cfg["edge_cut"], device)
        rows.append({"config": "fp32", "mode": "", "target": "", **fp32})
        log.info(f"fp32 {fp32}")
        qu.apply_quantization(model, cfg)
        model.to(device)
    base = copy.deepcopy(model)
    calibrate(base, calib, device)
    ref = evaluate(base, val, cfg["edge_cut"], device)
    rows.append({"config": f"uniform_int{args.base_bits}", "mode": "", "target": "", **ref})
    log.info(f"base {ref}")

    layers = [n for n, m in model.named_modules() if hasattr(m, "weight_quantizer") and m.enable_quantization]
    targets = {}
    for n in layers:
        key = n if args.granularity == "layer" else group_of(n)
        targets.setdefault(key, []).append(n)

    jobs = [(mode, args.low_bits) for mode in args.modes]
    if args.float_scan:
        jobs.append(("float", None))
    for mode, bits in jobs:
        for key, lyr in targets.items():
            m = copy.deepcopy(base)
            set_bits(m, lyr, mode, bits)
            calibrate(m, calib, device)
            r = evaluate(m, val, cfg["edge_cut"], device)
            row = {"config": f"{mode}{bits or ''}", "mode": mode, "target": key, **r}
            for k in ("target_eff", "target_pur", "auc", "total_auc", "val_loss", "fake_rate"):
                row[f"d_{k}"] = r[k] - ref[k]
            rows.append(row)
            log.info(f"[{time.time()-t0:6.0f}s] {mode}{bits} {key}: dAUC {row['d_auc']:+.2e} deff {row['d_target_eff']:+.4f}")
            del m
            pd.DataFrame(rows).to_csv(os.path.join(args.out, "sensitivity.csv"), index=False)
    plot(pd.DataFrame(rows), ref, fp32, args)


def plot(df, ref, fp32, args):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"w": "#257de0", "a": "#f47230", "wa": "#00b894", "float": "#6a4ce2"}
    label = {"w": f"W{args.low_bits}", "a": f"A{args.low_bits}", "wa": f"W{args.low_bits}A{args.low_bits}", "float": "float"}
    scan = df[df["mode"] != ""]
    order = list(dict.fromkeys(scan["target"]))
    modes = list(dict.fromkeys(scan["mode"]))
    for metric, title in (
        ("d_auc", "Change in target AUC"),
        ("d_target_eff", "Change in target efficiency"),
        ("d_target_pur", "Change in target purity"),
        ("d_val_loss", "Change in validation loss"),
    ):
        fig, ax = plt.subplots(figsize=(8, 0.16 * len(order) * len(modes) + 1.8))
        h = 0.8 / len(modes)
        y = np.arange(len(order))
        for j, mode in enumerate(modes):
            d = scan[scan["mode"] == mode].set_index("target").reindex(order)[metric]
            ax.barh(y + j * h, d.values, height=h * 0.9, color=colors.get(mode, "#999999"), label=label.get(mode, mode))
        ax.axvline(0, color="#666666", lw=1)
        ax.set_yticks(y + h * (len(modes) - 1) / 2)
        ax.set_yticklabels(order, fontsize=7 if len(order) > 25 else 9)
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.legend(frameon=False, loc="lower left")
        ax.set_xlabel(f"{title} vs uniform INT{args.base_bits} (one layer lowered at a time)")
        ax.set_title(f"Sensitivity scan: {os.path.basename(os.path.normpath(args.out))}")
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, f"sensitivity_{metric[2:]}.png"), dpi=130)
        plt.close(fig)


if __name__ == "__main__":
    main()
