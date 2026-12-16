#!/usr/bin/env python
"""Change the precision of one component or linear layer at a time and evaluate.

FP32 checkpoint: modes wa, w, a (PTQ at --bits), fp16.
Quantized checkpoint: modes wa, w, a (lower to --bits), float, or --scheme.
Output: <out>/sensitivity.csv, <out>/scan_config.json.
"""

import argparse
import copy
import json
import logging
import os
import re
import time

os.environ.setdefault("KERAS_BACKEND", "torch")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from acorn.core import quantization_utils as qu  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
log = logging.getLogger("sensitivity")

METRICS = ("target_eff", "target_pur", "pur", "total_pur", "fake_rate", "auc", "total_auc", "val_loss")


def group_of(name):
    m = re.match(r"(edge_network|node_network)\.(\d+)\.", name)
    if m:
        return f"{m.group(1)}.{m.group(2)}"
    return name.split(".")[0]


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
    model.eval()


def pq_layers(model):
    from pquant.core.torch.layers import PQDense

    return [(n, m) for n, m in model.named_modules() if isinstance(m, PQDense)]


def quantized_copy(fp32_model, cfg, bits):
    m = copy.deepcopy(fp32_model)
    c = copy.deepcopy(cfg)
    q = dict(c.get("quantization") or {})
    q.update({"weight_bits": bits, "data_bits": bits})
    c["quantization"] = q
    qu.apply_quantization(m, c)
    return m


class _NoQuant(torch.nn.Module):
    def forward(self, x):
        return x


def configure(model, target_layers, mode):
    n_act = 0
    for name, m in pq_layers(model):
        if name in target_layers:
            m.enable_quantization = True
            if mode == "w":
                m.quantize_input = False
            n_act += int(bool(m.quantize_input) and mode != "w")
        else:
            m.enable_quantization = False
    return n_act


def strip_weight_quant(model, target_layers):
    for name, m in pq_layers(model):
        if name in target_layers:
            m.weight_quantizer = _NoQuant()
            if getattr(m, "bias_quantizer", None) is not None:
                m.bias_quantizer = _NoQuant()


def _set_bits(q, bits, absmax=None):
    """absmax given: integer bits from absmax (weights). Otherwise keep the integer bits (inputs)."""
    k = q.k.data
    q.b.data = torch.full_like(q.b.data, float(bits))
    if absmax is not None:
        i, f = q.calculate_bits_from_abs(absmax.to(q.b.device).reshape(q.b.shape) if absmax.numel() == q.b.numel() else absmax.to(q.b.device))
    else:
        i = torch.clamp(q.i.data, min=0)
        i = torch.minimum(i, bits - k)
        f = torch.clamp(bits - k - i, min=0)
    q.set_quantization_bits(i, f)


def qat_change(model, target_layers, mode, bits):
    n = 0
    for name, m in pq_layers(model):
        if name not in target_layers:
            continue
        if mode == "float":
            m.enable_quantization = False
            n += 1
            continue
        if "w" in mode:
            w = m._weight.detach()
            q = m.weight_quantizer
            absmax = w.abs().amax(dim=1, keepdim=True) if q.b.numel() > 1 else w.abs().max()
            _set_bits(q, bits, absmax)
            n += 1
        if "a" in mode and m.quantize_input:
            _set_bits(m.input_quantizer, bits)
            n += 1
    return n


def fp16_copy(fp32_model, target_layers):
    m = copy.deepcopy(fp32_model)
    mods = dict(m.named_modules())
    rnd = lambda t: t.half().float()  # noqa: E731
    for n in target_layers:
        lin = mods[n]
        with torch.no_grad():
            lin.weight.data = rnd(lin.weight.data)
            if lin.bias is not None:
                lin.bias.data = rnd(lin.bias.data)
        lin.register_forward_pre_hook(lambda mod, inp: (rnd(inp[0]),) + tuple(inp[1:]))
        lin.register_forward_hook(lambda mod, inp, out: rnd(out))
    return m


def linear_names(model):
    return [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)]


def target_info(model, target_layers):
    n_params, w_absmax = 0, 0.0
    for name, m in pq_layers(model):
        if name in target_layers:
            n_params += m._weight.numel() + (m._bias.numel() if m._bias is not None else 0)
            w_absmax = max(w_absmax, float(m._weight.detach().abs().max()))
    return n_params, w_absmax


def run_variant(base, layers, mode, calib, val, edge_cut, device):
    m = copy.deepcopy(base)
    n_act = configure(m, set(layers), mode)
    calibrate(m, calib, device)
    if mode == "a":
        strip_weight_quant(m, set(layers))
    r = evaluate(m, val, edge_cut, device)
    del m
    return r, n_act


def main():
    from acorn.core.core_utils import load_module, str_to_class

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True, help="FP32 or quantized checkpoint")
    ap.add_argument("--out", required=True)
    ap.add_argument("--input-dir", default=None, help="override input_dir")
    ap.add_argument("--bits", type=int, nargs="+", default=[8], help="target bit width")
    ap.add_argument("--modes", nargs="+", default=["wa", "w", "a"], choices=["wa", "w", "a", "float", "fp16"])
    ap.add_argument("--scheme", action="append", default=[], help="NAME=MODE:REGEX[;MODE:REGEX], quantized checkpoint only")
    ap.add_argument("--fp32-ckpt", default=None, help="FP32 reference row, quantized checkpoint only")
    ap.add_argument("--granularity", choices=["layer", "group"], default="group")
    ap.add_argument("--n-val", type=int, default=100)
    ap.add_argument("--n-calib", type=int, default=20)
    ap.add_argument("--no-all", action="store_true", help="skip the all-layers row")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    json.dump(vars(args), open(os.path.join(args.out, "scan_config.json"), "w"), indent=1)
    csv_path = os.path.join(args.out, "sensitivity.csv")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    log.info(f"device {device}, threads {torch.get_num_threads()}")

    import yaml

    cfg = yaml.safe_load(open(args.config))
    cls = str_to_class(cfg["stage"], cfg["model"])
    model, _ = load_module(args.ckpt, cls, args.config)
    cfg = dict(model.hparams)
    qat = qu.is_quantized(model)
    if qat and "fp16" in args.modes:
        raise SystemExit("mode 'fp16' needs an FP32 checkpoint")
    if not qat and "float" in args.modes:
        raise SystemExit("mode 'float' only makes sense with a quantized (QAT) checkpoint")
    log.info("QAT mode: reference = loaded quantized model" if qat else "FP32 mode: reference = FP32 model")
    if args.input_dir:
        model.hparams["input_dir"] = args.input_dir
    model.hparams["data_split"] = [args.n_calib, args.n_val, 0]
    model.setup("fit")
    calib = [model.trainset[i] for i in range(len(model.trainset))]
    val = [model.valset[i] for i in range(len(model.valset))]
    log.info(f"{len(calib)} calibration / {len(val)} validation events from {model.hparams['input_dir']}")
    edge_cut = cfg["edge_cut"]

    model.to(device)
    t0 = time.time()
    ref = evaluate(model, val, edge_cut, device)
    ref_name = "qat_int8" if qat else "fp32"
    rows = [
        {
            "bits": 8 if qat else 32,
            "mode": "",
            "target": ref_name,
            "is_ref": True,
            "n_params": sum(m._weight.numel() for _, m in pq_layers(model)) if qat else sum(p.numel() for p in model.parameters()),
            **ref,
        }
    ]
    log.info(f"{ref_name} (reference) {ref}")
    if qat and args.fp32_ckpt:
        fp, _ = load_module(args.fp32_ckpt, cls, args.config)
        fp.to(device)
        r = evaluate(fp, val, edge_cut, device)
        rows.append({"bits": 32, "mode": "", "target": "fp32", "is_ref": False, **r, **{f"d_{k}": r[k] - ref[k] for k in METRICS}})
        log.info(f"fp32 {r}")
        del fp

    def save():
        pd.DataFrame(rows).to_csv(csv_path, index=False)

    def add_row(bits, mode, key, layers, base, r, n_act, dt):
        n_params, w_absmax = target_info(base, set(layers))
        row = {
            "bits": bits,
            "mode": mode,
            "target": key,
            "n_layers": len(layers),
            "n_params": n_params,
            "n_act_quantizers": n_act,
            "w_absmax": w_absmax,
            "seconds": round(dt, 1),
            **r,
        }
        for k in METRICS:
            row[f"d_{k}"] = r[k] - ref[k]
        rows.append(row)
        save()
        log.info(
            f"[{time.time() - t0:6.0f}s] {mode}{bits} {key}: deff {row['d_target_eff']:+.5f} "
            f"dpur {row['d_target_pur']:+.5f} dAUC {row['d_auc']:+.2e}"
        )

    save()
    if qat:
        layers = [n for n, _ in pq_layers(model)]
        targets = {}
        for n in layers:
            targets.setdefault(n if args.granularity == "layer" else group_of(n), []).append(n)
        log.info(f"{len(targets)} targets: {list(targets)}")
        if args.scheme:
            for spec in args.scheme:
                name, parts = spec.split("=", 1)
                t1 = time.time()
                m = copy.deepcopy(model)
                all_lyr, n_q = [], 0
                for part in parts.split(";"):
                    mode, rx = part.split(":", 1)
                    lyr = [n for n in layers if re.match(rx, n)]
                    all_lyr += lyr
                    n_q += qat_change(m, set(lyr), mode, args.bits[0])
                    log.info(f"scheme {name}: {mode}{args.bits[0]} on {len(lyr)} layers")
                r = evaluate(m, val, edge_cut, device)
                del m
                add_row(args.bits[0], "scheme", name, sorted(set(all_lyr)), model, r, n_q, time.time() - t1)
            log.info(f"done in {time.time() - t0:.0f}s -> {csv_path}")
            return
        for bits in args.bits:
            jobs = [] if args.no_all else [(mode, "ALL", layers) for mode in args.modes if mode != "float"]
            jobs += [(mode, key, lyr) for mode in args.modes for key, lyr in targets.items()]
            for mode, key, lyr in jobs:
                if mode == "float" and bits != args.bits[0]:
                    continue
                t1 = time.time()
                try:
                    m = copy.deepcopy(model)
                    n_q = qat_change(m, set(lyr), mode, bits)
                    r = evaluate(m, val, edge_cut, device)
                    del m
                except Exception as exc:
                    log.exception(f"{mode}{bits} {key} failed")
                    rows.append({"bits": bits, "mode": mode, "target": key, "error": repr(exc)})
                    save()
                    continue
                add_row(32 if mode == "float" else bits, mode, key, lyr, model, r, n_q, time.time() - t1)
        log.info(f"done in {time.time() - t0:.0f}s -> {csv_path}")
        return

    if "fp16" in args.modes:
        layers = linear_names(model)
        targets = {}
        for n in layers:
            targets.setdefault(n if args.granularity == "layer" else group_of(n), []).append(n)
        log.info(f"fp16: {len(targets)} targets")
        jobs = ([] if args.no_all else [("ALL", layers)]) + list(targets.items())
        for key, lyr in jobs:
            t1 = time.time()
            m = fp16_copy(model, set(lyr)).to(device)
            r = evaluate(m, val, edge_cut, device)
            del m
            n_params = sum(dict(model.named_modules())[n].weight.numel() for n in lyr)
            row = {"bits": 16, "mode": "fp16", "target": key, "n_layers": len(lyr), "n_params": n_params, "seconds": round(time.time() - t1, 1), **r}
            for k in METRICS:
                row[f"d_{k}"] = r[k] - ref[k]
            rows.append(row)
            save()
            log.info(f"[{time.time() - t0:6.0f}s] fp16 {key}: deff {row['d_target_eff']:+.5f} dAUC {row['d_auc']:+.2e}")
        args.modes = [m for m in args.modes if m != "fp16"]
        if not args.modes:
            log.info(f"done in {time.time() - t0:.0f}s -> {csv_path}")
            return

    for bits in args.bits:
        base = quantized_copy(model, cfg, bits).to(device)
        layers = [n for n, _ in pq_layers(base)]
        targets = {}
        for n in layers:
            targets.setdefault(n if args.granularity == "layer" else group_of(n), []).append(n)
        log.info(f"{bits} bit: {len(targets)} targets: {list(targets)}")

        jobs = [] if args.no_all else [("wa", "ALL", layers)]
        jobs += [(mode, key, lyr) for mode in args.modes for key, lyr in targets.items()]
        for mode, key, lyr in jobs:
            t1 = time.time()
            try:
                r, n_act = run_variant(base, lyr, mode, calib, val, edge_cut, device)
            except Exception as exc:
                log.exception(f"{mode}{bits} {key} failed")
                rows.append({"bits": bits, "mode": mode, "target": key, "error": repr(exc)})
                save()
                continue
            add_row(bits, mode, key, lyr, base, r, n_act, time.time() - t1)
        del base
    log.info(f"done in {time.time() - t0:.0f}s -> {csv_path}")


if __name__ == "__main__":
    main()
