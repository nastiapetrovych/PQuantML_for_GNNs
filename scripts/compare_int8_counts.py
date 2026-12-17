#!/usr/bin/env python
"""Count what INT8 loses vs FP32, event by event: edges, hits and tracks."""
import argparse
import json
import logging
import os
import sys
import time

os.environ.setdefault("KERAS_BACKEND", "torch")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from acorn.core import quantization_utils as qu  # noqa: E402
from acorn.core.core_utils import load_module, str_to_class  # noqa: E402
from sensitivity_scan import calibrate  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
log = logging.getLogger("counts")


@torch.no_grad()
def predict(model, ev, edge_cut, device):
    model.eval()
    out = model._forward_from_batch(ev.to(device))
    return (torch.sigmoid(out) > edge_cut).cpu()


def truth(ev):
    """Per-edge truth and per-particle edge lists for one event (CPU tensors)."""
    ev = ev.cpu()
    y = ev.edge_y.bool()
    tgt = y & (ev.edge_weights > 0)
    m = ev.track_to_edge_map
    has = m >= 0
    pid_key = "track_particle_id" if "track_particle_id" in ev.keys() else None
    seg_pid = ev[pid_key][has] if pid_key else torch.arange(int(has.sum()))
    seg_edge = m[has]
    keep = tgt[seg_edge]
    seg_edge, seg_pid = seg_edge[keep], seg_pid[keep]
    pe = torch.unique(torch.stack([seg_pid.long(), seg_edge.long()]), dim=1)
    _, pinv = torch.unique(pe[0], return_inverse=True)
    tgt_nodes = torch.unique(ev.edge_index[:, tgt].flatten())
    return dict(y=y, tgt=tgt, edge_index=ev.edge_index, pinv=pinv, pedge=pe[1],
                n_particles=int(pinv.max()) + 1 if pinv.numel() else 0, tgt_nodes=tgt_nodes,
                num_nodes=int(ev.num_nodes))


def counts(p, t):
    y, tgt, ei = t["y"], t["tgt"], t["edge_index"]
    kept_tgt = tgt & p
    n_nodes = t["num_nodes"]
    hit_ok = torch.zeros(n_nodes, dtype=torch.bool)
    hit_ok[ei[:, kept_tgt].flatten()] = True
    any_pass = torch.zeros(n_nodes, dtype=torch.bool)
    any_pass[ei[:, p].flatten()] = True
    npart = t["n_particles"]
    missing = torch.zeros(npart, dtype=torch.long)
    if npart:
        missing.index_add_(0, t["pinv"], (~p[t["pedge"]]).long())
    return {
        "edges_pass": int(p.sum()),
        "true_pass": int((p & y).sum()),
        "target_pass": int(kept_tgt.sum()),
        "fake_pass": int((p & ~y).sum()),
        "hits_in_output": int(any_pass.sum()),
        "target_hits_lost": int((~hit_ok[t["tgt_nodes"]]).sum()),
        "tracks_intact": int((missing == 0).sum()),
        "tracks_broken": int((missing > 0).sum()),
    }, missing


def load(config, ckpt):
    cfg = yaml.safe_load(open(config))
    cls = str_to_class(cfg["stage"], cfg["model"])
    model, _ = load_module(ckpt, cls, config)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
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

    fp32 = load(args.config, args.fp32_ckpt)
    assert not qu.is_quantized(fp32)
    cfg = dict(fp32.hparams)
    edge_cut = cfg["edge_cut"]
    n_val = args.n_events if "valset" in args.splits else 0
    n_test = args.n_events if "testset" in args.splits else 0
    fp32.hparams["data_split"] = [args.n_calib, n_val, n_test]
    fp32.setup("fit")
    log.info("loading events")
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

    models = {"fp32": fp32, "ptq": ptq, "qat": qat}
    all_preds = {s: [{} for _ in evs] for s, evs in events.items()}
    for n, m in models.items():
        m.to(device)
        for s, evs in events.items():
            for k, ev in enumerate(evs):
                all_preds[s][k][n] = predict(m, ev.clone(), edge_cut, device)
            log.info(f"{n} scored {s}")
        m.cpu()
        torch.cuda.empty_cache()

    summary = {}
    for split, evs in events.items():
        rows = []
        t0 = time.time()
        for k, ev in enumerate(evs):
            t = truth(ev)
            preds = all_preds[split][k]
            row = {"event": k, "edges_in": int(t["y"].numel()), "true_in": int(t["y"].sum()),
                   "target_in": int(t["tgt"].sum()), "target_hits": int(t["tgt_nodes"].numel()),
                   "target_tracks": t["n_particles"]}
            miss = {}
            for n, p in preds.items():
                c, miss[n] = counts(p, t)
                row.update({f"{n}_{key}": v for key, v in c.items()})
            pf = preds["fp32"]
            for n in ("ptq", "qat"):
                p = preds[n]
                row[f"{n}_target_lost"] = int((t["tgt"] & pf & ~p).sum())
                row[f"{n}_target_gained"] = int((t["tgt"] & ~pf & p).sum())
                row[f"{n}_fake_added"] = int((~t["y"] & ~pf & p).sum())
                row[f"{n}_fake_removed"] = int((~t["y"] & pf & ~p).sum())
                row[f"{n}_tracks_newly_broken"] = int(((miss["fp32"] == 0) & (miss[n] > 0)).sum())
                row[f"{n}_tracks_newly_intact"] = int(((miss["fp32"] > 0) & (miss[n] == 0)).sum())
            rows.append(row)
            if k % 10 == 0:
                log.info(f"[{time.time()-t0:5.0f}s] {split} {k}/{len(evs)}")
        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(args.out, f"{split}_per_event.csv"), index=False)
        s = df.drop(columns="event").sum().astype(int).to_dict()
        s["n_events"] = len(df)
        for n in models:
            s[f"{n}_target_eff"] = s[f"{n}_target_pass"] / s["target_in"]
            s[f"{n}_total_pur"] = s[f"{n}_true_pass"] / s[f"{n}_edges_pass"]
        summary[split] = s
        log.info(f"{split}: " + ", ".join(f"{n} eff {s[f'{n}_target_eff']:.5f}" for n in models))
        json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
