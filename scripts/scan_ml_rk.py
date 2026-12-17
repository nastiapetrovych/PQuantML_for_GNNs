"""Scan (r_infer, knn_infer) for metric-learning graph construction on the valset."""
import argparse, csv, os, time, itertools
import yaml, torch, numpy as np

from acorn.stages.graph_construction.models.metric_learning import MetricLearning
from acorn.stages.graph_construction.models.utils import build_edges

EX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "configs")
STAGE = os.path.join(os.environ.get("DATA_DIR", "/eos/home-a/apetrovy/PQuant/datasets"), "colliderml_ttbar_pu200/metric_learning")
CKPT = f"{STAGE}/artifacts/best-he5vf8pb-f1=0.001615-epoch=111.ckpt"

R_GRID = [0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.12]
K_GRID = [50, 100, 200, 300, 500, 1000, 5000]

p = argparse.ArgumentParser()
p.add_argument("--n-events", type=int, default=50)
p.add_argument("--out", default=f"{STAGE}/rk_scan")
p.add_argument("--r", type=float, nargs="+", default=R_GRID)
p.add_argument("--k", type=int, nargs="+", default=K_GRID)
p.add_argument("--device", default="cuda")
p.add_argument("--verbose", action="store_true")
p.add_argument("--ckpt", default=CKPT, help="metric-learning checkpoint to embed with")
p.add_argument("--backend", default="FRNN", help="FRNN (falls back to PyG radius) or sorted")
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)

infer_cfg = yaml.safe_load(open(f"{EX}/metric_learning_infer.yaml"))
eval_cfg = yaml.safe_load(open(f"{EX}/metric_learning_eval.yaml"))
targets = {
    "pt>1 (eval)": eval_cfg["target_tracks"],
    "pt>0.5": {**eval_cfg["target_tracks"], "track_particle_pt": [0.5, float("inf")]},
}

dev = torch.device(args.device)
R_GRID, K_GRID = args.r, args.k
model = MetricLearning.load_from_checkpoint(args.ckpt, map_location="cpu")
model._hparams = {**model._hparams, **infer_cfg}
model.setup(stage="predict")
model = model.to(dev).eval()
undirected = model.hparams.get("undirected", False)

sync = torch.cuda.synchronize if dev.type == "cuda" else (lambda: None)
grid = list(itertools.product(R_GRID, K_GRID))
acc = {g: {"edges": [], "true": [], "t_build": [],
           **{t: [0, 0] for t in targets}} for g in grid}

n = min(args.n_events, len(model.valset))
for i in range(n):
    t0 = time.time()
    event = model.valset[i].to(dev)
    with torch.no_grad():
        emb = model.apply_embedding(event)
    n_hits = emb.shape[0]
    for r, k in grid:
        ev = event.clone()
        sync(); tb = time.time()
        with torch.no_grad():
            edges = build_edges(query=emb, database=emb, indices=None,
                                r_max=r, k_max=k, backend=args.backend)
        sync(); tb = time.time() - tb
        ev.edge_index, ev.edge_y, ev.track_to_edge_map, _ = model.get_truth(ev, edges, undirected)
        a = acc[(r, k)]
        a["edges"].append(ev.edge_index.shape[1])
        a["true"].append(int(ev.edge_y.sum()))
        a["t_build"].append(tb)
        if args.verbose:
            print(f"  r={r:.2f} k={k}: {ev.edge_index.shape[1]:.3e} edges, build {tb:.1f}s, "
                  f"total {time.time()-t0:.1f}s", flush=True)
        for tname, tcfg in targets.items():
            model.apply_target_conditions(ev, tcfg)
            m = ev.track_target_mask
            a[tname][0] += int((ev.track_to_edge_map[m] >= 0).sum())
            a[tname][1] += int(m.sum())
        del ev, edges
    if dev.type == "cuda": torch.cuda.empty_cache()
    a = acc[grid[-1]]
    print(f"event {i+1}/{n}: {n_hits} hits, (r,k)={grid[-1]} edges={a['edges'][-1]:.3e} "
          f"[{time.time()-t0:.1f}s]", flush=True)

rows = []
for (r, k), a in acc.items():
    row = {"r": r, "k": k,
           "edges_mean": np.mean(a["edges"]), "edges_std": np.std(a["edges"]),
           "purity": sum(a["true"]) / max(sum(a["edges"]), 1),
           "build_ms": 1e3 * np.mean(a["t_build"])}
    for tname in targets:
        row[f"eff {tname}"] = a[tname][0] / max(a[tname][1], 1)
    rows.append(row)

with open(f"{args.out}/scan.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)

hdr = f"{'r':>5} {'k':>5} {'edges/evt':>10} {'eff pt>1':>9} {'eff pt>.5':>9} {'purity':>8} {'build ms':>8}"
print("\n" + hdr)
for row in rows:
    print(f"{row['r']:5.2f} {row['k']:5d} {row['edges_mean']:10.3e} {row['eff pt>1 (eval)']:9.5f} "
          f"{row['eff pt>0.5']:9.5f} {row['purity']:8.5f} {row['build_ms']:8.1f}")

import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(7, 5))
for k in K_GRID:
    sel = [x for x in rows if x["k"] == k]
    ax.plot([x["edges_mean"] for x in sel], [x["eff pt>1 (eval)"] for x in sel], "o-", label=f"k={k}")
    for x in sel:
        ax.annotate(f"{x['r']:.2f}", (x["edges_mean"], x["eff pt>1 (eval)"]), fontsize=6)
ax.set_xscale("log"); ax.set_xlabel("mean edges / event"); ax.set_ylabel("edge-wise efficiency (pt>1 GeV targets)")
ax.axhline(0.99, ls="--", c="gray", lw=0.8); ax.legend(fontsize=8); ax.grid(alpha=0.3)
ax.set_title(f"ML graph construction r/k scan ({n} val events; labels = r)")
fig.tight_layout(); fig.savefig(f"{args.out}/scan_eff_vs_size.png", dpi=130)
print(f"\nwrote {args.out}/scan.csv and scan_eff_vs_size.png")
