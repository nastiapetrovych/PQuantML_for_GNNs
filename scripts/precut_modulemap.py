#!/usr/bin/env python
"""Apply the ACORN hard cut (track_particle_pt >= 0.8 GeV) ONCE to bhuth's module-map graphs"""
import argparse
import gzip
import io
import os
import sys
import time

os.environ.setdefault("KERAS_BACKEND", "torch")

import torch  # noqa: E402

from acorn.utils.loading_utils import handle_hard_cuts  # noqa: E402

IN = os.environ.get("RAW_GRAPH_DIR", "/eos/project/n/ngt2-4/gnn_colliderml/full_odd_new_cuts/graph_construction")
OUT = os.path.join(os.environ.get("DATA_DIR", "/eos/home-a/apetrovy/PQuant/datasets"), "colliderml_modulemap_pt800")


def prune_nodes(ev):
    """Drop hits that are in no remaining graph edge and no kept truth segment (they are"""
    n = int(ev.num_nodes)
    keep = torch.zeros(n, dtype=torch.bool)
    keep[ev.edge_index.flatten()] = True
    keep[ev.track_edges.flatten()] = True
    new_id = torch.full((n,), -1, dtype=torch.long)
    new_id[keep] = torch.arange(int(keep.sum()))
    for key in list(ev.keys()):
        v = ev[key]
        if key.startswith("hit_") and isinstance(v, torch.Tensor) and v.dim() >= 1 and v.shape[0] == n:
            ev[key] = v[keep]
    ev.edge_index = new_id[ev.edge_index]
    ev.track_edges = new_id[ev.track_edges]
    ev.num_nodes = int(keep.sum())
    assert (ev.edge_index >= 0).all() and (ev.track_edges >= 0).all()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--chunk", type=int, required=True)
    ap.add_argument("--chunk-size", type=int, default=1000)
    ap.add_argument("--pt-min", type=float, default=0.8)
    args = ap.parse_args()
    torch.set_num_threads(1)

    files = open(f"{OUT}/filelists/{args.split}.txt").read().split()
    files = files[args.chunk * args.chunk_size:(args.chunk + 1) * args.chunk_size]
    os.makedirs(f"{OUT}/{args.split}", exist_ok=True)
    os.makedirs(f"{OUT}/stats", exist_ok=True)
    stats = open(f"{OUT}/stats/{args.split}_{args.chunk:03d}.csv", "a")
    t0 = time.time()
    for k, name in enumerate(files):
        dst = f"{OUT}/{args.split}/{name}"
        if os.path.exists(dst):
            continue
        with gzip.open(f"{IN}/{args.split}/{name}", "rb") as f:
            ev = torch.load(io.BytesIO(f.read()), weights_only=False)
        n_e0, n_t0, n_h0 = ev.edge_index.shape[1], int(ev.edge_y.sum()), int(ev.num_nodes)
        handle_hard_cuts(ev, {"track_particle_pt": [args.pt_min, float("inf")]})
        prune_nodes(ev)
        buf = io.BytesIO()
        torch.save(ev, buf)
        tmp = dst + ".tmp"
        with gzip.open(tmp, "wb", compresslevel=3) as f:
            f.write(buf.getvalue())
        os.replace(tmp, dst)
        stats.write(f"{name},{n_h0},{n_e0},{n_t0},{int(ev.num_nodes)},{ev.edge_index.shape[1]},"
                    f"{int(ev.edge_y.sum())},{int((ev.track_to_edge_map >= 0).sum())},{ev.track_edges.shape[1]}\n")
        stats.flush()
        if k % 50 == 0:
            print(f"[{time.time()-t0:6.0f}s] {k}/{len(files)} {name}: edges {n_e0} -> {ev.edge_index.shape[1]}",
                  flush=True)
    print(f"chunk {args.split} {args.chunk} done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
