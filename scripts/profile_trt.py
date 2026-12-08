#!/usr/bin/env python
"""Per-layer TensorRT profile of the IGNN2 engines written by bench_deploy.py."""
import argparse
import collections
import json
import logging
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_deploy as bd  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

log = logging.getLogger("profile")

CATS = ("dense", "aggregation", "reformat", "gather+concat", "other")


def category(name):
    if name.startswith("Reformatting"):
        return "reformat"
    if "ScatterElements" in name:
        return "aggregation"
    if re.search(r"(^|_)Fc|/Gemm", name):
        return "dense"
    if re.search(r"Gath|Conc|Repl|Move|Div", name):
        return "gather+concat"
    return "other"


def main():
    import tensorrt as trt

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--fp32-ckpt", required=True)
    ap.add_argument("--bench-dir", required=True)
    ap.add_argument("--n-events", type=int, default=10)
    ap.add_argument("--reps", type=int, default=10)
    args = ap.parse_args()
    dev = torch.device("cuda")

    m = bd.load(args.config, args.fp32_ckpt)
    h = m.hparams
    m.hparams["data_split"] = [1, 0, args.n_events]
    m.setup("fit")
    inputs = []
    for i in range(len(m.testset)):
        ev = m.testset[i]
        x = torch.stack([ev[f] for f in h["node_features"]], dim=-1).float()
        ea = torch.stack([ev[f] for f in h["edge_features"]], dim=-1).float()
        src, dst = ev.edge_index
        inputs.append(tuple(t.contiguous().to(dev) for t in (x, ea, src, dst)))
    log.info(f"{len(inputs)} events, edges mean {np.mean([i[1].shape[0] for i in inputs]):.0f}")

    class Prof(trt.IProfiler):
        def __init__(self):
            trt.IProfiler.__init__(self)
            self.t = collections.defaultdict(float)
            self.n = 0

        def report_layer_time(self, layer_name, ms):
            self.t[layer_name] += ms

    logger = trt.Logger(trt.Logger.WARNING)
    trt.init_libnvinfer_plugins(logger, "")
    runtime = trt.Runtime(logger)
    summary, lines = {}, []
    for mode in ("fp32", "fp16", "int8", "fp16_split", "int8_qat_qgather", "int8_qat_split"):
        path = os.path.join(args.bench_dir, f"ignn2_{mode}.engine")
        if not os.path.exists(path):
            continue
        engine = runtime.deserialize_cuda_engine(open(path, "rb").read())
        run = bd.trt_runner(engine)
        for i in inputs[:2]:
            run(*i)
        torch.cuda.synchronize()
        run.release()
        ctx = engine.create_execution_context()
        prof = Prof()
        ctx.profiler = prof
        calls = 0
        for inp in inputs:
            for name, t in (("x", inp[0]), ("edge_attr", inp[1]), ("src", inp[2]), ("dst", inp[3])):
                ctx.set_input_shape(name, tuple(t.shape))
                ctx.set_tensor_address(name, t.data_ptr())
            out = torch.empty(inp[2].shape[0], dtype=torch.float32, device=dev)
            ctx.set_tensor_address("scores", out.data_ptr())
            for _ in range(args.reps):
                ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
                torch.cuda.synchronize()
                calls += 1
        del ctx, run, engine, out
        torch.cuda.empty_cache()
        per_layer = {k: v / calls for k, v in prof.t.items()}
        with open(os.path.join(args.bench_dir, f"profile_{mode}.csv"), "w") as f:
            f.write("layer,category,ms_per_event\n")
            for k, v in sorted(per_layer.items(), key=lambda kv: -kv[1]):
                f.write(f"\"{k}\",{category(k)},{v:.5f}\n")
        tot = sum(per_layer.values())
        cat = {c: 0.0 for c in CATS}
        cnt = {c: 0 for c in CATS}
        for k, v in per_layer.items():
            cat[category(k)] += v
            cnt[category(k)] += 1
        summary[mode] = {"total_ms": tot, **{f"{c}_ms": cat[c] for c in CATS},
                         **{f"{c}_frac": cat[c] / tot for c in CATS}, **{f"{c}_n": cnt[c] for c in CATS}}
        top = sorted(per_layer.items(), key=lambda kv: -kv[1])[:12]
        log.info(f"== {mode}: profiled total {tot:.2f} ms/event; " +
                 ", ".join(f"{c} {cat[c]:.2f} ms ({100*cat[c]/tot:.0f}%, {cnt[c]} kernels)" for c in CATS))
        for k, v in top:
            log.info(f"   {v:7.3f} ms  {category(k):13s} {k[:120]}")
    json.dump(summary, open(os.path.join(args.bench_dir, "profile_summary.json"), "w"), indent=1)
    lines = ["| engine | profiled total [ms/event] | " + " | ".join(CATS) + " |", "|---" * (len(CATS) + 2) + "|"]
    for mode, s in summary.items():
        lines.append(f"| {mode} | {s['total_ms']:.2f} | " + " | ".join(
            f"{s[c + '_ms']:.2f} ms ({100*s[c + '_frac']:.0f}%)" for c in CATS) + " |")
    open(os.path.join(args.bench_dir, "profile_summary.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
