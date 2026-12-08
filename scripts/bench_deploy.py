#!/usr/bin/env python
"""Deployment benchmark of the IGNN2 edge classifier: FP32 vs FP16 vs INT8 (PQuantML QAT)."""
import argparse
import copy
import gc
import json
import logging
import os
import sys
import time

os.environ.setdefault("KERAS_BACKEND", "torch")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import yaml  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from acorn.core import quantization_utils as qu  # noqa: E402
from acorn.core.core_utils import load_module, str_to_class  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
log = logging.getLogger("bench")


class QLinear(nn.Module):
    """Linear with the trained PQuantML fixed-point quantization as torch fake-quant ops,"""

    def __init__(self, pq):
        super().__init__()
        pq.eval()
        with torch.no_grad():
            self.register_buffer("weight", pq.weight.detach().float().clone())
            self.register_buffer("bias", pq.bias.detach().float().clone())
        wq, iq = pq.weight_quantizer, getattr(pq, "input_quantizer", None)
        wb = wq.b.detach().flatten()
        assert torch.all(wb == 8), f"weight bits {wb.unique().tolist()} (only 8 supported)"
        self.register_buffer("w_scale", (2.0 ** -wq.f.detach().flatten().float()))
        self.register_buffer("w_zp", torch.zeros(wb.numel(), dtype=torch.int32))
        in_bits = int(iq.b.detach().max()) if (iq is not None and pq.quantize_input and pq.enable_quantization) else 32
        self.int8_in = in_bits == 8
        self.in_bits = in_bits
        self.in_scale = float(2.0 ** -float(iq.f.detach().max())) if iq is not None else 1.0
        self.in_qmax = float(2 ** (in_bits - 1)) if in_bits < 32 else None
        q = self.weight / self.w_scale[:, None]
        assert torch.allclose(q, q.round(), atol=1e-3) and q.abs().max() <= 128

    def quant_in(self, x):
        if self.int8_in:
            return torch.fake_quantize_per_tensor_affine(x, self.in_scale, 0, -128, 127)
        if self.in_qmax is not None:
            return torch.clamp(torch.floor(x / self.in_scale + 0.5), -self.in_qmax, self.in_qmax - 1) * self.in_scale
        return x

    def partial(self, x, lo, hi):
        """x @ W[:, lo:hi]^T without bias (input columns lo:hi of this layer), same quantization as forward."""
        w = self.weight[:, lo:hi]
        if self.int8_in:
            w = torch.fake_quantize_per_channel_affine(w, self.w_scale, self.w_zp, 0, -128, 127)
        return F.linear(self.quant_in(x), w)

    def forward(self, x):
        w = torch.fake_quantize_per_channel_affine(self.weight, self.w_scale, self.w_zp, 0, -128, 127) if self.int8_in else self.weight
        return F.linear(self.quant_in(x), w, self.bias)


def lin_quant_in(lin, x):
    return lin.quant_in(x) if isinstance(lin, QLinear) else x


def lin_partial(lin, x, lo, hi):
    return lin.partial(x, lo, hi) if isinstance(lin, QLinear) else F.linear(x, lin.weight[:, lo:hi])


def convert_seq(seq, qat):
    out = []
    for c in seq:
        name = type(c).__name__
        if name == "PQDense":
            assert qat
            out.append(QLinear(c))
        elif isinstance(c, nn.Linear):
            lin = nn.Linear(c.in_features, c.out_features, bias=c.bias is not None)
            lin.load_state_dict(c.state_dict())
            out.append(lin)
        elif "LayerNorm" in name:
            ln = nn.LayerNorm(c.normalized_shape, eps=c.eps, elementwise_affine=c.elementwise_affine)
            if c.elementwise_affine:
                ln.load_state_dict({k: v for k, v in c.state_dict().items() if k in ("weight", "bias")})
            out.append(ln)
        elif "ReLU" in name:
            out.append(nn.ReLU())
        elif name in ("Dropout", "Identity"):
            continue
        else:
            raise TypeError(f"unsupported layer {name} in {seq}")
    return nn.Sequential(*out)


class ExportIGNN2(nn.Module):
    """InteractionGNN2.forward (concat, in_out_diff_agg, sum or mean aggregation as ACORN, per-iteration nets)."""

    def __init__(self, m, qat=False, mode="plain"):
        super().__init__()
        assert mode in ("plain", "qgather", "split")
        self.mode = mode
        h = m.hparams
        assert h["concat"] and h["in_out_diff_agg"] and not h["node_net_recurrent"] and not h["edge_net_recurrent"]
        self.mean_aggr = h.get("aggr", "sum") != "sum"
        c = lambda s: convert_seq(s, qat)  # noqa: E731
        self.node_encoder, self.edge_encoder = c(m.node_encoder), c(m.edge_encoder)
        self.edge_network = nn.ModuleList(c(s) for s in m.edge_network)
        self.node_network = nn.ModuleList(c(s) for s in m.node_network)
        self.edge_decoder, self.edge_output_transform = c(m.edge_decoder), c(m.edge_output_transform)
        self.n_iters = h["n_graph_iters"]

    def forward(self, x, edge_attr, src, dst):
        x = self.node_encoder(x)
        e = self.edge_encoder(edge_attr)
        x0, e0 = x, e
        n = x.shape[0]
        if self.mean_aggr:
            one = torch.ones_like(e[:, :1])
            deg_in = torch.zeros(n, 1, dtype=e.dtype, device=e.device).scatter_add(0, dst.unsqueeze(-1), one).clamp(min=1)
            deg_out = torch.zeros(n, 1, dtype=e.dtype, device=e.device).scatter_add(0, src.unsqueeze(-1), one).clamp(min=1)
        for i in range(self.n_iters):
            net = self.edge_network[i]
            if self.mode == "split":
                w = [e.shape[1], e0.shape[1], x.shape[1], x0.shape[1], x.shape[1], x0.shape[1]]
                k = [sum(w[:j]) for j in range(6)]
                P = lambda t, j: lin_partial(net[0], t, k[j], k[j] + w[j])  # noqa: E731
                xs, xd = P(x, 2) + P(x0, 3), P(x, 4) + P(x0, 5)
                e = net[1:](P(e, 0) + P(e0, 1) + xs[src] + xd[dst] + net[0].bias)
                x = torch.cat([x, x0], dim=-1)
            else:
                x = torch.cat([x, x0], dim=-1)
                e = torch.cat([e, e0], dim=-1)
                if self.mode == "plain":
                    e = net(torch.cat([e, x[src], x[dst]], dim=-1))
                else:
                    xq = lin_quant_in(net[0], x)
                    e = net(torch.cat([lin_quant_in(net[0], e), xq[src], xq[dst]], dim=-1))
            if i == self.n_iters - 1:
                break
            c = e.shape[1]
            m_in = torch.zeros(n, c, dtype=e.dtype, device=e.device).scatter_add(0, dst.unsqueeze(-1).expand(-1, c), e)
            m_out = torch.zeros(n, c, dtype=e.dtype, device=e.device).scatter_add(0, src.unsqueeze(-1).expand(-1, c), e)
            if self.mean_aggr:
                m_in, m_out = m_in / deg_in, m_out / deg_out
            x = self.node_network[i](torch.cat([m_in, m_out, x], dim=-1))
        return self.edge_output_transform(self.edge_decoder(e)).squeeze(-1)


def build_trt(onnx_path, mode, shapes, out_dir, tag=None):
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    trt.init_libnvinfer_plugins(logger, "")
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(open(onnx_path, "rb").read()):
        raise RuntimeError("ONNX parse failed: " + "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 16 << 30)
    if mode == "fp32":
        config.clear_flag(trt.BuilderFlag.TF32)
    if mode in ("fp16", "int8"):
        config.set_flag(trt.BuilderFlag.FP16)
    if mode == "int8":
        config.set_flag(trt.BuilderFlag.INT8)
        config.set_flag(trt.BuilderFlag.PREFER_PRECISION_CONSTRAINTS)
        pinned = []
        for li in range(network.num_layers):
            layer = network.get_layer(li)
            if "_encoder.0/" in layer.name or "_encoder_0/" in layer.name:
                if layer.type in (trt.LayerType.CONSTANT, trt.LayerType.SHAPE):
                    continue
                layer.precision = trt.float32
                for oi in range(layer.num_outputs):
                    if layer.get_output(oi).dtype in (trt.float32, trt.float16):
                        layer.set_output_type(oi, trt.float32)
                pinned.append(f"{layer.name}:{layer.type.name}")
        log.info(f"TRT int8: {len(pinned)} layers pinned to FP32: {pinned}")
    profile = builder.create_optimization_profile()
    for name, (mn, opt, mx) in shapes.items():
        profile.set_shape(name, mn, opt, mx)
    config.add_optimization_profile(profile)
    t0 = time.time()
    ser = builder.build_serialized_network(network, config)
    if ser is None:
        raise RuntimeError(f"TensorRT build failed ({mode})")
    path = os.path.join(out_dir, f"ignn2_{tag or mode}.engine")
    open(path, "wb").write(bytes(ser))
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(ser)
    log.info(f"built TRT {mode} in {time.time()-t0:.0f}s, engine {len(bytes(ser))/1e6:.2f} MB")
    try:
        act = engine.device_memory_size_v2
    except AttributeError:
        act = engine.device_memory_size
    try:
        insp = engine.create_engine_inspector()
        info = insp.get_engine_information(trt.LayerInformationFormat.JSON)
        open(os.path.join(out_dir, f"ignn2_{tag or mode}_layers.json"), "w").write(info)
    except Exception as ex:  # noqa: BLE001
        log.info(f"engine inspector unavailable: {ex}")
    return engine, len(bytes(ser)), int(act)


class trt_runner:
    """Execution context created lazily and freed with release(): each context holds activation memory for the"""

    def __init__(self, engine):
        self.engine, self.ctx = engine, None

    def release(self):
        self.ctx = None

    def __call__(self, x, ea, src, dst):
        if self.ctx is None:
            self.ctx = self.engine.create_execution_context()
        ctx = self.ctx
        for name, t in (("x", x), ("edge_attr", ea), ("src", src), ("dst", dst)):
            ctx.set_input_shape(name, tuple(t.shape))
            ctx.set_tensor_address(name, t.data_ptr())
        out = torch.empty(src.shape[0], dtype=torch.float32, device=x.device)
        ctx.set_tensor_address("scores", out.data_ptr())
        ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        return out


def time_fn(fn, inputs, reps, warmup=3):
    """Median latency (ms) per event, mean over events."""
    per_event = []
    for args in inputs:
        for _ in range(warmup):
            fn(*args)
        torch.cuda.synchronize()
        ts = []
        for _ in range(reps):
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            fn(*args)
            e.record()
            torch.cuda.synchronize()
            ts.append(s.elapsed_time(e))
        per_event.append(float(np.median(ts)))
    return float(np.mean(per_event)), float(np.std(per_event)), per_event


def physics(scores, truth, edge_cut):
    s = torch.sigmoid(torch.cat([x.float().cpu() for x in scores]))
    y = torch.cat([t[0] for t in truth])
    tgt = torch.cat([t[1] for t in truth])
    p = s > edge_cut
    mask = tgt | ~y
    return {
        "target_eff": float((p & tgt).sum() / tgt.sum()),
        "total_pur": float((p & y).sum() / max(1, int(p.sum()))),
        "fake_edges_per_event": float((p & ~y).sum()) / len(scores),
        "target_edges_missed_per_event": float((~p & tgt).sum()) / len(scores),
        "auc": float(roc_auc_score(y[mask].numpy(), s[mask].numpy())),
    }


def load(config, ckpt):
    cfg = yaml.safe_load(open(config))
    cls = str_to_class(cfg["stage"], cfg["model"])
    model, _ = load_module(ckpt, cls, config)
    return model.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--fp32-ckpt", required=True)
    ap.add_argument("--qat-ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-events", type=int, default=50, help="test events for physics metrics")
    ap.add_argument("--n-timing", type=int, default=20, help="of which used for timing")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--skip-trt", action="store_true")
    ap.add_argument("--gather-variants", action="store_true", help="also qgather / split engines (see docstring)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    fp32 = load(args.config, args.fp32_ckpt)
    h = fp32.hparams
    edge_cut = h["edge_cut"]
    fp32.hparams["data_split"] = [1, 0, args.n_events]
    fp32.setup("fit")
    evs = [fp32.testset[i] for i in range(len(fp32.testset))]
    acorn_precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    log.info(f"float32 matmul precision: ACORN setup '{acorn_precision}' -> benchmark 'highest'")
    inputs, truth = [], []
    for ev in evs:
        x = torch.stack([ev[f] for f in h["node_features"]], dim=-1).float()
        ea = torch.stack([ev[f] for f in h["edge_features"]], dim=-1).float()
        src, dst = ev.edge_index
        inputs.append(tuple(t.contiguous().to(dev) for t in (x, ea, src, dst)))
        y = ev.edge_y.bool()
        truth.append((y, y & (ev.edge_weights > 0)))
    nn_ = [i[0].shape[0] for i in inputs]
    ne = [i[1].shape[0] for i in inputs]
    log.info(f"{len(evs)} test events: nodes {np.mean(nn_):.0f} (max {max(nn_)}), edges {np.mean(ne):.0f} (max {max(ne)})")
    timing_inputs = inputs[: args.n_timing]

    qat = load(args.config, args.qat_ckpt)
    assert qu.is_quantized(qat)
    net32 = ExportIGNN2(fp32).to(dev).eval()
    net16 = copy.deepcopy(net32).half()
    net8 = ExportIGNN2(qat, qat=True).to(dev).eval()
    extra = {}
    if args.gather_variants:
        extra = {"fp32_split": ExportIGNN2(fp32, mode="split").to(dev).eval(), "int8_qgather": ExportIGNN2(qat, qat=True, mode="qgather").to(dev).eval(), "int8_split": ExportIGNN2(qat, qat=True, mode="split").to(dev).eval()}
    log.info("INT8 layer inputs: " + ", ".join(f"{n}:{m.in_bits}" for n, m in net8.named_modules() if isinstance(m, QLinear) and m.in_bits != 8) + " (others 8-bit)")
    fp32.to(dev)
    qat.to(dev)

    variants = {}
    with torch.no_grad():
        ev0 = evs[0].clone().to(dev)
        ref = fp32(ev0)
        d32 = (net32(*inputs[0]) - ref).abs().max().item()
        log.info(f"export FP32 vs ACORN FP32: max |dlogit| = {d32:.2e}")
        assert d32 < 1e-2, "export net does not reproduce the ACORN model"
        r8, o8 = qat(ev0), net8(*inputs[0])
        flips = ((r8 > 0) != (o8 > 0)).float().mean().item()
        log.info(f"export INT8 vs PQuantML QAT: max |dlogit| = {(o8 - r8).abs().max().item():.2e}, "
                 f"median {(o8 - r8).abs().median().item():.2e}, decision flips {flips:.2e}")

        for name, net in extra.items():
            o, r = net(*inputs[0]), (net32 if name.startswith("fp32") else net8)(*inputs[0])
            log.info(f"export {name} vs plain: max |dlogit| = {(o - r).abs().max().item():.2e}, decision flips {((o > 0) != (r > 0)).float().mean().item():.2e}")
        variants["torch_fp32"] = lambda x, ea, s, d: net32(x, ea, s, d)
        variants["torch_fp16"] = lambda x, ea, s, d: net16(x.half(), ea.half(), s, d)
        evs_dev = [e.clone().to(dev) for e in evs[: args.n_timing]]
        pq_map = {id(inputs[k][0]): evs_dev[k] for k in range(len(evs_dev))}
        variants["torch_pquant_qat"] = lambda x, ea, s, d: qat(pq_map[id(x)]) if id(x) in pq_map else qat(_ev_for(x))
        variants["torch_int8_export"] = lambda x, ea, s, d: net8(x, ea, s, d)

        sizes = {"torch_fp32": 4 * sum(p.numel() for p in net32.state_dict().values()),
                 "torch_fp16": 2 * sum(p.numel() for p in net16.state_dict().values())}
        act_mem = {}
        if not args.skip_trt:
            shapes = {
                "x": ((100, nf := len(h["node_features"])), (int(np.median(nn_)), nf), (int(max(nn_) * 1.2), nf)),
                "edge_attr": ((100, ef := len(h["edge_features"])), (int(np.median(ne)), ef), (int(max(ne) * 1.2), ef)),
                "src": ((100,), (int(np.median(ne)),), (int(max(ne) * 1.2),)),
                "dst": ((100,), (int(np.median(ne)),), (int(max(ne) * 1.2),)),
            }
            for name, net in (("fp32", net32), ("int8", net8), *extra.items()):
                path = os.path.join(args.out, f"ignn2_{name}.onnx")
                torch.onnx.export(
                    net, inputs[0], path, input_names=["x", "edge_attr", "src", "dst"], output_names=["scores"],
                    dynamic_axes={"x": {0: "n"}, "edge_attr": {0: "e"}, "src": {0: "e"}, "dst": {0: "e"}, "scores": {0: "e"}},
                    opset_version=17, do_constant_folding=True,
                )
                import onnx

                ops = {}
                for nd in onnx.load(path).graph.node:
                    ops[nd.op_type] = ops.get(nd.op_type, 0) + 1
                log.info(f"ONNX {name}: {ops}")
            builds = [("fp32", "fp32", "trt_fp32"), ("fp16", "fp32", "trt_fp16"), ("int8", "int8", "trt_int8_qat")]
            if extra:
                builds += [("fp16", "fp32_split", "trt_fp16_split"), ("int8", "int8_qgather", "trt_int8_qat_qgather"), ("int8", "int8_split", "trt_int8_qat_split")]
            for mode, onnx_name, key in builds:
                try:
                    engine, size, act = build_trt(os.path.join(args.out, f"ignn2_{onnx_name}.onnx"), mode, shapes, args.out, tag=None if onnx_name in ("fp32", "int8") else key[4:])
                except Exception as ex:  # noqa: BLE001
                    log.info(f"TRT {key} FAILED: {ex}")
                    continue
                variants[key] = trt_runner(engine)
                sizes[key] = size
                act_mem[key] = act

        results = {}
        torch.set_float32_matmul_precision(acorn_precision)
        ref_scores = [qat._forward_from_batch(e.clone().to(dev)) for e in evs]
        torch.set_float32_matmul_precision("highest")
        results_ref = physics(ref_scores, truth, edge_cut)
        log.info(f"PQuantML QAT at '{acorn_precision}' precision (reference): {results_ref}")
        json.dump({"pquant_qat_acorn_precision": {"precision": acorn_precision, **results_ref}},
                  open(os.path.join(args.out, "reference.json"), "w"), indent=1)
        for name, fn in variants.items():
            if name == "torch_pquant_qat":
                scores = [qat(e.clone().to(dev)) for e in evs]
            else:
                scores = [fn(*i) for i in inputs]
            phys = physics(scores, truth, edge_cut)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            big = max(range(len(timing_inputs)), key=lambda k: ne[k])
            fn(*timing_inputs[big])
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated() - base
            mean, std, _ = time_fn(fn, timing_inputs, args.reps)
            results[name] = {"latency_ms": mean, "latency_std_ms": std, "events_per_s": 1000.0 / mean,
                             "peak_extra_gpu_mem_MB": (peak + act_mem.get(name, 0)) / 1e6,
                             "weights_or_engine_MB": sizes.get(name, float("nan")) / 1e6, **phys}
            log.info(f"{name:18s} {mean:8.2f} ms  eff {phys['target_eff']:.5f} pur {phys['total_pur']:.5f} "
                     f"fakes/evt {phys['fake_edges_per_event']:.1f}")
            json.dump(results, open(os.path.join(args.out, "bench.json"), "w"), indent=1)
            del scores
            if isinstance(fn, trt_runner):
                torch.cuda.synchronize()
                fn.release()
            gc.collect()
            torch.cuda.empty_cache()

    ref = results["torch_fp32"]["latency_ms"]
    lines = ["| variant | latency [ms/event] | speed-up vs torch FP32 | events/s | peak extra GPU mem [MB] | weights/engine [MB] | target eff | total purity | fakes/event | AUC |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for n, r in results.items():
        lines.append(f"| {n} | {r['latency_ms']:.2f} ± {r['latency_std_ms']:.2f} | {ref/r['latency_ms']:.2f}× | {r['events_per_s']:.0f} | "
                     f"{r['peak_extra_gpu_mem_MB']:.0f} | {r['weights_or_engine_MB']:.2f} | {r['target_eff']:.5f} | {r['total_pur']:.5f} | "
                     f"{r['fake_edges_per_event']:.1f} | {r['auc']:.5f} |")
    table = "\n".join(lines)
    open(os.path.join(args.out, "bench.md"), "w").write(
        f"GPU: {torch.cuda.get_device_name()}  events: {len(evs)} (timing {len(timing_inputs)}, {args.reps} reps)\n"
        f"mean nodes {np.mean(nn_):.0f}, edges {np.mean(ne):.0f}\n\n{table}\n")
    print(table)


def _ev_for(x):
    raise RuntimeError("no event for input")


if __name__ == "__main__":
    main()
