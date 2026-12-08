#!/usr/bin/env python
"""Check that PQuantML quantizes LayerNorm(elementwise_affine=False). CPU, fake data."""
import copy
import os
import traceback

os.environ.setdefault("KERAS_BACKEND", "torch")

import torch
import yaml

from acorn.core import quantization_utils as qu
from acorn.stages.edge_classifier import InteractionGNN2

CONFIG = "src/configs/gnn_qat_int8_ignn2_pt800.yaml"


def run(label, quantize_nonlinear):
    torch.manual_seed(0)
    cfg = yaml.safe_load(open(CONFIG))
    cfg.update(hidden=16, n_graph_iters=2)
    cfg["quantization"]["quantize_nonlinear"] = quantize_nonlinear
    try:
        model = InteractionGNN2(copy.deepcopy(cfg))
        qu.apply_quantization(model, cfg)
        model.train()
        model(qu._synthetic_batch(model.hparams)).sum().backward()
        kinds = {}
        for m in model.modules():
            name = type(m).__name__
            if name.startswith(("PQ", "_Float")):
                kinds[name] = kinds.get(name, 0) + 1
        print(f"[OK]   {label}: {kinds}")
    except Exception as exc:
        frame = traceback.extract_tb(exc.__traceback__)[-1]
        print(f"[FAIL] {label}: {type(exc).__name__}: {exc}")
        print(f"       {frame.filename.split('projects/')[-1]}:{frame.lineno}: {frame.line}")


run("nonlinear off", False)
run("nonlinear on", True)
