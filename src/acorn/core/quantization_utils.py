import copy
import fnmatch
import json
import logging
import os

import torch
import yaml
from pytorch_lightning.callbacks import Callback
from pytorch_lightning.loggers import CSVLogger

os.environ.setdefault("KERAS_BACKEND", "torch")

DEFAULTS = {
    "weight_bits": 8,
    "data_bits": 8,
    "bias_bits": 16,
    "quantize_nonlinear": False,
    "calibration_events": 20,
    "calibration_percentile": 99.9,
    "validate_before_fit": True,
    "eval_bits": "epoch_max",
    "layer_overrides": {},
}


def get_config(config):
    quantization = config.get("quantization")
    if not quantization:
        return None
    out = copy.deepcopy(DEFAULTS)
    out.update(quantization)
    return out


def _pquant_config(q):
    import pquant
    path = os.path.join(os.path.dirname(pquant.__file__), "configs", "config_pdp.yaml")
    with open(path) as f:
        dct = yaml.safe_load(f)
    dct["pruning_parameters"]["enable_pruning"] = False
    config = dct["quantization_parameters"]
    config.update(
        {
            "enable_quantization": True,
            "use_high_granularity_quantization": False,
            "granularity": "per_channel",
            "dynamic_data_mode": "training",
            "quantize_input": True,
            "quantize_output": False,
            "default_weight_keep_negatives": 1.0,
            "default_weight_integer_bits": 0.0,
            "default_weight_fractional_bits": float(q["weight_bits"] - 1),
            "default_data_keep_negatives": 1.0,
            "default_data_integer_bits": 0.0,
            "default_data_fractional_bits": float(q["data_bits"] - 1),
            "overflow_mode_parameters": "SAT",
            "overflow_mode_data": "SAT",
            "round_mode": "RND",
        }
    )
    return pquant.load_from_dictionary(dct)


def _layer_settings(name, q):
    layers_parameters = {
        "quantize": True,
        "weight_bits": q["weight_bits"],
        "data_bits": q["data_bits"],
        "bias_bits": q["bias_bits"],
    }
    for pattern, override in (q.get("layer_overrides") or {}).items():
        if fnmatch.fnmatchcase(name, pattern):
            layers_parameters.update(override)
    return layers_parameters


class _FloatLayerNorm(torch.nn.LayerNorm):
    pass


class _FloatReLU(torch.nn.ReLU):
    pass


def _protect_float_layers(module, config):
    for m in module.modules():
        for _, child in m.named_children():
            if child.__class__ is torch.nn.LayerNorm and (
                not config["quantize_nonlinear"] or not child.elementwise_affine
            ):
                child.__class__ = _FloatLayerNorm
            elif child.__class__ is torch.nn.ReLU and not config["quantize_nonlinear"]:
                child.__class__ = _FloatReLU


def is_quantized(module):
    from pquant.core.torch.layers import PQDense
    return any(isinstance(m, PQDense) for m in module.modules())


def _build_batch_from_data(stage_module, n_edges=2048):
    """Small subgraph of the first usable train event, used to trigger PQuantML's
    lazy quantizer build. Only the fields the forward pass reads are kept."""
    hparams = stage_module.hparams
    if stage_module.trainset is None:
        stage_module.setup(stage="fit")
    max_size = hparams.get("max_training_graph_size")
    event = None
    for idx in range(len(stage_module.trainset)):
        event = stage_module.trainset[idx]
        if max_size is None or event.edge_index.shape[1] <= max_size:
            break
    if event is None:
        raise RuntimeError("PQuantML build: trainset is empty")

    e = min(n_edges, event.edge_index.shape[1])
    nodes, edge_index = torch.unique(event.edge_index[:, :e], return_inverse=True)
    out = {"num_nodes": int(nodes.numel()), "edge_index": edge_index.cpu()}
    for f in hparams["node_features"]:
        out[f] = event[f][nodes].cpu()
    for f in hparams.get("edge_features") or []:
        out[f] = event[f][:e].cpu()
    return out


def _to_data(build_batch):
    from torch_geometric.data import Data

    return Data(**build_batch)


def apply_quantization(stage_module, config, build_batch=None):
    import pquant
    from pquant.core.torch.activations import PQActivation
    from pquant.core.torch.layers import PQDense, PQLayerNorm

    config = get_config(config)
    if config is None or is_quantized(stage_module):
        return config
    device = next(stage_module.parameters()).device
    stage_module.cpu()
    _protect_float_layers(stage_module, config)
    pquant.add_compression_layers(stage_module, _pquant_config(config))

    for name, module in stage_module.named_modules():
        if isinstance(module, PQDense):
            settings = _layer_settings(name, config)
            module.enable_quantization = bool(settings["quantize"])
            module.k_weight, module.i_weight, module.f_weight = 1.0, 0.0, float(settings["weight_bits"] - 1)
            module.k_input, module.i_input, module.f_input = 1.0, 0.0, float(settings["data_bits"] - 1)
            module.k_bias, module.i_bias, module.f_bias = 1.0, 0.0, float(settings["bias_bits"] - 1)
        elif isinstance(module, (PQActivation, PQLayerNorm)):
            on = bool(config["quantize_nonlinear"]) and bool(_layer_settings(name, config)["quantize"])
            module.quantize_input = on
            module.quantize_output = False

    if build_batch is None:
        build_batch = _build_batch_from_data(stage_module)
    stage_module._pq_build_batch = build_batch
    was_training = stage_module.training
    stage_module.train()
    with torch.no_grad():
        stage_module._forward_from_batch(_to_data(build_batch))
    stage_module.train(was_training)
    stage_module.to(device)

    n_q = sum(isinstance(module, PQDense) and module.enable_quantization for module in stage_module.modules())
    n_all = sum(isinstance(module, PQDense) for module in stage_module.modules())
    logging.info(f"PQuantML: {n_q}/{n_all} Linear layers quantized ({config['weight_bits']}b W / {config['data_bits']}b A)")
    return config


def data_quantizers(stage_module):
    from pquant.core.torch.activations import PQActivation
    from pquant.core.torch.layers import PQDense, PQLayerNorm

    out = {}
    for name, module in stage_module.named_modules():
        if isinstance(module, PQDense) and module.enable_quantization and module.quantize_input:
            out[f"{name}.input"] = module.input_quantizer
        elif isinstance(module, (PQActivation, PQLayerNorm)) and module.quantize_input:
            input_quantizer = getattr(module, "input_quantizer", None)
            if input_quantizer is not None:
                out[f"{name}.input"] = input_quantizer
    return out


def weight_quantizers(stage_module):
    from pquant.core.torch.layers import PQDense

    return {
        f"{name}.weight": module.weight_quantizer
        for name, module in stage_module.named_modules()
        if isinstance(module, PQDense) and module.enable_quantization
    }


@torch.no_grad()
def set_bias_ranges(stage_module):
    from pquant.core.torch.layers import PQDense

    for module in stage_module.modules():
        if isinstance(module, PQDense) and module.enable_quantization and module._bias is not None and module.built:
            bias_quantizer = module.bias_quantizer
            i, f = bias_quantizer.calculate_bits_from_abs(module._bias.detach().abs().amax().to(bias_quantizer.b.device))
            bias_quantizer.set_quantization_bits(i, f)


class QuantizationMonitor(Callback):
    def __init__(self, cfg, stage_dir):
        self.config = cfg
        self.stage_dir = stage_dir
        self.handles = []
        self.absmax = {}
        self.stats = {}

    def attach(self, stage_module):
        self.detach()
        self.quantizers = data_quantizers(stage_module)
        for name, qz in self.quantizers.items():
            self.handles.append(qz.register_forward_hook(self._make_hook(name)))

    def detach(self):
        for h in self.handles:
            h.remove()
        self.handles = []

    def _make_hook(self, name):
        def hook(module, inputs, output):
            x = inputs[0].detach()
            if module.training:
                m = x.abs().amax().float()
                prev = self.absmax.get(name)
                self.absmax[name] = m if prev is None else torch.maximum(prev, m)
            else:
                i = module.i.detach().float()
                f = module.f.detach().float()
                lim = 2.0**i - 2.0 ** (-f)
                xf = x.float()
                sat = (xf.abs() > lim).float().sum()
                err = (output.detach().float() - xf).pow(2).sum()
                ref = xf.pow(2).sum()
                s = self.stats.setdefault(name, torch.zeros(4, device=x.device))
                s += torch.stack([sat, torch.tensor(float(x.numel()), device=x.device), err, ref])

        return hook

    def apply_epoch_ranges(self):
        with torch.no_grad():
            for name, absmax in self.absmax.items():
                quantizer = self.quantizers[name]
                i, f = quantizer.calculate_bits_from_abs(absmax.to(quantizer.b.device))
                quantizer.set_quantization_bits(i, f)

    def on_fit_start(self, trainer, pl_module):
        self.attach(pl_module)

    def on_validation_start(self, trainer, pl_module):
        if not self.handles:
            self.attach(pl_module)

    def on_train_epoch_start(self, trainer, pl_module):
        self.absmax = {}

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        set_bias_ranges(pl_module)

    def on_validation_epoch_start(self, trainer, pl_module):
        if self.config["eval_bits"] == "epoch_max" and self.absmax:
            self.apply_epoch_ranges()
        self.stats = {}

    def on_validation_epoch_end(self, trainer, pl_module):
        if trainer.sanity_checking or not self.stats:
            return
        log = {}
        for name, s in self.stats.items():
            key = name[: -len(".input")]
            log[f"qbits/{key}"] = float(self.quantizers[name].i.detach().float().mean())
            log[f"qsat/{key}"] = float(s[0] / s[1].clamp(min=1))
            log[f"qerr/{key}"] = float((s[2] / s[3].clamp(min=1e-30)).sqrt())
        for lg in trainer.loggers:
            lg.log_metrics(log, step=trainer.global_step)
        self.stats = {}


def _calibration_events(stage_module, device):
    """Train events within max_training_graph_size, moved to device."""
    max_size = stage_module.hparams.get("max_training_graph_size")
    for idx in range(len(stage_module.trainset)):
        batch = stage_module.trainset[idx]
        if max_size is not None and batch.edge_index.shape[1] > max_size:
            continue
        yield batch.to(device)


def calibrate(stage_module, n_events, device, percentile=99.9):
    from pquant.core.torch.calibration import calibrate_data_quantizers

    if stage_module.trainset is None:
        stage_module.setup(stage="fit")
    stage_module.to(device)

    hparams = stage_module.hparams
    time_inference = hparams.get("time_inference", False)
    hparams["time_inference"] = False
    try:
        calibrate_data_quantizers(
            stage_module,
            _calibration_events(stage_module, device),
            num_batches=n_events,
            percentile=percentile,
            feed=lambda model, batch: model._forward_from_batch(batch),
        )
    finally:
        hparams["time_inference"] = time_inference
    set_bias_ranges(stage_module)
    logging.info(f"PQuantML: calibrated data quantizers on {n_events} train events ({percentile} percentile)")


def setup_quantization(stage_module, trainer, cfg):
    config = get_config(cfg)
    if config is None:
        return
    stage_dir = cfg["stage_dir"]
    os.makedirs(stage_dir, exist_ok=True)
    trainer.loggers = list(trainer.loggers) + [CSVLogger(save_dir=stage_dir, name="csv")]

    if config.get("fp32_reference", True) and not is_quantized(stage_module):
        if stage_module.valset is None:
            stage_module.setup(stage="fit")
        res = trainer.validate(stage_module)
        with open(os.path.join(stage_dir, "fp32_metrics.json"), "w") as f:
            json.dump(res[0] if res else {}, f, indent=1)
        logging.info(f"FP32 reference: {res}")

    apply_quantization(stage_module, cfg)
    monitor = QuantizationMonitor(config, stage_dir)
    trainer.callbacks.append(monitor)

    with open(os.path.join(stage_dir, "quantization_config.yaml"), "w") as f:
        yaml.safe_dump(config, f)

    if config["calibration_events"] > 0:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        calibrate(stage_module, config["calibration_events"], device, config["calibration_percentile"])

    if config["validate_before_fit"]:
        if stage_module.valset is None:
            stage_module.setup(stage="fit")
        res = trainer.validate(stage_module)
        with open(os.path.join(stage_dir, "ptq_metrics.json"), "w") as f:
            json.dump(res[0] if res else {}, f, indent=1)
        logging.info(f"PTQ (calibrated, before QAT): {res}")


def maybe_quantize_for_checkpoint(stage_module, checkpoint):
    state_dict = checkpoint.get("state_dict", {})
    if any(k.endswith("._weight") for k in state_dict) and not is_quantized(stage_module):
        quantization = stage_module.hparams.get("quantization") or {"weight_bits": 8, "data_bits": 8}
        apply_quantization(
            stage_module,
            {"quantization": quantization},
            build_batch=checkpoint.get("pquant_build_batch"),
        )
