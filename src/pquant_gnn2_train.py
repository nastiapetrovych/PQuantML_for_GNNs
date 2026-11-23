"""Train ACORN InteractionGNN2 on prepared graphs using PQuantML."""

import argparse
import os
from pathlib import Path
from statistics import mean

# PQuantML chooses its backend at import time.
os.environ["KERAS_BACKEND"] = "torch"

import torch
import yaml
from sklearn.metrics import roc_auc_score

from acorn.stages.edge_classifier.models.interaction_gnn import InteractionGNN2
from acorn.utils import get_optimizers, get_warmup_scale
from pquant import add_compression_layers, get_model_losses, load_from_file, train_model

GNN_BLOCKS = (
    "node_encoder",
    "edge_encoder",
    "edge_network",
    "node_network",
    "edge_decoder",
    "edge_output_transform",
)


@torch.no_grad()
def _convert_module(module, config):
    batch_norms = {
        name: layer
        for name, layer in module.named_modules()
        if isinstance(layer, torch.nn.BatchNorm1d)
    }
    module = add_compression_layers(module, config, input_shape=None)
    for name, original in batch_norms.items():
        converted = module.get_submodule(name)
        if converted is original:
            continue
        # The pinned PQuantML converter does not transfer BatchNorm state.
        if original.affine:
            converted._weight.copy_(original.weight)
            converted._bias.copy_(original.bias)
        if original.track_running_stats:
            converted.running_mean.copy_(original.running_mean)
            converted.running_var.copy_(original.running_var)
            converted.num_batches_tracked.copy_(original.num_batches_tracked)
    return module


def convert_layers(model, pquant_config, blocks=None):
    """Convert all supported layers or only the requested GNN2 blocks."""
    if blocks is None:
        return _convert_module(model, pquant_config)

    for name in blocks:
        # PQuantML sees names relative to the block when converting it alone.
        prefix = f"{name}."
        block_config = pquant_config.model_copy(deep=True)
        block_config.quantization_parameters.layer_specific = {
            key[len(prefix) :]: value
            for key, value in pquant_config.quantization_parameters.layer_specific.items()
            if key.startswith(prefix)
        }
        block_config.pruning_parameters.disable_pruning_for_layers = [
            key[len(prefix) :]
            for key in pquant_config.pruning_parameters.disable_pruning_for_layers
            if key.startswith(prefix)
        ]
        setattr(
            model,
            name,
            _convert_module(getattr(model, name), block_config),
        )
    return model


def training_loop(model, epoch, trainloader, optimizer, device, scheduler_config, **kwargs):
    """Called by PQuantML once per epoch; process every training graph."""
    task_sum = 0.0
    compression_sum = 0.0
    n_graphs = 0
    max_edges = model.hparams.get("max_training_graph_size")
    warmup = model.hparams.get("warmup") or 0
    plateau_schedule = isinstance(
        scheduler_config["scheduler"], torch.optim.lr_scheduler.ReduceLROnPlateau
    )

    for graph in trainloader:
        # Match EdgeClassifierStage.training_step's oversized-graph rule.
        if max_edges is not None and graph.edge_index.shape[1] > max_edges:
            continue

        graph = graph.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(graph)
        task_loss, _, _ = model.loss_function(logits, graph)
        compression_loss = get_model_losses(model, task_loss.new_zeros(()))
        (task_loss + compression_loss).backward()

        # ACORN's schedulers handle warmup except for ReduceLROnPlateau,
        # which ACORN warms up in a Trainer callback.
        for group in optimizer.param_groups:
            if plateau_schedule and int(epoch) < warmup:
                group["lr"] = model.hparams["lr"] * get_warmup_scale(int(epoch), warmup)
            group["lr"] = max(group["lr"], model.hparams.get("min_lr", 0))
        optimizer.step()
        if scheduler_config["interval"] == "step":
            scheduler_config["scheduler"].step()

        task_sum += task_loss.detach().item()
        compression_sum += compression_loss.detach().item()
        n_graphs += 1

    if n_graphs == 0:
        raise RuntimeError("No training graphs were processed in this epoch")
    print(
        f"epoch={int(epoch)} train_edge_loss={task_sum / n_graphs:.6g} "
        f"train_compression_loss={compression_sum / n_graphs:.6g}"
    )


def _edge_metrics(scores, all_truth, target_truth, edge_cut):
    """Compute the runner's per-graph edge classification metrics."""
    predicted = scores > edge_cut
    n_predicted = int(predicted.sum())
    n_target = int(target_truth.sum())
    target_hits = int((predicted & target_truth).sum())
    all_hits = int((predicted & all_truth).sum())
    purity_denominator = n_predicted - (all_hits - target_hits)
    metrics = {}
    for name, numerator, denominator in (
        ("eff", target_hits, n_target),
        ("target_pur", target_hits, n_predicted),
        ("total_pur", all_hits, n_predicted),
        ("pur", target_hits, purity_denominator),
    ):
        if denominator:
            metrics[name] = numerator / denominator
    if 0 < n_target < target_truth.numel():
        metrics["auc"] = float(roc_auc_score(target_truth.cpu(), scores.float().cpu()))
    return metrics


def validation_loop(
    model,
    epoch,
    valloader,
    optimizer,
    device,
    scheduler_config,
    output_dir,
    acorn_config,
    pquant_config,
    blocks,
    **kwargs,
):
    """Evaluate graphs with ACORN and report the mean per-graph metrics."""
    metric_values = {
        name: [] for name in ("val_loss", "eff", "target_pur", "total_pur", "pur", "auc")
    }
    with torch.no_grad():
        for batch_idx, graph in enumerate(valloader):
            graph = graph.to(device)
            result = model.shared_evaluation(graph, batch_idx)
            metric_values["val_loss"].append(result["loss"].item())
            for name, value in _edge_metrics(
                result["batch"].edge_scores,
                result["all_truth"],
                result["target_truth"],
                model.hparams["edge_cut"],
            ).items():
                metric_values[name].append(value)

    if not metric_values["val_loss"]:
        raise RuntimeError("No validation graphs were processed in this epoch")
    metrics = {
        name: mean(values) if values else float("nan")
        for name, values in metric_values.items()
    }
    val_loss = metrics.pop("val_loss")

    scheduler = scheduler_config["scheduler"]
    if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
        monitor = scheduler_config.get("monitor", "val_loss")
        scheduler.step(val_loss if monitor == "val_loss" else metrics[monitor])
    elif scheduler_config["interval"] == "epoch":
        scheduler.step()

    print(f"epoch={int(epoch)} val_loss={val_loss:.6g} metrics={metrics}")
    torch.save(
        {
            "epoch": int(epoch),
            "state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "acorn_config": acorn_config,
            "pquant_config": pquant_config.get_dict(),
            "blocks": blocks,
            "val_loss": val_loss,
            "metrics": metrics,
        },
        output_dir / "latest.pt",
    )


def run(acorn_yaml, pquant_yaml, output_dir, checkpoint=None, device_name=None, blocks=None):
    with open(acorn_yaml, encoding="utf-8") as stream:
        acorn_config = yaml.safe_load(stream)
    pquant_config = load_from_file(str(pquant_yaml))
    if pquant_config.fitcompress_parameters.enable_fitcompress:
        raise ValueError("FITCompress needs a graph-aware adapter for its data/loss interface")

    device = torch.device(device_name or ("cuda" if torch.cuda.is_available() else "cpu"))
    if checkpoint is None:
        model = InteractionGNN2(acorn_config)
    else:
        model = InteractionGNN2.load_from_checkpoint(
            str(checkpoint), map_location="cpu", hparams=acorn_config
        )

    # ACORN still prepares graph features, edge labels, and edge weights.
    model.setup(stage="fit")
    trainloader = model.train_dataloader()
    valloader = model.val_dataloader()
    if trainloader is None or valloader is None:
        raise ValueError("The ACORN config needs nonempty train and validation splits")

    # Replace supported layers before creating the optimizer. GNN2 takes graph
    # objects, so do not give add_compression_layers a tensor input_shape.
    model = convert_layers(model, pquant_config, blocks)

    # PQuantML creates some quantizers lazily on the first forward. Build them
    # with a real graph, then move them and create the optimizer afterward.
    model.eval()
    with torch.no_grad():
        model(next(iter(trainloader)))
    model.to(device)

    optimizers, scheduler_configs = get_optimizers(model.parameters(), acorn_config)
    optimizer = optimizers[0]
    scheduler_config = scheduler_configs[0]
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_model(
        model=model,
        config=pquant_config,
        train_func=training_loop,
        valid_func=validation_loop,
        input_shape=None,
        trainloader=trainloader,
        valloader=valloader,
        optimizer=optimizer,
        device=device,
        scheduler_config=scheduler_config,
        output_dir=output_dir,
        acorn_config=acorn_config,
        pquant_config=pquant_config,
        blocks=blocks,
    )
    # train_model runs its final stage hooks after the last validation callback.
    torch.save(
        {
            "state_dict": model.state_dict(),
            "acorn_config": acorn_config,
            "pquant_config": pquant_config.get_dict(),
            "blocks": blocks,
        },
        output_dir / "final.pt",
    )
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--acorn-config", type=Path, required=True)
    parser.add_argument("--pquant-config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device")
    parser.add_argument("--blocks", nargs="+", choices=GNN_BLOCKS)
    args = parser.parse_args()
    run(
        args.acorn_config,
        args.pquant_config,
        args.output_dir,
        args.checkpoint,
        args.device,
        args.blocks,
    )


if __name__ == "__main__":
    main()
