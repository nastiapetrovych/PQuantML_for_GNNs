import os
from ..graph_construction_stage import GraphConstructionStage

from pytorch_lightning import LightningModule
from torch_geometric.loader import DataLoader
import torch
import torch.nn.functional as F

from .utils import make_mlp, build_edges, graph_intersection
from ..utils import build_signal_edges
from acorn.utils import handle_weighting
from acorn.utils.version_utils import get_pyg_data_keys
from acorn.utils.loading_utils import remove_variable_name_prefix_in_pyg, save_pyg
from acorn.stages.track_building.utils import rearrange_by_distance


class MetricLearning(GraphConstructionStage, LightningModule):
    def __init__(self, hyper_parameters):
        super().__init__()
        in_channels = len(hyper_parameters["node_features"])

        self.network = make_mlp(
            in_channels,
            [hyper_parameters["emb_hidden"]] * hyper_parameters["nb_layer"] + [hyper_parameters["emb_dim"]],
            hidden_activation=hyper_parameters["activation"],
            output_activation=None,
            layer_norm=True,
        )
        self.save_hyperparameters(hyper_parameters)

    def forward(self, x):
        x_out = self.network(x)
        return F.normalize(x_out)

    def train_dataloader(self):
        if self.trainset is None:
            return None
        num_workers = (16 if ("num_workers" not in self.hparams or self.hparams["num_workers"] is None) else self.hparams["num_workers"][0])
        return DataLoader(self.trainset, batch_size=1, num_workers=num_workers)

    def val_dataloader(self):
        if self.valset is None:
            return None
        num_workers = (16 if ("num_workers" not in self.hparams or self.hparams["num_workers"] is None) else self.hparams["num_workers"][1])
        return DataLoader(self.valset, batch_size=1, num_workers=num_workers)

    def test_dataloader(self):
        if self.testset is None:
            return None
        num_workers = (16 if ("num_workers" not in self.hparams or self.hparams["num_workers"] is None)else self.hparams["num_workers"][2])
        return DataLoader(self.testset, batch_size=1, num_workers=num_workers)

    def _predict_datasets(self):
        return [d for d in (self.trainset, self.valset, self.testset) if d is not None]

    def predict_dataloader(self):
        loaders = [self.train_dataloader(), self.val_dataloader(), self.test_dataloader()]
        return [loader for loader in loaders if loader is not None]

    def configure_optimizers(self):
        optimizer = [
            torch.optim.AdamW(
                self.parameters(),
                lr=(self.hparams["lr"]),
                betas=(0.9, 0.999),
                eps=1e-08,
                amsgrad=True,
            )
        ]
        scheduler = [
            {
                "scheduler": torch.optim.lr_scheduler.StepLR(
                    optimizer[0],
                    step_size=self.hparams["patience"],
                    gamma=self.hparams["factor"],
                ),
                "interval": "epoch",
                "frequency": 1,
            }
        ]
        return optimizer, scheduler

    def on_train_start(self):
        self.trainer.strategy.optimizers = [self.trainer.lr_scheduler_configs[0].scheduler.optimizer]

    def get_input_data(self, batch):
        input_data = torch.stack([batch[feature] for feature in self.hparams["node_features"]], dim=-1).float()
        input_data[input_data != input_data] = 0
        return input_data

    def get_query_points(self, batch, spatial):
        query_indices = torch.arange(len(spatial), device=self.device)
        query_indices = query_indices[torch.randperm(len(query_indices))][: self.hparams["points_per_batch"]]
        query = spatial[query_indices]
        return query_indices, query

    def append_hnm_pairs(self, e_spatial, query, query_indices, spatial, r_train=None, knn=None):
        if r_train is None:
            r_train = self.hparams["r_train"]
        if knn is None:
            knn = self.hparams["knn"]

        knn_edges = build_edges(
            query=query,
            database=spatial,
            indices=query_indices,
            r_max=r_train,
            k_max=knn,
        )

        e_spatial = torch.cat([e_spatial, knn_edges], dim=-1)
        return e_spatial

    def append_random_pairs(self, e_spatial, query_indices, spatial):
        n_random = int(self.hparams["randomisation"] * len(query_indices))
        indices_src = torch.randint(0, len(query_indices), (n_random,), device=self.device)
        indices_dest = torch.randint(0, len(spatial), (n_random,), device=self.device)
        random_pairs = torch.stack([query_indices[indices_src], indices_dest])

        e_spatial = torch.cat([e_spatial, random_pairs], dim=-1)
        return e_spatial

    def append_signal_edges(self, batch, edges):
        true_edges = batch.track_edges
        signal_true_edges = build_signal_edges(batch, self.hparams["weighting"], true_edges)

        edges = torch.cat([edges, signal_true_edges],dim=-1)
        return edges

    def get_distances(self, embedding, pred_edges):
        reference = embedding[pred_edges[1]]
        neighbors = embedding[pred_edges[0]]

        try:
            d = torch.sum((reference - neighbors) ** 2, dim=-1)
        except RuntimeError:
            d = [torch.sum((ref - nei) ** 2, dim=-1) for ref, nei in zip(reference.chunk(10), neighbors.chunk(10))]
            d = torch.cat(d)

        return d

    def training_step(self, batch, batch_idx):
        batch.edge_index, embedding = self.get_training_edges(batch)
        self.apply_embedding(batch, embedding, batch.edge_index)
        batch.edge_index, batch.edge_y, batch.track_to_edge_map, _ = self.get_truth(batch, batch.edge_index, self.hparams.get("train_undirected", True))
        weights = self.get_weights(batch)
        loss = self.loss_function(batch, embedding, weights)
        self.log("train_loss", loss, batch_size=1)
        return loss

    def get_training_edges(self, batch):
        training_edges = torch.empty([2, 0], dtype=torch.int64, device=self.device)
        with torch.no_grad():
            embedding = self.apply_embedding(batch)

        query_indices, query = self.get_query_points(batch, embedding)
        training_edges = self.append_hnm_pairs(training_edges, query, query_indices, embedding)

        training_edges = self.append_random_pairs(training_edges, query_indices, embedding)
        training_edges = self.append_signal_edges(batch, training_edges)
        training_edges = torch.unique(training_edges, dim=-1)
        return training_edges, embedding

    def get_truth(self, batch, pred_edges, undirected):
        pred_edges = rearrange_by_distance(batch, pred_edges)
        true_edges = batch.track_edges
        pred_edges, truth, truth_map = graph_intersection(
            pred_edges,
            true_edges,
            return_y_pred=True,
            return_truth_to_pred=True,
            unique_pred=False,
            undirected=undirected,
        )

        return pred_edges, truth, truth_map, batch.track_edges

    def get_weights(self, batch):
        return handle_weighting(batch, self.hparams["weighting"])

    def apply_embedding(self, batch, embedding_inplace=None, training_edges=None):
        input_data = self.get_input_data(batch)
        if embedding_inplace is None or training_edges is None:
            return self(input_data)

        included_hits = training_edges.unique().long()
        embedding_inplace[included_hits] = self(input_data[included_hits])

    def loss_function(
        self, batch, embedding, weights=None, pred_edges=None, truth=None
    ):
        if pred_edges is None:
            assert "edge_index" in get_pyg_data_keys(batch), "Must provide pred_edges if not in batch"
            pred_edges = batch.edge_index

        if truth is None:
            assert "edge_y" in get_pyg_data_keys(batch), "Must provide truth if not in batch"
            truth = batch.edge_y

        if weights is None:
            weights = torch.ones_like(truth)

        d = self.get_distances(embedding, pred_edges)
        return self.weighted_hinge_loss(truth, d, weights)

    @staticmethod
    def _masked_mean(values, d):
        # Mean over an empty selection is NaN; return a zero that keeps the graph.
        if values.numel() == 0:
            return d.sum() * 0.0
        return values.mean()

    def weighted_hinge_loss(self, truth, d, weights):
        negative_mask = ((truth == 0) & (weights != 0)) | (weights < 0)

        negative_loss = torch.nn.functional.hinge_embedding_loss(
            d[negative_mask],
            torch.ones_like(d[negative_mask]) * -1,
            margin=self.hparams["margin"] ** 2,
            reduction="none",
        )
        negative_loss = self._masked_mean(negative_loss * weights[negative_mask].abs(), d)

        positive_mask = (truth == 1) & (weights > 0)
        positive_loss = torch.nn.functional.hinge_embedding_loss(
            d[positive_mask],
            torch.ones_like(d[positive_mask]),
            margin=self.hparams["margin"] ** 2,
            reduction="none",
        )
        positive_loss = self._masked_mean(positive_loss * weights[positive_mask].abs(), d)
        return negative_loss + positive_loss

    def shared_evaluation(self, batch, knn_radius, knn_num):
        embedding = self.apply_embedding(batch)
        batch.edge_index = build_edges(
            query=embedding,
            database=embedding,
            indices=None,
            r_max=knn_radius,
            k_max=knn_num,
        )
        batch.edge_index, batch.edge_y, batch.track_to_edge_map, true_edges =self.get_truth(batch, batch.edge_index, self.hparams.get("undirected", False))
        weights = self.get_weights(batch)
        d = self.get_distances(embedding, batch.edge_index)
        loss = self.weighted_hinge_loss(batch.edge_y, d, weights)

        if self._trainer is not None and self.trainer.state.stage in ["train", "validate"]:
            self.log_metrics(batch, loss, batch.edge_index, true_edges, batch.edge_y, weights)

        return {
            "loss": loss,
            "distances": d,
            "preds": embedding,
            "truth_graph": true_edges,
        }

    def log_metrics(self, batch, loss, pred_edges, true_edges, truth, weights):
        signal_true_edges = build_signal_edges(batch, self.hparams["weighting"], true_edges)
        true_pred_edges = pred_edges[:, truth == 1]
        signal_true_pred_edges = pred_edges[:, (truth == 1) & (weights > 0)]

        def ratio(num, den):
            return num / den if den > 0 else 0.0

        total_eff = ratio(true_pred_edges.shape[1], true_edges.shape[1])
        signal_eff = ratio(signal_true_pred_edges.shape[1], signal_true_edges.shape[1])
        total_pur = ratio(true_pred_edges.shape[1], pred_edges.shape[1])
        signal_pur = ratio(signal_true_pred_edges.shape[1], pred_edges.shape[1])
        f1 = ratio(2 * signal_eff * signal_pur, signal_eff + signal_pur)

        self.log_dict(
            {
                "val_loss": loss,
                "total_eff": total_eff,
                "total_pur": total_pur,
                "signal_eff": signal_eff,
                "signal_pur": signal_pur,
                "f1": f1,
            },
            batch_size=1,
            on_epoch=True,
            on_step=False,
            sync_dist=True,
        )

    def validation_step(self, batch, batch_idx):
        knn_val = 500 if "knn_val" not in self.hparams else self.hparams["knn_val"]
        outputs = self.shared_evaluation(batch, self.hparams["r_train"], knn_val)
        return outputs["loss"]

    def test_step(self, batch, batch_idx):
        return self.shared_evaluation(batch, self.hparams["r_train"], 1000)

    def on_before_optimizer_step(self, optimizer, *args, **kwargs):
        if self.hparams.get("warmup", 0) and (self.trainer.current_epoch < self.hparams["warmup"]):
            lr_scale = min(1.0, float(self.trainer.current_epoch + 1) / self.hparams["warmup"])
            for pg in optimizer.param_groups:
                pg["lr"] = lr_scale * self.hparams["lr"]

        for pg in optimizer.param_groups:
            pg["lr"] = max(pg["lr"], self.hparams.get("min_lr", 0))

    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        knn_infer = (500 if "knn_infer" not in self.hparams else self.hparams["knn_infer"])
        self.shared_evaluation(batch, self.hparams["r_infer"], knn_infer)

        dataset = self._predict_datasets()[dataloader_idx]
        dataset.unscale_features(batch)
        datatype = dataset.data_name
        self.save_graph(batch, datatype)

    def save_graph(self, event, datatype):
        event.config.append(self.hparams)
        os.makedirs(os.path.join(self.hparams["stage_dir"], datatype), exist_ok=True)

        event_id = (event.event_id[0] if isinstance(event.event_id, list) else event.event_id)
        if not self.hparams.get("variable_with_prefix"):
            event = remove_variable_name_prefix_in_pyg(event)
        save_pyg(event.cpu(), os.path.join(self.hparams["stage_dir"], datatype, f"event{event_id}.pyg"), subdir=self.hparams.get("subdir_size", None))
