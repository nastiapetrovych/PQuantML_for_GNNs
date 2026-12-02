from typing import Optional
import uproot
import torch.nn as nn
import torch


def load_module_map_uproot(filename):
    with uproot.open(f"{filename}:TreeModuleTriplet") as tree:
        df = tree.arrays(library="pd")
        df = df.rename(
            columns={
                "Module1": "mid_1",
                "Module2": "mid_2",
                "Module3": "mid_3",
                "Occurence": "occurence",
            }
        )
        return df


@torch.no_grad()
def sorted_knn_radius(
    query: torch.Tensor,
    database: torch.Tensor,
    r_max: float,
    k_max: int,
    max_chunk_elements: int = 2**28,
) -> torch.Tensor:
    k = min(k_max, database.shape[0])
    chunk = max(1, max_chunk_elements // max(database.shape[0], 1))
    q_list, d_list = [], []
    for start in range(0, query.shape[0], chunk):
        q = query[start : start + chunk]
        dists, idxs = torch.cdist(q, database).topk(k, dim=1, largest=False)
        keep = dists <= r_max
        rows = torch.arange(start, start + q.shape[0], device=query.device)
        q_list.append(rows.unsqueeze(1).expand_as(idxs)[keep])
        d_list.append(idxs[keep])
    return torch.stack([torch.cat(q_list), torch.cat(d_list)]).long()


def build_edges(
    query: torch.Tensor,
    database: torch.Tensor,
    indices: Optional[torch.Tensor] = None,
    r_max: float = 1.0,
    k_max: int = 10,
) -> torch.Tensor:
    edge_list = sorted_knn_radius(query, database, r_max, k_max)
    if indices is not None:
        edge_list[0] = indices[edge_list[0]]
    edge_list = edge_list[:, edge_list[0] != edge_list[1]]

    return edge_list


def graph_intersection(
    input_pred_graph,
    input_truth_graph,
    return_y_pred=True,
    return_y_truth=False,
    return_pred_to_truth=False,
    return_truth_to_pred=False,
    unique_pred=True,
    unique_truth=True,
    undirected=False,
):
    if not unique_pred:
        input_pred_graph = torch.unique(input_pred_graph, dim=1)
    if not unique_truth:
        input_truth_graph = torch.unique(input_truth_graph, dim=1)
    if undirected:
        input_pred_graph = torch.cat([input_pred_graph, input_pred_graph.flip(0)], dim=1)

    unique_edges, inverse = torch.unique(
        torch.cat([input_pred_graph, input_truth_graph], dim=1),
        dim=1,
        sorted=False,
        return_inverse=True,
        return_counts=False,
    )
    inverse_pred_map = torch.ones_like(unique_edges[1]) * -1
    inverse_pred_map[inverse[: input_pred_graph.shape[1]]] = torch.arange(input_pred_graph.shape[1], device=input_pred_graph.device)

    inverse_truth_map = torch.ones_like(unique_edges[1]) * -1
    inverse_truth_map[inverse[input_pred_graph.shape[1] :]] = torch.arange(input_truth_graph.shape[1], device=input_truth_graph.device)
    pred_to_truth = inverse_truth_map[inverse][: input_pred_graph.shape[1]]
    truth_to_pred = inverse_pred_map[inverse][input_pred_graph.shape[1] :]

    if undirected:
        input_pred_graph = input_pred_graph[:, : input_pred_graph.shape[1] // 2]
        pred_to_truth = torch.max(pred_to_truth.reshape(2, -1), dim=0)[0]
        truth_to_pred[truth_to_pred >= input_pred_graph.shape[1]] -= input_pred_graph.shape[1]
    return_tensors = []

    if not unique_pred:
        return_tensors.append(input_pred_graph)
    if not unique_truth:
        return_tensors.append(input_truth_graph)
    if return_y_pred:
        y_pred = pred_to_truth >= 0
        return_tensors.append(y_pred)
    if return_y_truth:
        y_truth = truth_to_pred >= 0
        return_tensors.append(y_truth)
    if return_pred_to_truth:
        return_tensors.append(pred_to_truth)
    if return_truth_to_pred:
        return_tensors.append(truth_to_pred)

    return return_tensors if len(return_tensors) > 1 else return_tensors[0]


def make_mlp(
    input_size,
    sizes,
    hidden_activation="ReLU",
    output_activation=None,
    layer_norm=False,
    batch_norm=False,
):
    hidden_activation = getattr(nn, hidden_activation)
    if output_activation is not None:
        output_activation = getattr(nn, output_activation)
    layers = []
    n_layers = len(sizes)
    sizes = [input_size] + sizes
    for i in range(n_layers - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if layer_norm:
            layers.append(nn.LayerNorm(sizes[i + 1], elementwise_affine=False))
        if batch_norm:
            layers.append(nn.BatchNorm1d(sizes[i + 1], track_running_stats=False, affine=False))
        layers.append(hidden_activation())
    layers.append(nn.Linear(sizes[-2], sizes[-1]))
    if output_activation is not None:
        if layer_norm:
            layers.append(nn.LayerNorm(sizes[-1], elementwise_affine=False))
        if batch_norm:
            layers.append(nn.BatchNorm1d(sizes[-1], track_running_stats=False, affine=False))
        layers.append(output_activation())
    return nn.Sequential(*layers)
