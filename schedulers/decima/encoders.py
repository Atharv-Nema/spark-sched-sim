from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.data import Batch
from torch_geometric.nn import AttentionalAggregation, GATv2Conv

from . import utils


class GATNodeEncoder(nn.Module):
    """Node embeddings from stacked GATv2 layers with skip connections."""

    def __init__(
        self,
        num_node_features: int,
        embed_dim: int,
        num_layers: int = 6,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"

        self.lin_in = nn.Linear(num_node_features, embed_dim)
        self.norms = nn.ModuleList(nn.LayerNorm(embed_dim) for _ in range(num_layers))
        self.convs = nn.ModuleList(
            GATv2Conv(
                embed_dim,
                embed_dim // num_heads,
                heads=num_heads,
                edge_dim=1,
                add_self_loops=False,
            )
            for _ in range(num_layers)
        )

    def forward(self, dag_batch: Batch) -> Tensor:
        """returns a tensor of shape [num_nodes, embed_dim]"""
        edge_index, direction = self._two_way_edges(
            dag_batch.edge_index, dag_batch.x.shape[0]
        )
        h = self.lin_in(dag_batch.x)
        for norm, conv in zip(self.norms, self.convs):
            h = h + F.elu(conv(norm(h), edge_index, direction))
        return h

    @staticmethod
    def _two_way_edges(edge_index: Tensor, num_nodes: int) -> tuple[Tensor, Tensor]:
        """Returns the (sender, receiver) pairs, and the direction of each:
        1 if the sender is a parent, -1 if it is a child, 0 if it is the node itself.
        """
        nodes = torch.arange(num_nodes, device=edge_index.device)
        pairs = torch.cat(
            [edge_index, edge_index.flip(0), torch.stack([nodes, nodes])], dim=1
        )
        num_edges = edge_index.shape[1]
        direction = torch.zeros(pairs.shape[1], 1, device=edge_index.device)
        direction[:num_edges] = 1
        direction[num_edges : 2 * num_edges] = -1
        return pairs, direction


class AttentionPooling(nn.Module):
    """Pools each segment of rows into one vector: a weighted sum of `mlp(x)`,
    where the weights are learned and average to 1 within a segment.
    """

    def __init__(
        self, input_dim: int, embed_dim: int, mlp_kwargs: dict[str, Any]
    ) -> None:
        super().__init__()
        mlp = utils.make_mlp(input_dim, output_dim=embed_dim, **mlp_kwargs)
        gate = nn.Linear(input_dim, 1, bias=False)
        self.pool = AttentionalAggregation(gate, mlp)
        nn.init.zeros_(gate.weight)

    def forward(self, x: Tensor, ptr: Tensor) -> Tensor:
        """returns a tensor of shape [num_segments, embed_dim]"""
        counts = utils.ptr_to_counts(ptr).unsqueeze(1)
        return counts * self.pool(x, ptr=ptr)


class AttentionDagEncoder(AttentionPooling):
    """Dag embeddings, pooled from the nodes of each dag."""

    def __init__(
        self, num_node_features: int, embed_dim: int, mlp_kwargs: dict[str, Any]
    ) -> None:
        super().__init__(num_node_features + embed_dim, embed_dim, mlp_kwargs)

    def forward(self, h_node: Tensor, dag_batch: Batch) -> Tensor:
        return super().forward(torch.cat([dag_batch.x, h_node], dim=1), dag_batch.ptr)


class AttentionGlobalEncoder(AttentionPooling):
    """Global embeddings, pooled from the dags of each observation."""

    def __init__(self, embed_dim: int, mlp_kwargs: dict[str, Any]) -> None:
        super().__init__(embed_dim, embed_dim, mlp_kwargs)

    def forward(self, h_dag: Tensor, obs_ptr: Tensor | None = None) -> Tensor:
        """returns a tensor of shape [num_observations, embed_dim]"""
        if obs_ptr is None:
            obs_ptr = torch.tensor([0, h_dag.shape[0]], device=h_dag.device)
        return super().forward(h_dag, obs_ptr)
