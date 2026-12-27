import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.data import Batch
from torch_geometric.nn import AttentionalAggregation, GATv2Conv
from torch_geometric.utils import softmax, to_dense_adj
from torch_scatter import segment_csr

from . import utils


class GATNodeEncoder(nn.Module):
    """Stacked GATv2 layers with skip connections."""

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
        """returns [num_nodes, embed_dim]"""
        edge_index, direction = self._two_way_edges(
            dag_batch.edge_index, dag_batch.x.shape[0]
        )
        h = self.lin_in(dag_batch.x)
        for norm, conv in zip(self.norms, self.convs):
            h = h + F.elu(conv(norm(h), edge_index, direction))
        return h

    @staticmethod
    def _two_way_edges(edge_index: Tensor, num_nodes: int) -> tuple[Tensor, Tensor]:
        """(sender, receiver) pairs, and whether the sender is a parent (1), child (-1)
        or the node itself (0)"""
        nodes = torch.arange(num_nodes, device=edge_index.device)
        pairs = torch.cat(
            [edge_index, edge_index.flip(0), torch.stack([nodes, nodes])], dim=1
        )
        num_edges = edge_index.shape[1]
        direction = torch.zeros(pairs.shape[1], 1, device=edge_index.device)
        direction[:num_edges] = 1
        direction[num_edges : 2 * num_edges] = -1
        return pairs, direction


class TransformerBlock(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.norm_attn = nn.LayerNorm(embed_dim)
        self.lin_qkv = nn.Linear(embed_dim, 3 * embed_dim)
        self.lin_out = nn.Linear(embed_dim, embed_dim)
        self.norm_mlp = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim), nn.GELU(), nn.Linear(embed_dim, embed_dim)
        )

    def forward(self, h: Tensor, pairs: Tensor, ptr: Tensor, bias: Tensor) -> Tensor:
        """
        pairs: (receiver, sender), sorted by receiver
        ptr: where each receiver's pairs start
        bias: added to the scores, [num_pairs, num_heads]
        """
        h = h + self._attention(self.norm_attn(h), pairs, ptr, bias)
        return h + self.mlp(self.norm_mlp(h))

    def _attention(
        self, h: Tensor, pairs: Tensor, ptr: Tensor, bias: Tensor
    ) -> Tensor:
        q, k, v = (
            z.unflatten(-1, (self.num_heads, -1))
            for z in self.lin_qkv(h).chunk(3, dim=-1)
        )
        receiver, sender = pairs
        scores = (q[receiver] * k[sender]).sum(-1) / math.sqrt(q.shape[-1]) + bias
        weights = softmax(scores, ptr=ptr)
        out = segment_csr(weights.unsqueeze(-1) * v[sender], ptr)
        return self.lin_out(out.flatten(1))


class TransformerNodeEncoder(nn.Module):
    """Nodes attend to their whole dag, with a learned bias per relative position."""

    def __init__(
        self,
        num_node_features: int,
        embed_dim: int,
        num_layers: int = 2,
        num_heads: int = 4,
        max_distance: int = 8,
    ) -> None:
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"

        self.max_distance = max_distance
        self.lin_in = nn.Linear(num_node_features, embed_dim)
        self.position_bias = nn.Embedding(2 * max_distance + 2, num_heads)
        nn.init.normal_(self.position_bias.weight, std=0.02)
        self.blocks = nn.ModuleList(
            TransformerBlock(embed_dim, num_heads) for _ in range(num_layers)
        )
        self.norm_out = nn.LayerNorm(embed_dim)

    def forward(self, dag_batch: Batch) -> Tensor:
        """returns [num_nodes, embed_dim]"""
        dag_sizes = utils.ptr_to_counts(dag_batch.ptr)
        max_size = int(dag_sizes.max())
        adj = to_dense_adj(
            dag_batch.edge_index, dag_batch.batch, max_num_nodes=max_size
        )

        # all pairs of nodes in the same dag
        is_node = torch.arange(max_size, device=adj.device) < dag_sizes.unsqueeze(1)
        is_pair = is_node.unsqueeze(2) & is_node.unsqueeze(1)
        dag, receiver, sender = is_pair.nonzero(as_tuple=True)
        pairs = torch.stack([receiver, sender]) + dag_batch.ptr[dag]
        ptr = F.pad(dag_sizes[dag_batch.batch].cumsum(0), (1, 0))

        bias = self.position_bias(self._relative_positions(adj)[is_pair])
        h = self.lin_in(dag_batch.x)
        for block in self.blocks:
            h = block(h, pairs, ptr, bias)
        return self.norm_out(h)

    def _relative_positions(self, adj: Tensor) -> Tensor:
        """Position of j from i: 0 if same, d if d steps before, max_distance + d if
        d steps after, 2 * max_distance + 1 if unrelated"""
        same = torch.eye(adj.shape[1], device=adj.device).expand_as(adj)
        distance = 1 - same
        reached = same
        while True:
            now_reached = (reached + reached @ adj).clamp(max=1)
            if torch.equal(now_reached, reached):
                break
            reached = now_reached
            distance = distance + (1 - reached)

        distance = distance.clamp(max=self.max_distance).long()
        is_after = reached > 0
        positions = torch.full_like(distance, 2 * self.max_distance + 1)
        positions = torch.where(is_after, self.max_distance + distance, positions)
        positions = torch.where(is_after.mT, distance.mT, positions)
        return positions.masked_fill(same > 0, 0)


class AttentionPooling(nn.Module):
    """Weighted sum of `mlp(x)` per segment, with learned weights that average to 1."""

    def __init__(
        self, input_dim: int, embed_dim: int, mlp_kwargs: dict[str, Any]
    ) -> None:
        super().__init__()
        mlp = utils.make_mlp(input_dim, output_dim=embed_dim, **mlp_kwargs)
        gate = nn.Linear(input_dim, 1, bias=False)
        self.pool = AttentionalAggregation(gate, mlp)
        nn.init.zeros_(gate.weight)

    def forward(self, x: Tensor, ptr: Tensor) -> Tensor:
        """returns [num_segments, embed_dim]"""
        counts = utils.ptr_to_counts(ptr).unsqueeze(1)
        return counts * self.pool(x, ptr=ptr)


class AttentionDagEncoder(AttentionPooling):
    """Pools the nodes of each dag."""

    def __init__(
        self, num_node_features: int, embed_dim: int, mlp_kwargs: dict[str, Any]
    ) -> None:
        super().__init__(num_node_features + embed_dim, embed_dim, mlp_kwargs)

    def forward(self, h_node: Tensor, dag_batch: Batch) -> Tensor:
        return super().forward(torch.cat([dag_batch.x, h_node], dim=1), dag_batch.ptr)


class AttentionGlobalEncoder(AttentionPooling):
    """Pools the dags of each observation."""

    def __init__(self, embed_dim: int, mlp_kwargs: dict[str, Any]) -> None:
        super().__init__(embed_dim, embed_dim, mlp_kwargs)

    def forward(self, h_dag: Tensor, obs_ptr: Tensor | None = None) -> Tensor:
        """returns [num_observations, embed_dim]"""
        if obs_ptr is None:
            obs_ptr = torch.tensor([0, h_dag.shape[0]], device=h_dag.device)
        return super().forward(h_dag, obs_ptr)
