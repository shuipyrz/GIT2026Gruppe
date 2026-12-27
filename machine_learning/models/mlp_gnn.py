"""Frozen-capable node MLP followed by edge-conditioned logit correction."""

from __future__ import annotations

import torch
from torch import nn

from .pure_gnn import EdgeConditionedGatedLayer


class NodeMLP(nn.Module):
    """Predict one L1 logit vector per node without using graph structure."""

    def __init__(
        self,
        input_dim: int = 412,
        hidden_dim: int = 64,
        num_classes: int = 17,
    ) -> None:
        super().__init__()
        if min(input_dim, hidden_dim, num_classes) < 1:
            raise ValueError("All MLP dimensions must be positive")
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 2 or x.shape[1] != self.input_dim:
            raise ValueError(f"x must have shape (N,{self.input_dim}), got {tuple(x.shape)}")
        return self.network(x)


class GNNCorrection(nn.Module):
    """Use graph structure and edge features to correct per-node class logits."""

    def __init__(
        self,
        num_classes: int = 17,
        edge_dim: int = 6,
        hidden_dim: int = 64,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        if min(num_classes, edge_dim, hidden_dim, num_layers) < 1:
            raise ValueError("All correction dimensions and num_layers must be positive")
        self.num_classes = num_classes
        self.edge_dim = edge_dim
        self.hidden_dim = hidden_dim
        self.input_projection = nn.Linear(num_classes, hidden_dim)
        self.message_layers = nn.ModuleList(
            EdgeConditionedGatedLayer(hidden_dim, edge_dim) for _ in range(num_layers)
        )
        self.correction_head = nn.Linear(hidden_dim, num_classes)
        nn.init.zeros_(self.correction_head.weight)
        nn.init.zeros_(self.correction_head.bias)

    def forward(
        self,
        logits: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        if logits.ndim != 2 or logits.shape[1] != self.num_classes:
            raise ValueError(
                f"logits must have shape (N,{self.num_classes}), got {tuple(logits.shape)}"
            )
        if edge_index.ndim != 2 or edge_index.shape[0] != 2:
            raise ValueError(f"edge_index must have shape (2,E), got {tuple(edge_index.shape)}")
        if edge_attr.ndim != 2 or edge_attr.shape != (edge_index.shape[1], self.edge_dim):
            raise ValueError(
                f"edge_attr must have shape (E,{self.edge_dim}), got {tuple(edge_attr.shape)}"
            )
        h = torch.relu(self.input_projection(logits))
        for layer in self.message_layers:
            h = layer(h, edge_index, edge_attr)
        return self.correction_head(h)


class MLPGNN(nn.Module):
    """Two-stage node classifier with residual GNN correction of MLP logits."""

    def __init__(
        self,
        input_dim: int = 412,
        edge_dim: int = 6,
        hidden_dim: int = 64,
        num_layers: int = 2,
        num_classes: int = 17,
        freeze_mlp: bool = False,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.edge_dim = edge_dim
        self.num_classes = num_classes
        self.mlp = NodeMLP(input_dim=input_dim, hidden_dim=hidden_dim, num_classes=num_classes)
        self.gnn_correction = GNNCorrection(
            num_classes=num_classes,
            edge_dim=edge_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
        )
        self.freeze_mlp(freeze_mlp)

    def freeze_mlp(self, frozen: bool = True) -> None:
        """Enable or disable gradient updates for the first-stage MLP."""
        for parameter in self.mlp.parameters():
            parameter.requires_grad_(not frozen)

    def forward_components(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mlp_logits = self.mlp(x)
        correction = self.gnn_correction(mlp_logits, edge_index, edge_attr)
        return mlp_logits, correction

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        mlp_logits, correction = self.forward_components(x, edge_index, edge_attr)
        return mlp_logits + correction

    def forward_graph(self, graph: object) -> torch.Tensor:
        """Run one existing GraphSample without combining it with other graphs."""
        try:
            x = graph.x
            edge_index = graph.edge_index
            edge_attr = graph.edge_attr
        except AttributeError as exc:
            raise TypeError("graph must provide x, edge_index, and edge_attr tensors") from exc
        return self(x, edge_index, edge_attr)
