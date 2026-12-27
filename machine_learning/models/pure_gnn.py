"""Pure node classifier using edge-conditioned gated message passing."""

from __future__ import annotations

import torch
from torch import nn


class EdgeConditionedGatedLayer(nn.Module):
    """One gated message passing layer with incoming-degree mean aggregation."""

    def __init__(self, hidden_dim: int = 64, edge_dim: int = 6) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.edge_dim = edge_dim
        self.message = nn.Sequential(
            nn.Linear(hidden_dim + edge_dim, hidden_dim),
            nn.ReLU(),
        )
        self.gate = nn.Sequential(
            nn.Linear(2 * hidden_dim + edge_dim, 1),
            nn.Sigmoid(),
        )
        self.update = nn.Linear(2 * hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        h: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        if h.ndim != 2 or h.shape[1] != self.hidden_dim:
            raise ValueError(f"h must have shape (N,{self.hidden_dim}), got {tuple(h.shape)}")
        if edge_index.ndim != 2 or edge_index.shape[0] != 2:
            raise ValueError(f"edge_index must have shape (2,E), got {tuple(edge_index.shape)}")
        if edge_attr.ndim != 2 or edge_attr.shape != (edge_index.shape[1], self.edge_dim):
            raise ValueError(
                f"edge_attr must have shape (E,{self.edge_dim}), got {tuple(edge_attr.shape)}"
            )

        source, target = edge_index
        messages = self.message(torch.cat((h[source], edge_attr), dim=1))
        gates = self.gate(torch.cat((h[source], h[target], edge_attr), dim=1))
        weighted_messages = gates * messages

        summed = torch.zeros_like(h).index_add(0, target, weighted_messages)
        degree = h.new_zeros((h.shape[0], 1)).index_add(
            0, target, h.new_ones((target.shape[0], 1))
        )
        mean_message = summed / degree.clamp_min(1)

        update = self.update(torch.cat((h, mean_message), dim=1))
        return torch.relu(self.norm(h + update))


class PureGNN(nn.Module):
    """Node classifier that propagates projected raw node features directly."""

    def __init__(
        self,
        input_dim: int = 412,
        edge_dim: int = 6,
        hidden_dim: int = 64,
        num_layers: int = 2,
        num_classes: int = 17,
    ) -> None:
        super().__init__()
        if min(input_dim, edge_dim, hidden_dim, num_layers, num_classes) < 1:
            raise ValueError("All model dimensions and num_layers must be positive")
        self.input_dim = input_dim
        self.edge_dim = edge_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes

        self.input_projection = nn.Linear(input_dim, hidden_dim)
        self.message_layers = nn.ModuleList(
            EdgeConditionedGatedLayer(hidden_dim, edge_dim) for _ in range(num_layers)
        )
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        if x.ndim != 2 or x.shape[1] != self.input_dim:
            raise ValueError(f"x must have shape (N,{self.input_dim}), got {tuple(x.shape)}")
        if edge_index.ndim != 2 or edge_index.shape[0] != 2:
            raise ValueError(f"edge_index must have shape (2,E), got {tuple(edge_index.shape)}")
        if edge_attr.ndim != 2 or edge_attr.shape != (edge_index.shape[1], self.edge_dim):
            raise ValueError(
                f"edge_attr must have shape (E,{self.edge_dim}), got {tuple(edge_attr.shape)}"
            )

        h = torch.relu(self.input_projection(x))
        for layer in self.message_layers:
            h = layer(h, edge_index, edge_attr)
        return self.classifier(h)
