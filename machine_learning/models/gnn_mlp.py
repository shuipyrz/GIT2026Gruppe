"""Pure GNN encoder followed by a node-wise nonlinear classifier."""

from .mlp_gnn import NodeMLP
from .pure_gnn import PureGNN


class GNNMLP(PureGNN):
    """Keep PureGNN's forward pass and replace only its classification head."""

    def __init__(self, **config: int) -> None:
        super().__init__(**config)
        self.classifier = NodeMLP(
            input_dim=self.hidden_dim,
            hidden_dim=self.hidden_dim,
            num_classes=self.num_classes,
        )
