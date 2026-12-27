"""Check the two-stage MLP + GNN model without training or parameter updates."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from machine_learning.models.mlp_gnn import GNNCorrection, MLPGNN, NodeMLP
from machine_learning.training_data import GraphSample, load_graph_dataset


def main() -> None:
    torch.manual_seed(20261215)
    dataset = load_graph_dataset(strict=True)
    sample_graphs = [dataset.get_split(split)[0] for split in ("train", "validation", "test")]
    model = MLPGNN()

    # Confirm the first stage works as a standalone, graph-independent model.
    graph = sample_graphs[0]
    standalone_mlp = NodeMLP()
    mlp_logits = standalone_mlp(graph.x)
    assert mlp_logits.shape == (graph.x.shape[0], 17)
    assert torch.isfinite(mlp_logits).all()

    # Confirm the correction stage can run independently from supplied logits.
    standalone_correction = GNNCorrection()
    correction = standalone_correction(mlp_logits, graph.edge_index, graph.edge_attr)
    assert correction.shape == (graph.x.shape[0], 17)
    assert torch.count_nonzero(correction) == 0

    # Zero-initialized correction makes the initial final logits equal the MLP logits.
    first_logits, first_correction = model.forward_components(
        graph.x, graph.edge_index, graph.edge_attr
    )
    final_logits = model(graph.x, graph.edge_index, graph.edge_attr)
    assert torch.equal(first_correction, torch.zeros_like(first_correction))
    assert torch.equal(final_logits, first_logits + first_correction)
    assert torch.equal(final_logits, first_logits)
    with torch.no_grad():
        model.gnn_correction.correction_head.bias.fill_(0.1)
    component_logits, component_correction = model.forward_components(
        graph.x, graph.edge_index, graph.edge_attr
    )
    assert torch.count_nonzero(component_correction) > 0
    assert torch.equal(
        model(graph.x, graph.edge_index, graph.edge_attr),
        component_logits + component_correction,
    )

    # Verify the same model can process each GraphSample independently.
    for sample in sample_graphs:
        result = model.forward_graph(sample)
        assert result.shape == (sample.x.shape[0], 17)
        assert torch.isfinite(result).all()

    # A frozen MLP receives no gradients while the correction head learns.
    frozen_model = MLPGNN(freeze_mlp=True)
    train_graph = sample_graphs[0]
    frozen_model.zero_grad(set_to_none=True)
    output = frozen_model(train_graph.x, train_graph.edge_index, train_graph.edge_attr)
    mask = train_graph.label_mask_l1
    if not mask.any():
        raise AssertionError(f"No supervised nodes in {train_graph.dataset_id}")
    loss = F.cross_entropy(output[mask], train_graph.y_l1[mask])
    loss.backward()
    assert all(not parameter.requires_grad for parameter in frozen_model.mlp.parameters())
    assert all(parameter.grad is None for parameter in frozen_model.mlp.parameters())
    correction_parameters = list(frozen_model.gnn_correction.parameters())
    assert all(parameter.grad is not None for parameter in correction_parameters)
    assert all(torch.isfinite(parameter.grad).all() for parameter in correction_parameters)
    assert frozen_model.gnn_correction.correction_head.weight.grad.abs().sum() > 0

    print(
        "MLP + GNN checks passed: standalone MLP/correction, (N,17) outputs, "
        "residual sum, zero initialization, GraphSample compatibility, "
        "frozen MLP gradients, and correction backpropagation."
    )


if __name__ == "__main__":
    main()
