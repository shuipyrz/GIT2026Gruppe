"""Run forward and backward checks without an optimizer or parameter updates."""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F

from machine_learning.models import PureGNN
from machine_learning.training_data import load_graph_dataset


def main() -> None:
    torch.manual_seed(20261215)
    dataset = load_graph_dataset()
    model = PureGNN()
    model.eval()

    split_samples = [dataset.get_split(split)[0] for split in ("train", "validation", "test")]
    min_graph = min(dataset.graphs, key=lambda graph: graph.x.shape[0])
    max_graph = max(dataset.graphs, key=lambda graph: graph.x.shape[0])
    samples = []
    seen = set()
    for graph in split_samples + [min_graph, max_graph]:
        if graph.dataset_id not in seen:
            seen.add(graph.dataset_id)
            samples.append(graph)

    forward_results = []
    with torch.no_grad():
        for graph in samples:
            logits = model(graph.x, graph.edge_index, graph.edge_attr)
            assert logits.shape == (graph.x.shape[0], 17), (
                graph.dataset_id,
                tuple(logits.shape),
            )
            assert torch.isfinite(logits).all(), graph.dataset_id
            forward_results.append(
                {
                    "dataset_id": graph.dataset_id,
                    "split": graph.split,
                    "nodes": graph.x.shape[0],
                    "edges": graph.edge_index.shape[1],
                    "logits_shape": list(logits.shape),
                    "finite": True,
                }
            )

    train_graph = split_samples[0]
    before = [parameter.detach().clone() for parameter in model.parameters()]
    model.zero_grad(set_to_none=True)
    logits = model(train_graph.x, train_graph.edge_index, train_graph.edge_attr)
    supervised = train_graph.label_mask_l1
    assert supervised.any(), f"No supervised nodes in {train_graph.dataset_id}"
    loss = F.cross_entropy(logits[supervised], train_graph.y_l1[supervised])
    loss.backward()
    gradients = [parameter.grad for parameter in model.parameters()]
    assert all(gradient is not None for gradient in gradients)
    assert all(torch.isfinite(gradient).all() for gradient in gradients if gradient is not None)
    unchanged = all(torch.equal(old, new.detach()) for old, new in zip(before, model.parameters()))
    assert unchanged, "Parameters changed during backward-only check"

    parameter_count = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    report = {
        "forward_pass": "PASS",
        "backward_pass": "PASS",
        "parameters_unchanged": unchanged,
        "gradient_tensors_finite": True,
        "loss_for_gradient_check_only": float(loss.detach()),
        "trainable_parameter_count": parameter_count,
        "tested_graph_count": len(forward_results),
        "smallest_graph_nodes": min_graph.x.shape[0],
        "largest_graph_nodes": max_graph.x.shape[0],
        "forward_results": forward_results,
    }
    output = Path(__file__).resolve().parent / "output" / "pure_gnn_forward_check.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(
        f"Forward: PASS ({len(forward_results)} graphs); "
        f"backward: PASS; parameters unchanged: {unchanged}; "
        f"trainable parameters: {parameter_count}"
    )
    for item in forward_results:
        print(
            f"{item['split']:10s} {item['dataset_id']} "
            f"N={item['nodes']} E={item['edges']} logits={tuple(item['logits_shape'])} finite=PASS"
        )
    print(f"Report: {output}")


if __name__ == "__main__":
    main()
