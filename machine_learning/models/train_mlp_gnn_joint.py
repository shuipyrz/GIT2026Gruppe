"""Train NodeMLP and GNNCorrection jointly on the official graph splits."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from machine_learning.models.mlp_gnn import MLPGNN
from machine_learning.models.mlp_preprocessing import fit_parameters, save_parameters, transform
from machine_learning.models.train_pure_gnn import set_seed
from machine_learning.training_data import GraphSample, load_graph_dataset


RUNS_ROOT = Path(__file__).resolve().parent / "mlp_gnn_joint_runs"
EXPECTED_SPLIT_COUNTS = {"train": 88, "validation": 19, "test": 19}
SEED = 20261215
EPOCHS = 100
LEARNING_RATE = 1e-3
MODEL_CONFIG = {
    "input_dim": 412,
    "edge_dim": 6,
    "hidden_dim": 64,
    "num_layers": 2,
    "num_classes": 17,
}


def _create_run_dir() -> Path:
    RUNS_ROOT.mkdir(parents=True, exist_ok=True)
    run_dir = RUNS_ROOT / datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%S_%fZ")
    run_dir.mkdir(exist_ok=False)
    return run_dir


def _prepare_graphs(
    split_graphs: dict[str, list[GraphSample]],
) -> tuple[dict[str, list[GraphSample]], dict[str, Any]]:
    """Fit preprocessing on Train graphs and preserve every graph's row order."""
    parameters = fit_parameters([graph.x for graph in split_graphs["train"]])
    prepared: dict[str, list[GraphSample]] = {}
    for split, graphs in split_graphs.items():
        prepared[split] = [
            GraphSample(
                dataset_id=graph.dataset_id,
                dataset_name=graph.dataset_name,
                split=graph.split,
                x=torch.from_numpy(transform(graph.x, parameters)),
                edge_index=graph.edge_index,
                edge_attr=graph.edge_attr,
                y_l1=graph.y_l1,
                label_mask_l1=graph.label_mask_l1,
                field_names=graph.field_names,
                review_status=graph.review_status,
            )
            for graph in graphs
        ]
    return prepared, parameters


def _supervised_count(graphs: list[GraphSample]) -> int:
    return sum(int(graph.label_mask_l1.sum().item()) for graph in graphs)


def _evaluate_split(
    model: MLPGNN,
    graphs: list[GraphSample],
    *,
    include_class_metrics: bool = False,
) -> dict[str, Any]:
    """Evaluate one split with node-weighted loss and optional class metrics."""
    model.eval()
    loss_sum = 0.0
    correct = 0
    supervised_nodes = 0
    confusion = torch.zeros((17, 17), dtype=torch.int64) if include_class_metrics else None
    with torch.no_grad():
        for graph in graphs:
            mask = graph.label_mask_l1
            node_count = int(mask.sum())
            if not node_count:
                continue
            logits = model(graph.x, graph.edge_index, graph.edge_attr)
            selected = logits[mask]
            labels = graph.y_l1[mask]
            loss_sum += float(F.cross_entropy(selected, labels, reduction="sum"))
            predictions = selected.argmax(dim=1)
            correct += int((predictions == labels).sum())
            if confusion is not None:
                encoded = labels.to(torch.int64) * 17 + predictions.to(torch.int64)
                confusion += torch.bincount(encoded, minlength=17 * 17).reshape(17, 17)
            supervised_nodes += node_count
    if not supervised_nodes:
        raise ValueError("Evaluation split contains no supervised L1 nodes")
    result: dict[str, Any] = {
        "loss": loss_sum / supervised_nodes,
        "accuracy": correct / supervised_nodes,
        "supervised_node_count": supervised_nodes,
        "evaluated_graph_count": sum(bool(g.label_mask_l1.any()) for g in graphs),
        "split_graph_count": len(graphs),
    }
    if confusion is not None:
        per_class: list[dict[str, Any]] = []
        f1_values: list[float] = []
        supports: list[int] = []
        for index in range(17):
            tp = int(confusion[index, index])
            fp = int(confusion[:, index].sum()) - tp
            fn = int(confusion[index, :].sum()) - tp
            support = int(confusion[index, :].sum())
            precision = tp / (tp + fp) if tp + fp else 0.0
            recall = tp / (tp + fn) if tp + fn else 0.0
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            supports.append(support)
            f1_values.append(f1)
            per_class.append({
                "class_id": f"L{index + 1:02d}",
                "support": support,
                "predicted_count": int(confusion[:, index].sum()),
                "precision": precision,
                "recall": recall,
                "f1_score": f1,
            })
        result.update({
            "macro_f1": float(np.mean(f1_values)),
            "weighted_f1": float(np.average(f1_values, weights=np.asarray(supports))),
            "per_class_metrics": per_class,
            "confusion_matrix": confusion.tolist(),
        })
    return result


def _train_epoch(
    model: MLPGNN,
    optimizer: torch.optim.Optimizer,
    graphs: list[GraphSample],
    total_supervised_nodes: int,
    generator: torch.Generator,
) -> dict[str, Any]:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    order = torch.randperm(len(graphs), generator=generator).tolist()
    loss_sum = 0.0
    correct = 0
    used_graphs = 0
    skipped_graphs = 0
    for index in order:
        graph = graphs[index]
        mask = graph.label_mask_l1
        if not mask.any():
            skipped_graphs += 1
            continue
        final_logits = model(graph.x, graph.edge_index, graph.edge_attr)
        graph_loss_sum = F.cross_entropy(final_logits[mask], graph.y_l1[mask], reduction="sum")
        (graph_loss_sum / total_supervised_nodes).backward()
        loss_sum += float(graph_loss_sum.detach())
        correct += int((final_logits.detach()[mask].argmax(dim=1) == graph.y_l1[mask]).sum())
        used_graphs += 1
    optimizer.step()
    return {
        "loss": loss_sum / total_supervised_nodes,
        "accuracy": correct / total_supervised_nodes,
        "supervised_node_count": total_supervised_nodes,
        "graphs_used": used_graphs,
        "graphs_skipped": skipped_graphs,
    }


def _gradient_update_check(graph: GraphSample) -> dict[str, Any]:
    """Exercise both branches and the MLP-to-correction gradient path."""
    if not graph.label_mask_l1.any():
        raise ValueError(f"Gradient check graph has no supervised nodes: {graph.dataset_id}")
    model = MLPGNN(**MODEL_CONFIG, freeze_mlp=False)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    model_parameters = list(model.parameters())
    optimizer_parameters = [p for group in optimizer.param_groups for p in group["params"]]
    if {id(p) for p in model_parameters} != {id(p) for p in optimizer_parameters}:
        raise AssertionError("Optimizer does not contain every MLPGNN parameter")
    if any(not p.requires_grad for p in model.mlp.parameters()):
        raise AssertionError("NodeMLP has a frozen parameter")

    mask = graph.label_mask_l1
    before_mlp = [p.detach().clone() for p in model.mlp.parameters()]
    before_gnn = [p.detach().clone() for p in model.gnn_correction.parameters()]
    model.train()
    optimizer.zero_grad(set_to_none=True)
    mlp_logits, correction = model.forward_components(graph.x, graph.edge_index, graph.edge_attr)
    if mlp_logits.shape != (graph.x.shape[0], 17) or correction.shape != mlp_logits.shape:
        raise AssertionError("MLPGNN component output dimensions are invalid")
    if not mlp_logits.requires_grad or mlp_logits.grad_fn is None:
        raise AssertionError("MLP logits are detached from the autograd graph")
    first_loss = F.cross_entropy((mlp_logits + correction)[mask], graph.y_l1[mask])
    first_loss.backward()
    mlp_first_grad = sum(float(p.grad.norm()) for p in model.mlp.parameters() if p.grad is not None)
    correction_head_grad = sum(
        float(p.grad.norm()) for p in model.gnn_correction.correction_head.parameters()
        if p.grad is not None
    )
    if not np.isfinite(mlp_first_grad) or mlp_first_grad <= 0:
        raise AssertionError("NodeMLP did not receive finite, nonzero gradients")
    if not np.isfinite(correction_head_grad) or correction_head_grad <= 0:
        raise AssertionError("GNN correction head did not receive finite, nonzero gradients")
    optimizer.step()
    mlp_updated = any(not torch.equal(old, new) for old, new in zip(before_mlp, model.mlp.parameters()))
    gnn_updated = any(not torch.equal(old, new) for old, new in zip(before_gnn, model.gnn_correction.parameters()))
    if not mlp_updated or not gnn_updated:
        raise AssertionError("Both NodeMLP and GNNCorrection must update after optimizer.step()")

    # The correction head starts at zero, so its upstream message layers only
    # receive effective gradients after the first optimizer update.
    optimizer.zero_grad(set_to_none=True)
    next_logits = model(graph.x, graph.edge_index, graph.edge_attr)
    second_loss = F.cross_entropy(next_logits[mask], graph.y_l1[mask])
    second_loss.backward()
    gnn_trunk_grad = sum(
        float(p.grad.norm()) for name, p in model.gnn_correction.named_parameters()
        if not name.startswith("correction_head.") and p.grad is not None
    )
    if not np.isfinite(gnn_trunk_grad) or gnn_trunk_grad <= 0:
        raise AssertionError("GNN correction message layers did not receive effective gradients")
    return {
        "optimizer_contains_all_model_parameters": True,
        "mlp_trainable": True,
        "mlp_logits_attached_to_autograd": True,
        "mlp_gradient_norm_first_backward": mlp_first_grad,
        "correction_head_gradient_norm_first_backward": correction_head_grad,
        "mlp_parameters_updated": mlp_updated,
        "gnn_correction_parameters_updated": gnn_updated,
        "correction_message_layer_gradient_norm_after_head_update": gnn_trunk_grad,
        "forward_shape": list(next_logits.shape),
        "first_loss": float(first_loss.detach()),
        "second_loss": float(second_loss.detach()),
        "status": "passed",
    }


def run_correctness_check() -> dict[str, Any]:
    """Load official graphs and run the requested one-graph forward/backward check."""
    dataset = load_graph_dataset(strict=True)
    if dataset.l1_code_to_index != {f"L{i:02d}": i - 1 for i in range(1, 18)}:
        raise ValueError("Loaded graph data do not use the fixed L01-L17 mapping")
    split_graphs = {split: dataset.get_split(split) for split in EXPECTED_SPLIT_COUNTS}
    counts = {split: len(graphs) for split, graphs in split_graphs.items()}
    if counts != EXPECTED_SPLIT_COUNTS:
        raise ValueError(f"Official split counts changed: {counts}")
    prepared, preprocessing = _prepare_graphs(split_graphs)
    check = _gradient_update_check(next(g for g in prepared["train"] if g.label_mask_l1.any()))
    return {
        "status": "passed",
        "split_graph_counts": counts,
        "split_supervised_nodes": {s: _supervised_count(gs) for s, gs in prepared.items()},
        "preprocessing_fit_graphs": len(prepared["train"]),
        "test_used_for_gradient_check": False,
        "gradient_check": check,
        "no_oof_or_final_logits_loaded": True,
        "preprocessing_fit_split": "train",
    }


def run_training() -> dict[str, Any]:
    dataset = load_graph_dataset(strict=True)
    expected_mapping = {f"L{i:02d}": i - 1 for i in range(1, 18)}
    if dataset.l1_code_to_index != expected_mapping:
        raise ValueError("Loaded graph data do not use the fixed L01-L17 label mapping")
    split_graphs = {split: dataset.get_split(split) for split in EXPECTED_SPLIT_COUNTS}
    counts = {split: len(graphs) for split, graphs in split_graphs.items()}
    if counts != EXPECTED_SPLIT_COUNTS:
        raise ValueError(f"Official split counts changed: {counts}")
    graphs, preprocessing = _prepare_graphs(split_graphs)
    train_graphs, validation_graphs, test_graphs = (
        graphs["train"], graphs["validation"], graphs["test"]
    )
    train_supervised = _supervised_count(train_graphs)
    if train_supervised <= 0 or _supervised_count(validation_graphs) <= 0:
        raise ValueError("Train and Validation must contain supervised nodes")

    set_seed(SEED)
    gradient_check = _gradient_update_check(next(g for g in train_graphs if g.label_mask_l1.any()))
    model = MLPGNN(**MODEL_CONFIG, freeze_mlp=False)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    order_generator = torch.Generator(device="cpu").manual_seed(SEED)
    run_dir = _create_run_dir()
    save_parameters(preprocessing, run_dir / "preprocessing.json")
    config = {
        "model": "MLPGNN",
        "model_config": MODEL_CONFIG,
        "optimizer": "Adam",
        "learning_rate": LEARNING_RATE,
        "epochs": EPOCHS,
        "random_seed": SEED,
        "device": "cpu",
        "loss": "CrossEntropyLoss(final_logits=MLP(x)+GNNCorrection(MLP(x),edge_index,edge_attr), selected by label_mask_l1)",
        "gradient_update": "per-graph supervised loss sums divided by total Train supervised nodes; one optimizer step per epoch",
        "preprocessing_fit": "all nodes from Train graphs only; same row-preserving transform applied to every split",
        "train_logits_source": "computed dynamically by NodeMLP on every forward pass",
        "mlp_parameters_in_optimizer": True,
        "mlp_logits_detached": False,
        "official_split_counts": counts,
        "split_supervised_node_counts": {
            split: _supervised_count(items) for split, items in graphs.items()
        },
        "test_used_for_training_or_selection": False,
        "correctness_check": gradient_check,
        "l1_code_to_index": dataset.l1_code_to_index,
    }
    (run_dir / "training_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (run_dir / "correctness_check.json").write_text(
        json.dumps(gradient_check, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    best_macro_f1 = -1.0
    best_epoch = 0
    history: list[dict[str, Any]] = []
    checkpoint_path = run_dir / "best_model.pt"
    for epoch in range(1, EPOCHS + 1):
        train_result = _train_epoch(
            model, optimizer, train_graphs, train_supervised, order_generator
        )
        validation_result = _evaluate_split(model, validation_graphs, include_class_metrics=True)
        is_best = validation_result["macro_f1"] > best_macro_f1
        if is_best:
            best_macro_f1 = validation_result["macro_f1"]
            best_epoch = epoch
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_config": MODEL_CONFIG,
                    "epoch": epoch,
                    "validation_macro_f1": best_macro_f1,
                    "optimizer": "Adam",
                    "learning_rate": LEARNING_RATE,
                    "random_seed": SEED,
                },
                checkpoint_path,
            )
        row = {
            "epoch": epoch,
            "train_loss": train_result["loss"],
            "train_accuracy": train_result["accuracy"],
            "train_supervised_nodes": train_result["supervised_node_count"],
            "train_graphs_used": train_result["graphs_used"],
            "validation_loss": validation_result["loss"],
            "validation_accuracy": validation_result["accuracy"],
            "validation_macro_f1": validation_result["macro_f1"],
            "validation_weighted_f1": validation_result["weighted_f1"],
            "validation_per_class_metrics": validation_result["per_class_metrics"],
            "best_epoch_so_far": best_epoch,
        }
        history.append(row)
        print(
            f"Epoch {epoch:03d}/{EPOCHS}: train_loss={row['train_loss']:.6f} "
            f"validation_loss={row['validation_loss']:.6f} "
            f"validation_macro_f1={row['validation_macro_f1']:.6f}"
            f"{' [best]' if is_best else ''}"
        )

    (run_dir / "training_history.json").write_text(
        json.dumps(
            {
                "epoch_count": len(history),
                "best_epoch": best_epoch,
                "best_validation_macro_f1": best_macro_f1,
                "epochs": history,
            },
            ensure_ascii=False,
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    validation_result = _evaluate_split(model, validation_graphs, include_class_metrics=True)
    (run_dir / "validation_summary.json").write_text(
        json.dumps({"best_epoch": best_epoch, **validation_result}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    test_result = _evaluate_split(model, test_graphs, include_class_metrics=True)
    (run_dir / "test_summary.json").write_text(
        json.dumps({"checkpoint_epoch": best_epoch, "selected_using_test": False, **test_result}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return {"run_dir": str(run_dir), "best_epoch": best_epoch, "best_validation_macro_f1": best_macro_f1}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Run data and gradient correctness checks without starting full training",
    )
    args = parser.parse_args(argv)
    if args.check_only:
        print(json.dumps(run_correctness_check(), ensure_ascii=False, indent=2))
        return 0
    result = run_training()
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
