"""Train the existing final NodeMLP with validation-loss checkpointing."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from machine_learning.models.mlp_gnn import NodeMLP
from machine_learning.models.mlp_preprocessing import fit_parameters, save_parameters, transform
from machine_learning.models.train_mlp_final import (
    EXPECTED_SPLIT_COUNTS,
    FINAL_RUNS_ROOT,
    _create_run_dir,
    _predict_split,
    _sha256,
    _supervised_count,
    _validate_oof_reference,
    _verify_saved_predictions,
)
from machine_learning.models.train_mlp_oof import (
    EPOCHS,
    GRAPH_METADATA,
    LEARNING_RATE,
    MODEL_CONFIG,
    PROJECT_ROOT,
    SEED,
    SPLIT_MANIFEST,
    _logit_filename,
    set_seed,
)
from machine_learning.training_data import GraphSample, load_graph_dataset


PATIENCE = 15


def _supervised_arrays(
    graphs: list[GraphSample], preprocessing: dict[str, Any]
) -> tuple[torch.Tensor, torch.Tensor]:
    features: list[torch.Tensor] = []
    labels: list[torch.Tensor] = []
    for graph in graphs:
        mask = graph.label_mask_l1
        if mask.any():
            x = torch.from_numpy(transform(graph.x, preprocessing)).to(torch.float32)
            features.append(x[mask])
            labels.append(graph.y_l1[mask].to(torch.long))
    if not features:
        raise ValueError("Split contains no supervised L1 nodes")
    x_all = torch.cat(features)
    y_all = torch.cat(labels)
    if x_all.shape[1] != MODEL_CONFIG["input_dim"]:
        raise AssertionError(f"Expected {MODEL_CONFIG['input_dim']} input features")
    if int(y_all.min()) < 0 or int(y_all.max()) >= MODEL_CONFIG["num_classes"]:
        raise ValueError("Supervised labels are outside the fixed L01-L17 index range")
    return x_all, y_all


def _measure(model: NodeMLP, x: torch.Tensor, y: torch.Tensor) -> tuple[float, float]:
    model.eval()
    with torch.no_grad():
        logits = model(x)
        loss = float(F.cross_entropy(logits, y).item())
        accuracy = float((logits.argmax(dim=1) == y).sum().item() / y.numel())
    return loss, accuracy


def _class_metrics(logits: torch.Tensor, labels: torch.Tensor) -> tuple[list[dict[str, Any]], list[list[int]]]:
    predictions = logits.argmax(dim=1)
    cm = torch.zeros((17, 17), dtype=torch.int64)
    for truth, prediction in zip(labels.tolist(), predictions.tolist()):
        cm[truth, prediction] += 1
    rows: list[dict[str, Any]] = []
    f1_values: list[float] = []
    for index in range(17):
        tp = int(cm[index, index])
        fp = int(cm[:, index].sum()) - tp
        fn = int(cm[index, :].sum()) - tp
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        f1_values.append(f1)
        rows.append(
            {
                "class_id": f"L{index + 1:02d}",
                "support": int(cm[index, :].sum()),
                "predicted_count": int(cm[:, index].sum()),
                "precision": precision,
                "recall": recall,
                "f1_score": f1,
            }
        )
    support = cm.sum(dim=1).numpy()
    macro_f1 = float(np.mean(f1_values))
    weighted_f1 = float(np.average(f1_values, weights=support))
    rows.append({"_macro_f1": macro_f1, "_weighted_f1": weighted_f1})
    return rows, cm.tolist()


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def run_final_early_stopping() -> dict[str, Any]:
    oof_dir = Path(__file__).resolve().parent / "mlp_oof_runs" / "run_20261215T180019_739850Z"
    oof_run_id, oof_config = _validate_oof_reference(oof_dir)
    for key, expected in (
        ("model_config", MODEL_CONFIG),
        ("optimizer", "Adam"),
        ("learning_rate", LEARNING_RATE),
        ("epochs", EPOCHS),
        ("random_seed", SEED),
    ):
        if oof_config.get(key) != expected:
            raise ValueError(f"Existing MLP configuration mismatch for {key}")

    dataset = load_graph_dataset(strict=True)
    expected_mapping = {f"L{i:02d}": i - 1 for i in range(1, 18)}
    if dataset.l1_code_to_index != expected_mapping:
        raise ValueError("Loaded graph data do not use the fixed L01-L17 mapping")
    split_graphs = {split: dataset.get_split(split) for split in EXPECTED_SPLIT_COUNTS}
    split_counts = {split: len(graphs) for split, graphs in split_graphs.items()}
    if split_counts != EXPECTED_SPLIT_COUNTS:
        raise ValueError(f"Official Graph split counts changed: {split_counts}")
    train_graphs = split_graphs["train"]
    validation_graphs = split_graphs["validation"]
    test_graphs = split_graphs["test"]
    train_ids = {graph.dataset_id for graph in train_graphs}
    val_ids = {graph.dataset_id for graph in validation_graphs}
    test_ids = {graph.dataset_id for graph in test_graphs}
    if train_ids & val_ids or train_ids & test_ids or val_ids & test_ids:
        raise AssertionError("Official Train/Validation/Test Graph IDs overlap")

    run_dir = _create_run_dir()
    preprocessing = fit_parameters([graph.x for graph in train_graphs])
    fit_node_count = sum(int(graph.x.shape[0]) for graph in train_graphs)
    if preprocessing["fit_row_count"] != fit_node_count:
        raise AssertionError("Preprocessing was not fitted on all nodes from the Train split")
    save_parameters(preprocessing, run_dir / "preprocessing.json")

    train_x, train_y = _supervised_arrays(train_graphs, preprocessing)
    val_x, val_y = _supervised_arrays(validation_graphs, preprocessing)
    if int(train_y.numel()) != _supervised_count(train_graphs):
        raise AssertionError("Training labels do not match label_mask_l1")
    if int(val_y.numel()) != _supervised_count(validation_graphs):
        raise AssertionError("Validation labels do not match label_mask_l1")

    set_seed(SEED)
    model = NodeMLP(**MODEL_CONFIG)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    best_val_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    rows: list[dict[str, Any]] = []
    checkpoint_path = run_dir / "best_model.pt"
    stop_reason = "maximum_epochs_reached"

    for epoch in range(1, EPOCHS + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        train_loss = F.cross_entropy(model(train_x), train_y)
        train_loss.backward()
        optimizer.step()

        measured_train_loss, train_accuracy = _measure(model, train_x, train_y)
        val_loss, val_accuracy = _measure(model, val_x, val_y)
        improved = val_loss < best_val_loss
        rows.append(
            {
                "epoch": epoch,
                "training_loss": measured_train_loss,
                "validation_loss": val_loss,
                "training_accuracy": train_accuracy,
                "validation_accuracy": val_accuracy,
                "validation_loss_improved": improved,
            }
        )
        if improved:
            best_val_loss = val_loss
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_config": MODEL_CONFIG,
                    "optimizer": "Adam",
                    "learning_rate": LEARNING_RATE,
                    "max_epochs": EPOCHS,
                    "selected_epoch": best_epoch,
                    "best_validation_loss": best_val_loss,
                    "random_seed": SEED,
                    "trained_graph_ids": sorted(train_ids),
                    "trained_graph_count": len(train_ids),
                    "supervised_node_count": int(train_y.numel()),
                    "oof_run_id": oof_run_id,
                },
                checkpoint_path,
            )
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= PATIENCE:
                stop_reason = f"early_stopping_patience_{PATIENCE}_exhausted"
                break

    stopped_epoch = rows[-1]["epoch"]
    if best_epoch == 0:
        raise AssertionError("No best checkpoint was selected")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint.get("selected_epoch") != best_epoch:
        raise AssertionError("Saved checkpoint epoch does not match best epoch")
    best_model = NodeMLP(**checkpoint["model_config"])
    best_model.load_state_dict(checkpoint["model_state_dict"])
    best_model.eval()

    val_loss, val_accuracy = _measure(best_model, val_x, val_y)
    if abs(val_loss - best_val_loss) > 1e-7:
        raise AssertionError("Reloaded checkpoint does not reproduce best Validation Loss")
    validation_summary = {
        "selected_epoch": best_epoch,
        "best_validation_loss": val_loss,
        "accuracy": val_accuracy,
        "graph_count": len(validation_graphs),
        "supervised_node_count": int(val_y.numel()),
        "selected_by": "lowest validation cross entropy",
    }
    _write_json(run_dir / "validation_summary.json", validation_summary)

    # Test data are first evaluated only after the validation-selected checkpoint is restored.
    test_x, test_y = _supervised_arrays(test_graphs, preprocessing)
    test_loss, test_accuracy = _measure(best_model, test_x, test_y)
    best_model.eval()
    with torch.no_grad():
        test_logits = best_model(test_x)
    class_rows, confusion_matrix = _class_metrics(test_logits, test_y)
    aggregates = class_rows.pop()
    macro_f1 = aggregates["_macro_f1"]
    weighted_f1 = aggregates["_weighted_f1"]
    test_summary = {
        "selected_epoch": best_epoch,
        "loss": test_loss,
        "accuracy": test_accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "per_class_metrics": class_rows,
        "confusion_matrix": confusion_matrix,
        "graph_count": len(test_graphs),
        "supervised_node_count": int(test_y.numel()),
        "evaluation_count": 1,
        "test_used_for_training_or_selection": False,
    }
    _write_json(run_dir / "test_summary.json", test_summary)

    validation_predictions = _predict_split(
        best_model, validation_graphs, preprocessing, "validation", run_dir / "validation_logits"
    )
    test_predictions = _predict_split(best_model, test_graphs, preprocessing, "test", run_dir / "test_logits")
    _verify_saved_predictions(
        validation_predictions,
        validation_graphs,
        best_model,
        preprocessing,
        run_dir / "validation_logits",
        "validation",
    )
    _verify_saved_predictions(
        test_predictions, test_graphs, best_model, preprocessing, run_dir / "test_logits", "test"
    )
    for predictions in (validation_predictions, test_predictions):
        for record in predictions.values():
            record.pop("_logits")

    history = {
        "training_graph_count": len(train_graphs),
        "supervised_node_count": int(train_y.numel()),
        "epochs": rows,
        "best_epoch": best_epoch,
        "best_validation_loss": best_val_loss,
        "stopped_epoch": stopped_epoch,
        "early_stopping_triggered": stop_reason.startswith("early_stopping"),
        "early_stopping_reason": stop_reason,
        "patience": PATIENCE,
    }
    _write_json(run_dir / "training_history.json", history)
    config = {
        "model": "NodeMLP",
        "model_config": MODEL_CONFIG,
        "optimizer": "Adam",
        "learning_rate": LEARNING_RATE,
        "max_epochs": EPOCHS,
        "early_stopping_patience": PATIENCE,
        "random_seed": SEED,
        "device": "cpu",
        "batching": "one full batch of all label_mask_l1=True Train nodes; one optimizer update per epoch",
        "loss": "CrossEntropyLoss over label_mask_l1=True nodes only",
        "model_selection": "lowest validation loss; Test evaluated once after checkpoint restore",
        "official_split_counts": split_counts,
        "split_supervised_node_counts": {
            split: _supervised_count(graphs) for split, graphs in split_graphs.items()
        },
        "train_preprocessing_fit_graph_count": len(train_graphs),
        "train_preprocessing_fit_node_count": fit_node_count,
        "train_graph_ids": sorted(train_ids),
        "l1_code_to_index": dataset.l1_code_to_index,
        "official_manifest_path": str(SPLIT_MANIFEST),
        "official_manifest_sha256": _sha256(SPLIT_MANIFEST),
        "graph_metadata_path": str(GRAPH_METADATA),
        "graph_metadata_sha256": _sha256(GRAPH_METADATA),
        "oof_run_id": oof_run_id,
        "oof_config_sha256": _sha256(oof_dir / "training_config.json"),
        "validation_labels_used_only_for_checkpoint_selection": True,
        "test_labels_used_for_training_or_selection": False,
        "best_epoch": best_epoch,
        "best_validation_loss": best_val_loss,
        "stopped_epoch": stopped_epoch,
        "early_stopping_reason": stop_reason,
    }
    _write_json(run_dir / "training_config.json", config)
    _write_json(
        run_dir / "prediction_summary.json",
        {
            "status": "complete",
            "selected_epoch": best_epoch,
            "split_graph_counts": split_counts,
            "validation_prediction_count": len(validation_predictions),
            "test_prediction_count": len(test_predictions),
            "all_nodes_predicted": True,
            "logit_shape": "(N,17)",
            "logit_dtype": "float32",
            "softmax_applied": False,
            "validation_graphs": validation_predictions,
            "test_graphs": test_predictions,
        },
    )
    print(
        f"Early-stopped Final MLP complete: epochs={stopped_epoch}, best_epoch={best_epoch}, "
        f"best_val_loss={best_val_loss:.6f}, test_loss={test_loss:.6f}, "
        f"test_accuracy={test_accuracy:.6f}, test_macro_f1={macro_f1:.6f}, "
        f"test_weighted_f1={weighted_f1:.6f}, run={run_dir}"
    )
    return {"run_dir": str(run_dir), "training_history": history, "validation_summary": validation_summary, "test_summary": test_summary}


if __name__ == "__main__":
    run_final_early_stopping()
