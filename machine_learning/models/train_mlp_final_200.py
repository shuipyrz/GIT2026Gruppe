"""Run the existing Final NodeMLP procedure with a 200-epoch maximum."""

from __future__ import annotations

import json

import torch
import torch.nn.functional as F

from machine_learning.models import train_mlp_final_early_stopping as shared


MAX_EPOCHS = 200


def run_final_200() -> dict:
    oof_dir = shared.Path(__file__).resolve().parent / "mlp_oof_runs" / "run_20261215T180019_739850Z"
    oof_run_id, oof_config = shared._validate_oof_reference(oof_dir)
    for key, expected in (
        ("model_config", shared.MODEL_CONFIG),
        ("optimizer", "Adam"),
        ("learning_rate", shared.LEARNING_RATE),
        ("random_seed", shared.SEED),
    ):
        if oof_config.get(key) != expected:
            raise ValueError(f"Existing MLP configuration mismatch for {key}")

    dataset = shared.load_graph_dataset(strict=True)
    expected_mapping = {f"L{i:02d}": i - 1 for i in range(1, 18)}
    if dataset.l1_code_to_index != expected_mapping:
        raise ValueError("Loaded graph data do not use the fixed L01-L17 mapping")
    split_graphs = {split: dataset.get_split(split) for split in shared.EXPECTED_SPLIT_COUNTS}
    split_counts = {split: len(graphs) for split, graphs in split_graphs.items()}
    if split_counts != shared.EXPECTED_SPLIT_COUNTS:
        raise ValueError(f"Official Graph split counts changed: {split_counts}")
    train_graphs = split_graphs["train"]
    validation_graphs = split_graphs["validation"]
    test_graphs = split_graphs["test"]
    train_ids = {g.dataset_id for g in train_graphs}
    val_ids = {g.dataset_id for g in validation_graphs}
    test_ids = {g.dataset_id for g in test_graphs}
    if train_ids & val_ids or train_ids & test_ids or val_ids & test_ids:
        raise AssertionError("Official split Graph IDs overlap")

    run_dir = shared._create_run_dir()
    preprocessing = shared.fit_parameters([g.x for g in train_graphs])
    fit_node_count = sum(int(g.x.shape[0]) for g in train_graphs)
    if preprocessing["fit_row_count"] != fit_node_count:
        raise AssertionError("Preprocessing fit did not use all Train nodes")
    shared.save_parameters(preprocessing, run_dir / "preprocessing.json")
    train_x, train_y = shared._supervised_arrays(train_graphs, preprocessing)
    val_x, val_y = shared._supervised_arrays(validation_graphs, preprocessing)
    if train_y.numel() != shared._supervised_count(train_graphs):
        raise AssertionError("Train labels do not match label_mask_l1")
    if val_y.numel() != shared._supervised_count(validation_graphs):
        raise AssertionError("Validation labels do not match label_mask_l1")

    shared.set_seed(shared.SEED)
    model = shared.NodeMLP(**shared.MODEL_CONFIG)
    optimizer = torch.optim.Adam(model.parameters(), lr=shared.LEARNING_RATE)
    best_val_loss = float("inf")
    best_epoch = 0
    stale_epochs = 0
    rows = []
    checkpoint_path = run_dir / "best_model.pt"
    stop_reason = "maximum_epochs_reached"

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(train_x), train_y)
        loss.backward()
        optimizer.step()

        train_loss, train_accuracy = shared._measure(model, train_x, train_y)
        val_loss, val_accuracy = shared._measure(model, val_x, val_y)
        improved = val_loss < best_val_loss
        rows.append(
            {
                "epoch": epoch,
                "training_loss": train_loss,
                "validation_loss": val_loss,
                "training_accuracy": train_accuracy,
                "validation_accuracy": val_accuracy,
                "validation_loss_improved": improved,
            }
        )
        if improved:
            best_val_loss = val_loss
            best_epoch = epoch
            stale_epochs = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_config": shared.MODEL_CONFIG,
                    "optimizer": "Adam",
                    "learning_rate": shared.LEARNING_RATE,
                    "max_epochs": MAX_EPOCHS,
                    "selected_epoch": best_epoch,
                    "best_validation_loss": best_val_loss,
                    "random_seed": shared.SEED,
                    "trained_graph_ids": sorted(train_ids),
                    "trained_graph_count": len(train_ids),
                    "supervised_node_count": int(train_y.numel()),
                    "oof_run_id": oof_run_id,
                },
                checkpoint_path,
            )
        else:
            stale_epochs += 1
            if stale_epochs >= shared.PATIENCE:
                stop_reason = f"early_stopping_patience_{shared.PATIENCE}_exhausted"
                break

    stopped_epoch = rows[-1]["epoch"]
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint.get("selected_epoch") != best_epoch:
        raise AssertionError("Best checkpoint epoch mismatch")
    best_model = shared.NodeMLP(**checkpoint["model_config"])
    best_model.load_state_dict(checkpoint["model_state_dict"])
    best_model.eval()
    val_loss, val_accuracy = shared._measure(best_model, val_x, val_y)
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
    shared._write_json(run_dir / "validation_summary.json", validation_summary)

    # Test labels are first used after the best validation checkpoint is restored.
    test_x, test_y = shared._supervised_arrays(test_graphs, preprocessing)
    test_loss, test_accuracy = shared._measure(best_model, test_x, test_y)
    with torch.no_grad():
        test_logits = best_model(test_x)
    class_rows, confusion_matrix = shared._class_metrics(test_logits, test_y)
    aggregates = class_rows.pop()
    test_summary = {
        "selected_epoch": best_epoch,
        "loss": test_loss,
        "accuracy": test_accuracy,
        "macro_f1": aggregates["_macro_f1"],
        "weighted_f1": aggregates["_weighted_f1"],
        "per_class_metrics": class_rows,
        "confusion_matrix": confusion_matrix,
        "graph_count": len(test_graphs),
        "supervised_node_count": int(test_y.numel()),
        "evaluation_count": 1,
        "test_used_for_training_or_selection": False,
    }
    shared._write_json(run_dir / "test_summary.json", test_summary)

    val_predictions = shared._predict_split(
        best_model, validation_graphs, preprocessing, "validation", run_dir / "validation_logits"
    )
    test_predictions = shared._predict_split(
        best_model, test_graphs, preprocessing, "test", run_dir / "test_logits"
    )
    shared._verify_saved_predictions(
        val_predictions, validation_graphs, best_model, preprocessing,
        run_dir / "validation_logits", "validation"
    )
    shared._verify_saved_predictions(
        test_predictions, test_graphs, best_model, preprocessing,
        run_dir / "test_logits", "test"
    )
    for predictions in (val_predictions, test_predictions):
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
        "patience": shared.PATIENCE,
    }
    shared._write_json(run_dir / "training_history.json", history)
    config = {
        "model": "NodeMLP",
        "model_config": shared.MODEL_CONFIG,
        "optimizer": "Adam",
        "learning_rate": shared.LEARNING_RATE,
        "max_epochs": MAX_EPOCHS,
        "early_stopping_patience": shared.PATIENCE,
        "random_seed": shared.SEED,
        "device": "cpu",
        "batching": "one full batch of all label_mask_l1=True Train nodes; one optimizer update per epoch",
        "loss": "CrossEntropyLoss over label_mask_l1=True nodes only",
        "model_selection": "lowest validation loss; Test evaluated once after checkpoint restore",
        "official_split_counts": split_counts,
        "split_supervised_node_counts": {
            split: shared._supervised_count(graphs) for split, graphs in split_graphs.items()
        },
        "train_preprocessing_fit_graph_count": len(train_graphs),
        "train_preprocessing_fit_node_count": fit_node_count,
        "train_graph_ids": sorted(train_ids),
        "l1_code_to_index": dataset.l1_code_to_index,
        "official_manifest_path": str(shared.SPLIT_MANIFEST),
        "official_manifest_sha256": shared._sha256(shared.SPLIT_MANIFEST),
        "graph_metadata_path": str(shared.GRAPH_METADATA),
        "graph_metadata_sha256": shared._sha256(shared.GRAPH_METADATA),
        "oof_run_id": oof_run_id,
        "oof_config_sha256": shared._sha256(oof_dir / "training_config.json"),
        "validation_labels_used_only_for_checkpoint_selection": True,
        "test_labels_used_for_training_or_selection": False,
        "best_epoch": best_epoch,
        "best_validation_loss": best_val_loss,
        "stopped_epoch": stopped_epoch,
        "early_stopping_reason": stop_reason,
    }
    shared._write_json(run_dir / "training_config.json", config)
    shared._write_json(
        run_dir / "prediction_summary.json",
        {
            "status": "complete",
            "selected_epoch": best_epoch,
            "split_graph_counts": split_counts,
            "validation_prediction_count": len(val_predictions),
            "test_prediction_count": len(test_predictions),
            "all_nodes_predicted": True,
            "logit_shape": "(N,17)",
            "logit_dtype": "float32",
            "softmax_applied": False,
            "validation_graphs": val_predictions,
            "test_graphs": test_predictions,
        },
    )
    print(
        f"200-epoch Final MLP complete: epochs={stopped_epoch}, best_epoch={best_epoch}, "
        f"best_val_loss={best_val_loss:.6f}, early_stop={history['early_stopping_triggered']}, "
        f"test_loss={test_loss:.6f}, test_accuracy={test_accuracy:.6f}, "
        f"test_macro_f1={test_summary['macro_f1']:.6f}, "
        f"test_weighted_f1={test_summary['weighted_f1']:.6f}, run={run_dir}"
    )
    return {"run_dir": str(run_dir), "training_history": history, "test_summary": test_summary}


if __name__ == "__main__":
    run_final_200()
