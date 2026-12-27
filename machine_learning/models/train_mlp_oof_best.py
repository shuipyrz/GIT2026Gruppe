"""Generate grouped OOF logits using fold-local validation-selected NodeMLPs."""

from __future__ import annotations

import csv
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from machine_learning.models import train_mlp_oof as base
from machine_learning.models.mlp_gnn import NodeMLP
from machine_learning.models.mlp_preprocessing import fit_parameters, save_parameters, transform
from machine_learning.training_data import GraphSample, load_graph_dataset


MAX_EPOCHS = 400
PATIENCE = 30
FINAL_MLP_RUN_ID = "run_20261215T222744_636187Z"


def _arrays(graphs: list[GraphSample], parameters: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
    xs: list[torch.Tensor] = []
    ys: list[torch.Tensor] = []
    for graph in graphs:
        mask = graph.label_mask_l1
        if mask.any():
            x = torch.from_numpy(transform(graph.x, parameters)).to(torch.float32)
            xs.append(x[mask])
            ys.append(graph.y_l1[mask].to(torch.long))
    if not xs:
        raise ValueError("Training or Validation set has no supervised nodes")
    x_all, y_all = torch.cat(xs), torch.cat(ys)
    if x_all.shape[1] != 412 or int(y_all.min()) < 0 or int(y_all.max()) >= 17:
        raise ValueError("Invalid MLP training arrays or non-L01-L17 labels")
    return x_all, y_all


def _metrics(model: NodeMLP, x: torch.Tensor, y: torch.Tensor) -> tuple[float, float]:
    model.eval()
    with torch.no_grad():
        logits = model(x)
        return (
            float(F.cross_entropy(logits, y).item()),
            float((logits.argmax(dim=1) == y).sum().item() / y.numel()),
        )


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = ["epoch", "training_loss", "training_accuracy", "validation_loss", "validation_accuracy", "is_best"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run_oof_best() -> dict[str, Any]:
    # Do not recreate or rewrite the fixed canonical split assignment.
    canonical = base.CANONICAL_FOLD_MANIFEST
    previous_oof = base.RUNS_ROOT / "run_20261215T180019_739850Z"
    previous_manifest = previous_oof / "fold_manifest.csv"
    if not canonical.is_file() or not previous_manifest.is_file():
        raise FileNotFoundError("The fixed canonical and original OOF fold manifests must both exist")
    if base._sha256(canonical) != base._sha256(previous_manifest):
        raise ValueError("Canonical fold manifest differs from the original fixed OOF assignment")

    final_mlp_dir = base.RUNS_ROOT.parent / "mlp_final_runs" / FINAL_MLP_RUN_ID
    final_config_path = final_mlp_dir / "training_config.json"
    final_summary_path = final_mlp_dir / "prediction_summary.json"
    final_checkpoint_path = final_mlp_dir / "best_model.pt"
    if not all(p.is_file() for p in (final_config_path, final_summary_path, final_checkpoint_path)):
        raise FileNotFoundError(f"Final MLP 247 run is incomplete: {final_mlp_dir}")
    final_config = json.loads(final_config_path.read_text(encoding="utf-8"))
    final_summary = json.loads(final_summary_path.read_text(encoding="utf-8"))
    final_checkpoint = torch.load(final_checkpoint_path, map_location="cpu", weights_only=True)
    if final_config.get("best_epoch") != 247 or final_checkpoint.get("selected_epoch") != 247:
        raise ValueError("Final MLP source is not the selected epoch 247 checkpoint")
    if final_config.get("official_manifest_sha256") != base._sha256(base.SPLIT_MANIFEST):
        raise ValueError("Final MLP source has a different official split manifest")
    if final_config.get("graph_metadata_sha256") != base._sha256(base.GRAPH_METADATA):
        raise ValueError("Final MLP source has different graph metadata")
    if final_summary.get("status") != "complete" or len(final_summary.get("validation_graphs", {})) != 19 or len(final_summary.get("test_graphs", {})) != 19:
        raise ValueError("Final MLP source does not contain all validation and test logits")

    dataset = load_graph_dataset(strict=True)
    expected_mapping = {f"L{i:02d}": i - 1 for i in range(1, 18)}
    if dataset.l1_code_to_index != expected_mapping:
        raise ValueError("Dataset does not use the fixed L01-L17 mapping")
    train_graphs = dataset.get_split("train")
    validation_graphs = dataset.get_split("validation")
    train_rows = base._read_official_train_rows()
    train_ids = {graph.dataset_id for graph in train_graphs}
    if len(train_graphs) != 88 or train_ids != {row["dataset_id"] for row in train_rows}:
        raise ValueError("Loaded Train Graphs differ from the official 88-Graph split")
    if len(validation_graphs) != 19:
        raise ValueError("Expected the full official 19-Graph Validation split")
    validation_ids = {graph.dataset_id for graph in validation_graphs}
    if set(final_summary["validation_graphs"]) != validation_ids:
        raise ValueError("Final MLP Validation logits IDs differ from the official split")

    fold_rows = base._load_or_create_fold_manifest(train_rows, canonical)
    if base._sha256(canonical) != base._sha256(previous_manifest):
        raise ValueError("Fixed fold manifest changed during validation")
    if len(fold_rows) != 88 or {r["fold_id"] for r in fold_rows} != {0, 1, 2}:
        raise ValueError("Fixed OOF manifest must assign all 88 graphs to folds 0, 1, and 2")
    groups_by_fold: dict[str, set[int]] = {}
    for row in fold_rows:
        groups_by_fold.setdefault(row["effective_group_key"], set()).add(int(row["fold_id"]))
    if any(len(folds) != 1 for folds in groups_by_fold.values()):
        raise ValueError("Fixed OOF manifest splits a group/series across folds")

    run_dir = base._create_run_dir()
    shutil.copy2(canonical, run_dir / "fold_manifest.csv")
    (run_dir / "oof_logits").mkdir()
    if base._sha256(run_dir / "fold_manifest.csv") != base._sha256(canonical):
        raise AssertionError("Per-run fold manifest copy differs from the fixed source")
    manifest_json = {
        "source_manifest_path": str(canonical),
        "source_manifest_sha256": base._sha256(canonical),
        "fold_manifest_sha256": base._sha256(run_dir / "fold_manifest.csv"),
        "group_key_rule": "series_group_id if non-empty, otherwise group_id",
        "rows": fold_rows,
    }
    _write_json(run_dir / "fold_manifest.json", manifest_json)

    fold_rows_by_id = {row["dataset_id"]: row for row in fold_rows}
    graph_by_id = {graph.dataset_id: graph for graph in train_graphs}
    by_fold = {fold: [r for r in fold_rows if int(r["fold_id"]) == fold] for fold in range(3)}
    split_counts = {"train": 88, "validation": 19, "test": 19}
    run_config = {
        "model": "NodeMLP",
        "model_config": base.MODEL_CONFIG,
        "optimizer": "Adam",
        "learning_rate": base.LEARNING_RATE,
        "max_epochs": MAX_EPOCHS,
        "early_stopping_patience": PATIENCE,
        "monitor": "Validation Loss on the full official Validation split",
        "random_seed": base.SEED,
        "device": "cpu",
        "loss": "CrossEntropyLoss over label_mask_l1=True nodes only",
        "fold_count": 3,
        "fold_manifest_path": str(run_dir / "fold_manifest.csv"),
        "fold_manifest_sha256": base._sha256(run_dir / "fold_manifest.csv"),
        "group_key_rule": "series_group_id if non-empty, otherwise group_id",
        "preprocessing_fit_scope": "all nodes, including unlabeled nodes, in the two fit folds only",
        "official_split_counts": split_counts,
        "train_supervised_node_count": base._supervised_count(train_graphs),
        "validation_supervised_node_count": base._supervised_count(validation_graphs),
        "l1_code_to_index": dataset.l1_code_to_index,
        "official_manifest_sha256": base._sha256(base.SPLIT_MANIFEST),
        "graph_metadata_sha256": base._sha256(base.GRAPH_METADATA),
        "validation_used_for_checkpoint_selection_only": True,
        "test_used": False,
        "final_mlp_run_id": FINAL_MLP_RUN_ID,
        "final_mlp_checkpoint_epoch": 247,
        "final_mlp_config_sha256": base._sha256(final_config_path),
        "final_mlp_prediction_summary_sha256": base._sha256(final_summary_path),
        "gnn_correction_trained": False,
    }
    _write_json(run_dir / "training_config.json", run_config)

    # Match the original OOF seed semantics: one seeded stream, independent model initialization per fold.
    base.set_seed(base.SEED)
    histories: list[dict[str, Any]] = []
    fold_comparison: list[dict[str, Any]] = []
    fold_summary_rows: list[dict[str, Any]] = []
    coverage: dict[str, list[int]] = {did: [] for did in train_ids}
    graph_predictions: dict[str, dict[str, Any]] = {}
    fold_audits: list[dict[str, Any]] = []

    for fold_id in range(3):
        held_rows = by_fold[fold_id]
        held_ids = {row["dataset_id"] for row in held_rows}
        fit_ids = train_ids - held_ids
        fit_graphs = [graph_by_id[did] for did in sorted(fit_ids)]
        held_graphs = [graph_by_id[row["dataset_id"]] for row in held_rows]
        fit_groups = {fold_rows_by_id[did]["effective_group_key"] for did in fit_ids}
        held_groups = {row["effective_group_key"] for row in held_rows}
        if not fit_ids or fit_ids & held_ids or fit_groups & held_groups:
            raise AssertionError(f"Fold {fold_id} has invalid fit/held Graph or group overlap")

        parameters = fit_parameters([graph.x for graph in fit_graphs])
        fit_node_count = sum(int(graph.x.shape[0]) for graph in fit_graphs)
        if parameters["fit_row_count"] != fit_node_count:
            raise AssertionError(f"Fold {fold_id} preprocessing rows differ from its fit Graphs")
        fit_x, fit_y = _arrays(fit_graphs, parameters)
        validation_x, validation_y = _arrays(validation_graphs, parameters)
        fold_dir = run_dir / f"fold_{fold_id}"
        fold_dir.mkdir()
        save_parameters(parameters, fold_dir / "preprocessing.json")
        preproc_sha256 = base._sha256(fold_dir / "preprocessing.json")

        fold_config = {
            "fold_id": fold_id,
            "model": "NodeMLP",
            "model_config": base.MODEL_CONFIG,
            "optimizer": "Adam",
            "learning_rate": base.LEARNING_RATE,
            "max_epochs": MAX_EPOCHS,
            "early_stopping_patience": PATIENCE,
            "random_seed": base.SEED,
            "loss": "CrossEntropyLoss over label_mask_l1=True fit nodes",
            "fit_graph_ids": sorted(fit_ids),
            "held_out_graph_ids": [row["dataset_id"] for row in held_rows],
            "fit_group_keys": sorted(fit_groups),
            "held_out_group_keys": sorted(held_groups),
            "fit_graph_count": len(fit_graphs),
            "held_out_graph_count": len(held_graphs),
            "fit_supervised_node_count": int(fit_y.numel()),
            "preprocessing_fit_node_count": fit_node_count,
            "preprocessing_sha256": preproc_sha256,
            "validation_graph_ids_used_for_selection": sorted(validation_ids),
            "validation_used_for_gradient_update": False,
            "held_out_graphs_used_for_selection": False,
            "test_used": False,
        }
        _write_json(fold_dir / "training_config.json", fold_config)

        model = NodeMLP(**base.MODEL_CONFIG)
        optimizer = torch.optim.Adam(model.parameters(), lr=base.LEARNING_RATE)
        best_val_loss = float("inf")
        best_epoch = 0
        stale_epochs = 0
        epoch_rows: list[dict[str, Any]] = []
        checkpoint_path = fold_dir / "best_model.pt"
        stop_reason = "maximum_epochs_reached"
        for epoch in range(1, MAX_EPOCHS + 1):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            train_loss = F.cross_entropy(model(fit_x), fit_y)
            train_loss.backward()
            optimizer.step()

            train_loss_value, train_accuracy = _metrics(model, fit_x, fit_y)
            val_loss, val_accuracy = _metrics(model, validation_x, validation_y)
            improved = val_loss < best_val_loss
            epoch_rows.append(
                {
                    "epoch": epoch,
                    "training_loss": train_loss_value,
                    "training_accuracy": train_accuracy,
                    "validation_loss": val_loss,
                    "validation_accuracy": val_accuracy,
                    "is_best": improved,
                }
            )
            if improved:
                best_val_loss = val_loss
                best_epoch = epoch
                stale_epochs = 0
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "model_config": base.MODEL_CONFIG,
                        "fold_id": fold_id,
                        "epoch": epoch,
                        "selected_epoch": epoch,
                        "validation_loss": best_val_loss,
                        "optimizer": "Adam",
                        "learning_rate": base.LEARNING_RATE,
                        "random_seed": base.SEED,
                        "trained_graph_ids": sorted(fit_ids),
                        "held_out_graph_ids": sorted(held_ids),
                        "trained_group_keys": sorted(fit_groups),
                        "held_out_group_keys": sorted(held_groups),
                        "preprocessing_sha256": preproc_sha256,
                    },
                    checkpoint_path,
                )
            else:
                stale_epochs += 1
                if stale_epochs >= PATIENCE:
                    stop_reason = f"early_stopping_patience_{PATIENCE}_exhausted"
                    break

        stopped_epoch = epoch_rows[-1]["epoch"]
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if checkpoint.get("selected_epoch") != best_epoch:
            raise AssertionError(f"Fold {fold_id} checkpoint epoch mismatch")
        best_model = NodeMLP(**checkpoint["model_config"])
        best_model.load_state_dict(checkpoint["model_state_dict"])
        best_model.eval()
        selected_val_loss, selected_val_accuracy = _metrics(best_model, validation_x, validation_y)
        if abs(selected_val_loss - best_val_loss) > 1e-7:
            raise AssertionError(f"Fold {fold_id} checkpoint does not reproduce selected Validation Loss")
        _write_csv(fold_dir / "training_history.csv", epoch_rows)
        val_summary = {
            "fold_id": fold_id,
            "selected_epoch": best_epoch,
            "best_validation_loss": selected_val_loss,
            "validation_accuracy": selected_val_accuracy,
            "validation_graph_count": len(validation_graphs),
            "validation_supervised_node_count": int(validation_y.numel()),
            "selected_by": "lowest official Validation Loss",
            "stopped_epoch": stopped_epoch,
            "early_stopping_triggered": stop_reason.startswith("early_stopping"),
            "early_stopping_reason": stop_reason,
        }
        _write_json(fold_dir / "validation_summary.json", val_summary)

        held_records: dict[str, Any] = {}
        with torch.no_grad():
            for graph in held_graphs:
                held_x_np = transform(graph.x, parameters)
                held_x = torch.from_numpy(held_x_np).to(torch.float32)
                logits = best_model(held_x).cpu().numpy().astype(np.float32, copy=False)
                if logits.shape != (graph.x.shape[0], 17) or not np.isfinite(logits).all():
                    raise AssertionError(f"Fold {fold_id}: invalid OOF logits for {graph.dataset_id}")
                filename = base._logit_filename(graph.dataset_id)
                np.savez_compressed(
                    run_dir / "oof_logits" / filename,
                    dataset_id=np.asarray(graph.dataset_id),
                    fold_id=np.asarray(fold_id, dtype=np.int64),
                    node_count=np.asarray(graph.x.shape[0], dtype=np.int64),
                    logits=logits,
                )
                held_records[graph.dataset_id] = {
                    "fold_id": fold_id,
                    "node_count": int(graph.x.shape[0]),
                    "logits_shape": list(logits.shape),
                    "logits_dtype": str(logits.dtype),
                    "logits_file": filename,
                }
                coverage[graph.dataset_id].append(fold_id)
                graph_predictions[graph.dataset_id] = held_records[graph.dataset_id]

        fit_class_counts = base._class_counts(fit_graphs)
        held_class_counts = base._class_counts(held_graphs)
        fold_comparison.append(
            {
                "fold_id": fold_id,
                "training_graphs": len(fit_graphs),
                "held_out_graphs": len(held_graphs),
                "training_groups": len(fit_groups),
                "held_out_groups": len(held_groups),
                "best_epoch": best_epoch,
                "best_validation_loss": best_val_loss,
                "stopped_epoch": stopped_epoch,
                "early_stopping_reason": stop_reason,
            }
        )
        fold_summary_rows.append(
            {
                "fold_id": fold_id,
                "fit_graph_count": len(fit_graphs),
                "held_graph_count": len(held_graphs),
                "fit_group_count": len(fit_groups),
                "held_group_count": len(held_groups),
                "fit_supervised_node_count": int(fit_y.numel()),
                "held_supervised_node_count": base._supervised_count(held_graphs),
                "fit_l1_node_counts": fit_class_counts,
                "held_l1_node_counts": held_class_counts,
                "fit_graph_ids": sorted(fit_ids),
                "held_graph_ids": sorted(held_ids),
                "fit_group_keys": sorted(fit_groups),
                "held_group_keys": sorted(held_groups),
                "group_intersection": sorted(fit_groups & held_groups),
                "best_epoch": best_epoch,
                "best_validation_loss": best_val_loss,
                "preprocessing_fit_node_count": fit_node_count,
                "preprocessing_sha256": preproc_sha256,
                "oof_prediction_count": len(held_records),
            }
        )
        histories.append(
            {
                "fold_id": fold_id,
                "best_epoch": best_epoch,
                "best_validation_loss": best_val_loss,
                "stopped_epoch": stopped_epoch,
                "early_stopping_reason": stop_reason,
                "epoch_count": len(epoch_rows),
                "initial_training_loss": epoch_rows[0]["training_loss"],
                "final_training_loss": epoch_rows[-1]["training_loss"],
            }
        )
        print(
            f"OOF Fold {fold_id}: best_epoch={best_epoch}, validation_loss={best_val_loss:.6f}, "
            f"stopped_epoch={stopped_epoch}, held_graphs={len(held_records)}"
        )

    missing = sorted(did for did, folds in coverage.items() if not folds)
    duplicates = {did: folds for did, folds in coverage.items() if len(folds) != 1}
    if missing or duplicates or set(graph_predictions) != train_ids:
        raise AssertionError(f"OOF prediction coverage failure: missing={missing}, invalid={duplicates}")
    if len(list((run_dir / "oof_logits").glob("graph_*.npz"))) != 88:
        raise AssertionError("OOF output directory does not contain exactly 88 graph logits")

    for did, record in graph_predictions.items():
        fold_id = int(record["fold_id"])
        checkpoint = torch.load(run_dir / f"fold_{fold_id}" / "best_model.pt", map_location="cpu", weights_only=True)
        row = fold_rows_by_id[did]
        if did in checkpoint["trained_graph_ids"] or did not in checkpoint["held_out_graph_ids"]:
            raise AssertionError(f"OOF checkpoint did not hold out {did}")
        if row["effective_group_key"] in checkpoint["trained_group_keys"]:
            raise AssertionError(f"OOF checkpoint trained on held group {row['effective_group_key']}")
        if record["logits_shape"] != [graph_by_id[did].x.shape[0], 17] or record["logits_dtype"] != "float32":
            raise AssertionError(f"OOF record shape/dtype invalid for {did}")

    comparison = {
        "class_order": [f"L{i:02d}" for i in range(1, 18)],
        "folds": fold_comparison,
    }
    _write_json(run_dir / "fold_comparison.json", comparison)
    _write_json(
        run_dir / "fold_summary.json",
        {"fold_count": 3, "folds": fold_summary_rows, "class_order": comparison["class_order"]},
    )
    oof_summary = {
        "status": "complete",
        "train_graph_count": 88,
        "predicted_graph_count": len(graph_predictions),
        "missing_graph_ids": missing,
        "duplicate_predictions": duplicates,
        "prediction_count_per_graph": {did: len(folds) for did, folds in coverage.items()},
        "supervised_node_count": base._supervised_count(train_graphs),
        "output_file_count": len(list((run_dir / "oof_logits").glob("graph_*.npz"))),
        "logit_shape_per_graph": "(N,17)",
        "logit_dtype": "float32",
        "graph_predictions": graph_predictions,
        "folds": histories,
    }
    _write_json(run_dir / "oof_summary.json", oof_summary)
    audit = {
        "status": "passed",
        "official_train_graph_count": len(train_graphs),
        "official_validation_graph_count": len(validation_graphs),
        "official_test_graph_count": 19,
        "official_manifest_sha256": base._sha256(base.SPLIT_MANIFEST),
        "canonical_fold_manifest_sha256": base._sha256(canonical),
        "copied_fold_manifest_sha256": base._sha256(run_dir / "fold_manifest.csv"),
        "all_88_train_graphs_predicted_once": True,
        "group_series_never_split": True,
        "each_fold_fit_and_held_groups_disjoint": True,
        "fold_local_preprocessing_only": True,
        "validation_used_only_for_checkpoint_selection": True,
        "test_used": False,
        "per_fold": [
            {
                "fold_id": row["fold_id"],
                "fit_graph_count": row["fit_graph_count"],
                "held_graph_count": row["held_graph_count"],
                "fit_preprocessing_rows": row["preprocessing_fit_node_count"],
                "preprocessing_sha256": row["preprocessing_sha256"],
                "group_intersection": row["group_intersection"],
                "best_epoch": row["best_epoch"],
            }
            for row in fold_summary_rows
        ],
        "final_mlp_run_id": FINAL_MLP_RUN_ID,
        "final_mlp_best_epoch": 247,
        "final_mlp_config_sha256": base._sha256(final_config_path),
        "final_mlp_prediction_summary_sha256": base._sha256(final_summary_path),
    }
    _write_json(run_dir / "input_data_audit.json", audit)
    print(f"Grouped OOF best-checkpoint generation complete: 88/88 graphs; run={run_dir}")
    return {"run_dir": str(run_dir), "fold_comparison": comparison, "oof_summary": oof_summary}


if __name__ == "__main__":
    run_oof_best()
