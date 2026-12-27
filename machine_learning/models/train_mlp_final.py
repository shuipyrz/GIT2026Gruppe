"""Fit the final NodeMLP on all official train graphs and predict val/test."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from machine_learning.models.mlp_gnn import NodeMLP
from machine_learning.models.mlp_preprocessing import (
    fit_parameters,
    load_parameters,
    save_parameters,
    transform,
)
from machine_learning.models.train_mlp_oof import (
    EPOCHS,
    GRAPH_METADATA,
    LEARNING_RATE,
    MODEL_CONFIG,
    PROJECT_ROOT,
    RUNS_ROOT as OOF_RUNS_ROOT,
    SEED,
    SPLIT_MANIFEST,
    _logit_filename,
    _measure_loss,
    set_seed,
)
from machine_learning.training_data import GraphSample, load_graph_dataset


FINAL_RUNS_ROOT = Path(__file__).resolve().parent / "mlp_final_runs"
DEFAULT_OOF_RUN = OOF_RUNS_ROOT / "run_20261215T180019_739850Z"
EXPECTED_SPLIT_COUNTS = {"train": 88, "validation": 19, "test": 19}


def _sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _create_run_dir() -> Path:
    FINAL_RUNS_ROOT.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%S_%fZ")
    run_dir = FINAL_RUNS_ROOT / run_id
    run_dir.mkdir(exist_ok=False)
    return run_dir


def _supervised_count(graphs: list[GraphSample]) -> int:
    return sum(int(graph.label_mask_l1.sum().item()) for graph in graphs)


def _validate_oof_reference(oof_run_dir: Path) -> tuple[str, dict[str, Any]]:
    config_path = oof_run_dir / "training_config.json"
    summary_path = oof_run_dir / "oof_summary.json"
    fold_manifest_path = oof_run_dir / "fold_manifest.csv"
    if not all(path.is_file() for path in (config_path, summary_path, fold_manifest_path)):
        raise FileNotFoundError(f"OOF reference is incomplete: {oof_run_dir}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    expected_run_id = oof_run_dir.name
    if summary.get("status") != "complete" or summary.get("train_graph_count") != 88:
        raise ValueError(f"OOF run is not complete for all 88 train graphs: {oof_run_dir}")
    if summary.get("predicted_graph_count") != 88 or summary.get("output_file_count") != 88:
        raise ValueError(f"OOF run does not contain 88 graph predictions: {oof_run_dir}")
    if config.get("model") != "NodeMLP" or config.get("gnn_correction_trained") is not False:
        raise ValueError("OOF reference config is not the expected MLP-only run")
    if config.get("official_manifest_sha256") != _sha256(SPLIT_MANIFEST):
        raise ValueError("OOF run was generated against a different official split manifest")
    if config.get("graph_metadata_sha256") != _sha256(GRAPH_METADATA):
        raise ValueError("OOF run was generated against different graph metadata")
    return expected_run_id, config


def _predict_split(
    model: NodeMLP,
    graphs: list[GraphSample],
    parameters: dict[str, Any],
    split: str,
    output_dir: Path,
) -> dict[str, dict[str, Any]]:
    model.eval()
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions: dict[str, dict[str, Any]] = {}
    with torch.no_grad():
        for graph in graphs:
            transformed_x = torch.from_numpy(transform(graph.x, parameters)).to(torch.float32)
            logits = model(transformed_x).detach().cpu().numpy().astype(np.float32, copy=False)
            if logits.shape != (graph.x.shape[0], 17):
                raise AssertionError(f"Logits shape mismatch for {graph.dataset_id}: {logits.shape}")
            if logits.dtype != np.float32 or not np.isfinite(logits).all():
                raise AssertionError(f"Logits are non-finite or not float32 for {graph.dataset_id}")
            filename = _logit_filename(graph.dataset_id)
            np.savez_compressed(
                output_dir / filename,
                dataset_id=np.asarray(graph.dataset_id),
                split=np.asarray(split),
                node_count=np.asarray(graph.x.shape[0], dtype=np.int64),
                logits=logits,
            )
            predictions[graph.dataset_id] = {
                "dataset_id": graph.dataset_id,
                "split": split,
                "node_count": int(graph.x.shape[0]),
                "supervised_node_count": int(graph.label_mask_l1.sum().item()),
                "logits_shape": list(logits.shape),
                "logits_dtype": str(logits.dtype),
                "logits_file": filename,
                "_logits": logits,
            }
    return predictions


def _verify_saved_predictions(
    predictions: dict[str, dict[str, Any]],
    graphs: list[GraphSample],
    model: NodeMLP,
    parameters: dict[str, Any],
    prediction_dir: Path,
    split: str,
) -> None:
    expected_ids = {graph.dataset_id for graph in graphs}
    if set(predictions) != expected_ids or len(predictions) != len(graphs):
        raise AssertionError(f"{split} prediction coverage is incomplete or duplicated")
    if len(list(prediction_dir.glob("graph_*.npz"))) != len(graphs):
        raise AssertionError(f"{split} output file count does not equal graph count")

    model.eval()
    with torch.no_grad():
        for graph in graphs:
            record = predictions[graph.dataset_id]
            path = prediction_dir / record["logits_file"]
            with np.load(path, allow_pickle=False) as archive:
                logits = archive["logits"]
                if str(archive["dataset_id"].item()) != graph.dataset_id:
                    raise AssertionError(f"Saved dataset_id mismatch in {path}")
                if str(archive["split"].item()) != split:
                    raise AssertionError(f"Saved split mismatch in {path}")
                if int(archive["node_count"].item()) != graph.x.shape[0]:
                    raise AssertionError(f"Saved node count mismatch in {path}")
                if logits.shape != (graph.x.shape[0], 17) or logits.dtype != np.float32:
                    raise AssertionError(f"Saved logits shape/dtype mismatch in {path}")
                if not np.isfinite(logits).all():
                    raise AssertionError(f"Saved logits contain NaN/Inf in {path}")
                transformed_x = torch.from_numpy(transform(graph.x, parameters)).to(torch.float32)
                reloaded_logits = model(transformed_x).cpu().numpy().astype(np.float32, copy=False)
                if not np.array_equal(logits, reloaded_logits):
                    raise AssertionError(f"Reloaded prediction differs for {graph.dataset_id}")
                if not np.array_equal(logits, record["_logits"]):
                    raise AssertionError(f"Saved prediction differs from original for {graph.dataset_id}")


def run_final(*, oof_run_dir: Path = DEFAULT_OOF_RUN) -> dict[str, Any]:
    oof_run_dir = oof_run_dir.resolve()
    oof_run_id, oof_config = _validate_oof_reference(oof_run_dir)

    dataset = load_graph_dataset(strict=True)
    expected_mapping = {f"L{i:02d}": i - 1 for i in range(1, 18)}
    if dataset.l1_code_to_index != expected_mapping:
        raise ValueError("Loaded graph data do not use the fixed L01-L17 label mapping")
    split_graphs = {split: dataset.get_split(split) for split in EXPECTED_SPLIT_COUNTS}
    split_counts = {split: len(graphs) for split, graphs in split_graphs.items()}
    if split_counts != EXPECTED_SPLIT_COUNTS:
        raise ValueError(f"Official Graph split counts changed: {split_counts}")
    train_graphs = split_graphs["train"]
    validation_graphs = split_graphs["validation"]
    test_graphs = split_graphs["test"]
    train_ids = {graph.dataset_id for graph in train_graphs}
    validation_ids = {graph.dataset_id for graph in validation_graphs}
    test_ids = {graph.dataset_id for graph in test_graphs}
    if train_ids & validation_ids or train_ids & test_ids or validation_ids & test_ids:
        raise AssertionError("Official Train/Validation/Test Graph IDs overlap")
    if set(oof_config.get("l1_code_to_index", {})) != set(expected_mapping):
        raise ValueError("Referenced OOF run does not use the project's L01-L17 classes")
    for key, expected in (
        ("model_config", MODEL_CONFIG),
        ("optimizer", "Adam"),
        ("learning_rate", LEARNING_RATE),
        ("epochs", EPOCHS),
        ("random_seed", SEED),
    ):
        if oof_config.get(key) != expected:
            raise ValueError(f"Final MLP config differs from OOF config for {key}")

    run_dir = _create_run_dir()
    # Fit the single final preprocessing state on all nodes from the 88 train graphs.
    preprocessing = fit_parameters([graph.x for graph in train_graphs])
    expected_preprocessing_rows = sum(int(graph.x.shape[0]) for graph in train_graphs)
    if preprocessing["fit_row_count"] != expected_preprocessing_rows:
        raise AssertionError("Final preprocessing did not use all nodes from all train graphs")
    save_parameters(preprocessing, run_dir / "preprocessing.json")

    # Supervised optimization data contain only mask=True train nodes.
    transformed_train = [transform(graph.x, preprocessing) for graph in train_graphs]
    supervised_x = [
        torch.from_numpy(x)[graph.label_mask_l1]
        for x, graph in zip(transformed_train, train_graphs)
        if graph.label_mask_l1.any()
    ]
    supervised_y = [
        graph.y_l1[graph.label_mask_l1]
        for graph in train_graphs
        if graph.label_mask_l1.any()
    ]
    if not supervised_x:
        raise ValueError("Official train split contains no supervised L1 nodes")
    train_x = torch.cat(supervised_x, dim=0).to(torch.float32)
    train_y = torch.cat(supervised_y, dim=0).to(torch.long)
    if train_y.numel() != _supervised_count(train_graphs):
        raise AssertionError("Final MLP labels do not match label_mask_l1")
    if int(train_y.min()) < 0 or int(train_y.max()) >= 17:
        raise ValueError("Supervised labels are outside the fixed L01-L17 index range")

    set_seed(SEED)
    model = NodeMLP(**MODEL_CONFIG)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    initial_loss = _measure_loss(model, train_x, train_y)
    epoch_rows: list[dict[str, Any]] = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(train_x), train_y)
        loss.backward()
        optimizer.step()
        epoch_rows.append({"epoch": epoch, "training_loss": _measure_loss(model, train_x, train_y)})

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "model_config": MODEL_CONFIG,
        "optimizer": "Adam",
        "learning_rate": LEARNING_RATE,
        "epochs": EPOCHS,
        "selected_epoch": EPOCHS,
        "random_seed": SEED,
        "trained_graph_ids": sorted(train_ids),
        "trained_graph_count": len(train_ids),
        "supervised_node_count": int(train_y.numel()),
        "oof_run_id": oof_run_id,
    }
    checkpoint_path = run_dir / "model.pt"
    torch.save(checkpoint, checkpoint_path)
    history = {
        "training_graph_ids": sorted(train_ids),
        "training_graph_count": len(train_ids),
        "supervised_node_count": int(train_y.numel()),
        "initial_training_loss": initial_loss,
        "epochs": epoch_rows,
        "final_training_loss": epoch_rows[-1]["training_loss"],
        "early_stopping": False,
        "model_selection": "fixed final epoch 100",
    }
    (run_dir / "training_history.json").write_text(
        json.dumps(history, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    config = {
        "model": "NodeMLP",
        "model_config": MODEL_CONFIG,
        "optimizer": "Adam",
        "learning_rate": LEARNING_RATE,
        "epochs": EPOCHS,
        "random_seed": SEED,
        "device": "cpu",
        "loss": "CrossEntropyLoss over label_mask_l1=True nodes only",
        "early_stopping": False,
        "model_selection": "epoch 100",
        "official_split_counts": split_counts,
        "split_supervised_node_counts": {
            split: _supervised_count(graphs) for split, graphs in split_graphs.items()
        },
        "train_preprocessing_fit_graph_ids": sorted(train_ids),
        "train_preprocessing_fit_graph_count": len(train_ids),
        "train_preprocessing_fit_node_count": expected_preprocessing_rows,
        "mlp_training_graph_ids": sorted(train_ids),
        "mlp_training_graph_count": len(train_ids),
        "mlp_training_supervised_node_count": int(train_y.numel()),
        "l1_code_to_index": dataset.l1_code_to_index,
        "official_manifest_path": str(SPLIT_MANIFEST),
        "official_manifest_sha256": _sha256(SPLIT_MANIFEST),
        "graph_metadata_path": str(GRAPH_METADATA),
        "graph_metadata_sha256": _sha256(GRAPH_METADATA),
        "oof_run_id": oof_run_id,
        "oof_run_path": str(oof_run_dir),
        "oof_config_sha256": _sha256(oof_run_dir / "training_config.json"),
        "oof_summary_sha256": _sha256(oof_run_dir / "oof_summary.json"),
        "oof_logits_used_for_final_mlp_training": False,
        "validation_test_labels_used_for_training_or_selection": False,
        "gnn_correction_trained": False,
    }
    (run_dir / "training_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    # Final MLP logits are independent artifacts; no OOF logits are mixed in.
    val_predictions = _predict_split(
        model, validation_graphs, preprocessing, "validation", run_dir / "validation_logits"
    )
    test_predictions = _predict_split(
        model, test_graphs, preprocessing, "test", run_dir / "test_logits"
    )

    # Reload both persisted components, then require exact prediction reproduction.
    loaded_checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    reloaded_model = NodeMLP(**loaded_checkpoint["model_config"])
    reloaded_model.load_state_dict(loaded_checkpoint["model_state_dict"])
    loaded_preprocessing = load_parameters(run_dir / "preprocessing.json")
    _verify_saved_predictions(
        val_predictions,
        validation_graphs,
        reloaded_model,
        loaded_preprocessing,
        run_dir / "validation_logits",
        "validation",
    )
    _verify_saved_predictions(
        test_predictions,
        test_graphs,
        reloaded_model,
        loaded_preprocessing,
        run_dir / "test_logits",
        "test",
    )

    # Remove in-memory arrays from the persisted summary; files contain raw logits.
    for split_predictions in (val_predictions, test_predictions):
        for record in split_predictions.values():
            record.pop("_logits")
    prediction_summary = {
        "status": "complete",
        "split_graph_counts": split_counts,
        "split_supervised_node_counts": config["split_supervised_node_counts"],
        "validation_prediction_count": len(val_predictions),
        "test_prediction_count": len(test_predictions),
        "all_nodes_predicted": True,
        "logit_shape": "(N,17)",
        "logit_dtype": "float32",
        "softmax_applied": False,
        "reloaded_model_and_preprocessing_match": True,
        "validation_graphs": val_predictions,
        "test_graphs": test_predictions,
    }
    (run_dir / "prediction_summary.json").write_text(
        json.dumps(prediction_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"Final MLP complete: train_graphs={len(train_graphs)}, "
        f"supervised_nodes={int(train_y.numel())}, "
        f"validation_graphs={len(validation_graphs)}, test_graphs={len(test_graphs)}, "
        f"loss={initial_loss:.6f}->{epoch_rows[-1]['training_loss']:.6f}, run={run_dir}"
    )
    return {
        "run_dir": str(run_dir),
        "training_history": history,
        "prediction_summary": prediction_summary,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oof-run", type=Path, default=DEFAULT_OOF_RUN)
    args = parser.parse_args(argv)
    run_final(oof_run_dir=args.oof_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
