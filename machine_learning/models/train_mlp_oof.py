"""Train three series-grouped OOF NodeMLPs on the official train graphs only."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import GroupKFold

from machine_learning.models.mlp_gnn import NodeMLP
from machine_learning.models.mlp_preprocessing import fit_parameters, save_parameters, transform
from machine_learning.training_data import GraphSample, load_graph_dataset
from machine_learning.models.train_pure_gnn import _sha256, set_seed


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUNS_ROOT = Path(__file__).resolve().parent / "mlp_oof_runs"
SPLIT_MANIFEST = PROJECT_ROOT / "machine_learning/graph_split_analysis/graph_split_manifest.csv"
GRAPH_METADATA = PROJECT_ROOT / "machine_learning/graph_assembly/output_v2/graph_metadata.json"
CANONICAL_FOLD_MANIFEST = RUNS_ROOT / "fold_manifest_3fold.csv"
NUM_FOLDS = 3
SEED = 20261215
EPOCHS = 100
LEARNING_RATE = 1e-3
MODEL_CONFIG = {"input_dim": 412, "hidden_dim": 64, "num_classes": 17}
FOLD_MANIFEST_FIELDS = [
    "dataset_id",
    "dataset_name",
    "split",
    "group_id",
    "series_group_id",
    "effective_group_key",
    "fold_id",
]


def _read_official_train_rows(path: Path = SPLIT_MANIFEST) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    required = {"dataset_id", "dataset_name", "split", "group_id", "series_group_id"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"Official split manifest is missing columns: {sorted(required)}")
    train_rows = [row for row in rows if row["split"] == "train"]
    ids = [row["dataset_id"].strip() for row in train_rows]
    if len(train_rows) != 88 or len(set(ids)) != 88:
        raise ValueError(f"Expected 88 unique official train graphs, found {len(set(ids))}")
    for row in train_rows:
        row["dataset_id"] = row["dataset_id"].strip()
        row["dataset_name"] = row["dataset_name"].strip()
        row["group_id"] = row["group_id"].strip()
        row["series_group_id"] = row["series_group_id"].strip()
        key = row["series_group_id"] or row["group_id"]
        if not key:
            raise ValueError(f"Train graph {row['dataset_id']} has no effective group key")
        row["effective_group_key"] = key
    return train_rows


def _write_fold_manifest(path: Path, rows: list[dict[str, Any]], *, exclusive: bool) -> None:
    mode = "x" if exclusive else "w"
    with path.open(mode, encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FOLD_MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _make_fold_manifest(train_rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    groups = np.asarray([row["effective_group_key"] for row in train_rows], dtype=object)
    dummy_x = np.zeros((len(train_rows), 1), dtype=np.float32)
    fold_by_id: dict[str, int] = {}
    splitter = GroupKFold(n_splits=NUM_FOLDS)
    for fold_id, (_, held_indices) in enumerate(splitter.split(dummy_x, groups=groups)):
        for index in held_indices.tolist():
            dataset_id = train_rows[index]["dataset_id"]
            if dataset_id in fold_by_id:
                raise AssertionError(f"Graph assigned to multiple folds: {dataset_id}")
            fold_by_id[dataset_id] = fold_id
    if set(fold_by_id) != {row["dataset_id"] for row in train_rows}:
        raise AssertionError("GroupKFold did not assign every official train graph")
    return [
        {**{field: row[field] for field in FOLD_MANIFEST_FIELDS if field != "fold_id"},
         "fold_id": fold_by_id[row["dataset_id"]]}
        for row in train_rows
    ]


def _load_or_create_fold_manifest(
    train_rows: list[dict[str, str]], path: Path = CANONICAL_FOLD_MANIFEST
) -> list[dict[str, Any]]:
    path.parent.mkdir(parents=True, exist_ok=True)
    current_by_id = {row["dataset_id"]: row for row in train_rows}
    if not path.exists():
        rows = _make_fold_manifest(train_rows)
        try:
            _write_fold_manifest(path, rows, exclusive=True)
            return rows
        except FileExistsError:
            # Another process created the canonical manifest; validate and reuse it.
            pass

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or not set(FOLD_MANIFEST_FIELDS).issubset(rows[0]):
        raise ValueError(f"Stored fold manifest is missing columns: {FOLD_MANIFEST_FIELDS}")
    if len(rows) != len(train_rows):
        raise ValueError("Stored fold manifest does not contain exactly 88 train graphs")
    ids = [row["dataset_id"].strip() for row in rows]
    if len(set(ids)) != 88 or set(ids) != set(current_by_id):
        raise ValueError("Stored fold manifest graph IDs differ from the official train split")

    normalized: list[dict[str, Any]] = []
    for row in rows:
        dataset_id = row["dataset_id"].strip()
        source = current_by_id[dataset_id]
        for field in ("dataset_name", "split", "group_id", "series_group_id"):
            if row[field].strip() != source[field]:
                raise ValueError(f"Stored fold manifest {field} changed for {dataset_id}")
        effective = source["effective_group_key"]
        if row["effective_group_key"].strip() != effective:
            raise ValueError(f"Stored effective group key changed for {dataset_id}")
        try:
            fold_id = int(row["fold_id"])
        except ValueError as exc:
            raise ValueError(f"Invalid fold_id for {dataset_id}: {row['fold_id']!r}") from exc
        if fold_id not in range(NUM_FOLDS):
            raise ValueError(f"fold_id for {dataset_id} must be 0, 1, or 2")
        normalized.append({**source, "fold_id": fold_id})

    group_folds: dict[str, set[int]] = {}
    for row in normalized:
        group_folds.setdefault(row["effective_group_key"], set()).add(row["fold_id"])
    if any(len(folds) != 1 for folds in group_folds.values()):
        raise ValueError("Stored fold manifest splits at least one group/series")
    if {row["fold_id"] for row in normalized} != set(range(NUM_FOLDS)):
        raise ValueError("Stored fold manifest does not use all three folds")
    return normalized


def _create_run_dir() -> Path:
    RUNS_ROOT.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%S_%fZ")
    run_dir = RUNS_ROOT / run_id
    run_dir.mkdir(exist_ok=False)
    return run_dir


def _class_counts(graphs: list[GraphSample], num_classes: int = 17) -> list[int]:
    counts = torch.zeros(num_classes, dtype=torch.long)
    for graph in graphs:
        mask = graph.label_mask_l1
        if mask.any():
            counts += torch.bincount(graph.y_l1[mask], minlength=num_classes)
    return counts.tolist()


def _supervised_count(graphs: list[GraphSample]) -> int:
    return sum(int(graph.label_mask_l1.sum().item()) for graph in graphs)


def _logit_filename(dataset_id: str) -> str:
    # Dataset IDs can contain ':' (Windows alternate data stream syntax).
    # A stable ASCII digest keeps filenames portable while IDs remain in NPZ metadata.
    digest = hashlib.sha256(dataset_id.encode("utf-8")).hexdigest()[:24]
    return f"graph_{digest}.npz"


def _measure_loss(model: NodeMLP, x: torch.Tensor, y: torch.Tensor) -> float:
    model.eval()
    with torch.no_grad():
        return float(F.cross_entropy(model(x), y).item())


def _train_fold(
    *,
    fold_id: int,
    fit_graphs: list[GraphSample],
    held_graphs: list[GraphSample],
    run_dir: Path,
    base_seed: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    fit_ids = [graph.dataset_id for graph in fit_graphs]
    held_ids = [graph.dataset_id for graph in held_graphs]
    fit_groups = {row["effective_group_key"] for row in _fold_rows_for_ids(run_dir, fit_ids)}
    held_groups = {row["effective_group_key"] for row in _fold_rows_for_ids(run_dir, held_ids)}
    if set(fit_ids) & set(held_ids):
        raise AssertionError(f"Fold {fold_id} has overlapping fit and held graph IDs")
    if fit_groups & held_groups:
        raise AssertionError(f"Fold {fold_id} has overlapping fit and held groups: {fit_groups & held_groups}")

    # Fit preprocessing on every node in fit graphs, including unlabeled nodes.
    preprocessing = fit_parameters([graph.x for graph in fit_graphs])
    fit_x = [transform(graph.x, preprocessing) for graph in fit_graphs]
    supervised_x = [torch.from_numpy(x)[graph.label_mask_l1] for x, graph in zip(fit_x, fit_graphs)
                    if graph.label_mask_l1.any()]
    supervised_y = [graph.y_l1[graph.label_mask_l1] for graph in fit_graphs if graph.label_mask_l1.any()]
    if not supervised_x:
        raise ValueError(f"Fold {fold_id} fit set has no supervised nodes")
    train_x = torch.cat(supervised_x, dim=0).to(torch.float32)
    train_y = torch.cat(supervised_y, dim=0).to(torch.long)
    if train_y.numel() and (int(train_y.min()) < 0 or int(train_y.max()) >= 17):
        raise ValueError(f"Fold {fold_id} labels are outside the fixed L01-L17 index range")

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

    fold_dir = run_dir / f"fold_{fold_id}"
    fold_dir.mkdir()
    save_parameters(preprocessing, fold_dir / "preprocessing.json")
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "model_config": MODEL_CONFIG,
        "fold_id": fold_id,
        "base_random_seed": base_seed,
        "optimizer": "Adam",
        "learning_rate": LEARNING_RATE,
        "epochs": EPOCHS,
        "selected_epoch": EPOCHS,
        "trained_graph_ids": fit_ids,
        "held_out_graph_ids": held_ids,
        "trained_group_keys": sorted(fit_groups),
        "held_out_group_keys": sorted(held_groups),
    }
    torch.save(checkpoint, fold_dir / "model.pt")
    history = {
        "fold_id": fold_id,
        "fit_graph_ids": fit_ids,
        "held_out_graph_ids": held_ids,
        "fit_group_keys": sorted(fit_groups),
        "held_out_group_keys": sorted(held_groups),
        "group_intersection": sorted(fit_groups & held_groups),
        "fit_graph_count": len(fit_graphs),
        "fit_supervised_node_count": int(train_y.numel()),
        "initial_training_loss": initial_loss,
        "epochs": epoch_rows,
        "final_training_loss": epoch_rows[-1]["training_loss"],
        "selection": "fixed final epoch 100; no early stopping",
    }
    (fold_dir / "training_history.json").write_text(
        json.dumps(history, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    # The held-out labels are not accessed here; predict every node in each held graph.
    model.eval()
    held_summary: dict[str, Any] = {}
    with torch.no_grad():
        for graph in held_graphs:
            held_x = torch.from_numpy(transform(graph.x, preprocessing)).to(torch.float32)
            logits = model(held_x).detach().cpu().numpy().astype(np.float32, copy=False)
            if logits.shape != (graph.x.shape[0], 17) or not np.isfinite(logits).all():
                raise AssertionError(f"Invalid OOF logits for graph {graph.dataset_id}")
            logits_file = _logit_filename(graph.dataset_id)
            output_path = run_dir / "oof_logits" / logits_file
            output_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                output_path,
                dataset_id=np.asarray(graph.dataset_id),
                fold_id=np.asarray(fold_id, dtype=np.int64),
                node_count=np.asarray(graph.x.shape[0], dtype=np.int64),
                logits=logits,
            )
            held_summary[graph.dataset_id] = {
                "fold_id": fold_id,
                "node_count": int(graph.x.shape[0]),
                "logits_shape": list(logits.shape),
                "logits_dtype": str(logits.dtype),
                "logits_file": logits_file,
            }
    return history, held_summary


def _fold_rows_for_ids(run_dir: Path, graph_ids: list[str]) -> list[dict[str, str]]:
    with (run_dir / "fold_manifest.csv").open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    requested = set(graph_ids)
    result = [row for row in rows if row["dataset_id"] in requested]
    if len(result) != len(requested):
        raise AssertionError("A fit or held graph is absent from the saved fold manifest")
    return result


def run_oof() -> dict[str, Any]:
    dataset = load_graph_dataset(strict=True)
    expected_mapping = {f"L{i:02d}": i - 1 for i in range(1, 18)}
    if dataset.l1_code_to_index != expected_mapping:
        raise ValueError("Loaded graph data do not use the fixed L01-L17 label mapping")
    train_graphs = dataset.get_split("train")
    train_rows = _read_official_train_rows()
    train_ids = {graph.dataset_id for graph in train_graphs}
    if len(train_graphs) != 88 or train_ids != {row["dataset_id"] for row in train_rows}:
        raise ValueError("GraphSample train split differs from the 88-graph official manifest")
    rows_by_id = {row["dataset_id"]: row for row in train_rows}

    fold_rows = _load_or_create_fold_manifest(train_rows, CANONICAL_FOLD_MANIFEST)
    rows_by_id = {row["dataset_id"]: row for row in fold_rows}
    # Persist a per-run copy so every result bundle is self-contained.
    run_dir = _create_run_dir()
    _write_fold_manifest(run_dir / "fold_manifest.csv", fold_rows, exclusive=True)
    by_fold = {
        fold_id: [row for row in fold_rows if row["fold_id"] == fold_id]
        for fold_id in range(NUM_FOLDS)
    }
    graph_by_id = {graph.dataset_id: graph for graph in train_graphs}

    # Verify the full saved assignment before fitting any model.
    if len(fold_rows) != 88 or len({row["dataset_id"] for row in fold_rows}) != 88:
        raise AssertionError("Fold manifest must contain every train graph exactly once")
    group_to_folds: dict[str, set[int]] = {}
    for row in fold_rows:
        group_to_folds.setdefault(row["effective_group_key"], set()).add(int(row["fold_id"]))
    if any(len(folds) != 1 for folds in group_to_folds.values()):
        raise AssertionError("A group/series is split between OOF folds")

    config = {
        "model": "NodeMLP",
        "model_config": MODEL_CONFIG,
        "optimizer": "Adam",
        "learning_rate": LEARNING_RATE,
        "epochs": EPOCHS,
        "random_seed": SEED,
        "device": "cpu",
        "loss": "CrossEntropyLoss over label_mask_l1 supervised nodes only",
        "early_stopping": False,
        "model_selection": "epoch 100",
        "fold_count": NUM_FOLDS,
        "group_key_rule": "series_group_id if non-empty, otherwise group_id",
        "preprocessing_fit_rows": "all nodes from fit graphs, including unlabeled nodes",
        "training_labels": "y_l1 with label_mask_l1; fixed L01-L17 mapping",
        "official_split_counts": {"train": 88, "validation": 19, "test": 19},
        "train_supervised_node_count": _supervised_count(train_graphs),
        "l1_code_to_index": dataset.l1_code_to_index,
        "official_manifest_path": str(SPLIT_MANIFEST),
        "official_manifest_sha256": _sha256(SPLIT_MANIFEST),
        "canonical_fold_manifest_path": str(CANONICAL_FOLD_MANIFEST),
        "graph_metadata_sha256": _sha256(GRAPH_METADATA),
        "validation_test_used": False,
        "gnn_correction_trained": False,
    }
    (run_dir / "training_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    set_seed(SEED)
    coverage: dict[str, list[int]] = {dataset_id: [] for dataset_id in train_ids}
    fold_summaries: list[dict[str, Any]] = []
    oof_graph_summary: dict[str, Any] = {}
    for fold_id in range(NUM_FOLDS):
        held_rows = by_fold[fold_id]
        held_ids = {row["dataset_id"] for row in held_rows}
        fit_ids = train_ids - held_ids
        fit_graphs = [graph_by_id[dataset_id] for dataset_id in sorted(fit_ids)]
        held_graphs = [graph_by_id[row["dataset_id"]] for row in held_rows]
        fit_groups = {rows_by_id[dataset_id]["effective_group_key"] for dataset_id in fit_ids}
        held_groups = {row["effective_group_key"] for row in held_rows}
        group_intersection = fit_groups & held_groups
        if group_intersection:
            raise AssertionError(f"Fold {fold_id} has fit/held group overlap: {group_intersection}")
        if fit_ids | held_ids != train_ids or fit_ids & held_ids:
            raise AssertionError(f"Fold {fold_id} fit/held graph partition is invalid")

        history, held_predictions = _train_fold(
            fold_id=fold_id,
            fit_graphs=fit_graphs,
            held_graphs=held_graphs,
            run_dir=run_dir,
            base_seed=SEED,
        )
        for dataset_id, prediction in held_predictions.items():
            coverage[dataset_id].append(fold_id)
            oof_graph_summary[dataset_id] = prediction

        fit_class_counts = _class_counts(fit_graphs)
        held_class_counts = _class_counts(held_graphs)
        fold_summaries.append(
            {
                "fold_id": fold_id,
                "fit_graph_count": len(fit_graphs),
                "held_graph_count": len(held_graphs),
                "fit_group_count": len(fit_groups),
                "held_group_count": len(held_groups),
                "fit_supervised_node_count": _supervised_count(fit_graphs),
                "held_supervised_node_count": _supervised_count(held_graphs),
                "fit_l1_node_counts": fit_class_counts,
                "held_l1_node_counts": held_class_counts,
                "fit_graph_ids": sorted(fit_ids),
                "held_graph_ids": [row["dataset_id"] for row in held_rows],
                "fit_group_keys": sorted(fit_groups),
                "held_group_keys": sorted(held_groups),
                "group_intersection": sorted(group_intersection),
                "initial_training_loss": history["initial_training_loss"],
                "final_training_loss": history["final_training_loss"],
            }
        )
        print(
            f"Fold {fold_id}: fit_graphs={len(fit_graphs)}, held_graphs={len(held_graphs)}, "
            f"fit_supervised={_supervised_count(fit_graphs)}, "
            f"held_supervised={_supervised_count(held_graphs)}, "
            f"loss={history['initial_training_loss']:.6f}->{history['final_training_loss']:.6f}"
        )

    missing_predictions = sorted(dataset_id for dataset_id, folds in coverage.items() if len(folds) == 0)
    duplicate_predictions = {
        dataset_id: folds for dataset_id, folds in coverage.items() if len(folds) > 1
    }
    if missing_predictions or duplicate_predictions or set(oof_graph_summary) != train_ids:
        raise AssertionError(
            f"OOF coverage invalid: missing={missing_predictions}, duplicates={duplicate_predictions}"
        )
    for dataset_id, folds in coverage.items():
        if len(folds) != 1:
            raise AssertionError(f"Graph {dataset_id} was predicted {len(folds)} times")
        row = rows_by_id[dataset_id]
        output_path = run_dir / "oof_logits" / _logit_filename(dataset_id)
        with np.load(output_path, allow_pickle=False) as archive:
            logits = archive["logits"]
            graph = graph_by_id[dataset_id]
            if str(archive["dataset_id"].item()) != dataset_id:
                raise AssertionError(f"Stored dataset_id mismatch in {output_path}")
            if int(archive["fold_id"].item()) != int(row["fold_id"]):
                raise AssertionError(f"Stored fold_id mismatch for {dataset_id}")
            if int(archive["node_count"].item()) != graph.x.shape[0]:
                raise AssertionError(f"Stored node_count mismatch for {dataset_id}")
            if logits.shape != (graph.x.shape[0], 17) or logits.dtype != np.float32:
                raise AssertionError(f"Stored OOF logits have wrong shape/dtype for {dataset_id}")
            if not np.isfinite(logits).all():
                raise AssertionError(f"Stored OOF logits contain NaN/Inf for {dataset_id}")
            checkpoint_path = run_dir / f"fold_{int(row['fold_id'])}" / "model.pt"
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            if dataset_id in checkpoint["trained_graph_ids"]:
                raise AssertionError(f"OOF model was trained on its held graph {dataset_id}")
            if row["effective_group_key"] in checkpoint["trained_group_keys"]:
                raise AssertionError(f"OOF model was trained on held group {row['effective_group_key']}")

    fold_summary = {
        "fold_count": NUM_FOLDS,
        "folds": fold_summaries,
        "class_order": [f"L{i:02d}" for i in range(1, 18)],
    }
    (run_dir / "fold_summary.json").write_text(
        json.dumps(fold_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    oof_summary = {
        "status": "complete",
        "train_graph_count": len(train_graphs),
        "predicted_graph_count": len(oof_graph_summary),
        "missing_graph_ids": missing_predictions,
        "duplicate_predictions": duplicate_predictions,
        "prediction_count_per_graph": {dataset_id: len(folds) for dataset_id, folds in coverage.items()},
        "supervised_node_count": _supervised_count(train_graphs),
        "output_file_count": len(list((run_dir / "oof_logits").glob("graph_*.npz"))),
        "logit_shape_per_graph": "(N,17)",
        "logit_dtype": "float32",
        "graph_predictions": oof_graph_summary,
    }
    if oof_summary["output_file_count"] != len(train_graphs):
        raise AssertionError(
            f"Expected {len(train_graphs)} distinct portable OOF files, "
            f"found {oof_summary['output_file_count']}"
        )
    (run_dir / "oof_summary.json").write_text(
        json.dumps(oof_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"OOF complete: {len(oof_graph_summary)}/{len(train_graphs)} train graphs; run={run_dir}")
    return {"run_dir": str(run_dir), "fold_summary": fold_summary, "oof_summary": oof_summary}


def main(argv: list[str] | None = None) -> int:
    global CANONICAL_FOLD_MANIFEST
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fold-manifest",
        type=Path,
        default=CANONICAL_FOLD_MANIFEST,
        help="Existing fixed fold manifest to reuse, or target path for its first creation.",
    )
    args = parser.parse_args(argv)
    CANONICAL_FOLD_MANIFEST = args.fold_manifest.resolve()
    run_oof()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
