"""Train GNNCorrection on OOF train logits and final-MLP val/test logits."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from machine_learning.models.mlp_gnn import GNNCorrection
from machine_learning.models.train_pure_gnn import set_seed
from machine_learning.training_data import GraphSample, load_graph_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUNS_ROOT = Path(__file__).resolve().parent / "gnn_correction_runs"
SPLIT_MANIFEST = PROJECT_ROOT / "machine_learning/graph_split_analysis/graph_split_manifest.csv"
GRAPH_METADATA = PROJECT_ROOT / "machine_learning/graph_assembly/output_v2/graph_metadata.json"
DEFAULT_OOF_RUN = (
    Path(__file__).resolve().parent
    / "mlp_oof_runs"
    / "run_20261215T180019_739850Z"
)
DEFAULT_FINAL_RUN = (
    Path(__file__).resolve().parent
    / "mlp_final_runs"
    / "run_20261215T211457_416286Z"
)
EXPECTED_SPLIT_COUNTS = {"train": 88, "validation": 19, "test": 19}
SEED = 20261215
EPOCHS = 200
LEARNING_RATE = 1e-3
MODEL_CONFIG = {"num_classes": 17, "edge_dim": 6, "hidden_dim": 64, "num_layers": 2}


@dataclass
class CorrectionGraph:
    """One graph joined by dataset_id to logits and original graph tensors."""

    dataset_id: str
    split: str
    mlp_logits: torch.Tensor
    edge_index: torch.Tensor
    edge_attr: torch.Tensor
    y_l1: torch.Tensor
    label_mask_l1: torch.Tensor
    field_names: tuple[str, ...]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def _create_run_dir() -> Path:
    RUNS_ROOT.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%S_%fZ")
    run_dir = RUNS_ROOT / run_id
    run_dir.mkdir(exist_ok=False)
    return run_dir


def _count_supervised(graphs: list[CorrectionGraph]) -> int:
    return sum(int(graph.label_mask_l1.sum().item()) for graph in graphs)


def _manifest_rows() -> dict[str, dict[str, str]]:
    with SPLIT_MANIFEST.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    required = {"dataset_id", "dataset_name", "split", "group_id", "series_group_id"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError("Official split manifest is missing required columns")
    ids = [row["dataset_id"].strip() for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Official split manifest contains duplicate dataset_id values")
    return {row["dataset_id".strip()]: row for row in rows}


def _verify_common_config(config: dict[str, Any], label: str) -> None:
    if config.get("official_manifest_sha256") != _sha256(SPLIT_MANIFEST):
        raise ValueError(f"{label} run official split manifest hash differs from current data")
    if config.get("graph_metadata_sha256") != _sha256(GRAPH_METADATA):
        raise ValueError(f"{label} run graph metadata hash differs from current data")


def _verify_oof_run(oof_dir: Path, train_ids: set[str], manifest: dict[str, dict[str, str]]) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    config = _json(oof_dir / "training_config.json")
    summary = _json(oof_dir / "oof_summary.json")
    _verify_common_config(config, "OOF MLP")
    if config.get("model") != "NodeMLP" or config.get("gnn_correction_trained") is not False:
        raise ValueError("The referenced OOF run is not an MLP-only run")
    if summary.get("status") != "complete":
        raise ValueError("OOF summary is not marked complete")
    if summary.get("train_graph_count") != 88 or summary.get("predicted_graph_count") != 88:
        raise ValueError("OOF run does not cover all 88 train graphs")
    if summary.get("output_file_count") != 88:
        raise ValueError("OOF run does not report 88 logits files")
    if summary.get("missing_graph_ids") or summary.get("duplicate_predictions"):
        raise ValueError("OOF summary reports missing or duplicate predictions")
    if set(summary.get("graph_predictions", {})) != train_ids:
        raise ValueError("OOF summary dataset IDs do not exactly match the official train split")
    counts = summary.get("prediction_count_per_graph", {})
    if set(counts) != train_ids or any(int(counts[did]) != 1 for did in train_ids):
        raise ValueError("Every official train graph must have exactly one OOF prediction")

    fold_manifest_path = oof_dir / "fold_manifest.csv"
    with fold_manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
        fold_rows = list(csv.DictReader(handle))
    required_fold_cols = {"dataset_id", "split", "group_id", "series_group_id", "effective_group_key", "fold_id"}
    if len(fold_rows) != 88 or not required_fold_cols.issubset(fold_rows[0] if fold_rows else {}):
        raise ValueError("OOF fold manifest is incomplete or missing required columns")
    fold_ids = [row["dataset_id"].strip() for row in fold_rows]
    if len(set(fold_ids)) != 88 or set(fold_ids) != train_ids:
        raise ValueError("OOF fold manifest graph IDs do not match the official train split")
    row_by_id = {row["dataset_id"].strip(): row for row in fold_rows}
    folds_by_group: dict[str, set[int]] = {}
    for did, row in row_by_id.items():
        official = manifest[did]
        if row["split"] != "train" or official["split"] != "train":
            raise ValueError(f"Non-train graph found in OOF fold manifest: {did}")
        expected_key = official["series_group_id"].strip() or official["group_id"].strip()
        try:
            fold_id = int(row["fold_id"])
        except ValueError as exc:
            raise ValueError(f"Invalid fold_id for {did}") from exc
        if fold_id not in (0, 1, 2):
            raise ValueError(f"Unexpected OOF fold_id for {did}: {fold_id}")
        if row["effective_group_key"].strip() != expected_key:
            raise ValueError(f"OOF group key differs from the official split manifest for {did}")
        if row["group_id"].strip() != official["group_id"].strip() or row["series_group_id"].strip() != official["series_group_id"].strip():
            raise ValueError(f"OOF group metadata differs from the official split manifest for {did}")
        folds_by_group.setdefault(expected_key, set()).add(fold_id)
    if any(len(values) != 1 for values in folds_by_group.values()):
        raise ValueError("OOF manifest splits a group/series across folds")
    if {next(iter(values)) for values in folds_by_group.values()} != {0, 1, 2}:
        raise ValueError("OOF manifest does not use all three folds")

    checkpoints: dict[int, dict[str, Any]] = {}
    for fold_id in range(3):
        fold_dir = oof_dir / f"fold_{fold_id}"
        checkpoint_path = fold_dir / "best_model.pt"
        if not checkpoint_path.is_file():
            # Preserve compatibility with the earlier fixed-epoch OOF artifact name.
            checkpoint_path = fold_dir / "model.pt"
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Missing OOF fold checkpoint: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if int(checkpoint.get("fold_id", -1)) != fold_id:
            raise ValueError(f"OOF checkpoint fold_id mismatch in fold_{fold_id}")
        checkpoints[fold_id] = checkpoint

    return config, summary, {"fold_rows": row_by_id, "checkpoints": checkpoints}


def _verify_final_run(final_dir: Path, validation_ids: set[str], test_ids: set[str], train_ids: set[str]) -> tuple[dict[str, Any], dict[str, Any]]:
    config = _json(final_dir / "training_config.json")
    summary = _json(final_dir / "prediction_summary.json")
    _verify_common_config(config, "Final MLP")
    if config.get("model") != "NodeMLP" or config.get("gnn_correction_trained", False) is not False:
        raise ValueError("The referenced final run is not an MLP-only run")
    legacy_isolation = config.get("validation_test_labels_used_for_training_or_selection") is False
    best_epoch_isolation = (
        config.get("validation_labels_used_only_for_checkpoint_selection") is True
        and config.get("test_labels_used_for_training_or_selection") is False
    )
    if not (legacy_isolation or best_epoch_isolation):
        raise ValueError("Final MLP run does not certify Validation/Test label isolation")
    if summary.get("status") != "complete":
        raise ValueError("Final MLP prediction summary is not complete")
    if set(summary.get("validation_graphs", {})) != validation_ids:
        raise ValueError("Final MLP validation prediction IDs do not match the official split")
    if set(summary.get("test_graphs", {})) != test_ids:
        raise ValueError("Final MLP test prediction IDs do not match the official split")
    checkpoint_path = final_dir / "best_model.pt"
    if not checkpoint_path.is_file():
        # Preserve compatibility with the original fixed-epoch Final MLP run.
        checkpoint_path = final_dir / "model.pt"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Missing final MLP checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    selected_epoch = checkpoint.get("selected_epoch", checkpoint.get("epoch"))
    configured_best_epoch = config.get("best_epoch")
    if configured_best_epoch is not None and selected_epoch != configured_best_epoch:
        raise ValueError("Final MLP checkpoint epoch differs from its training config")
    trained_ids = set(checkpoint.get("trained_graph_ids", []))
    if trained_ids != train_ids or trained_ids & (validation_ids | test_ids):
        raise ValueError("Final MLP checkpoint training graph IDs are not exactly the official train split")
    return config, summary


def _read_graph_logits(
    *,
    artifact_dir: Path,
    record: dict[str, Any],
    dataset_id: str,
    expected_split: str,
    graph: GraphSample,
    oof: bool,
) -> tuple[torch.Tensor, str, int | None]:
    filename = record.get("logits_file")
    if not isinstance(filename, str) or not filename:
        raise ValueError(f"Missing summary logits_file for {dataset_id}")
    # Resolve only the filename supplied by the summary; never construct it from dataset_id.
    path = (artifact_dir / filename).resolve()
    if not path.is_relative_to(artifact_dir.resolve()) or not path.is_file():
        raise FileNotFoundError(f"Invalid or missing logits file for {dataset_id}: {path}")
    with np.load(path, allow_pickle=False) as archive:
        required = {"dataset_id", "node_count", "logits"}
        if not required.issubset(archive.files):
            raise ValueError(f"Logits file is missing required arrays: {path}")
        if str(archive["dataset_id"].item()) != dataset_id:
            raise ValueError(f"Stored dataset_id does not match summary/GraphSample: {dataset_id}")
        if int(archive["node_count"].item()) != graph.x.shape[0]:
            raise ValueError(f"Stored node_count does not match GraphSample for {dataset_id}")
        logits = archive["logits"].copy()
        fold_id = int(archive["fold_id"].item()) if oof and "fold_id" in archive.files else None
        if oof:
            if fold_id is None:
                raise ValueError(f"OOF logits file has no fold_id for {dataset_id}")
        else:
            if "split" not in archive.files or str(archive["split"].item()) != expected_split:
                raise ValueError(f"Stored split does not match GraphSample for {dataset_id}")
    if graph.dataset_id != dataset_id or graph.split != expected_split:
        raise ValueError(f"GraphSample identity/split mismatch for {dataset_id}")
    if logits.shape != (graph.x.shape[0], 17):
        raise ValueError(f"Logits shape is not (N,17) for {dataset_id}: {logits.shape}")
    if logits.dtype != np.float32 or not np.isfinite(logits).all():
        raise ValueError(f"Logits must be finite float32 for {dataset_id}")
    if graph.edge_index.ndim != 2 or graph.edge_index.shape[0] != 2:
        raise ValueError(f"Invalid edge_index in GraphSample for {dataset_id}")
    if graph.edge_attr.shape != (graph.edge_index.shape[1], 6):
        raise ValueError(f"Invalid edge_attr alignment/dimension in GraphSample for {dataset_id}")
    if len(graph.field_names) != graph.x.shape[0]:
        raise ValueError(f"field_names node order/count does not match x for {dataset_id}")
    return torch.from_numpy(logits), _sha256(path), fold_id


def _evaluate_split(
    model: GNNCorrection,
    graphs: list[CorrectionGraph],
    *,
    include_class_metrics: bool = False,
) -> dict[str, Any]:
    model.eval()
    loss_sum = 0.0
    correct = 0
    supervised_nodes = 0
    graphs_used = 0
    confusion = torch.zeros((17, 17), dtype=torch.int64) if include_class_metrics else None
    with torch.no_grad():
        for graph in graphs:
            mask = graph.label_mask_l1
            node_count = int(mask.sum().item())
            if not node_count:
                continue
            correction = model(graph.mlp_logits, graph.edge_index, graph.edge_attr)
            final_logits = graph.mlp_logits + correction
            selected = final_logits[mask]
            labels = graph.y_l1[mask]
            loss_sum += float(F.cross_entropy(selected, labels, reduction="sum"))
            correct += int((selected.argmax(dim=1) == labels).sum().item())
            if confusion is not None:
                encoded = labels.to(torch.int64) * 17 + selected.argmax(dim=1).to(torch.int64)
                confusion += torch.bincount(encoded, minlength=17 * 17).reshape(17, 17)
            supervised_nodes += node_count
            graphs_used += 1
    if supervised_nodes == 0:
        raise ValueError("Evaluation split contains no supervised L1 nodes")
    result = {
        "loss": loss_sum / supervised_nodes,
        "accuracy": correct / supervised_nodes,
        "supervised_node_count": supervised_nodes,
        "evaluated_graph_count": graphs_used,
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
            per_class.append(
                {
                    "class_id": f"L{index + 1:02d}",
                    "support": support,
                    "predicted_count": int(confusion[:, index].sum()),
                    "precision": precision,
                    "recall": recall,
                    "f1_score": f1,
                }
            )
        result.update(
            {
                "macro_f1": float(np.mean(f1_values)),
                "weighted_f1": float(np.average(f1_values, weights=np.asarray(supports))),
                "per_class_metrics": per_class,
                "confusion_matrix": confusion.tolist(),
            }
        )
    return result


def _train_epoch(
    model: GNNCorrection,
    optimizer: torch.optim.Optimizer,
    graphs: list[CorrectionGraph],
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
        correction = model(graph.mlp_logits, graph.edge_index, graph.edge_attr)
        final_logits = graph.mlp_logits + correction
        graph_loss_sum = F.cross_entropy(final_logits[mask], graph.y_l1[mask], reduction="sum")
        (graph_loss_sum / total_supervised_nodes).backward()
        loss_sum += float(graph_loss_sum.detach())
        correct += int((final_logits.detach()[mask].argmax(dim=1) == graph.y_l1[mask]).sum().item())
        used_graphs += 1
    optimizer.step()
    return {
        "loss": loss_sum / total_supervised_nodes,
        "accuracy": correct / total_supervised_nodes,
        "supervised_node_count": total_supervised_nodes,
        "graphs_used": used_graphs,
        "graphs_skipped": skipped_graphs,
    }


def _run_preflight(
    oof_dir: Path,
    final_dir: Path,
) -> tuple[dict[str, list[CorrectionGraph]], dict[str, Any], dict[str, str]]:
    dataset = load_graph_dataset(strict=True)
    expected_map = {f"L{i:02d}": i - 1 for i in range(1, 18)}
    if dataset.l1_code_to_index != expected_map:
        raise ValueError("GraphSample dataset does not use the fixed L01-L17 mapping")
    split_samples = {split: dataset.get_split(split) for split in EXPECTED_SPLIT_COUNTS}
    counts = {split: len(graphs) for split, graphs in split_samples.items()}
    if counts != EXPECTED_SPLIT_COUNTS:
        raise ValueError(f"Official Graph split counts changed: {counts}")
    ids_by_split = {split: {g.dataset_id for g in graphs} for split, graphs in split_samples.items()}
    if any(len(ids_by_split[s]) != counts[s] for s in counts):
        raise ValueError("dataset_id values are not unique within a split")
    if ids_by_split["train"] & ids_by_split["validation"] or ids_by_split["train"] & ids_by_split["test"] or ids_by_split["validation"] & ids_by_split["test"]:
        raise ValueError("Official split dataset_id values overlap")

    manifest = _manifest_rows()
    for split, graphs in split_samples.items():
        for graph in graphs:
            row = manifest.get(graph.dataset_id)
            if row is None or row["split"] != split:
                raise ValueError(f"GraphSample split does not match official manifest: {graph.dataset_id}")

    oof_config, oof_summary, oof_details = _verify_oof_run(oof_dir, ids_by_split["train"], manifest)
    final_config, final_summary = _verify_final_run(
        final_dir, ids_by_split["validation"], ids_by_split["test"], ids_by_split["train"]
    )
    if oof_config.get("l1_code_to_index") != expected_map or final_config.get("l1_code_to_index") != expected_map:
        raise ValueError("MLP result runs do not use the fixed L01-L17 label mapping")

    sample_meta = _json(GRAPH_METADATA).get("graphs", {})
    if set(sample_meta) != set().union(*ids_by_split.values()):
        raise ValueError("Graph metadata dataset IDs do not match the official splits")
    samples_by_id = {graph.dataset_id: graph for graphs in split_samples.values() for graph in graphs}
    paired: dict[str, list[CorrectionGraph]] = {split: [] for split in EXPECTED_SPLIT_COUNTS}
    graph_audit: dict[str, list[dict[str, Any]]] = {split: [] for split in EXPECTED_SPLIT_COUNTS}
    logits_hashes: dict[str, str] = {}

    for split, graph_list in split_samples.items():
        for graph in graph_list:
            did = graph.dataset_id
            if split == "train":
                record = oof_summary["graph_predictions"].get(did)
                if not isinstance(record, dict):
                    raise ValueError(f"Train graph has no OOF summary record: {did}")
                fold_row = oof_details["fold_rows"][did]
                fold_id = int(fold_row["fold_id"])
                if int(record.get("fold_id", -1)) != fold_id:
                    raise ValueError(f"OOF summary/fold manifest fold mismatch for {did}")
                checkpoint = oof_details["checkpoints"][fold_id]
                trained_ids = set(checkpoint.get("trained_graph_ids", []))
                held_ids = set(checkpoint.get("held_out_graph_ids", []))
                key = fold_row["effective_group_key"]
                if did in trained_ids or did not in held_ids:
                    raise ValueError(f"OOF model did not hold out its predicted graph: {did}")
                if key in set(checkpoint.get("trained_group_keys", [])) or key not in set(checkpoint.get("held_out_group_keys", [])):
                    raise ValueError(f"OOF model did not hold out the graph's full group/series: {did}")
                logits, logits_sha, stored_fold_id = _read_graph_logits(
                    artifact_dir=oof_dir / "oof_logits",
                    record=record,
                    dataset_id=did,
                    expected_split=split,
                    graph=graph,
                    oof=True,
                )
                if stored_fold_id != fold_id:
                    raise ValueError(f"OOF NPZ fold_id differs from manifest for {did}")
                source_kind = "out_of_fold"
            else:
                split_records = final_summary.get(f"{split}_graphs", {})
                record = split_records.get(did) if isinstance(split_records, dict) else None
                if not isinstance(record, dict):
                    raise ValueError(f"{split} graph has no Final MLP prediction record: {did}")
                logits, logits_sha, stored_fold_id = _read_graph_logits(
                    artifact_dir=final_dir / f"{split}_logits",
                    record=record,
                    dataset_id=did,
                    expected_split=split,
                    graph=graph,
                    oof=False,
                )
                if stored_fold_id is not None:
                    raise ValueError(f"Final MLP prediction unexpectedly contains fold_id for {did}")
                source_kind = "final_mlp"

            meta = sample_meta[did]
            sample_rel = meta.get("sample_file", "")
            sample_path = (GRAPH_METADATA.parent / sample_rel).resolve()
            if not sample_path.is_file():
                raise FileNotFoundError(f"Graph sample file missing for {did}: {sample_path}")
            field_signature = hashlib.sha256("\n".join(graph.field_names).encode("utf-8")).hexdigest()
            if int(meta.get("node_count", -1)) != graph.x.shape[0] or list(meta.get("field_names", [])) != list(graph.field_names):
                raise ValueError(f"Graph metadata node order/count differs from GraphSample for {did}")
            paired[split].append(
                CorrectionGraph(
                    dataset_id=did,
                    split=split,
                    mlp_logits=logits,
                    edge_index=graph.edge_index,
                    edge_attr=graph.edge_attr,
                    y_l1=graph.y_l1,
                    label_mask_l1=graph.label_mask_l1,
                    field_names=graph.field_names,
                )
            )
            rel_key = f"{split}:{did}"
            logits_hashes[rel_key] = logits_sha
            graph_audit[split].append(
                {
                    "dataset_id": did,
                    "split": split,
                    "node_count": int(graph.x.shape[0]),
                    "edge_count": int(graph.edge_index.shape[1]),
                    "edge_feature_shape": list(graph.edge_attr.shape),
                    "supervised_node_count": int(graph.label_mask_l1.sum().item()),
                    "field_names_sha256": field_signature,
                    "mlp_logits_source": source_kind,
                    "mlp_logits_file": record["logits_file"],
                    "mlp_logits_sha256": logits_sha,
                    "oof_fold_id": fold_id if split == "train" else None,
                    "graph_sample_sha256": _sha256(sample_path),
                    "node_order_check": "same GraphSample rows passed through row-preserving transform/model path; no sorting/reindexing",
                }
            )

    if {s: len(paired[s]) for s in paired} != EXPECTED_SPLIT_COUNTS:
        raise ValueError("Not all official Graphs were paired with matching MLP logits")
    supervised_counts = {split: _count_supervised(graphs) for split, graphs in paired.items()}
    # The source generators do not store field_names inside logits NPZ files;
    # exact row alignment is established by their direct GraphSample.x inference path
    # and the matching graph metadata hash and field order checks above.
    checks = {
        "all_88_train_graphs_have_oof_logits": len(paired["train"]) == 88,
        "all_19_validation_graphs_have_final_logits": len(paired["validation"]) == 19,
        "all_19_test_graphs_have_final_logits": len(paired["test"]) == 19,
        "dataset_ids_unique_and_split_aligned": True,
        "logit_shapes_dtype_and_finiteness": True,
        "edge_index_and_edge_attr_from_same_graphsample": True,
        "graph_metadata_hash_matches_both_mlp_runs": True,
        "oof_fold_and_training_source_verified": True,
        "node_order_generation_path_and_metadata_verified": True,
    }
    audit = {
        "status": "passed",
        "checks": checks,
        "split_graph_counts": counts,
        "split_supervised_node_counts": supervised_counts,
        "label_mapping": expected_map,
        "official_manifest_sha256": _sha256(SPLIT_MANIFEST),
        "graph_metadata_sha256": _sha256(GRAPH_METADATA),
        "oof_run_id": oof_dir.name,
        "oof_config_sha256": _sha256(oof_dir / "training_config.json"),
        "oof_summary_sha256": _sha256(oof_dir / "oof_summary.json"),
        "oof_fold_manifest_sha256": _sha256(oof_dir / "fold_manifest.csv"),
        "final_mlp_run_id": final_dir.name,
        "final_config_sha256": _sha256(final_dir / "training_config.json"),
        "final_prediction_summary_sha256": _sha256(final_dir / "prediction_summary.json"),
        "per_graph": graph_audit,
        "node_order_limitation": "Logits archives do not embed per-node field_names; alignment is verified from the recorded row-preserving inference code, matching dataset_id and run graph metadata hash, and current GraphSample field order.",
    }
    input_hashes = {
        "manifest_sha256": _sha256(SPLIT_MANIFEST),
        "graph_metadata_sha256": _sha256(GRAPH_METADATA),
        "mlp_logits_sha256_by_split_and_dataset_id": logits_hashes,
        "graph_sample_sha256_by_split_and_dataset_id": {
            f"{split}:{record['dataset_id']}": record["graph_sample_sha256"]
            for split, records in graph_audit.items()
            for record in records
        },
    }
    return paired, audit, input_hashes


def _gradient_check(model: GNNCorrection, graph: CorrectionGraph) -> dict[str, Any]:
    model.zero_grad(set_to_none=True)
    correction = model(graph.mlp_logits, graph.edge_index, graph.edge_attr)
    if not torch.equal(correction, torch.zeros_like(correction)):
        raise AssertionError("Correction head is not zero-initialized")
    final_logits = graph.mlp_logits + correction
    if not torch.equal(final_logits, graph.mlp_logits):
        raise AssertionError("Initial final logits do not equal the MLP logits")
    mask = graph.label_mask_l1
    if not mask.any():
        raise ValueError("Gradient check graph has no supervised nodes")
    loss = F.cross_entropy(final_logits[mask], graph.y_l1[mask])
    loss.backward()
    head = model.correction_head
    if head.weight.grad is None or head.bias.grad is None:
        raise AssertionError("Correction head did not receive gradients")
    if not torch.isfinite(head.weight.grad).all() or not torch.isfinite(head.bias.grad).all():
        raise AssertionError("Correction head gradients contain NaN/Inf")
    head_grad_norm = float(head.weight.grad.norm().item() + head.bias.grad.norm().item())
    if head_grad_norm <= 0.0:
        raise AssertionError("Correction head gradients are not effective")
    upstream_grad_norm = sum(
        float(parameter.grad.norm().item())
        for name, parameter in model.named_parameters()
        if not name.startswith("correction_head.") and parameter.grad is not None
    )
    model.zero_grad(set_to_none=True)
    return {
        "initial_correction_is_zero": True,
        "initial_final_logits_equal_mlp_logits": True,
        "correction_head_gradient_finite_and_nonzero": True,
        "correction_head_gradient_norm": head_grad_norm,
        "upstream_gradient_norm_first_backward": upstream_grad_norm,
        "upstream_zero_gradient_is_allowed_under_zero_initialized_head": True,
        "check_loss": float(loss.detach().item()),
    }


def run_training(*, oof_run_dir: Path = DEFAULT_OOF_RUN, final_mlp_run_dir: Path = DEFAULT_FINAL_RUN) -> dict[str, Any]:
    oof_run_dir = oof_run_dir.resolve()
    final_mlp_run_dir = final_mlp_run_dir.resolve()
    paired, audit, input_hashes = _run_preflight(oof_run_dir, final_mlp_run_dir)
    train_graphs = paired["train"]
    validation_graphs = paired["validation"]
    test_graphs = paired["test"]
    train_supervised = _count_supervised(train_graphs)
    validation_supervised = _count_supervised(validation_graphs)
    test_supervised = _count_supervised(test_graphs)
    if min(train_supervised, validation_supervised, test_supervised) <= 0:
        raise ValueError("Train, Validation, and Test must each contain supervised nodes")

    set_seed(SEED)
    model = GNNCorrection(**MODEL_CONFIG)
    parameter_count = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    gradient_check = _gradient_check(model, train_graphs[0])
    audit["zero_init_gradient_check"] = gradient_check
    audit["status"] = "passed"

    RUNS_ROOT.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%S_%fZ")
    run_dir = RUNS_ROOT / run_id
    run_dir.mkdir(exist_ok=False)
    (run_dir / "input_data_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    training_config = {
        "model": "GNNCorrection",
        "model_config": MODEL_CONFIG,
        "trainable_parameter_count": parameter_count,
        "optimizer": "Adam",
        "learning_rate": LEARNING_RATE,
        "epochs": EPOCHS,
        "random_seed": SEED,
        "device": "cpu",
        "loss": "CrossEntropyLoss(final_logits=mlp_logits+correction, selected by label_mask_l1)",
        "gradient_update": "per-graph supervised loss sums normalized by total train supervised nodes; one optimizer step per epoch",
        "checkpoint_selection": "lowest validation loss",
        "train_logits_source": "OOF MLP logits",
        "validation_test_logits_source": "Final MLP logits",
        "oof_run_id": oof_run_dir.name,
        "oof_run_path": str(oof_run_dir),
        "final_mlp_run_id": final_mlp_run_dir.name,
        "final_mlp_run_path": str(final_mlp_run_dir),
        "official_split_counts": EXPECTED_SPLIT_COUNTS,
        "split_supervised_node_counts": {
            "train": train_supervised,
            "validation": validation_supervised,
            "test": test_supervised,
        },
        "l1_code_to_index": {f"L{i:02d}": i - 1 for i in range(1, 18)},
        "mlp_parameters_in_optimizer": False,
        "mlp_logits_recomputed": False,
        "test_used_for_training_or_selection": False,
        "input_hashes": input_hashes,
    }
    (run_dir / "training_config.json").write_text(
        json.dumps(training_config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    order_generator = torch.Generator(device="cpu").manual_seed(SEED)
    best_validation_loss = float("inf")
    best_epoch = 0
    history_rows: list[dict[str, Any]] = []
    checkpoint_path = run_dir / "best_model.pt"

    for epoch in range(1, EPOCHS + 1):
        train_result = _train_epoch(
            model, optimizer, train_graphs, train_supervised, order_generator
        )
        validation_result = _evaluate_split(model, validation_graphs)
        is_best = validation_result["loss"] < best_validation_loss
        if is_best:
            best_validation_loss = validation_result["loss"]
            best_epoch = epoch
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_config": MODEL_CONFIG,
                    "epoch": epoch,
                    "validation_loss": best_validation_loss,
                    "optimizer": "Adam",
                    "learning_rate": LEARNING_RATE,
                    "random_seed": SEED,
                    "oof_run_id": oof_run_dir.name,
                    "final_mlp_run_id": final_mlp_run_dir.name,
                    "train_graph_ids": [graph.dataset_id for graph in train_graphs],
                    "validation_graph_ids": [graph.dataset_id for graph in validation_graphs],
                    "test_graph_ids_not_used_until_final_evaluation": [graph.dataset_id for graph in test_graphs],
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
            "validation_supervised_nodes": validation_result["supervised_node_count"],
            "best_validation_epoch": best_epoch,
        }
        history_rows.append(row)
        print(
            f"Epoch {epoch:03d}/{EPOCHS}: train_loss={row['train_loss']:.6f} "
            f"validation_loss={row['validation_loss']:.6f}"
            f"{' [best]' if is_best else ''}"
        )

    if best_epoch == 0 or not checkpoint_path.is_file():
        raise RuntimeError("No best GNNCorrection checkpoint was produced")
    (run_dir / "training_history.json").write_text(
        json.dumps(
            {
                "epoch_count": len(history_rows),
                "initial_train_loss": history_rows[0]["train_loss"],
                "final_train_loss": history_rows[-1]["train_loss"],
                "best_epoch": best_epoch,
                "best_validation_loss": best_validation_loss,
                "epochs": history_rows,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    best_checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(best_checkpoint["model_state_dict"])
    final_validation = _evaluate_split(model, validation_graphs)
    validation_summary = {
        "selected_epoch": best_epoch,
        "selection_loss": best_validation_loss,
        "restored_checkpoint_validation": final_validation,
        "graph_count": len(validation_graphs),
        "supervised_node_count": validation_supervised,
    }
    (run_dir / "validation_summary.json").write_text(
        json.dumps(validation_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    # Test is evaluated exactly once, after restoring the validation-selected checkpoint.
    test_result = _evaluate_split(model, test_graphs, include_class_metrics=True)
    test_summary = {
        "checkpoint_epoch": best_epoch,
        "loss": test_result["loss"],
        "accuracy": test_result["accuracy"],
        "macro_f1": test_result["macro_f1"],
        "weighted_f1": test_result["weighted_f1"],
        "per_class_metrics": test_result["per_class_metrics"],
        "confusion_matrix": test_result["confusion_matrix"],
        "graph_count": len(test_graphs),
        "supervised_node_count": test_result["supervised_node_count"],
        "evaluation_count": 1,
        "selected_using_test": False,
    }
    (run_dir / "test_summary.json").write_text(
        json.dumps(test_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    result = {
        "run_dir": str(run_dir),
        "trainable_parameter_count": parameter_count,
        "best_epoch": best_epoch,
        "best_validation_loss": best_validation_loss,
        "test_loss": test_result["loss"],
        "test_accuracy": test_result["accuracy"],
    }
    print(
        f"GNNCorrection complete: best_epoch={best_epoch}, "
        f"validation_loss={best_validation_loss:.6f}, "
        f"test_loss={test_result['loss']:.6f}, test_accuracy={test_result['accuracy']:.4f}, "
        f"parameters={parameter_count}, run={run_dir}"
    )
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oof-run", type=Path, default=DEFAULT_OOF_RUN)
    parser.add_argument("--final-mlp-run", type=Path, default=DEFAULT_FINAL_RUN)
    args = parser.parse_args(argv)
    run_training(oof_run_dir=args.oof_run, final_mlp_run_dir=args.final_mlp_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
