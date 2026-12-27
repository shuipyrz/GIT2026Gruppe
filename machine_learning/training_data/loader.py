"""Load existing per-dataset NPZ graphs and validate the official split manifest."""

from __future__ import annotations

import csv
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from machine_learning.edge_features import EDGE_FEATURE_DIMENSION, EDGE_FEATURE_NAMES
from machine_learning.feature_extraction import FEATURE_DIMENSION, FEATURE_NAMES


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_GRAPH_DIR = PROJECT_ROOT / "machine_learning/graph_assembly/output_v2"
DEFAULT_MANIFEST = PROJECT_ROOT / "machine_learning/graph_split_analysis/graph_split_manifest.csv"
DEFAULT_METADATA = DEFAULT_GRAPH_DIR / "graph_metadata.json"
EXPECTED_SPLITS = {"train": 88, "validation": 19, "test": 19}
EXPECTED_L1_CODES = tuple(f"L{i:02d}" for i in range(1, 18))
SUPERVISED_STATUSES = {"SUGGESTED", "REVIEW", "CONFIRMED"}


@dataclass
class GraphSample:
    """One independent graph, stored as PyTorch tensors for model use."""

    dataset_id: str
    dataset_name: str
    split: str
    x: torch.Tensor
    edge_index: torch.Tensor
    edge_attr: torch.Tensor
    y_l1: torch.Tensor
    label_mask_l1: torch.Tensor
    field_names: tuple[str, ...]
    review_status: tuple[str, ...]

    def to_pyg_data(self):
        """Return a PyTorch Geometric Data object when PyG is installed."""
        try:
            from torch_geometric.data import Data
        except ImportError as exc:
            raise ImportError(
                "PyTorch Geometric is not installed; use this GraphSample's "
                "PyTorch tensors directly or install torch-geometric to call to_pyg_data()."
            ) from exc
        return Data(
            x=self.x,
            edge_index=self.edge_index,
            edge_attr=self.edge_attr,
            y=self.y_l1,
            mask=self.label_mask_l1,
            field_names=list(self.field_names),
            dataset_id=self.dataset_id,
            dataset_name=self.dataset_name,
            split=self.split,
        )


@dataclass
class LoadedGraphDataset:
    """A collection of separate graphs with direct split access."""

    graphs: list[GraphSample]
    l1_code_to_index: dict[str, int]
    l1_index_to_code: dict[int, str]
    validation_report: dict[str, Any]

    def get_split(self, split: str) -> list[GraphSample]:
        if split not in EXPECTED_SPLITS:
            raise ValueError(f"Unknown split {split!r}; expected one of {tuple(EXPECTED_SPLITS)}")
        return [graph for graph in self.graphs if graph.split == split]


class GraphDataValidationError(ValueError):
    """Raised when strict graph loading finds any missing or invalid data."""

    def __init__(self, report: dict[str, Any]):
        self.report = report
        errors = report.get("errors", [])
        summary = "; ".join(f"{e['dataset_id']}: {e['reason']}" for e in errors[:5])
        if len(errors) > 5:
            summary += f"; and {len(errors) - 5} more error(s)"
        super().__init__(summary or "Graph data validation failed")


def _read_manifest(path: Path) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    errors: list[dict[str, str]] = []
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
    except Exception as exc:
        return [], [{"dataset_id": "<manifest>", "reason": f"Cannot read manifest {path}: {exc}"}]
    required = {"dataset_id", "dataset_name", "split", "group_id", "series_group_id"}
    if not rows or not required.issubset(rows[0]):
        return [], [{"dataset_id": "<manifest>", "reason": f"Missing required manifest columns: {sorted(required)}"}]
    seen: set[str] = set()
    for row in rows:
        did = row["dataset_id"].strip()
        row["dataset_id"] = did
        if not did:
            errors.append({"dataset_id": "<blank>", "reason": "Manifest contains a blank dataset_id"})
        elif did in seen:
            errors.append({"dataset_id": did, "reason": "Duplicate dataset_id in manifest"})
        seen.add(did)
        if row["split"] not in EXPECTED_SPLITS:
            errors.append({"dataset_id": did or "<blank>", "reason": f"Unknown split {row['split']!r}"})
    counts = {split: sum(row["split"] == split for row in rows) for split in EXPECTED_SPLITS}
    if counts != EXPECTED_SPLITS:
        errors.append({"dataset_id": "<manifest>", "reason": f"Expected split counts {EXPECTED_SPLITS}, found {counts}"})
    return rows, errors


def _add_error(errors: list[dict[str, str]], dataset_id: str, reason: str) -> None:
    errors.append({"dataset_id": dataset_id, "reason": reason})


def _load_one(
    row: dict[str, str],
    graph_dir: Path,
    graph_meta: dict[str, Any],
    l1_code_to_index: dict[str, int],
    errors: list[dict[str, str]],
    *,
    supervision_from_mask: bool = False,
) -> GraphSample | None:
    did = row["dataset_id"]
    meta = graph_meta.get("graphs", {}).get(did)
    if meta is None:
        _add_error(errors, did, "dataset_id is absent from graph_metadata.json")
        return None
    sample_rel = meta.get("sample_file", "")
    path = (graph_dir / sample_rel).resolve()
    if not path.is_relative_to(graph_dir.resolve()):
        _add_error(errors, did, f"Sample path escapes graph directory: {sample_rel!r}")
        return None
    if not path.is_file():
        _add_error(errors, did, f"NPZ sample not found: {path}")
        return None

    local_errors: list[str] = []
    try:
        with np.load(path, allow_pickle=False) as archive:
            required = {"x", "edge_index", "edge_attr", "y_l1", "label_mask_l1", "review_status"}
            if supervision_from_mask:
                required.add("supervision_enabled")
            missing = required - set(archive.files)
            if missing:
                _add_error(errors, did, f"NPZ is missing keys: {sorted(missing)}")
                return None
            arrays = {key: archive[key].copy() for key in required}
    except Exception as exc:
        _add_error(errors, did, f"Cannot load NPZ {path}: {type(exc).__name__}: {exc}")
        return None

    x = arrays["x"]
    edge_index = arrays["edge_index"]
    edge_attr = arrays["edge_attr"]
    y = arrays["y_l1"]
    mask = arrays["label_mask_l1"]
    status = arrays["review_status"].astype(str)
    if x.ndim != 2 or x.shape[1] != FEATURE_DIMENSION:
        local_errors.append(f"x must have shape (N,{FEATURE_DIMENSION}), got {x.shape}")
    n = x.shape[0] if x.ndim else 0
    if x.dtype != np.float32:
        local_errors.append(f"x dtype must be float32, got {x.dtype}")
    if not np.isfinite(x).all():
        local_errors.append("x contains NaN or Inf")
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        local_errors.append(f"edge_index must have shape (2,E), got {edge_index.shape}")
        edge_count = -1
    else:
        edge_count = edge_index.shape[1]
        if edge_index.dtype != np.int64:
            local_errors.append(f"edge_index dtype must be int64, got {edge_index.dtype}")
        if edge_index.size and (edge_index.min() < 0 or edge_index.max() >= n):
            local_errors.append(f"edge_index has node indices outside [0,{n})")
    if edge_attr.ndim != 2 or edge_attr.shape[1] != EDGE_FEATURE_DIMENSION:
        local_errors.append(f"edge_attr must have shape (E,{EDGE_FEATURE_DIMENSION}), got {edge_attr.shape}")
    if edge_attr.ndim == 2 and edge_count >= 0 and edge_attr.shape[0] != edge_count:
        local_errors.append(f"edge_attr row count {edge_attr.shape[0]} does not match edge_index E={edge_count}")
    if edge_attr.dtype != np.float32:
        local_errors.append(f"edge_attr dtype must be float32, got {edge_attr.dtype}")
    if not np.isfinite(edge_attr).all():
        local_errors.append("edge_attr contains NaN or Inf")
    if y.shape != (n,):
        local_errors.append(f"y_l1 must have shape ({n},), got {y.shape}")
    if y.dtype != np.int64:
        local_errors.append(f"y_l1 dtype must be int64, got {y.dtype}")
    if mask.shape != (n,):
        local_errors.append(f"label_mask_l1 must have shape ({n},), got {mask.shape}")
    if mask.dtype != np.bool_:
        local_errors.append(f"label_mask_l1 dtype must be bool, got {mask.dtype}")
    if status.shape != (n,):
        local_errors.append(f"review_status must have shape ({n},), got {status.shape}")
    if y.shape == (n,) and mask.shape == (n,):
        if np.any(mask & ((y < 0) | (y >= len(l1_code_to_index)))):
            local_errors.append("supervised y_l1 values must be in [0,16]")
        if np.any(~mask & (y != -1)):
            local_errors.append("unmasked nodes must retain y_l1=-1")
        if supervision_from_mask:
            enabled = arrays["supervision_enabled"]
            if enabled.dtype != np.bool_ or enabled.shape != (n,) or not np.array_equal(mask, enabled):
                local_errors.append("label_mask_l1 differs from final supervision_enabled")
        else:
            expected_mask = np.isin(status, list(SUPERVISED_STATUSES))
            if status.shape == (n,) and not np.array_equal(mask, expected_mask):
                local_errors.append("label_mask_l1 does not match SUGGESTED/REVIEW/CONFIRMED status policy")
            if np.any(np.isin(status, ["UNLABELED", "REJECTED"]) & mask):
                local_errors.append("UNLABELED/REJECTED nodes must not be supervised")

    field_names = meta.get("field_names", [])
    if len(field_names) != n:
        local_errors.append(f"metadata field_names length {len(field_names)} does not match N={n}")
    if len(field_names) != len(set(field_names)):
        local_errors.append("metadata field_names contains duplicates")
    if int(meta.get("node_count", -1)) != n:
        local_errors.append(f"metadata node_count {meta.get('node_count')} does not match NPZ N={n}")
    if int(meta.get("edge_count", -1)) != edge_count:
        local_errors.append(f"metadata edge_count {meta.get('edge_count')} does not match NPZ E={edge_count}")
    feature_names = meta.get("feature_names", [])
    if feature_names != list(FEATURE_NAMES):
        local_errors.append("node feature names/order differs from feature_extraction.FEATURE_NAMES")
    if int(meta.get("node_feature_dimension", -1)) != FEATURE_DIMENSION:
        local_errors.append("metadata node_feature_dimension is not 412")
    if int(meta.get("edge_feature_dimension", -1)) != EDGE_FEATURE_DIMENSION:
        local_errors.append("metadata edge_feature_dimension is not 6")
    if row.get("dataset_name", "") != meta.get("dataset_name", ""):
        local_errors.append("dataset_name differs between manifest and graph metadata")
    if local_errors:
        for reason in local_errors:
            _add_error(errors, did, reason)
        return None

    return GraphSample(
        dataset_id=did,
        dataset_name=row.get("dataset_name", ""),
        split=row["split"],
        x=torch.from_numpy(x),
        edge_index=torch.from_numpy(edge_index),
        edge_attr=torch.from_numpy(edge_attr),
        y_l1=torch.from_numpy(y),
        label_mask_l1=torch.from_numpy(mask),
        field_names=tuple(field_names),
        review_status=tuple(status.tolist()),
    )


def load_graph_dataset(
    graph_dir: str | Path = DEFAULT_GRAPH_DIR,
    manifest_path: str | Path = DEFAULT_MANIFEST,
    metadata_path: str | Path = DEFAULT_METADATA,
    *,
    strict: bool = True,
) -> LoadedGraphDataset:
    """Load all manifest graphs separately and validate their stored arrays.

    In strict mode any missing/invalid sample raises GraphDataValidationError.
    With ``strict=False``, valid samples and the complete error list are returned,
    which is useful for producing diagnostics without hiding failed graph IDs.
    """
    graph_dir = Path(graph_dir).resolve()
    manifest_path = Path(manifest_path).resolve()
    metadata_path = Path(metadata_path).resolve()
    if metadata_path == DEFAULT_METADATA.resolve() and graph_dir != DEFAULT_GRAPH_DIR.resolve():
        metadata_path = graph_dir / 'graph_metadata.json'
    if metadata_path.is_file():
        try:
            schema_version = json.loads(metadata_path.read_text(encoding='utf-8')).get('assembly_schema_version')
        except (OSError, ValueError):
            schema_version = None
        if schema_version == 3:
            return load_verified_graph_dataset(graph_dir, split_manifest=manifest_path,
                                               metadata_path=metadata_path, strict=strict)
    errors: list[dict[str, str]] = []
    manifest, manifest_errors = _read_manifest(manifest_path)
    errors.extend(manifest_errors)
    try:
        graph_meta = json.loads(metadata_path.read_text(encoding="utf-8"))
    except Exception as exc:
        graph_meta = {}
        _add_error(errors, "<metadata>", f"Cannot read graph metadata {metadata_path}: {exc}")

    l1_code_to_index = graph_meta.get("label_maps", {}).get("l1_code_to_index", {})
    expected_map = {code: index for index, code in enumerate(EXPECTED_L1_CODES)}
    if l1_code_to_index != expected_map:
        _add_error(errors, "<metadata>", f"L1 code/index mapping mismatch: expected {expected_map}, found {l1_code_to_index}")
    l1_index_to_code = {index: code for code, index in l1_code_to_index.items()}
    if graph_meta.get("node_feature_dimension") != FEATURE_DIMENSION:
        _add_error(errors, "<metadata>", "Global node_feature_dimension is not 412")
    if graph_meta.get("edge_feature_dimension") != EDGE_FEATURE_DIMENSION:
        _add_error(errors, "<metadata>", "Global edge_feature_dimension is not 6")
    if len(FEATURE_NAMES) != FEATURE_DIMENSION:
        _add_error(errors, "<feature-schema>", f"Feature definition has {len(FEATURE_NAMES)} names, expected 412")
    if len(EDGE_FEATURE_NAMES) != EDGE_FEATURE_DIMENSION:
        _add_error(errors, "<edge-schema>", f"Edge definition has {len(EDGE_FEATURE_NAMES)} names, expected 6")

    manifest_ids = {row["dataset_id"] for row in manifest}
    metadata_ids = set(graph_meta.get("graphs", {}))
    for did in sorted(manifest_ids - metadata_ids):
        _add_error(errors, did, "Manifest dataset_id has no graph metadata record")
    for did in sorted(metadata_ids - manifest_ids):
        _add_error(errors, did, "Graph metadata dataset_id is absent from manifest")

    expected_files = set()
    for did, meta in graph_meta.get("graphs", {}).items():
        rel = meta.get("sample_file", "")
        sample_path = (graph_dir / rel).resolve()
        if sample_path.is_relative_to(graph_dir) and sample_path.suffix.lower() == ".npz":
            expected_files.add(sample_path)
    actual_files = {path.resolve() for path in (graph_dir / "samples").glob("*.npz")}
    for path in sorted(actual_files - expected_files):
        _add_error(errors, path.stem, f"Unreferenced NPZ found in samples directory: {path}")
    for path in sorted(expected_files - actual_files):
        # Missing files are also reported with their dataset_id by _load_one.
        pass

    graphs: list[GraphSample] = []
    for row in manifest:
        sample = _load_one(row, graph_dir, graph_meta, l1_code_to_index, errors)
        if sample is not None:
            graphs.append(sample)
    if len(graphs) != 126:
        _add_error(errors, "<dataset>", f"Successfully loaded {len(graphs)} of 126 expected Graphs")

    status_counts = Counter(status for graph in graphs for status in graph.review_status)
    split_summary: dict[str, Any] = {}
    for split, expected_count in EXPECTED_SPLITS.items():
        selected = [graph for graph in graphs if graph.split == split]
        class_counts = {code: 0 for code in EXPECTED_L1_CODES}
        class_graph_counts = {code: 0 for code in EXPECTED_L1_CODES}
        for graph in selected:
            labels = graph.y_l1[graph.label_mask_l1].numpy()
            for index, code in enumerate(EXPECTED_L1_CODES):
                amount = int(np.sum(labels == index))
                class_counts[code] += amount
                class_graph_counts[code] += int(amount > 0)
        split_summary[split] = {
            "graph_count": len(selected),
            "expected_graph_count": expected_count,
            "node_count": sum(graph.x.shape[0] for graph in selected),
            "edge_count": sum(graph.edge_index.shape[1] for graph in selected),
            "supervised_node_count": sum(int(graph.label_mask_l1.sum()) for graph in selected),
            "suggested_count": sum(graph.review_status.count("SUGGESTED") for graph in selected),
            "review_count": sum(graph.review_status.count("REVIEW") for graph in selected),
            "l1_node_counts": class_counts,
            "l1_graph_counts": class_graph_counts,
        }
    report = {
        "overall_pass": not errors and len(graphs) == 126,
        "loaded_graph_count": len(graphs),
        "expected_graph_count": 126,
        "split_counts": {split: sum(row["split"] == split for row in manifest) for split in EXPECTED_SPLITS},
        "total_node_count": sum(graph.x.shape[0] for graph in graphs),
        "total_edge_count": sum(graph.edge_index.shape[1] for graph in graphs),
        "supervised_node_count": sum(int(graph.label_mask_l1.sum()) for graph in graphs),
        "status_counts": dict(status_counts),
        "feature_dimension": FEATURE_DIMENSION,
        "feature_names_match": len(FEATURE_NAMES) == FEATURE_DIMENSION and all(
            graph_meta.get("graphs", {}).get(g.dataset_id, {}).get("feature_names") == list(FEATURE_NAMES)
            for g in graphs
        ),
        "edge_feature_dimension": EDGE_FEATURE_DIMENSION,
        "edge_feature_names": list(EDGE_FEATURE_NAMES),
        "edge_feature_names_embedded_in_npz_or_metadata": False,
        "edge_feature_order_source": "machine_learning.edge_features.EDGE_FEATURE_NAMES",
        "split_summary": split_summary,
        "failed_graph_count": len({error["dataset_id"] for error in errors if not error["dataset_id"].startswith("<")}),
        "error_count": len(errors),
        "errors": errors,
    }
    dataset = LoadedGraphDataset(graphs, l1_code_to_index, l1_index_to_code, report)
    if strict and not report["overall_pass"]:
        raise GraphDataValidationError(report)
    return dataset


def load_verified_graph_dataset(
    graph_dir: str | Path = PROJECT_ROOT / 'machine_learning/graph_assembly/output_verified_224',
    *,
    split_manifest: str | Path | None = None,
    metadata_path: str | Path | None = None,
    strict: bool = True,
) -> LoadedGraphDataset:
    """Load verified graphs without assigning train/validation/test splits.

    The saved supervision mask is authoritative. Consumers must use the returned
    code/index mapping when interpreting logits. Split assignment is a separate step.
    """
    graph_dir = Path(graph_dir).resolve()
    meta = json.loads((Path(metadata_path) if metadata_path else graph_dir / 'graph_metadata.json').read_text(encoding='utf-8'))
    codes = tuple(f'L{i:02d}' for i in range(1, 18) if i != 14)
    mapping = meta.get('label_maps', {}).get('l1_code_to_index', {})
    errors: list[dict[str, str]] = []
    if mapping != {code: i for i, code in enumerate(codes)}:
        _add_error(errors, '<metadata>', 'Verified L1 mapping does not match the 16-class schema')
    if meta.get('node_feature_dimension') != FEATURE_DIMENSION or meta.get('edge_feature_dimension') != EDGE_FEATURE_DIMENSION:
        _add_error(errors, '<metadata>', 'Verified feature dimensions do not match the schema')
    assignments = {}
    if split_manifest is not None:
        try:
            with Path(split_manifest).open(encoding='utf-8-sig', newline='') as f:
                rows = list(csv.DictReader(f))
            group_splits = {}
            for row in rows:
                did, split, gid = row['dataset_id'], row['split'], row['group_id']
                if did in assignments or split not in EXPECTED_SPLITS or not gid:
                    _add_error(errors, did, 'Invalid or duplicate verified split assignment')
                if gid in group_splits and group_splits[gid] != split:
                    _add_error(errors, did, f'Group {gid} crosses splits')
                group_splits[gid] = split
                assignments[did] = row
            if set(assignments) != set(meta.get('graphs', {})):
                _add_error(errors, '<manifest>', 'Verified split IDs differ from graph metadata')
        except (OSError, KeyError, ValueError) as exc:
            _add_error(errors, '<manifest>', f'Cannot read verified split manifest: {exc}')
    graphs = []
    for did, info in meta.get('graphs', {}).items():
        assignment = assignments.get(did, {})
        if assignment and assignment.get('dataset_name') != info['dataset_name']:
            _add_error(errors, did, 'Dataset name differs between verified manifest and metadata')
        row = {'dataset_id': did, 'dataset_name': info['dataset_name'], 'split': assignment.get('split', 'unassigned')}
        graph = _load_one(row, graph_dir, meta, mapping, errors, supervision_from_mask=True)
        if graph is not None:
            graphs.append(graph)
    counts = {code: 0 for code in codes}
    coverage = {code: 0 for code in codes}
    for graph in graphs:
        labels = graph.y_l1[graph.label_mask_l1].numpy()
        for i, code in enumerate(codes):
            n = int(np.sum(labels == i))
            counts[code] += n
            coverage[code] += int(n > 0)
    split_summary = {}
    for split in (*EXPECTED_SPLITS, 'unassigned'):
        selected = [g for g in graphs if g.split == split]
        if not selected:
            continue
        class_counts = {code: 0 for code in codes}
        class_coverage = {code: 0 for code in codes}
        for g in selected:
            labels = g.y_l1[g.label_mask_l1].numpy()
            for i, code in enumerate(codes):
                n = int(np.sum(labels == i)); class_counts[code] += n; class_coverage[code] += int(n > 0)
        split_summary[split] = {'graph_count': len(selected), 'node_count': sum(g.x.shape[0] for g in selected),
                                'supervised_node_count': sum(int(g.label_mask_l1.sum()) for g in selected),
                                'l1_node_counts': class_counts, 'l1_graph_counts': class_coverage}
    report = {'overall_pass': not errors, 'loaded_graph_count': len(graphs),
              'total_node_count': sum(g.x.shape[0] for g in graphs),
              'total_edge_count': sum(g.edge_index.shape[1] for g in graphs),
              'supervised_node_count': sum(int(g.label_mask_l1.sum()) for g in graphs),
              'l1_node_counts': counts, 'l1_graph_counts': coverage, 'split_summary': split_summary, 'errors': errors}
    if strict and errors:
        raise GraphDataValidationError(report)
    return LoadedGraphDataset(graphs, mapping, {i: c for c, i in mapping.items()}, report)
