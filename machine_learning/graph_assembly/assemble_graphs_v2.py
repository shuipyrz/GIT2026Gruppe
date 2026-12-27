"""Assemble v2 graph samples from cached features and hierarchical labels."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from machine_learning.dataset_discovery.manifest import PROJECT_DIR
from machine_learning.semantic_annotation.v2.annotate_fields import read_csv
from machine_learning.semantic_annotation.v2.annotate_fields import write_csv_atomic
from machine_learning.semantic_annotation.v2.annotate_fields import load_taxonomy


PACKAGE_DIR = Path(__file__).resolve().parent
DEFAULT_MANIFEST = PROJECT_DIR / "machine_learning/dataset_filtering/output/revised/selected_data/selected_dataset_manifest.csv"
SOURCE_GRAPH_DIR = PACKAGE_DIR / "output"
SOURCE_METADATA = SOURCE_GRAPH_DIR / "graph_metadata.json"
CANDIDATES_PATH = PROJECT_DIR / "machine_learning/semantic_annotation/v2/output/semantic_annotation_candidates.csv"
OUTPUT_DIR = PACKAGE_DIR / "output_v2"
SAMPLES_DIR = OUTPUT_DIR / "samples"
METADATA_PATH = OUTPUT_DIR / "graph_metadata.json"
REPORT_PATH = OUTPUT_DIR / "graph_assembly_report.csv"
REPORT_FIELDS = [
    "dataset_id", "dataset_name", "node_count", "edge_count", "node_feature_dimension",
    "edge_feature_dimension", "usable_label_count", "masked_label_count", "assembly_status",
    "graph_file", "error_message",
]
USABLE_STATUSES = {"SUGGESTED", "REVIEW", "CONFIRMED"}


def _read_manifest(path: Path) -> list[dict[str, str]]:
    _, rows = read_csv(path)
    return [row for row in rows if row.get("validation_status", "").strip() == "Success"]


def _safe_id(dataset_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", dataset_id).strip("._") or "dataset"


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent,
                                         prefix=f".{path.name}.", suffix=".tmp", delete=False) as handle:
            temp_path = Path(handle.name)
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        for attempt in range(8):
            try:
                os.replace(temp_path, path)
                break
            except PermissionError:
                if attempt == 7:
                    raise
                time.sleep(0.5 * (attempt + 1))
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()


def _atomic_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile("wb", dir=path.parent, prefix=f".{path.stem}.",
                                         suffix=".npz", delete=False) as handle:
            temp_path = Path(handle.name)
            np.savez_compressed(handle, **arrays)
        for attempt in range(8):
            try:
                os.replace(temp_path, path)
                break
            except PermissionError:
                if attempt == 7:
                    raise
                time.sleep(0.5 * (attempt + 1))
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_annotations(path: Path) -> dict[tuple[str, str], dict[str, str]]:
    _, rows = read_csv(path)
    annotations: dict[tuple[str, str], dict[str, str]] = {}
    for row in rows:
        key = (row.get("dataset_id", "").strip(), row.get("field_name", "").strip())
        if not all(key):
            raise ValueError("Candidate row is missing dataset_id or field_name")
        if key in annotations:
            raise ValueError(f"Duplicate annotation candidate for {key}")
        annotations[key] = row
    return annotations


def _load_source_sample(dataset_id: str, source_meta: dict[str, Any]) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    graph_meta = source_meta.get("graphs", {}).get(dataset_id)
    if not graph_meta or graph_meta.get("assembly_status") != "Success":
        raise ValueError(f"No successful source graph metadata for {dataset_id}")
    relative_sample = graph_meta.get("sample_file", "")
    if not relative_sample:
        raise ValueError(f"Missing source sample path for {dataset_id}")
    sample_path = SOURCE_GRAPH_DIR / relative_sample
    if not sample_path.is_file():
        raise FileNotFoundError(f"Cached graph sample not found: {sample_path}")
    with np.load(sample_path, allow_pickle=False) as sample:
        arrays = {key: sample[key].copy() for key in ("x", "edge_index", "edge_attr")}
    return arrays, graph_meta


def assemble(manifest_path: Path = DEFAULT_MANIFEST,
             candidates_path: Path = CANDIDATES_PATH,
             output_dir: Path = OUTPUT_DIR) -> dict[str, Any]:
    l1_map, l2_map, _ = load_taxonomy()
    l1_codes = list(l1_map)
    l2_codes = list(l2_map)
    l1_index = {code: index for index, code in enumerate(l1_codes)}
    l2_index = {code: index for index, code in enumerate(l2_codes)}
    manifest_rows = _read_manifest(manifest_path)
    if len(manifest_rows) != 126:
        raise ValueError(f"Expected 126 selected datasets, found {len(manifest_rows)}")
    source_meta = json.loads(SOURCE_METADATA.read_text(encoding="utf-8"))
    annotations = _load_annotations(candidates_path)
    report: list[dict[str, str]] = []
    graphs: dict[str, Any] = {}
    total_statuses: Counter[str] = Counter()
    all_seen_annotation_keys: set[tuple[str, str]] = set()

    for dataset in manifest_rows:
        dataset_id = dataset["dataset_id"].strip()
        dataset_name = dataset.get("dataset_name", "")
        csv_path = PROJECT_DIR / dataset["file_path"].replace("\\", "/")
        try:
            if not csv_path.is_file():
                raise FileNotFoundError(f"Selected CSV not found: {csv_path}")
            with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
                field_names = list(csv.reader(handle).__next__())
            if len(field_names) != len(set(field_names)):
                raise ValueError(f"Duplicate field names in CSV for {dataset_id}")

            source_arrays, source_graph_meta = _load_source_sample(dataset_id, source_meta)
            if list(source_graph_meta.get("field_names", [])) != field_names:
                raise ValueError(f"Cached graph node order does not match CSV fields for {dataset_id}")
            x = source_arrays["x"]
            edge_index = source_arrays["edge_index"]
            edge_attr = source_arrays["edge_attr"]
            node_count = len(field_names)
            if x.ndim != 2 or x.shape[0] != node_count:
                raise ValueError(f"Cached node feature shape mismatch for {dataset_id}: {x.shape}")
            if edge_index.ndim != 2 or edge_index.shape[0] != 2:
                raise ValueError(f"Invalid edge_index shape for {dataset_id}: {edge_index.shape}")
            if edge_attr.ndim != 2 or edge_attr.shape[0] != edge_index.shape[1]:
                raise ValueError(f"Cached edge feature shape mismatch for {dataset_id}")

            y_l1 = np.full(node_count, -1, dtype=np.int64)
            y_l2 = np.full(node_count, -1, dtype=np.int64)
            label_mask = np.zeros(node_count, dtype=np.bool_)
            review_status = np.full(node_count, "MISSING", dtype="U16")
            annotation_method = np.full(node_count, "", dtype="U16")
            confidence = np.full(node_count, np.nan, dtype=np.float32)
            for node_index, field_name in enumerate(field_names):
                key = (dataset_id, field_name)
                row = annotations.get(key)
                if row is None:
                    raise ValueError(f"No v2 annotation candidate for ({dataset_id}, {field_name})")
                all_seen_annotation_keys.add(key)
                status = row.get("review_status", "").strip().upper()
                review_status[node_index] = status or "MISSING"
                annotation_method[node_index] = row.get("annotation_method", "")[:16]
                try:
                    confidence[node_index] = float(row.get("confidence", ""))
                except (TypeError, ValueError):
                    pass
                total_statuses[status] += 1
                if status not in USABLE_STATUSES:
                    continue
                l1_code = row.get("l1_code", "").strip().upper()
                l2_code = row.get("l2_code", "").strip().upper()
                if l1_code not in l1_index or l2_code not in l2_index:
                    raise ValueError(f"Usable row has invalid L1/L2 code for ({dataset_id}, {field_name})")
                if l2_map[l2_code]["l1_code"] != l1_code:
                    raise ValueError(f"Inconsistent L1/L2 pair for ({dataset_id}, {field_name})")
                y_l1[node_index] = l1_index[l1_code]
                y_l2[node_index] = l2_index[l2_code]
                label_mask[node_index] = True

            sample_path = output_dir / "samples" / f"{_safe_id(dataset_id)}.npz"
            _atomic_npz(sample_path, {
                "x": x,
                "edge_index": edge_index,
                "edge_attr": edge_attr,
                "y_l1": y_l1,
                "y_l2": y_l2,
                "label_mask": label_mask,
                "label_mask_l1": label_mask.copy(),
                "label_mask_l2": label_mask.copy(),
                "review_status": review_status,
                "annotation_method": annotation_method,
                "confidence": confidence,
            })
            graphs[dataset_id] = {
                "dataset_name": dataset_name,
                "field_names": field_names,
                "feature_names": source_graph_meta.get("feature_names", []),
                "field_types": source_graph_meta.get("field_types", {}),
                "sample_file": str(sample_path.relative_to(output_dir)).replace("\\", "/"),
                "node_count": node_count,
                "edge_count": int(edge_index.shape[1]),
                "node_feature_dimension": int(x.shape[1]),
                "edge_feature_dimension": int(edge_attr.shape[1]),
                "usable_label_count": int(label_mask.sum()),
                "masked_label_count": int((~label_mask).sum()),
                "source_graph_sample": source_graph_meta.get("sample_file", ""),
                "source_graph_fingerprint": source_graph_meta.get("input_fingerprint", ""),
                "source_csv_sha256": _sha256(csv_path),
            }
            report.append({
                "dataset_id": dataset_id, "dataset_name": dataset_name,
                "node_count": str(node_count), "edge_count": str(edge_index.shape[1]),
                "node_feature_dimension": str(x.shape[1]),
                "edge_feature_dimension": str(edge_attr.shape[1]),
                "usable_label_count": str(int(label_mask.sum())),
                "masked_label_count": str(int((~label_mask).sum())),
                "assembly_status": "Success", "graph_file": str(sample_path), "error_message": "",
            })
        except Exception as exc:
            report.append({
                "dataset_id": dataset_id, "dataset_name": dataset_name,
                "node_count": "0", "edge_count": "0", "node_feature_dimension": "0",
                "edge_feature_dimension": "0", "usable_label_count": "0", "masked_label_count": "0",
                "assembly_status": "Failed", "graph_file": "",
                "error_message": f"{type(exc).__name__}: {exc}",
            })

    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv_atomic(output_dir / "graph_assembly_report.csv", REPORT_FIELDS, report)
    unexpected = set(annotations) - all_seen_annotation_keys
    if unexpected:
        raise ValueError(f"Candidate annotations include {len(unexpected)} fields outside the selected 126 CSVs")
    failed = [row for row in report if row["assembly_status"] != "Success"]
    if failed:
        raise RuntimeError(f"Graph assembly failed for {len(failed)} datasets; see report: {output_dir / 'graph_assembly_report.csv'}")

    metadata = {
        "assembly_schema_version": 2,
        "taxonomy_version": "2.0",
        "label_policy": "SUGGESTED, REVIEW, and CONFIRMED are usable labels for this provisional run; UNLABELED/REJECTED nodes remain in the graph with y=-1 and label_mask=false.",
        "label_status_counts": dict(total_statuses),
        "label_maps": {
            "l1_code_to_index": l1_index,
            "l1_code_to_name": {code: l1_map[code]["name"] for code in l1_codes},
            "l2_code_to_index": l2_index,
            "l2_code_to_name": {code: l2_map[code]["name"] for code in l2_codes},
            "l2_code_to_l1_code": {code: l2_map[code]["l1_code"] for code in l2_codes},
        },
        "node_feature_dimension": int(report[0]["node_feature_dimension"]) if report else 0,
        "edge_feature_dimension": int(report[0]["edge_feature_dimension"]) if report else 0,
        "annotation_candidates_sha256": _sha256(candidates_path),
        "graphs": graphs,
    }
    _atomic_json(output_dir / "graph_metadata.json", metadata)
    return metadata


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--annotations", type=Path, default=CANDIDATES_PATH)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args(argv)
    metadata = assemble(args.manifest, args.annotations, args.output_dir)
    print(f"Datasets assembled: {len(metadata['graphs'])}")
    print(f"Label statuses: {metadata['label_status_counts']}")
    print(f"Output: {args.output_dir}")


if __name__ == "__main__":
    main()
