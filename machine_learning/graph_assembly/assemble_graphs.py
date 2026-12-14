"""Assemble independent field graphs for validation-successful Manifest datasets."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from machine_learning.dataset_discovery.manifest import DEFAULT_MANIFEST, DatasetManifest, PROJECT_DIR
from machine_learning.edge_features import EDGE_FEATURE_DIMENSION, extract_edge_features
from machine_learning.feature_extraction import FEATURE_DIMENSION, extract_features
from machine_learning.feature_extraction.config import EMBEDDING_MODEL

PACKAGE_DIR = Path(__file__).resolve().parent
ANNOTATIONS = PROJECT_DIR / "machine_learning" / "semantic_annotation" / "annotation_review.csv"
LABEL_RULES = PROJECT_DIR / "machine_learning" / "semantic_annotation" / "rules.json"
OUTPUT_DIR = PACKAGE_DIR / "output"
SAMPLES_DIR = OUTPUT_DIR / "samples"
REPORT_PATH = OUTPUT_DIR / "graph_assembly_report.csv"
METADATA_PATH = OUTPUT_DIR / "graph_metadata.json"
STALE_DIR = OUTPUT_DIR / "stale"
ASSEMBLY_SCHEMA_VERSION = 1

REPORT_FIELDS = [
    "dataset_id", "dataset_name", "node_count", "edge_count", "feature_dimension",
    "edge_feature_dimension", "labelled_node_count", "excluded_node_count",
    "assembly_status", "graph_file", "input_hash", "error_message",
]


@dataclass
class GraphSample:
    """One independent graph; unlabeled nodes have y=-1 and label_mask=False."""

    x: np.ndarray
    edge_index: np.ndarray
    edge_attr: np.ndarray
    y: np.ndarray
    label_mask: np.ndarray
    dataset_id: str
    field_names: list[str]
    label_map: dict[str, int]
    label_names: dict[str, str]


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _safe_id(dataset_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", dataset_id).strip("._") or "dataset"


def _label_maps() -> tuple[dict[str, int], dict[str, str]]:
    definitions = json.loads(LABEL_RULES.read_text(encoding="utf-8-sig"))
    expected = [f"L{i:02}" for i in range(1, 11)]
    if list(definitions) != expected:
        raise ValueError(f"Expected the established L01-L10 taxonomy, got {list(definitions)}")
    return ({label_id: index for index, label_id in enumerate(expected)},
            {label_id: definitions[label_id]["name"] for label_id in expected})


def _annotations_by_dataset(path: Path) -> dict[str, list[dict[str, str]]]:
    grouped: dict[str, list[dict[str, str]]] = {}
    for row in _read_csv(path):
        grouped.setdefault(row.get("dataset_id", "").strip(), []).append(row)
    return grouped


def _active_annotation_payload(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    active = []
    for row in rows:
        record_status = row.get("record_status", "Active").strip().casefold()
        if record_status not in {"", "active"}:
            continue
        active.append({
            "field_name": row.get("field_name", "").strip(),
            "semantic_label": row.get("semantic_label", "").strip(),
            "review_status": row.get("review_status", "").strip(),
            "record_status": row.get("record_status", "Active").strip() or "Active",
        })
    return sorted(active, key=lambda row: row["field_name"])


def _labels_for_dataset(rows: list[dict[str, str]], label_map: dict[str, int]) -> dict[str, int]:
    labels: dict[str, int] = {}
    for row in _active_annotation_payload(rows):
        status = row["review_status"].casefold()
        if status not in {"suggested", "confirmed"}:
            continue
        match = re.match(r"^(L\d{2})(?:\s|$)", row["semantic_label"])
        if not match or match.group(1) not in label_map:
            continue
        field_name = row["field_name"]
        if field_name in labels:
            raise ValueError(f"Duplicate active annotation for ({row.get('dataset_id', '')}, {field_name})")
        labels[field_name] = label_map[match.group(1)]
    return labels


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _input_fingerprint(path: Path, annotation_rows: list[dict[str, str]]) -> str:
    payload = {
        "assembly_schema_version": ASSEMBLY_SCHEMA_VERSION,
        "data_sha256": _sha256_file(path),
        "active_annotations": _active_annotation_payload(annotation_rows),
        "embedding_model": EMBEDDING_MODEL,
        "node_feature_dimension": FEATURE_DIMENSION,
        "edge_feature_dimension": EDGE_FEATURE_DIMENSION,
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _resolve_path(file_path: str, project_root: Path) -> Path:
    path = Path(file_path)
    return path if path.is_absolute() else project_root / path


def _stored_path(path: Path, project_root: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(project_root.resolve()))
    except ValueError:
        return str(resolved)


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent,
                                         prefix=f".{path.name}.", suffix=".tmp", delete=False) as handle:
            temp_path = Path(handle.name)
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        os.replace(temp_path, path)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()


def _atomic_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8-sig", newline="", dir=path.parent,
                                         prefix=f".{path.name}.", suffix=".tmp", delete=False) as handle:
            temp_path = Path(handle.name)
            writer = csv.DictWriter(handle, fieldnames=REPORT_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temp_path, path)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()


def _atomic_save_sample(path: Path, sample: GraphSample) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile("wb", dir=path.parent, prefix=f".{path.stem}.",
                                         suffix=".npz", delete=False) as handle:
            temp_path = Path(handle.name)
            np.savez_compressed(handle, x=sample.x, edge_index=sample.edge_index,
                                edge_attr=sample.edge_attr, y=sample.y,
                                label_mask=sample.label_mask)
        os.replace(temp_path, path)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()


def _archive_stale(sample_path: Path, stale_dir: Path) -> str:
    if not sample_path.exists():
        return ""
    stale_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    target = stale_dir / f"{sample_path.stem}.{timestamp}{sample_path.suffix}"
    suffix = 1
    while target.exists():
        target = stale_dir / f"{sample_path.stem}.{timestamp}.{suffix}{sample_path.suffix}"
        suffix += 1
    shutil.move(str(sample_path), str(target))
    return str(target)


def _load_metadata(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _sample_metadata(dataset_id: str, sample_path: Path, output_dir: Path,
                     field_names: list[str], feature_names: tuple[str, ...] | list[str],
                     field_types: dict[str, str], fingerprint: str, sample: GraphSample,
                     assembly_status: str = "Success", error_message: str = "") -> dict[str, Any]:
    return {
        "dataset_id": dataset_id,
        "field_names": field_names,
        "feature_names": list(feature_names),
        "field_types": field_types,
        "label_map": sample.label_map,
        "label_names": sample.label_names,
        "label_policy": "Suggested and Confirmed labels are included; Review, inactive, and blank labels use y=-1 and label_mask=false.",
        "sample_file": str(sample_path.relative_to(output_dir)) if assembly_status == "Success" else "",
        "input_fingerprint": fingerprint,
        "node_count": int(sample.x.shape[0]),
        "edge_count": int(sample.edge_index.shape[1]),
        "feature_dimension": int(sample.x.shape[1]),
        "edge_feature_dimension": int(sample.edge_attr.shape[1]),
        "labelled_node_count": int(sample.label_mask.sum()),
        "excluded_node_count": int((~sample.label_mask).sum()),
        "assembly_status": assembly_status,
        "error_message": error_message,
    }


def _error_metadata(dataset_id: str, label_map: dict[str, int], label_names: dict[str, str],
                    fingerprint: str, error_message: str) -> dict[str, Any]:
    return {
        "dataset_id": dataset_id, "field_names": [], "feature_names": [], "field_types": {},
        "label_map": label_map, "label_names": label_names, "label_policy": "",
        "sample_file": "", "input_fingerprint": fingerprint, "node_count": 0,
        "edge_count": 0, "feature_dimension": 0, "edge_feature_dimension": 0,
        "labelled_node_count": 0, "excluded_node_count": 0,
        "assembly_status": "Failed", "error_message": error_message,
    }


def _report_row(dataset_id: str, dataset_name: str, *, status: str,
                metadata: dict[str, Any] | None = None, graph_file: str = "",
                input_hash: str = "", error_message: str = "") -> dict[str, str]:
    meta = metadata or {}
    return {
        "dataset_id": dataset_id,
        "dataset_name": dataset_name,
        "node_count": str(meta.get("node_count", 0)),
        "edge_count": str(meta.get("edge_count", 0)),
        "feature_dimension": str(meta.get("feature_dimension", 0)),
        "edge_feature_dimension": str(meta.get("edge_feature_dimension", 0)),
        "labelled_node_count": str(meta.get("labelled_node_count", 0)),
        "excluded_node_count": str(meta.get("excluded_node_count", 0)),
        "assembly_status": status,
        "graph_file": graph_file,
        "input_hash": input_hash,
        "error_message": error_message,
    }


def assemble_graphs(*, manifest_path: Path = DEFAULT_MANIFEST,
                    annotations_path: Path = ANNOTATIONS,
                    output_dir: Path = OUTPUT_DIR,
                    project_root: Path = PROJECT_DIR,
                    model=None,
                    retry_failed: bool = False,
                    dataset_ids: set[str] | None = None) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Build independent graphs for validated datasets listed in the Manifest.

    Successful samples are skipped only when both the Manifest and metadata carry
    the current source/annotation fingerprint and the referenced NPZ still exists.
    ``retry_failed`` selects failed Manifest rows; ``dataset_ids`` limits processing
    to selected IDs and lets a single failed dataset be explicitly retried.
    """
    label_map, label_names = _label_maps()
    manifest = DatasetManifest(manifest_path)
    annotation_rows = _annotations_by_dataset(annotations_path)
    old_meta = _load_metadata(output_dir / "graph_metadata.json")
    graphs: dict[str, Any] = dict(old_meta.get("graphs", {}))
    samples_dir = output_dir / "samples"
    stale_dir = output_dir / "stale"
    output_dir.mkdir(parents=True, exist_ok=True)

    owners: dict[str, list[str]] = {}
    for dataset_id in manifest.records:
        owners.setdefault(_safe_id(dataset_id), []).append(dataset_id)
    collisions = {dataset_id for ids in owners.values() if len(ids) > 1 for dataset_id in ids}

    model_load_attempted = model is not None
    model_load_error: Exception | None = None
    report: list[dict[str, str]] = []
    manifest_updates: dict[str, dict[str, object]] = {}

    for dataset_id, record in manifest.records.items():
        dataset_name = record.get("dataset_name", "")
        if record.get("validation_status") != "Success":
            report.append(_report_row(dataset_id, dataset_name,
                                      status=f"Skipped: validation status {record.get('validation_status') or 'unset'}"))
            continue
        if dataset_ids is not None and dataset_id not in dataset_ids:
            report.append(_report_row(dataset_id, dataset_name, status="Skipped: not selected"))
            continue
        if retry_failed and record.get("graph_status") != "Failed":
            report.append(_report_row(dataset_id, dataset_name, status="Skipped: not failed"))
            continue
        if not retry_failed and record.get("graph_status") == "Failed" and dataset_ids is None:
            report.append(_report_row(dataset_id, dataset_name, status="Skipped: failed; use --retry-failed"))
            continue

        sample_path = samples_dir / f"{_safe_id(dataset_id)}.npz"
        fingerprint = ""
        previous_meta = graphs.get(dataset_id, {})
        try:
            if dataset_id in collisions:
                raise ValueError(f"Dataset ID filename collision after sanitizing: {_safe_id(dataset_id)}")
            data_path = _resolve_path(record.get("file_path", ""), project_root)
            if not record.get("file_path") or not data_path.is_file():
                raise FileNotFoundError(f"Validated input file not found: {data_path}")
            ds_annotations = annotation_rows.get(dataset_id, [])
            fingerprint = _input_fingerprint(data_path, ds_annotations)

            metadata_sample = previous_meta.get("sample_file", "")
            metadata_path = output_dir / metadata_sample if metadata_sample else sample_path
            manifest_path_value = record.get("graph_output_path", "")
            manifest_sample = _resolve_path(manifest_path_value, project_root) if manifest_path_value else metadata_path
            unchanged = (
                record.get("graph_status") == "Success"
                and record.get("graph_input_hash") == fingerprint
                and previous_meta.get("input_fingerprint") == fingerprint
                and manifest_sample.is_file()
                and metadata_path.is_file()
            )
            if unchanged:
                report.append(_report_row(dataset_id, dataset_name, status="Skipped: unchanged",
                                          metadata=previous_meta,
                                          graph_file=record.get("graph_output_path", ""),
                                          input_hash=fingerprint))
                continue

            if model is None:
                if not model_load_attempted:
                    model_load_attempted = True
                    try:
                        from sentence_transformers import SentenceTransformer

                        model = SentenceTransformer(EMBEDDING_MODEL)
                    except Exception as exc:
                        model_load_error = exc
                if model_load_error is not None:
                    raise RuntimeError(f"Could not initialize embedding model: {model_load_error}") from model_load_error

            # Move an old artifact out of the active sample directory before
            # processing. A failed refresh can therefore never look like Success.
            if sample_path.exists():
                _archive_stale(sample_path, stale_dir)

            x, field_names, feature_names, field_types = extract_features(data_path, model=model)
            edge_index, edge_attr = extract_edge_features(
                data_path, x, field_names=field_names, field_types=field_types
            )
            field_labels = _labels_for_dataset(ds_annotations, label_map)
            y = np.full(len(field_names), -1, dtype=np.int64)
            label_mask = np.zeros(len(field_names), dtype=np.bool_)
            for index, field_name in enumerate(field_names):
                if field_name in field_labels:
                    y[index] = field_labels[field_name]
                    label_mask[index] = True

            sample = GraphSample(x, edge_index, edge_attr, y, label_mask,
                                 dataset_id, field_names, label_map, label_names)
            if sample.x.shape != (len(field_names), FEATURE_DIMENSION):
                raise ValueError(f"Unexpected node feature shape: {sample.x.shape}")
            if sample.edge_attr.shape != (sample.edge_index.shape[1], EDGE_FEATURE_DIMENSION):
                raise ValueError(f"Unexpected edge feature shape: {sample.edge_attr.shape}")
            if sample.edge_index.shape[1] != len(field_names) * (len(field_names) - 1):
                raise ValueError("Edge count does not match fully connected graph design")

            _atomic_save_sample(sample_path, sample)
            meta = _sample_metadata(dataset_id, sample_path, output_dir, field_names,
                                    feature_names, field_types, fingerprint, sample)
            graphs[dataset_id] = meta
            output_path = _stored_path(sample_path, project_root)
            manifest_updates[dataset_id] = {
                "status": "Success", "input_hash": fingerprint,
                "output_path": output_path, "error_message": "",
            }
            report.append(_report_row(dataset_id, dataset_name, status="Success", metadata=meta,
                                      graph_file=output_path, input_hash=fingerprint))
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            archived = ""
            if sample_path.exists():
                try:
                    archived = _archive_stale(sample_path, stale_dir)
                except Exception as archive_exc:
                    message += f"; stale sample could not be archived: {type(archive_exc).__name__}: {archive_exc}"
            graphs[dataset_id] = _error_metadata(dataset_id, label_map, label_names, fingerprint, message)
            manifest_updates[dataset_id] = {
                "status": "Failed", "input_hash": fingerprint,
                "output_path": "", "error_message": message,
            }
            report.append(_report_row(dataset_id, dataset_name,
                                      status=f"Failed: {type(exc).__name__}",
                                      graph_file=f"Archived stale sample: {archived}" if archived else "",
                                      input_hash=fingerprint, error_message=message))

    if manifest_updates:
        manifest.update_graph_results(manifest_updates)

    metadata = {"label_map": label_map, "label_names": label_names,
                "graphs": graphs, "feature_dimension": FEATURE_DIMENSION,
                "edge_feature_dimension": EDGE_FEATURE_DIMENSION,
                "assembly_schema_version": ASSEMBLY_SCHEMA_VERSION}
    _atomic_json(output_dir / "graph_metadata.json", metadata)
    _atomic_csv(output_dir / "graph_assembly_report.csv", report)
    return report, metadata


def load_graph_sample(sample_path: Path, metadata_path: Path = METADATA_PATH) -> GraphSample:
    """Load a saved sample into the unified downstream training input structure."""
    metadata_all = json.loads(metadata_path.read_text(encoding="utf-8"))
    with np.load(sample_path, allow_pickle=False) as arrays:
        dataset_id = next((key for key, value in metadata_all["graphs"].items()
                           if Path(value.get("sample_file", "")).name == sample_path.name
                           and value.get("assembly_status") == "Success"), None)
        if dataset_id is None:
            raise KeyError(f"No successful graph metadata entry for {sample_path}")
        meta = metadata_all["graphs"][dataset_id]
        return GraphSample(
            arrays["x"], arrays["edge_index"], arrays["edge_attr"], arrays["y"],
            arrays["label_mask"], dataset_id, meta["field_names"],
            metadata_all["label_map"], metadata_all["label_names"],
        )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--annotations", type=Path, default=ANNOTATIONS)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--project-root", type=Path, default=PROJECT_DIR)
    parser.add_argument("--retry-failed", action="store_true", help="Process only Manifest rows with graph_status=Failed")
    parser.add_argument("--dataset-id", action="append", dest="dataset_ids",
                        help="Restrict to this ID; may be supplied more than once")
    args = parser.parse_args(argv)
    report, _ = assemble_graphs(
        manifest_path=args.manifest, annotations_path=args.annotations,
        output_dir=args.output_dir, project_root=args.project_root,
        retry_failed=args.retry_failed,
        dataset_ids=set(args.dataset_ids) if args.dataset_ids else None,
    )
    for row in report:
        print("\t".join(row[field] for field in ("dataset_id", "node_count", "edge_count",
                                                   "labelled_node_count", "excluded_node_count",
                                                   "assembly_status", "error_message")))
    print(f"Report: {args.output_dir / 'graph_assembly_report.csv'}")


if __name__ == "__main__":
    main()
