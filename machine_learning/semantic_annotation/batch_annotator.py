"""Suggest field labels for successfully validated Manifest datasets."""

from __future__ import annotations

import argparse
import csv
import json
import os
import tempfile
from collections import Counter, OrderedDict
from pathlib import Path
from typing import Any

import pandas as pd

from machine_learning.dataset_discovery.manifest import (
    DEFAULT_MANIFEST,
    DatasetManifest,
    PROJECT_DIR,
)
from machine_learning.feature_extraction.feature_extraction import _load_table
from machine_learning.semantic_annotation.prepare_dataset_annotations import (
    LABEL_NOTES,
    OUTPUT_FIELDS,
    _label_for,
    load_labels,
)

PACKAGE_DIR = Path(__file__).resolve().parent
DEFAULT_ANNOTATIONS = PACKAGE_DIR / "annotation_review.csv"
DEFAULT_REPORT = PACKAGE_DIR / "annotation_batch_report.csv"
RECORD_STATUS_FIELD = "record_status"
ACTIVE = "Active"
ORPHANED = "Orphaned"
NOT_REVALIDATED = "Not revalidated"
ANNOTATION_STATUSES = {"Suggested", "Review", "Confirmed"}


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    if not path.exists():
        return [], []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


def _atomic_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8-sig", newline="", dir=path.parent,
            prefix=f".{path.name}.", suffix=".tmp", delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def _key(row: dict[str, Any]) -> tuple[str, str]:
    return str(row.get("dataset_id", "")).strip(), str(row.get("field_name", "")).strip()


def _resolve_path(file_path: str, project_root: Path) -> Path:
    path = Path(file_path)
    return path if path.is_absolute() else project_root / path


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str) and not value.strip():
        return True
    try:
        result = pd.isna(value)
        return bool(result) if not hasattr(result, "__len__") else False
    except (TypeError, ValueError):
        return False


def _plain(value: Any) -> Any:
    return value.item() if hasattr(value, "item") else value


def _field_records(dataset_id: str, dataset_name: str, path: Path,
                   label_names: dict[str, str]) -> list[dict[str, str]]:
    if path.suffix.casefold() not in {".csv", ".json", ".geojson"}:
        raise ValueError(f"Unsupported validated attribute file format: {path.suffix or '(none)'}")
    frame = _load_table(path)
    records = []
    for column in frame.columns:
        field_name = str(column)
        series = frame[column]
        raw_values = series.tolist()
        valid = [value for value in raw_values if not _is_missing(value)]
        examples = []
        for value in valid:
            plain = _plain(value)
            if plain not in examples:
                examples.append(plain)
            if len(examples) == 5:
                break

        kind = str(series.dtype)
        if kind == "object":
            kind = "str"
        label_id = _label_for(dataset_name, field_name)
        if label_id:
            label = f"{label_id} {label_names[label_id]}"
            status = "Suggested"
            note = f"初步建议：{LABEL_NOTES[label_id]} 依据字段名与当前数据集背景提出，示例值用于复核；尚未人工确认。"
        else:
            label = ""
            status = "Review"
            note = "字段名或实际样例不足以可靠确定一级类别；请结合该数据集语义人工审核，不自动归入 L10。"

        total = len(raw_values)
        records.append({
            "dataset_id": dataset_id,
            "dataset_name": dataset_name,
            "field_name": field_name,
            "data_type": kind,
            "example_values": json.dumps(examples, ensure_ascii=False, default=str),
            "non_null_count": str(len(valid)),
            "missing_ratio": str((total - len(valid)) / total if total else 0.0),
            "semantic_label": label,
            "review_status": status,
            "annotation_note": note,
            RECORD_STATUS_FIELD: ACTIVE,
        })
    return records


def _dataset_annotation_status(rows: list[dict[str, Any]]) -> tuple[str, Counter[str]]:
    counts = Counter(row.get("review_status", "") for row in rows if row.get(RECORD_STATUS_FIELD, ACTIVE) == ACTIVE)
    if counts["Review"]:
        status = "Review"
    elif counts["Suggested"]:
        status = "Suggested"
    elif counts["Confirmed"]:
        status = "Confirmed"
    else:
        status = "Pending"
    return status, counts


def run_batch(manifest_path: Path = DEFAULT_MANIFEST,
              annotations_path: Path = DEFAULT_ANNOTATIONS,
              report_path: Path = DEFAULT_REPORT,
              project_root: Path = PROJECT_DIR,
              dataset_ids: set[str] | None = None) -> list[dict[str, str]]:
    """Merge suggestions for all validated Manifest datasets, preserving existing review rows."""
    label_names = load_labels()
    expected_ids = [f"L{i:02}" for i in range(1, 11)]
    if list(label_names) != expected_ids:
        raise ValueError(f"Expected the existing L01-L10 categories, got {list(label_names)}")

    manifest = DatasetManifest(manifest_path)
    existing_fields, existing_rows = _read_csv(annotations_path)
    previous: OrderedDict[tuple[str, str], dict[str, str]] = OrderedDict()
    for row in existing_rows:
        key = _key(row)
        if key in previous:
            raise ValueError(f"Duplicate annotation key in existing file: {key}")
        previous[key] = dict(row)

    output: OrderedDict[tuple[str, str], dict[str, str]] = OrderedDict(previous)
    successful_validations: set[str] = set()
    manifest_summaries: dict[str, dict[str, object]] = {}
    report: list[dict[str, str]] = []

    for dataset_id, manifest_row in manifest.records.items():
        if dataset_ids is not None and dataset_id not in dataset_ids:
            report.append({
                "dataset_id": dataset_id, "dataset_name": manifest_row.get("dataset_name", ""),
                "batch_status": "Skipped: not selected", "field_count": "0",
                "new_records": "0", "preserved_records": "0", "orphaned_records": "0",
                "suggested_count": "0", "review_count": "0", "confirmed_count": "0",
                "error_message": "",
            })
            continue
        if manifest_row.get("validation_status") != "Success":
            report.append({
                "dataset_id": dataset_id, "dataset_name": manifest_row.get("dataset_name", ""),
                "batch_status": "Skipped: validation not successful", "field_count": "0",
                "new_records": "0", "preserved_records": "0", "orphaned_records": "0",
                "suggested_count": "0", "review_count": "0", "confirmed_count": "0",
                "error_message": "",
            })
            continue

        dataset_name = manifest_row.get("dataset_name", "")
        file_path = _resolve_path(manifest_row.get("file_path", ""), project_root)
        try:
            if not manifest_row.get("file_path") or not file_path.is_file():
                raise FileNotFoundError(f"Validated file not found: {file_path}")
            candidates = _field_records(dataset_id, dataset_name, file_path, label_names)
            if len({_key(row) for row in candidates}) != len(candidates):
                raise ValueError(f"Duplicate field names in dataset file {file_path.name}")
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            manifest.record_error(dataset_id, message)
            report.append({
                "dataset_id": dataset_id, "dataset_name": dataset_name,
                "batch_status": "Failed", "field_count": "0", "new_records": "0",
                "preserved_records": "0", "orphaned_records": "0", "suggested_count": "0",
                "review_count": "0", "confirmed_count": "0", "error_message": message,
            })
            continue

        successful_validations.add(dataset_id)
        active_rows: list[dict[str, str]] = []
        new_count = preserved_count = 0
        for candidate in candidates:
            key = _key(candidate)
            old = previous.get(key)
            if old is not None:
                merged = dict(old)
                # Preserve the prior label, status, examples, and all human notes verbatim.
                merged[RECORD_STATUS_FIELD] = ACTIVE
                preserved_count += 1
            else:
                merged = candidate
                new_count += 1
            output[key] = merged
            active_rows.append(merged)

        active_keys = {_key(row) for row in candidates}
        orphaned_count = 0
        for key, old in previous.items():
            if key[0] != dataset_id or key in active_keys:
                continue
            orphaned = dict(old)
            orphaned[RECORD_STATUS_FIELD] = ORPHANED
            output[key] = orphaned
            orphaned_count += 1

        status, counts = _dataset_annotation_status(active_rows)
        manifest_summaries[dataset_id] = {
            "status": status,
            "suggested": counts["Suggested"],
            "review": counts["Review"],
            "confirmed": counts["Confirmed"],
        }
        report.append({
            "dataset_id": dataset_id, "dataset_name": dataset_name,
            "batch_status": "Success", "field_count": str(len(active_rows)),
            "new_records": str(new_count), "preserved_records": str(preserved_count),
            "orphaned_records": str(orphaned_count),
            "suggested_count": str(counts["Suggested"]),
            "review_count": str(counts["Review"]),
            "confirmed_count": str(counts["Confirmed"]), "error_message": "",
        })

    # Keep records for datasets that are absent from the Manifest or not yet revalidated.
    for key, old in previous.items():
        if dataset_ids is not None and key[0] not in dataset_ids:
            continue
        if key[0] not in successful_validations:
            preserved = dict(output.get(key, old))
            preserved[RECORD_STATUS_FIELD] = NOT_REVALIDATED
            output[key] = preserved

    manifest.update_annotation_summaries(manifest_summaries)
    output_fields = list(dict.fromkeys(existing_fields + OUTPUT_FIELDS + [RECORD_STATUS_FIELD]))
    _atomic_csv(annotations_path, output_fields, list(output.values()))
    report_fields = [
        "dataset_id", "dataset_name", "batch_status", "field_count", "new_records",
        "preserved_records", "orphaned_records", "suggested_count", "review_count",
        "confirmed_count", "error_message",
    ]
    _atomic_csv(report_path, report_fields, report)
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--annotations", type=Path, default=DEFAULT_ANNOTATIONS)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--project-root", type=Path, default=PROJECT_DIR)
    args = parser.parse_args(argv)
    rows = run_batch(args.manifest, args.annotations, args.report, args.project_root)
    for row in rows:
        print("\t".join(row[field] for field in ("dataset_id", "batch_status", "field_count",
                                                   "new_records", "preserved_records", "orphaned_records")))
    print(f"Annotation report: {args.report}")


if __name__ == "__main__":
    main()
