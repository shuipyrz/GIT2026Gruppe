"""Lightweight CSV manifest for dataset preparation stages."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Mapping

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = PACKAGE_DIR.parents[1]
DEFAULT_MANIFEST = PACKAGE_DIR / "output" / "dataset_manifest.csv"
VALIDATION_REPORT = PACKAGE_DIR / "output" / "validation_report.csv"
VALIDATED_DATA_DIR = PACKAGE_DIR / "output" / "validated_data"
GRAPH_REPORT = PROJECT_DIR / "machine_learning" / "graph_assembly" / "output" / "graph_assembly_report.csv"
GRAPH_METADATA = PROJECT_DIR / "machine_learning" / "graph_assembly" / "output" / "graph_metadata.json"
ANNOTATIONS = PROJECT_DIR / "machine_learning" / "semantic_annotation" / "annotation_review.csv"

FIELDS = (
    "dataset_id", "source", "source_dataset_id", "dataset_name", "file_path",
    "file_format", "download_status", "validation_status", "annotation_status",
    "graph_status", "error_message", "last_updated", "source_format", "publisher",
    "annotation_file", "annotation_suggested_count", "annotation_review_count",
    "annotation_confirmed_count", "graph_input_hash", "graph_output_path",
    "validation_input_hash",
)
STAGE_STATUSES = {
    "download": {"Pending", "Success", "Failed"},
    "validation": {"Pending", "Success", "Failed"},
    "annotation": {"Pending", "Suggested", "Review", "Confirmed"},
    "graph": {"Pending", "Success", "Failed"},
}
STAGE_FIELD = {
    "download": "download_status",
    "validation": "validation_status",
    "annotation": "annotation_status",
    "graph": "graph_status",
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _safe_id(dataset_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", dataset_id).strip("._") or "dataset"


class DatasetManifest:
    """CSV-backed manifest with idempotent add and targeted status updates."""

    def __init__(self, path: Path = DEFAULT_MANIFEST):
        self.path = Path(path)
        self.records: dict[str, dict[str, str]] = {}
        if self.path.exists():
            with self.path.open("r", encoding="utf-8-sig", newline="") as handle:
                for row in csv.DictReader(handle):
                    dataset_id = (row.get("dataset_id") or "").strip()
                    if not dataset_id:
                        continue
                    if dataset_id in self.records:
                        raise ValueError(f"Duplicate dataset_id in manifest: {dataset_id}")
                    self.records[dataset_id] = {field: row.get(field, "") or "" for field in FIELDS}
        else:
            self.save()

    def save(self) -> None:
        """Atomically persist current records to CSV."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                "w", encoding="utf-8-sig", newline="", dir=self.path.parent,
                prefix=f".{self.path.name}.", suffix=".tmp", delete=False,
            ) as handle:
                temporary_path = Path(handle.name)
                writer = csv.DictWriter(handle, fieldnames=FIELDS, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(self.records.values())
            os.replace(temporary_path, self.path)
        finally:
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()

    def add_dataset(self, record: Mapping[str, object]) -> bool:
        """Add a dataset once. Existing rows are left untouched; return True if added."""
        dataset_id = str(record.get("dataset_id", "")).strip()
        if not dataset_id:
            raise ValueError("dataset_id is required")
        if dataset_id in self.records:
            return False
        row = {field: "" for field in FIELDS}
        row.update({field: str(record.get(field, "") or "") for field in FIELDS})
        row["dataset_id"] = dataset_id
        row["source_dataset_id"] = row["source_dataset_id"] or dataset_id
        for stage, field in STAGE_FIELD.items():
            row[field] = row[field] or ("Pending" if stage != "annotation" else "Pending")
            if row[field] not in STAGE_STATUSES[stage]:
                raise ValueError(f"Invalid {stage} status: {row[field]}")
        row["last_updated"] = row["last_updated"] or _now()
        self.records[dataset_id] = row
        self.save()
        return True

    def initialize(self, records: Iterable[Mapping[str, object]]) -> int:
        """Idempotently add records and persist the batch with one atomic write."""
        added = 0
        for record in records:
            dataset_id = str(record.get("dataset_id", "")).strip()
            if not dataset_id:
                continue
            if dataset_id in self.records:
                continue
            row = {field: "" for field in FIELDS}
            row.update({field: str(record.get(field, "") or "") for field in FIELDS})
            row["dataset_id"] = dataset_id
            row["source_dataset_id"] = row["source_dataset_id"] or dataset_id
            for stage, field in STAGE_FIELD.items():
                row[field] = row[field] or "Pending"
                if row[field] not in STAGE_STATUSES[stage]:
                    raise ValueError(f"Invalid {stage} status: {row[field]}")
            row["last_updated"] = row["last_updated"] or _now()
            self.records[dataset_id] = row
            added += 1
        # A single replace avoids a window where the manifest is repeatedly
        # swapped while spreadsheet previewers or sync clients inspect it.
        self.save()
        return added

    def get_dataset(self, dataset_id: str) -> dict[str, str] | None:
        row = self.records.get(str(dataset_id))
        return dict(row) if row is not None else None

    def update_status(self, dataset_id: str, stage: str, status: str,
                      error_message: str = "") -> dict[str, str]:
        """Update only one dataset's selected stage and its latest error metadata."""
        stage = stage.strip().lower()
        if stage not in STAGE_FIELD:
            raise ValueError(f"Unknown stage {stage!r}; expected one of {sorted(STAGE_FIELD)}")
        if status not in STAGE_STATUSES[stage]:
            raise ValueError(f"Invalid {stage} status {status!r}; expected {sorted(STAGE_STATUSES[stage])}")
        if dataset_id not in self.records:
            raise KeyError(f"Unknown dataset_id: {dataset_id}")
        row = self.records[dataset_id]
        row[STAGE_FIELD[stage]] = status
        row["error_message"] = str(error_message) if status == "Failed" else ""
        row["last_updated"] = _now()
        self.save()
        return dict(row)

    def by_status(self, stage: str, status: str) -> list[dict[str, str]]:
        stage = stage.strip().lower()
        if stage not in STAGE_FIELD:
            raise ValueError(f"Unknown stage {stage!r}; expected one of {sorted(STAGE_FIELD)}")
        if status not in STAGE_STATUSES[stage]:
            raise ValueError(f"Invalid {stage} status {status!r}")
        field = STAGE_FIELD[stage]
        return [dict(row) for row in self.records.values() if row[field] == status]

    def pending(self, stage: str) -> list[dict[str, str]]:
        return self.by_status(stage, "Pending")

    def failed(self, stage: str) -> list[dict[str, str]]:
        return self.by_status(stage, "Failed")

    def update_annotation_summary(self, dataset_id: str, status: str, *, suggested: int,
                                  review: int, confirmed: int) -> dict[str, str]:
        """Update dataset-level annotation status and field-count summary only."""
        updated = self.update_annotation_summaries({
            dataset_id: {"status": status, "suggested": suggested,
                         "review": review, "confirmed": confirmed},
        })
        return updated[dataset_id]

    def update_annotation_summaries(self, updates: Mapping[str, Mapping[str, object]]) -> dict[str, dict[str, str]]:
        """Update several dataset summaries with one CSV write."""
        validated: dict[str, dict[str, object]] = {}
        for dataset_id, values in updates.items():
            status = str(values.get("status", ""))
            if status not in STAGE_STATUSES["annotation"]:
                raise ValueError(f"Invalid annotation status {status!r}")
            if dataset_id not in self.records:
                raise KeyError(f"Unknown dataset_id: {dataset_id}")
            counts = {name: values.get(name) for name in ("suggested", "review", "confirmed")}
            if any(not isinstance(value, int) or value < 0 for value in counts.values()):
                raise ValueError("Annotation counts must be non-negative integers")
            validated[dataset_id] = {"status": status, **counts}

        updated = {}
        for dataset_id, values in validated.items():
            row = self.records[dataset_id]
            row["annotation_status"] = str(values["status"])
            for name in ("suggested", "review", "confirmed"):
                row[f"annotation_{name}_count"] = str(values[name])
            row["error_message"] = ""
            row["last_updated"] = _now()
            updated[dataset_id] = dict(row)
        if validated:
            self.save()
        return updated

    def record_error(self, dataset_id: str, error_message: str) -> dict[str, str]:
        """Record a stage error without changing any stage status."""
        if dataset_id not in self.records:
            raise KeyError(f"Unknown dataset_id: {dataset_id}")
        row = self.records[dataset_id]
        row["error_message"] = str(error_message)
        row["last_updated"] = _now()
        self.save()
        return dict(row)

    def update_graph_results(self, updates: Mapping[str, Mapping[str, object]]) -> dict[str, dict[str, str]]:
        """Update graph status, source fingerprint, output path, and error in one CSV write."""
        validated: dict[str, dict[str, str]] = {}
        for dataset_id, values in updates.items():
            status = str(values.get("status", ""))
            if status not in STAGE_STATUSES["graph"]:
                raise ValueError(f"Invalid graph status {status!r}")
            if dataset_id not in self.records:
                raise KeyError(f"Unknown dataset_id: {dataset_id}")
            validated[dataset_id] = {
                "status": status,
                "input_hash": str(values.get("input_hash", "") or ""),
                "output_path": str(values.get("output_path", "") or ""),
                "error_message": str(values.get("error_message", "") or ""),
            }
        updated = {}
        for dataset_id, values in validated.items():
            row = self.records[dataset_id]
            row["graph_status"] = values["status"]
            row["graph_input_hash"] = values["input_hash"]
            row["graph_output_path"] = values["output_path"] if values["status"] == "Success" else ""
            row["error_message"] = values["error_message"] if values["status"] == "Failed" else ""
            row["last_updated"] = _now()
            updated[dataset_id] = dict(row)
        if validated:
            self.save()
        return updated

    def update_validation_results(self, updates: Mapping[str, Mapping[str, object]]) -> dict[str, dict[str, str]]:
        """Update validation/download statuses and validation input fingerprints."""
        validated: dict[str, dict[str, str]] = {}
        for dataset_id, values in updates.items():
            validation_status = str(values.get("validation_status", ""))
            download_status = str(values.get("download_status", ""))
            if validation_status not in STAGE_STATUSES["validation"]:
                raise ValueError(f"Invalid validation status {validation_status!r}")
            if download_status not in STAGE_STATUSES["download"]:
                raise ValueError(f"Invalid download status {download_status!r}")
            if dataset_id not in self.records:
                raise KeyError(f"Unknown dataset_id: {dataset_id}")
            validated[dataset_id] = {
                "validation_status": validation_status,
                "download_status": download_status,
                "input_hash": str(values.get("input_hash", "") or ""),
                "file_path": str(values.get("file_path", "") or ""),
                "file_format": str(values.get("file_format", "") or ""),
                "source_format": str(values.get("source_format", "") or ""),
                "publisher": str(values.get("publisher", "") or ""),
                "dataset_name": str(values.get("dataset_name", "") or ""),
                "error_message": str(values.get("error_message", "") or ""),
            }
        updated = {}
        for dataset_id, values in validated.items():
            row = self.records[dataset_id]
            row["validation_status"] = values["validation_status"]
            row["download_status"] = values["download_status"]
            row["validation_input_hash"] = values["input_hash"]
            for field in ("file_path", "file_format", "source_format", "publisher", "dataset_name"):
                if values[field]:
                    row[field] = values[field]
            row["error_message"] = values["error_message"]
            row["last_updated"] = _now()
            updated[dataset_id] = dict(row)
        if validated:
            self.save()
        return updated


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def project_records() -> list[dict[str, str]]:
    """Build initial rows from the existing 10 validation, graph, and annotation artifacts."""
    validations = _read_csv(VALIDATION_REPORT)
    graph_rows = {row["dataset_id"]: row for row in _read_csv(GRAPH_REPORT)}
    annotation_rows = _read_csv(ANNOTATIONS)
    try:
        graph_meta = json.loads(GRAPH_METADATA.read_text(encoding="utf-8"))["graphs"]
    except (OSError, KeyError, json.JSONDecodeError):
        graph_meta = {}

    annotation_by_id: dict[str, list[dict[str, str]]] = {}
    for row in annotation_rows:
        annotation_by_id.setdefault(row.get("dataset_id", ""), []).append(row)

    results = []
    for validation in validations:
        dataset_id = validation["dataset_id"]
        safe_id = _safe_id(dataset_id)
        local_path = VALIDATED_DATA_DIR / f"{safe_id}.csv"
        graph = graph_rows.get(dataset_id, {})
        graph_file = graph_meta.get(dataset_id, {}).get("sample_file", f"samples/{safe_id}.npz")
        graph_path = GRAPH_REPORT.parent / graph_file
        field_annotations = annotation_by_id.get(dataset_id, [])
        status_counts = {
            status.lower(): sum(row.get("review_status", "").strip().casefold() == status.lower()
                                for row in field_annotations)
            for status in ("Suggested", "Review", "Confirmed")
        }
        if status_counts["review"]:
            annotation_status = "Review"
        elif status_counts["suggested"]:
            annotation_status = "Suggested"
        elif status_counts["confirmed"]:
            annotation_status = "Confirmed"
        else:
            annotation_status = "Pending"
        download_status = "Success" if validation.get("download_status", "").startswith("Success") else "Failed"
        validation_status = "Success" if validation.get("read_status") == "Success" and local_path.exists() else "Failed"
        graph_status = "Success" if graph.get("assembly_status") == "Success" and graph_path.exists() else (
            "Failed" if graph else "Pending"
        )
        errors = [graph.get("assembly_status", ""), validation.get("error_message", "")]
        error_message = next((message for message in errors if message and message != "Success" and "Success (" not in message), "")
        results.append({
            "dataset_id": dataset_id,
            "source": "Sachsen Open Data",
            "source_dataset_id": dataset_id,
            "dataset_name": validation.get("title", ""),
            "file_path": str(local_path.relative_to(PROJECT_DIR)) if local_path.exists() else "",
            "file_format": "CSV" if local_path.exists() else "",
            "download_status": download_status,
            "validation_status": validation_status,
            "annotation_status": annotation_status,
            "graph_status": graph_status,
            "error_message": error_message,
            "source_format": validation.get("source_format", ""),
            "publisher": validation.get("publisher", ""),
            "annotation_file": str(ANNOTATIONS.relative_to(PROJECT_DIR)) if field_annotations else "",
            "annotation_suggested_count": str(status_counts["suggested"]),
            "annotation_review_count": str(status_counts["review"]),
            "annotation_confirmed_count": str(status_counts["confirmed"]),
        })
    return results


def initialize_project_manifest(path: Path = DEFAULT_MANIFEST) -> tuple[DatasetManifest, int]:
    manifest = DatasetManifest(path)
    added = manifest.initialize(project_records())
    return manifest, added


def import_candidate_manifest(path: Path = DEFAULT_MANIFEST,
                              candidates_path: Path = PACKAGE_DIR / "output" / "sachsen_candidates.csv") -> tuple[DatasetManifest, int]:
    """Idempotently register the existing Sachsen candidate list.

    Existing rows are deliberately untouched so their validation, review, and
    graph state remains authoritative.
    """
    manifest = DatasetManifest(path)
    records = []
    with Path(candidates_path).open("r", encoding="utf-8-sig", newline="") as handle:
        for candidate in csv.DictReader(handle):
            dataset_id = (candidate.get("dataset_id") or "").strip()
            if not dataset_id:
                continue
            records.append({
                "dataset_id": dataset_id,
                "source": "Sachsen Open Data",
                "source_dataset_id": dataset_id,
                "dataset_name": candidate.get("title", ""),
                "source_format": candidate.get("format_priority", ""),
                "publisher": candidate.get("publisher", ""),
                "download_status": "Pending",
                "validation_status": "Pending",
                "annotation_status": "Pending",
                "graph_status": "Pending",
            })
    added = manifest.initialize(records)
    return manifest, added


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--initialize-project", action="store_true",
                        help="Register datasets represented in current validation/graph/annotation artifacts")
    parser.add_argument("--import-candidates", action="store_true",
                        help="Idempotently register existing Sachsen candidate rows")
    parser.add_argument("--candidates", type=Path, default=PACKAGE_DIR / "output" / "sachsen_candidates.csv")
    args = parser.parse_args(argv)
    if args.import_candidates:
        manifest, added = import_candidate_manifest(args.manifest, args.candidates)
        print(f"Manifest: {args.manifest}; registered {len(manifest.records)} datasets ({added} newly added from candidates).")
    elif args.initialize_project:
        manifest, added = initialize_project_manifest(args.manifest)
        print(f"Manifest: {args.manifest}; registered {len(manifest.records)} datasets ({added} newly added).")
    else:
        manifest = DatasetManifest(args.manifest)
        print(f"Manifest: {args.manifest}; {len(manifest.records)} datasets.")


if __name__ == "__main__":
    main()
