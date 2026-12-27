"""Lightweight orchestration for the existing dataset preparation stages."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from machine_learning.dataset_discovery.manifest import DEFAULT_MANIFEST, DatasetManifest, import_candidate_manifest
from machine_learning.dataset_discovery.validate_samples import run_manifest_validation
from machine_learning.graph_assembly.assemble_graphs import OUTPUT_DIR as DEFAULT_GRAPH_OUTPUT_DIR
from machine_learning.graph_assembly.assemble_graphs import assemble_graphs
from machine_learning.semantic_annotation.batch_annotator import run_batch

PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_REPORT = PROJECT_DIR / "machine_learning" / "pipeline_output" / "pipeline_report.csv"
PIPELINE_REPORT_FIELDS = ("run_timestamp", "stage", "dataset_id", "status", "error_message")


def _report_rows(stage: str, rows: list[dict[str, Any]]) -> list[dict[str, str]]:
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    result = []
    for row in rows:
        status = row.get("status") or row.get("batch_status") or row.get("assembly_status") or "Unknown"
        result.append({
            "run_timestamp": timestamp,
            "stage": stage,
            "dataset_id": str(row.get("dataset_id", "")),
            "status": str(status),
            "error_message": str(row.get("error_message", "")),
        })
    return result


def _record_stage_error(manifest_path: Path, stage: str, ids: set[str] | None, exc: Exception) -> None:
    try:
        manifest = DatasetManifest(manifest_path)
        targets = ids if ids is not None else set(manifest.records)
        for dataset_id in targets:
            if dataset_id in manifest.records:
                manifest.record_error(dataset_id, f"{stage}: {type(exc).__name__}: {exc}")
    except Exception:
        # Stage-specific reports still capture the orchestration error if the
        # Manifest itself cannot be updated (for example, a transient file lock).
        pass


def run_pipeline(*, mode: str, manifest_path: Path = DEFAULT_MANIFEST,
                 dataset_ids: set[str] | None = None, retry_failed: bool = False,
                 report_path: Path = DEFAULT_REPORT,
                 graph_output_dir: Path = DEFAULT_GRAPH_OUTPUT_DIR,
                 import_candidates: bool = False) -> list[dict[str, str]]:
    """Run validation, annotation, and/or graph assembly in dependency order."""
    if mode not in {"all", "validate", "annotate", "assemble"}:
        raise ValueError(f"Unsupported pipeline mode: {mode}")
    stages = ["validate", "annotate", "assemble"] if mode == "all" else [mode]
    collected: list[dict[str, str]] = []

    if import_candidates:
        if mode != "validate":
            raise ValueError("Candidate import is only available with validation-only mode")
        try:
            manifest, added = import_candidate_manifest(manifest_path)
            print(f"Candidate import: {len(manifest.records)} manifest rows; {added} newly added")
        except Exception as exc:
            row = _report_rows("manifest-import", [{"dataset_id": "", "status": "Failed",
                                                     "error_message": f"{type(exc).__name__}: {exc}"}])
            _write_report(report_path, row)
            return row

    try:
        manifest = DatasetManifest(manifest_path)
        known_ids = set(manifest.records)
    except Exception as exc:
        row = _report_rows("manifest", [{"dataset_id": "", "status": "Failed", "error_message": str(exc)}])
        _write_report(report_path, row)
        return row

    selected_ids = dataset_ids
    missing_ids = (dataset_ids or set()) - known_ids

    for stage in stages:
        if stage == "validate":
            try:
                outcomes = run_manifest_validation(
                    manifest_path=manifest_path,
                    dataset_ids=selected_ids,
                    retry_failed=retry_failed,
                )
                collected.extend(_report_rows(stage, outcomes))
            except Exception as exc:
                _record_stage_error(manifest_path, stage, selected_ids, exc)
                collected.extend(_report_rows(stage, [{"dataset_id": dataset_id, "status": "Failed",
                                                       "error_message": f"{type(exc).__name__}: {exc}"}
                                                      for dataset_id in (selected_ids or {""})]))
        elif stage == "annotate":
            try:
                outcomes = run_batch(manifest_path=manifest_path, dataset_ids=selected_ids)
                collected.extend(_report_rows(stage, outcomes))
            except Exception as exc:
                _record_stage_error(manifest_path, stage, selected_ids, exc)
                collected.extend(_report_rows(stage, [{"dataset_id": dataset_id, "status": "Failed",
                                                       "error_message": f"{type(exc).__name__}: {exc}"}
                                                      for dataset_id in (selected_ids or {""})]))
        else:
            try:
                current = DatasetManifest(manifest_path)
                if mode == "all":
                    graph_ids = {
                        dataset_id for dataset_id, row in current.records.items()
                        if row.get("validation_status") == "Success"
                        and (selected_ids is None or dataset_id in selected_ids)
                        and (retry_failed or row.get("graph_status") != "Failed")
                    }
                    outcomes, _ = assemble_graphs(
                        manifest_path=manifest_path, dataset_ids=graph_ids,
                        output_dir=graph_output_dir,
                    )
                else:
                    outcomes, _ = assemble_graphs(
                        manifest_path=manifest_path, dataset_ids=selected_ids,
                        output_dir=graph_output_dir, retry_failed=retry_failed,
                    )
                collected.extend(_report_rows(stage, outcomes))
            except Exception as exc:
                _record_stage_error(manifest_path, stage, selected_ids, exc)
                collected.extend(_report_rows(stage, [{"dataset_id": dataset_id, "status": "Failed",
                                                       "error_message": f"{type(exc).__name__}: {exc}"}
                                                      for dataset_id in (selected_ids or {""})]))

    if missing_ids:
        for stage in stages:
            collected.extend(_report_rows(stage, [{
                "dataset_id": dataset_id, "status": "Failed",
                "error_message": "dataset_id is not present in dataset_manifest.csv",
            } for dataset_id in sorted(missing_ids)]))
    _write_report(report_path, collected)
    return collected


def _write_report(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=PIPELINE_REPORT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--all", action="store_true", help="Run validation, annotation, then graph assembly")
    modes.add_argument("--validate", action="store_true", help="Run Manifest-driven data validation only")
    modes.add_argument("--annotate", action="store_true", help="Run batch semantic annotation only")
    modes.add_argument("--assemble", action="store_true", help="Run graph assembly only")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--dataset-id", action="append", dest="dataset_ids",
                        help="Restrict to one dataset; may be supplied more than once")
    parser.add_argument("--retry-failed", action="store_true", help="Retry failed validation/graph work")
    parser.add_argument("--import-candidates", action="store_true",
                        help="On --validate, import the existing Sachsen candidate CSV before processing")
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--graph-output-dir", type=Path, default=DEFAULT_GRAPH_OUTPUT_DIR,
                        help="Graph samples and metadata output directory for --assemble or --all")
    args = parser.parse_args(argv)
    mode = "all" if args.all else "validate" if args.validate else "annotate" if args.annotate else "assemble"
    rows = run_pipeline(mode=mode, manifest_path=args.manifest,
                        dataset_ids=set(args.dataset_ids) if args.dataset_ids else None,
                        retry_failed=args.retry_failed, report_path=args.report,
                        graph_output_dir=args.graph_output_dir,
                        import_candidates=args.import_candidates)
    failed = sum(row["status"].startswith("Failed") for row in rows)
    print(f"Pipeline mode: {mode}; stage records: {len(rows)}; failures: {failed}")
    print(f"Pipeline report: {args.report}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
