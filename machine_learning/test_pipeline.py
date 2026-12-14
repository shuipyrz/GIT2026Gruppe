"""Tests for orchestration order and Manifest-driven validation integration."""

import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from machine_learning.dataset_discovery.manifest import DatasetManifest
from machine_learning.dataset_discovery import validate_samples
from machine_learning import pipeline


class PipelineOrchestrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.manifest_path = self.root / "dataset_manifest.csv"
        self.report_path = self.root / "pipeline_report.csv"
        manifest = DatasetManifest(self.manifest_path)
        manifest.initialize([
            {"dataset_id": "ds-a", "dataset_name": "A", "validation_status": "Success",
             "graph_status": "Pending", "file_path": "a.csv"},
            {"dataset_id": "ds-b", "dataset_name": "B", "validation_status": "Success",
             "graph_status": "Pending", "file_path": "b.csv"},
        ])

    def tearDown(self):
        self.temp.cleanup()

    def test_all_runs_stages_in_order_and_filters_dataset(self):
        order = []

        def validate(**kwargs):
            order.append("validate")
            self.assertEqual(kwargs["dataset_ids"], {"ds-a"})
            return [{"dataset_id": "ds-a", "status": "Skipped: unchanged", "error_message": ""}]

        def annotate(**kwargs):
            order.append("annotate")
            self.assertEqual(kwargs["dataset_ids"], {"ds-a"})
            return [{"dataset_id": "ds-a", "batch_status": "Success"}]

        def assemble(**kwargs):
            order.append("assemble")
            self.assertEqual(kwargs["dataset_ids"], {"ds-a"})
            return ([{"dataset_id": "ds-a", "assembly_status": "Skipped: unchanged"}], {})

        with patch.object(pipeline, "run_manifest_validation", side_effect=validate), \
             patch.object(pipeline, "run_batch", side_effect=annotate), \
             patch.object(pipeline, "assemble_graphs", side_effect=assemble):
            rows = pipeline.run_pipeline(mode="all", manifest_path=self.manifest_path,
                                         dataset_ids={"ds-a"}, retry_failed=True,
                                         report_path=self.report_path)
        self.assertEqual(order, ["validate", "annotate", "assemble"])
        self.assertEqual([r["stage"] for r in rows], ["validate", "annotate", "assemble"])

    def test_failed_stage_does_not_prevent_later_stages(self):
        order = []

        def fail_validation(**kwargs):
            order.append("validate")
            raise RuntimeError("validation service unavailable")

        def annotate(**kwargs):
            order.append("annotate")
            return [{"dataset_id": "ds-a", "batch_status": "Success"}]

        def assemble(**kwargs):
            order.append("assemble")
            return ([{"dataset_id": "ds-a", "assembly_status": "Success"}], {})

        with patch.object(pipeline, "run_manifest_validation", side_effect=fail_validation), \
             patch.object(pipeline, "run_batch", side_effect=annotate), \
             patch.object(pipeline, "assemble_graphs", side_effect=assemble):
            rows = pipeline.run_pipeline(mode="all", manifest_path=self.manifest_path,
                                         dataset_ids={"ds-a"}, report_path=self.report_path)
        self.assertEqual(order, ["validate", "annotate", "assemble"])
        self.assertEqual(rows[0]["status"], "Failed")


class ManifestValidationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.manifest_path = self.root / "manifest.csv"
        self.data_dir = self.root / "validated_data"
        self.data_dir.mkdir()
        self.input_csv = self.root / "candidates.csv"
        self.report_csv = self.root / "validation_report.csv"
        self.stats_csv = self.root / "attribute_statistics.csv"
        self.quality_report = self.root / "quality.md"

    def tearDown(self):
        self.temp.cleanup()

    def _candidate_rows(self, ids):
        return [{"dataset_id": dataset_id, "title": dataset_id, "publisher": "Publisher",
                 "format_priority": "CSV", "description": "Description", "keywords": "[]",
                 "distributions": "[]", "download_url": "[]", "access_url": "[]"}
                for dataset_id in ids]

    def _write_candidates(self, rows):
        with self.input_csv.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def _patch_outputs(self):
        return patch.multiple(
            validate_samples,
            DATA_DIR=self.data_dir,
            OUTPUT_DIR=self.root,
            REPORT_CSV=self.report_csv,
            STATS_CSV=self.stats_csv,
            QUALITY_REPORT=self.quality_report,
        )

    def test_existing_success_is_adopted_then_unchanged_input_skips(self):
        dataset_id = "ds-existing"
        path = self.data_dir / f"{dataset_id}.csv"
        path.write_text("field\nvalue\n", encoding="utf-8")
        manifest = DatasetManifest(self.manifest_path)
        manifest.add_dataset({"dataset_id": dataset_id, "dataset_name": dataset_id,
                              "file_path": str(path), "file_format": "CSV",
                              "source_format": "CSV", "validation_status": "Success"})
        candidates = self._candidate_rows([dataset_id])
        self._write_candidates(candidates)
        with self._patch_outputs(), patch.object(validate_samples, "validate_one") as validate_one:
            first = validate_samples.run_manifest_validation(
                manifest_path=self.manifest_path, candidates_path=self.input_csv)
            second = validate_samples.run_manifest_validation(
                manifest_path=self.manifest_path, candidates_path=self.input_csv)
        self.assertEqual(first[0]["status"], "Skipped: adopted existing validation")
        self.assertEqual(second[0]["status"], "Skipped: unchanged")
        validate_one.assert_not_called()
        self.assertTrue(DatasetManifest(self.manifest_path).get_dataset(dataset_id)["validation_input_hash"])

    def test_one_validation_failure_does_not_block_other_manifest_rows(self):
        ids = ["ds-fail", "ds-ok"]
        manifest = DatasetManifest(self.manifest_path)
        manifest.initialize([{"dataset_id": dataset_id, "dataset_name": dataset_id,
                              "source_format": "CSV", "validation_status": "Pending"}
                             for dataset_id in ids])
        self._write_candidates(self._candidate_rows(ids))

        def validate(_session, dataset_id, _format, _coverage, _candidate):
            if dataset_id == "ds-fail":
                raise OSError("temporary read failure")
            (self.data_dir / "ds-ok.csv").write_text("field\nvalue\n", encoding="utf-8")
            return ({"dataset_id": dataset_id, "title": dataset_id, "publisher": "Publisher",
                     "source_format": "CSV", "download_status": "Success (1 bytes)",
                     "read_status": "Success", "feature_count": 1, "attribute_count": 1,
                     "geometry_type": "", "field_names": '["field"]', "error_message": ""},
                    [{"dataset_id": dataset_id, "title": dataset_id, "field_name": "field",
                      "data_type": "str", "feature_count": 1, "non_null_count": 1,
                      "missing_count": 0, "missing_ratio": 0, "example_values": '["value"]'}])

        with self._patch_outputs(), patch.object(validate_samples, "validate_one", side_effect=validate):
            outcomes = validate_samples.run_manifest_validation(
                manifest_path=self.manifest_path, candidates_path=self.input_csv)
        self.assertEqual([r["status"] for r in outcomes], ["Failed", "Success"])
        current = DatasetManifest(self.manifest_path)
        self.assertEqual(current.get_dataset("ds-fail")["validation_status"], "Failed")
        self.assertEqual(current.get_dataset("ds-ok")["validation_status"], "Success")


if __name__ == "__main__":
    unittest.main()
