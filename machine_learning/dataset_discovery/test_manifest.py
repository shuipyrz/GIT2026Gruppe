"""Basic regression tests for CSV dataset-manifest behavior."""

import tempfile
import unittest
from pathlib import Path

from machine_learning.dataset_discovery.manifest import DatasetManifest


class DatasetManifestTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.manifest_path = Path(self.temp_dir.name) / "dataset_manifest.csv"
        self.manifest = DatasetManifest(self.manifest_path)

    def tearDown(self):
        self.temp_dir.cleanup()

    @staticmethod
    def record(dataset_id, **overrides):
        record = {
            "dataset_id": dataset_id,
            "source": "Sachsen Open Data",
            "source_dataset_id": dataset_id,
            "dataset_name": f"Dataset {dataset_id}",
            "file_path": f"data/{dataset_id}.csv",
            "file_format": "CSV",
            "download_status": "Success",
            "validation_status": "Success",
            "annotation_status": "Suggested",
            "graph_status": "Success",
        }
        record.update(overrides)
        return record

    def test_initialization_and_add(self):
        self.assertTrue(self.manifest_path.exists())
        added = self.manifest.initialize([self.record("ds-a"), self.record("ds-b")])
        self.assertEqual(added, 2)
        self.assertEqual(len(self.manifest.records), 2)
        self.assertEqual(self.manifest.get_dataset("ds-a")["graph_status"], "Success")

    def test_duplicate_add_does_not_reset_existing_status_or_annotation(self):
        self.manifest.add_dataset(self.record("ds-a", annotation_status="Confirmed"))
        duplicate = self.record("ds-a", annotation_status="Pending", graph_status="Pending")
        self.assertFalse(self.manifest.add_dataset(duplicate))
        row = self.manifest.get_dataset("ds-a")
        self.assertEqual(row["annotation_status"], "Confirmed")
        self.assertEqual(row["graph_status"], "Success")
        self.assertEqual(len(self.manifest.records), 1)

    def test_update_changes_only_selected_dataset_and_stage(self):
        self.manifest.initialize([self.record("ds-a"), self.record("ds-b")])
        before_b = self.manifest.get_dataset("ds-b")
        self.manifest.update_status("ds-a", "validation", "Failed", "invalid geometry")
        after_a = self.manifest.get_dataset("ds-a")
        after_b = self.manifest.get_dataset("ds-b")
        self.assertEqual(after_a["validation_status"], "Failed")
        self.assertEqual(after_a["error_message"], "invalid geometry")
        self.assertEqual(after_a["graph_status"], "Success")
        self.assertEqual(after_b, before_b)

    def test_reinitialization_preserves_review_and_completed_status(self):
        self.manifest.add_dataset(self.record("ds-a", annotation_status="Confirmed"))
        self.manifest.update_status("ds-a", "graph", "Failed", "temporary failure")
        added = self.manifest.initialize([self.record("ds-a"), self.record("ds-b")])
        self.assertEqual(added, 1)
        self.assertEqual(self.manifest.get_dataset("ds-a")["annotation_status"], "Confirmed")
        self.assertEqual(self.manifest.get_dataset("ds-a")["graph_status"], "Failed")
        self.assertEqual(self.manifest.get_dataset("ds-a")["error_message"], "temporary failure")

    def test_pending_and_failed_queries(self):
        self.manifest.initialize([
            self.record("ds-pending", graph_status="Pending"),
            self.record("ds-failed", graph_status="Failed", error_message="graph error"),
            self.record("ds-done", graph_status="Success"),
        ])
        self.assertEqual([r["dataset_id"] for r in self.manifest.pending("graph")], ["ds-pending"])
        self.assertEqual([r["dataset_id"] for r in self.manifest.failed("graph")], ["ds-failed"])
        self.assertEqual(self.manifest.failed("validation"), [])


if __name__ == "__main__":
    unittest.main()
