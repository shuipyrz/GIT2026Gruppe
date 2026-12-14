"""Regression tests for Manifest-driven independent Graph Assembly."""

import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from machine_learning.dataset_discovery.manifest import DatasetManifest
from machine_learning.graph_assembly.assemble_graphs import assemble_graphs, load_graph_sample


class FakeEmbeddingModel:
    def encode(self, texts, convert_to_numpy=True):
        matrix = np.zeros((len(texts), 384), dtype=np.float32)
        for index, value in enumerate(texts):
            matrix[index, 0] = 1.0
            matrix[index, 1] = float(sum(map(ord, value)) % 997) / 997.0
        return matrix


class GraphAssemblyBatchTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.manifest_path = self.root / "dataset_manifest.csv"
        self.annotation_path = self.root / "annotation_review.csv"
        self.output_dir = self.root / "graph_output"
        self.model = FakeEmbeddingModel()

    def tearDown(self):
        self.temp.cleanup()

    def _write_dataset(self, name):
        path = self.root / name
        with path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["objectid", "name", "unknown_field"])
            writer.writeheader()
            writer.writerows([
                {"objectid": "01", "name": "first", "unknown_field": "x"},
                {"objectid": "02", "name": "second", "unknown_field": ""},
            ])
        return path

    @staticmethod
    def _manifest_record(dataset_id, file_path, validation_status="Success"):
        return {
            "dataset_id": dataset_id, "dataset_name": dataset_id,
            "file_path": str(file_path), "file_format": "CSV",
            "download_status": "Success", "validation_status": validation_status,
            "annotation_status": "Pending", "graph_status": "Pending",
        }

    def _write_annotations(self):
        with self.annotation_path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=[
                "dataset_id", "dataset_name", "field_name", "semantic_label",
                "review_status", "annotation_note", "record_status",
            ])
            writer.writeheader()
            writer.writerows([
                {"dataset_id": "ds-a", "field_name": "objectid", "semantic_label": "L09 Provenance / Metadata",
                 "review_status": "Confirmed", "annotation_note": "Human confirmed.", "record_status": "Active"},
                {"dataset_id": "ds-a", "field_name": "name", "semantic_label": "L04 Identity / Naming",
                 "review_status": "Suggested", "annotation_note": "Existing suggestion.", "record_status": "Active"},
                {"dataset_id": "ds-a", "field_name": "unknown_field", "semantic_label": "L01 Feature Classification",
                 "review_status": "Review", "annotation_note": "Review stays excluded.", "record_status": "Active"},
                {"dataset_id": "ds-a", "field_name": "removed", "semantic_label": "L02 Physical Characteristics",
                 "review_status": "Confirmed", "annotation_note": "Retain manual row.", "record_status": "Orphaned"},
            ])

    def test_dynamic_batch_labels_shapes_skip_and_retries(self):
        a = self._write_dataset("a.csv")
        c = self._write_dataset("c.csv")
        manifest = DatasetManifest(self.manifest_path)
        manifest.initialize([
            self._manifest_record("ds-a", "a.csv"),
            self._manifest_record("ds-b", "missing.csv"),
            self._manifest_record("ds-c", "c.csv", "Failed"),
        ])
        self._write_annotations()

        # A stale sample must be moved aside when this dataset fails.
        stale_sample = self.output_dir / "samples" / "ds-b.npz"
        stale_sample.parent.mkdir(parents=True)
        stale_sample.write_bytes(b"old sample")

        report, metadata = assemble_graphs(
            manifest_path=self.manifest_path, annotations_path=self.annotation_path,
            output_dir=self.output_dir, project_root=self.root, model=self.model,
        )
        rows = {row["dataset_id"]: row for row in report}
        self.assertEqual(len(report), 3)  # Deliberately not ten datasets.
        self.assertEqual(rows["ds-a"]["assembly_status"], "Success")
        self.assertEqual(rows["ds-b"]["assembly_status"], "Failed: FileNotFoundError")
        self.assertIn("validation status Failed", rows["ds-c"]["assembly_status"])
        self.assertFalse(stale_sample.exists())
        self.assertEqual(len(list((self.output_dir / "stale").glob("ds-b.*.npz"))), 1)

        sample_path = self.output_dir / "samples" / "ds-a.npz"
        sample = load_graph_sample(sample_path, self.output_dir / "graph_metadata.json")
        self.assertEqual(sample.x.shape, (3, 412))
        self.assertEqual(sample.edge_index.shape, (2, 6))
        self.assertEqual(sample.edge_attr.shape, (6, 6))
        self.assertEqual(sample.y.tolist(), [8, 3, -1])
        self.assertEqual(sample.label_mask.tolist(), [True, True, False])
        self.assertEqual(metadata["graphs"]["ds-a"]["excluded_node_count"], 1)
        self.assertEqual(metadata["graphs"]["ds-a"]["feature_dimension"], 412)
        self.assertEqual(metadata["graphs"]["ds-a"]["edge_feature_dimension"], 6)

        current_manifest = DatasetManifest(self.manifest_path)
        self.assertEqual(current_manifest.get_dataset("ds-a")["graph_status"], "Success")
        self.assertEqual(current_manifest.get_dataset("ds-a")["graph_input_hash"], rows["ds-a"]["input_hash"])
        self.assertEqual(current_manifest.get_dataset("ds-b")["graph_status"], "Failed")
        self.assertIn("FileNotFoundError", current_manifest.get_dataset("ds-b")["error_message"])

        # An unchanged success is skipped and retains its metadata and arrays.
        second, _ = assemble_graphs(
            manifest_path=self.manifest_path, annotations_path=self.annotation_path,
            output_dir=self.output_dir, project_root=self.root, model=self.model,
        )
        second_rows = {row["dataset_id"]: row for row in second}
        self.assertEqual(second_rows["ds-a"]["assembly_status"], "Skipped: unchanged")
        self.assertEqual(second_rows["ds-b"]["assembly_status"], "Skipped: failed; use --retry-failed")

        # Retry can target a single failed dataset after its input is corrected.
        self._write_dataset("b.csv")
        current_manifest = DatasetManifest(self.manifest_path)
        current_manifest.records["ds-b"]["file_path"] = "b.csv"
        current_manifest.save()
        retry, _ = assemble_graphs(
            manifest_path=self.manifest_path, annotations_path=self.annotation_path,
            output_dir=self.output_dir, project_root=self.root, model=self.model,
            retry_failed=True, dataset_ids={"ds-b"},
        )
        retry_rows = {row["dataset_id"]: row for row in retry}
        self.assertEqual(retry_rows["ds-b"]["assembly_status"], "Success")
        self.assertEqual(retry_rows["ds-a"]["assembly_status"], "Skipped: not selected")
        self.assertEqual(DatasetManifest(self.manifest_path).get_dataset("ds-b")["graph_status"], "Success")

        # A source change invalidates the successful fingerprint and rebuilds only that graph.
        b_path = self.root / "b.csv"
        contents = b_path.read_text(encoding="utf-8-sig")
        b_path.write_text(contents.replace("first", "updated"), encoding="utf-8-sig")
        current_manifest = DatasetManifest(self.manifest_path)
        before_hash = current_manifest.get_dataset("ds-b")["graph_input_hash"]
        changed, _ = assemble_graphs(
            manifest_path=self.manifest_path, annotations_path=self.annotation_path,
            output_dir=self.output_dir, project_root=self.root, model=self.model,
            dataset_ids={"ds-b"},
        )
        changed_rows = {row["dataset_id"]: row for row in changed}
        self.assertEqual(changed_rows["ds-b"]["assembly_status"], "Success")
        self.assertNotEqual(DatasetManifest(self.manifest_path).get_dataset("ds-b")["graph_input_hash"], before_hash)


if __name__ == "__main__":
    unittest.main()
