"""Tests for Manifest-driven annotation merge and review preservation."""

import csv
import tempfile
import unittest
from pathlib import Path

from machine_learning.dataset_discovery.manifest import DatasetManifest
from machine_learning.semantic_annotation.batch_annotator import run_batch
from machine_learning.semantic_annotation.prepare_dataset_annotations import load_labels


class BatchAnnotatorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.manifest_path = self.root / "dataset_manifest.csv"
        self.annotations_path = self.root / "annotation_review.csv"
        self.report_path = self.root / "annotation_batch_report.csv"
        self.data_path = self.root / "data.csv"

    def tearDown(self):
        self.temp.cleanup()

    def _write_csv(self, path, headers, rows):
        with path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=headers)
            writer.writeheader()
            writer.writerows(rows)

    def test_dynamic_fields_preserve_manual_rows_and_update_manifest(self):
        self._write_csv(self.data_path, ["objectid", "gattung", "unknown_new_field"], [
            {"objectid": "01", "gattung": "Tilia", "unknown_new_field": "x"},
            {"objectid": "02", "gattung": "Acer", "unknown_new_field": ""},
        ])
        manifest = DatasetManifest(self.manifest_path)
        manifest.add_dataset({
            "dataset_id": "ds-1", "dataset_name": "Baumkataster",
            "file_path": "data.csv", "file_format": "CSV",
            "validation_status": "Success", "annotation_status": "Pending",
        })
        old_fields = ["dataset_id", "dataset_name", "field_name", "data_type", "example_values",
                      "non_null_count", "missing_ratio", "semantic_label", "review_status", "annotation_note"]
        existing = [
            {"dataset_id": "ds-1", "dataset_name": "Baumkataster", "field_name": "objectid",
             "semantic_label": "L04 Identity / Naming", "review_status": "Confirmed",
             "annotation_note": "Human confirmed label and note."},
            {"dataset_id": "ds-1", "dataset_name": "Baumkataster", "field_name": "unknown_new_field",
             "semantic_label": "", "review_status": "Review", "annotation_note": "Keep this manual review."},
            {"dataset_id": "ds-1", "dataset_name": "Baumkataster", "field_name": "removed_field",
             "semantic_label": "L03 Spatial / Location Information", "review_status": "Confirmed",
             "annotation_note": "Retain as historical record."},
        ]
        self._write_csv(self.annotations_path, old_fields, existing)

        report = run_batch(self.manifest_path, self.annotations_path, self.report_path, self.root)
        with self.annotations_path.open("r", encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        indexed = {(row["dataset_id"], row["field_name"]): row for row in rows}

        self.assertEqual(list(load_labels()), [f"L{i:02}" for i in range(1, 11)])
        self.assertEqual(len(rows), 4)
        self.assertEqual(indexed[("ds-1", "objectid")]["semantic_label"], "L04 Identity / Naming")
        self.assertEqual(indexed[("ds-1", "objectid")]["review_status"], "Confirmed")
        self.assertEqual(indexed[("ds-1", "objectid")]["annotation_note"], "Human confirmed label and note.")
        self.assertEqual(indexed[("ds-1", "unknown_new_field")]["review_status"], "Review")
        self.assertEqual(indexed[("ds-1", "unknown_new_field")]["annotation_note"], "Keep this manual review.")
        self.assertEqual(indexed[("ds-1", "gattung")]["semantic_label"], "L01 Feature Classification")
        self.assertEqual(indexed[("ds-1", "gattung")]["review_status"], "Suggested")
        self.assertEqual(indexed[("ds-1", "removed_field")]["record_status"], "Orphaned")
        self.assertEqual(indexed[("ds-1", "removed_field")]["annotation_note"], "Retain as historical record.")

        manifest = DatasetManifest(self.manifest_path)
        ds = manifest.get_dataset("ds-1")
        self.assertEqual(ds["annotation_status"], "Review")
        self.assertEqual(ds["annotation_suggested_count"], "1")
        self.assertEqual(ds["annotation_review_count"], "1")
        self.assertEqual(ds["annotation_confirmed_count"], "1")
        self.assertEqual(report[0]["new_records"], "1")
        self.assertEqual(report[0]["orphaned_records"], "1")

        # A second run must not change any field-level human label, status, or note.
        protected = {key: (row["semantic_label"], row["review_status"], row["annotation_note"])
                     for key, row in indexed.items()}
        run_batch(self.manifest_path, self.annotations_path, self.report_path, self.root)
        with self.annotations_path.open("r", encoding="utf-8-sig", newline="") as handle:
            repeated = {(row["dataset_id"], row["field_name"]): row for row in csv.DictReader(handle)}
        self.assertEqual(protected, {key: (row["semantic_label"], row["review_status"], row["annotation_note"])
                                     for key, row in repeated.items()})

    def test_unvalidated_dataset_is_not_annotated_or_reset(self):
        manifest = DatasetManifest(self.manifest_path)
        manifest.add_dataset({"dataset_id": "ds-pending", "dataset_name": "Pending",
                              "file_path": "missing.csv", "validation_status": "Pending",
                              "annotation_status": "Confirmed"})
        fields = ["dataset_id", "dataset_name", "field_name", "semantic_label", "review_status",
                  "annotation_note", "record_status"]
        self._write_csv(self.annotations_path, fields, [{
            "dataset_id": "ds-pending", "dataset_name": "Pending", "field_name": "legacy_field",
            "semantic_label": "L04 Identity / Naming", "review_status": "Confirmed",
            "annotation_note": "Keep the human decision.", "record_status": "Active",
        }])
        report = run_batch(self.manifest_path, self.annotations_path, self.report_path, self.root)
        self.assertEqual(report[0]["batch_status"], "Skipped: validation not successful")
        self.assertEqual(DatasetManifest(self.manifest_path).get_dataset("ds-pending")["annotation_status"], "Confirmed")
        with self.annotations_path.open("r", encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["review_status"], "Confirmed")
        self.assertEqual(rows[0]["annotation_note"], "Keep the human decision.")
        self.assertEqual(rows[0]["record_status"], "Not revalidated")

    def test_dataset_filter_leaves_other_dataset_annotations_untouched(self):
        for dataset_id in ("ds-a", "ds-b"):
            data_file = self.root / f"{dataset_id}.csv"
            data_file.write_text("new_field\nvalue\n", encoding="utf-8")
        manifest = DatasetManifest(self.manifest_path)
        manifest.initialize([
            {"dataset_id": "ds-a", "dataset_name": "A", "file_path": "ds-a.csv",
             "validation_status": "Success", "annotation_status": "Pending"},
            {"dataset_id": "ds-b", "dataset_name": "B", "file_path": "ds-b.csv",
             "validation_status": "Success", "annotation_status": "Confirmed"},
        ])
        fields = ["dataset_id", "dataset_name", "field_name", "semantic_label", "review_status",
                  "annotation_note", "record_status"]
        self._write_csv(self.annotations_path, fields, [{
            "dataset_id": "ds-b", "dataset_name": "B", "field_name": "human_field",
            "semantic_label": "L04 Identity / Naming", "review_status": "Confirmed",
            "annotation_note": "Do not touch this other dataset.", "record_status": "Active",
        }])
        report = run_batch(self.manifest_path, self.annotations_path, self.report_path,
                           self.root, dataset_ids={"ds-a"})
        with self.annotations_path.open("r", encoding="utf-8-sig", newline="") as handle:
            output = list(csv.DictReader(handle))
        ds_b = next(row for row in output if row["dataset_id"] == "ds-b")
        self.assertEqual(ds_b["review_status"], "Confirmed")
        self.assertEqual(ds_b["annotation_note"], "Do not touch this other dataset.")
        self.assertEqual(ds_b["record_status"], "Active")
        report_b = next(row for row in report if row["dataset_id"] == "ds-b")
        self.assertEqual(report_b["batch_status"], "Skipped: not selected")


if __name__ == "__main__":
    unittest.main()
