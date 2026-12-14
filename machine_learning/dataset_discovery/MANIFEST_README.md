# Dataset Manifest

Initialize or repeat the import of datasets represented in the existing
validation, annotation, and graph artifacts:

```powershell
python -m machine_learning.dataset_discovery.manifest --initialize-project
```

The CSV is `machine_learning/dataset_discovery/output/dataset_manifest.csv`.
Repeated initialization adds missing IDs only and leaves existing rows,
including their statuses and annotation state, unchanged.

Use the standard-library API in `manifest.py` to add records, retrieve a row,
update one dataset's stage, or query `pending(stage)` / `failed(stage)`. Stages
are `download`, `validation`, `annotation`, and `graph`. A Failed update stores
the latest error text; a later non-failed update clears that error.

Important columns:

- `dataset_id`: stable unique key used by this project.
- `source` / `source_dataset_id`: portal name and its original dataset key.
- `dataset_name`, `publisher`: display and provider metadata.
- `file_path`, `file_format`: current local attribute file; `source_format`
  records the original validated distribution type (for example WFS or GPKG).
- `download_status`, `validation_status`, `annotation_status`, `graph_status`:
  current completion state for each stage.
- `annotation_file` and annotation counts: point to the existing field-level
  review table and summarize Suggested, Review, and Confirmed rows per dataset.
- `error_message`: most recent stage failure; `last_updated`: UTC update time.

Run the basic tests with:

```powershell
python -m unittest machine_learning.dataset_discovery.test_manifest
```
