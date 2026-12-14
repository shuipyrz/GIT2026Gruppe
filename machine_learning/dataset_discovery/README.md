# Sachsen Open Data Dataset Discovery

This module searches the public DCAT Dataset catalog through the official Sachsen Open Data API. It collects metadata only; it does not download the data described by dataset distributions.

Run from the repository root:

```powershell
.\.venv\Scripts\python.exe -m machine_learning.dataset_discovery.discover
```

The module uses the existing `requests` dependency (also used by the project) and needs no additional package. To select another output directory:

```powershell
.\.venv\Scripts\python.exe -m machine_learning.dataset_discovery.discover --output-dir path\to\output
```

By default, the script writes `output/sachsen_datasets.csv` and `output/sachsen_datasets_report.txt` next to this README. Multi-valued fields are JSON arrays in the CSV; `distributions` retains each distribution's identifier, format, download URL, and access URL.

The catalog search is paginated in batches of 100. The script reads the official RDF/XML catalog dump once per run to resolve referenced distributions, publishers, and licenses, avoiding thousands of individual metadata requests. Transient search failures are retried; datasets absent from the dump remain in the output with fields from the search result and missing values left blank.

## First-pass geographic candidates

Run the rule-based candidate filter from the repository root:

```powershell
.\.venv\Scripts\python.exe -m machine_learning.dataset_discovery.filter_candidates
```

By default, it reads `output/sachsen_datasets.csv` and writes `output/sachsen_candidates.csv`. Use `--input` or `--output` to select other paths. It preserves all source columns and adds `relevance_score`, `relevance_reason`, `format_priority`, and `review_status` (`Pending`). The format priority favors GeoJSON, GPKG, SHP, KML, and WFS. CSV, JSON, and ZIP need both a geographic signal and a target-theme match. WMS, WMTS, PDF, and HTML alone are excluded. The initial result is capped at 200 highest scoring datasets; similar titles with overlapping topics are retained and marked for review.

## Small-sample format validation

Run the ten-dataset real-data check from the repository root:

```powershell
.\.venv\Scripts\python.exe -m machine_learning.dataset_discovery.validate_samples
```

The fixed sample plan uses three WFS services, two GeoJSON resources, two Shapefiles, two GeoPackages, and one CSV, with distinct dataset IDs and publishers from Leipzig, Chemnitz, and Saxony-wide agencies. The script uses the project's installed GeoPandas/Pandas stack, follows WFS `GetCapabilities` and paginates at most 500 Features per service, and limits individual file downloads to 60 MiB, WFS pages to 12 MiB, and ZIP expansion to 180 MiB. It writes:

- `output/validation_report.csv`: one validation row per selected dataset.
- `output/attribute_statistics.csv`: one row per non-geometry field with dtype, null counts/ratio, and example values.
- `output/validated_data/<dataset_id>.csv`: the actual non-geometry attribute rows read for each successful sample, for later manual semantic-annotation work.

If the sample files already exist and only statistics need to be refreshed, run:

```powershell
.\.venv\Scripts\python.exe -m machine_learning.dataset_discovery.validate_samples --statistics-only
```

This reads the saved attribute CSVs and does not download the data again. The adjacent `output/data_quality_report.md` records before/after missing-value counts and any fields whose counts changed.
