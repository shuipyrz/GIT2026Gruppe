# OSM GeoJSON Data Quality Assessment

This read-only module analyzes `features[].properties.tags` in each input GeoJSON independently. It does not modify inputs, filter fields, fill missing values, build graphs, or train models. `properties.id` is treated as an object identifier and never counted as a semantic tag.

Run from the repository root with the project virtual environment:

```powershell
.\.venv\Scripts\python.exe -m machine_learning.data_quality_assessment.assess
```

By default, all `machine_learning/rawdate/*.geojson` files are analyzed and outputs are written to `machine_learning/data_quality_assessment/output/`. Specific paths and output directory can be supplied:

```powershell
.\.venv\Scripts\python.exe -m machine_learning.data_quality_assessment.assess path\one.geojson path\two.geojson --output-dir path\to\output
```

## Outputs

- `dataset_summary.csv`: one row per dataset with feature, tag, and overall completeness metrics.
- `attribute_frequency.csv`: one row per dataset and key. `frequency` counts features containing the key; `number_of_non_null_values` counts usable values; presence and missing ratios use non-empty values over all features. Frequency buckets are descriptive only.
- `feature_completeness.csv`: counts and shares for 0, 1, 2–3, 4–5, and more than 5 non-empty tags.
- `value_statistics.csv`: non-null value counts, unique ratio, JSON type distribution, examples, and numeric statistics when values can be parsed as finite numbers. Booleans are not treated as numbers; unparseable values are counted separately.
- `data_quality_report.md`: concise comparison and potential implications for later node features.
- Three PNG charts are generated when `matplotlib` is installed. Use `--no-plots` to skip charts.

All fields are retained in the output, including low-frequency fields. `null`, JSON `NaN`, empty strings, and whitespace-only strings are excluded from value-level statistics without changing source data; numeric zero and the string `"0"` remain valid values. `value_statistics.csv` marks identifier-like keys (such as IDs, postal codes, codes, and numbering fields) with `numeric_statistics_status=excluded_identifier`; their parseable-value count is retained for audit, while min/max/mean/standard deviation are left blank.
