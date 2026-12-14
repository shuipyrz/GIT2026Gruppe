# Dataset Sample Data Quality Statistics

Validated datasets: 200  
Feature rows: 115139  
Dataset-field cells with missing values: 81,964 → 81,964  
Non-missing values: 1,160,535 → 1,160,535

Missing-value rule: `None`, NaN, empty strings, and strings containing only whitespace are missing. Numeric `0` and string `"0"` remain valid. Source attribute values and stored field types are not modified.

## Changed fields

| Dataset | Field | Non-missing before → after | Missing before → after |
|---|---|---:|---:|
| (none) | | | |

## Numeric identifier handling

`attribute_statistics.csv` reports the original field dtype and descriptive missing-value statistics; it does not coerce fields to numeric. The separate OSM Data Quality Assessment module excludes identifier-like fields from continuous numeric summaries.
