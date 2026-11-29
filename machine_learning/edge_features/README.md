# Edge Feature Extraction

This module creates 6-dimensional relationship attributes for a fully connected graph of dataset fields. It reuses the existing node feature matrix and data type inference from `machine_learning.feature_extraction`; it does not load or run an embedding model.

## Features

In fixed order, each edge has:

1. **Semantic similarity** — cosine similarity of the fields' existing 384-dimensional name embeddings. Missing, non-finite, wrong-sized, or zero-norm embeddings map to `0`.
2. **Pearson correlation** — pairwise-complete Pearson correlation of original values when both fields are `integer` or `float`; otherwise or when undefined it maps to `0`.
3. **Correlation validity** — `1` only when the correlation was computable (at least two paired finite values and non-constant columns); otherwise `0`.
4. **Type relationship** — one-hot `[Num-Num, Num-Text, Text-Text]`, based on the existing types (`integer`/`float` are numerical; `string` is text). Unsupported combinations use `[0, 0, 0]`.

The return value is `(edge_index, edge_attr)`: `edge_index` has shape `(2, E)` and `int64` node indices; `edge_attr` has shape `(E, 6)` and `float32` features. Each distinct pair is emitted as `(i,j)` then `(j,i)` with identical attributes. There are no self-loops.

## Usage

```python
from machine_learning.feature_extraction import extract_features
from machine_learning.edge_features import extract_edge_features

X, names, feature_names, types = extract_features("data.csv")
edge_index, edge_attr = extract_edge_features(
    "data.csv", X, field_names=names, field_types=types
)
```

`source` also accepts a pandas DataFrame or supported JSON/GeoJSON input. If `field_types` is omitted, types are inferred with the same helper used by node extraction. Call `python -m machine_learning.edge_features.test_edge_features` to run the included validation example.
