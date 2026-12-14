"""Build directed fully connected edges with fixed-width field relationship features.

Each undirected node pair is emitted consecutively in both directions, with
identical attributes. No model is loaded here: name embeddings are read from
the existing node feature matrix.
"""

import numpy as np
import pandas as pd

from machine_learning.feature_extraction.config import EMBEDDING_DIMENSION
from machine_learning.feature_extraction.data_type import infer_field_type
from machine_learning.feature_extraction.feature_extraction import _load_table

EDGE_FEATURE_NAMES = (
    "semantic_similarity",
    "pearson_correlation",
    "correlation_validity",
    "type_num_num",
    "type_num_text",
    "type_text_text",
)
EDGE_FEATURE_DIMENSION = len(EDGE_FEATURE_NAMES)
_NUMERIC_TYPES = {"integer", "float"}
_TEXT_TYPES = {"string"}


def _safe_cosine(left, right):
    """Return cosine similarity, or 0 for missing, invalid, or zero vectors."""
    try:
        left = np.asarray(left, dtype=np.float64).reshape(-1)
        right = np.asarray(right, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return 0.0
    if (left.size != EMBEDDING_DIMENSION or right.size != EMBEDDING_DIMENSION
            or not np.isfinite(left).all() or not np.isfinite(right).all()):
        return 0.0
    denominator = np.linalg.norm(left) * np.linalg.norm(right)
    if not np.isfinite(denominator) or denominator == 0:
        return 0.0
    return float(np.clip(np.dot(left, right) / denominator, -1.0, 1.0))


def _correlation(left, right):
    """Pairwise-complete Pearson correlation; None means not computable."""
    x = pd.to_numeric(pd.Series(left), errors="coerce").to_numpy(dtype=float)
    y = pd.to_numeric(pd.Series(right), errors="coerce").to_numpy(dtype=float)
    if x.shape != y.shape:
        raise ValueError("Dataset columns have inconsistent lengths.")
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    if x.size < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    corr = float(np.corrcoef(x, y)[0, 1])
    return float(np.clip(corr, -1.0, 1.0)) if np.isfinite(corr) else None


def extract_edge_features(source, node_features, field_names=None, field_types=None):
    """Return ``(edge_index, edge_attr)`` for all distinct field pairs.

    Args:
        source: DataFrame, supported JSON/GeoJSON object, or CSV/JSON path.
        node_features: Existing node feature matrix. Its first 384 columns are
            the name embeddings produced by ``extract_features``.
        field_names: Node order. Defaults to the source's column order.
        field_types: Existing type mapping from ``extract_features``. Missing
            entries are inferred with the same ``infer_data_type`` helper.

    Unknown types receive an all-zero type relationship vector. Correlation
    is zero with validity zero whenever it is inapplicable or uncomputable.
    """
    frame = _load_table(source)
    names = [str(c) for c in frame.columns] if field_names is None else [str(n) for n in field_names]
    if len(names) != len(set(names)):
        raise ValueError("field_names must be unique.")
    missing = [name for name in names if name not in {str(c) for c in frame.columns}]
    if missing:
        raise ValueError(f"Fields are missing from the dataset: {missing}")
    matrix = np.asarray(node_features)
    if matrix.ndim != 2 or matrix.shape[0] != len(names) or matrix.shape[1] < EMBEDDING_DIMENSION:
        raise ValueError(f"node_features must have shape ({len(names)}, >= {EMBEDDING_DIMENSION}).")

    columns = {str(column): frame[column].tolist() for column in frame.columns}
    types = dict(field_types or {})
    for name in names:
        if name not in types:
            types[name] = infer_field_type(name, columns[name])

    edges, attributes = [], []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            left_type, right_type = types[names[i]], types[names[j]]
            if left_type in _NUMERIC_TYPES and right_type in _NUMERIC_TYPES:
                corr = _correlation(columns[names[i]], columns[names[j]])
                validity = float(corr is not None)
                corr_value = corr if corr is not None else 0.0
                type_bits = (1.0, 0.0, 0.0)
            else:
                corr_value, validity = 0.0, 0.0
                pair_types = {left_type, right_type}
                if pair_types <= _NUMERIC_TYPES:
                    type_bits = (1.0, 0.0, 0.0)
                elif ((left_type in _NUMERIC_TYPES and right_type in _TEXT_TYPES)
                      or (right_type in _NUMERIC_TYPES and left_type in _TEXT_TYPES)):
                    type_bits = (0.0, 1.0, 0.0)
                elif pair_types <= _TEXT_TYPES:
                    type_bits = (0.0, 0.0, 1.0)
                else:
                    type_bits = (0.0, 0.0, 0.0)
            semantic = _safe_cosine(matrix[i, :EMBEDDING_DIMENSION], matrix[j, :EMBEDDING_DIMENSION])
            attr = [semantic, corr_value, validity, *type_bits]
            edges.extend(((i, j), (j, i)))
            attributes.extend((attr, attr.copy()))

    edge_index = np.asarray(edges, dtype=np.int64).T if edges else np.empty((2, 0), dtype=np.int64)
    edge_attr = np.asarray(attributes, dtype=np.float32).reshape((-1, EDGE_FEATURE_DIMENSION))
    return edge_index, edge_attr
