"""Fold-local preprocessing for the project's 412-dimensional node features.

This module never loads project data. Callers explicitly pass fitting arrays to
``fit_parameters`` and pass the returned parameters to ``transform``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from machine_learning.feature_extraction import FEATURE_DIMENSION, FEATURE_NAMES


FORMAT_VERSION = 1
EMBEDDING_SLICE = slice(0, 384)
TYPE_ONE_HOT_SLICE = slice(384, 389)
MISSING_RATIO_INDEX = 389
UNIQUE_RATIO_INDEX = 390
NUMBER_OF_VALUES_INDEX = 391
NUMERIC_STATS_SLICE = slice(392, 399)
TEXT_STATS_SLICE = slice(399, 402)
NUMERIC_APPLICABILITY_SLICE = slice(402, 409)
TEXT_APPLICABILITY_SLICE = slice(409, 412)
APPLICABILITY_SLICE = slice(402, 412)
CONDITIONAL_STATS_SLICE = slice(392, 402)
CONTINUOUS_STANDARDIZED_INDICES = tuple(range(389, 392)) + tuple(range(392, 402))
SCALE_EPSILON = 1e-8


def _expected_feature_names() -> tuple[str, ...]:
    return tuple(
        [f"name_embedding_{i:03d}" for i in range(384)]
        + [f"type_{name}" for name in ("integer", "float", "string", "boolean", "datetime")]
        + ["missing_ratio", "unique_ratio", "number_of_values"]
        + [f"numeric_{name}" for name in ("mean", "std", "min", "max", "q25", "q50", "q75")]
        + [f"text_{name}" for name in ("mean_length", "max_length", "mean_word_count")]
        + [f"applicable_numeric_{name}" for name in ("mean", "std", "min", "max", "q25", "q50", "q75")]
        + [f"applicable_text_{name}" for name in ("mean_length", "max_length", "mean_word_count")]
    )


def _schema_signature() -> str:
    if FEATURE_DIMENSION != 412 or tuple(FEATURE_NAMES) != _expected_feature_names():
        raise RuntimeError("Current FEATURE_NAMES no longer match the preprocessing column layout")
    return hashlib.sha256("\n".join(FEATURE_NAMES).encode("utf-8")).hexdigest()


def _to_numpy(value: Any) -> np.ndarray:
    """Convert a NumPy-like or Torch tensor input to a float64 matrix."""
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    try:
        return np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("Feature input must contain numeric values") from exc


def _validate_matrix(x: np.ndarray, *, allow_empty: bool = False) -> None:
    if x.ndim != 2 or x.shape[1] != FEATURE_DIMENSION:
        raise ValueError(f"features must have shape (N,412), got {tuple(x.shape)}")
    if not allow_empty and x.shape[0] == 0:
        raise ValueError("At least one feature row is required")
    if not np.isfinite(x).all():
        raise ValueError("features contain NaN or Inf")

    ratios = x[:, MISSING_RATIO_INDEX : UNIQUE_RATIO_INDEX + 1]
    if np.any((ratios < 0.0) | (ratios > 1.0)):
        raise ValueError("missing_ratio and unique_ratio must be within [0,1]")
    if np.any(x[:, NUMBER_OF_VALUES_INDEX] < 0.0):
        raise ValueError("number_of_values must be non-negative for log1p")

    type_bits = x[:, TYPE_ONE_HOT_SLICE]
    applicability = x[:, APPLICABILITY_SLICE]
    for name, bits in (("type one-hot", type_bits), ("applicability", applicability)):
        if np.any((bits != 0.0) & (bits != 1.0)):
            raise ValueError(f"{name} features must contain only 0 or 1")
    if x.shape[0] and not np.all(type_bits.sum(axis=1) == 1.0):
        raise ValueError("each node must have exactly one active type one-hot feature")


def _fit_matrices(fit_data: np.ndarray | Iterable[Any]) -> list[np.ndarray]:
    # A single ndarray or Torch tensor is one matrix; other iterables are a
    # collection of matrices (for example one supervised node block per graph).
    if isinstance(fit_data, np.ndarray) or hasattr(fit_data, "detach"):
        values = [fit_data]
    else:
        try:
            values = list(fit_data)
        except TypeError as exc:
            raise ValueError("fit_data must be a feature matrix or iterable of matrices") from exc
    if not values:
        raise ValueError("fit_data contains no feature matrices")

    matrices: list[np.ndarray] = []
    for value in values:
        matrix = _to_numpy(value)
        _validate_matrix(matrix, allow_empty=True)
        if matrix.shape[0]:
            matrices.append(matrix)
    if not matrices:
        raise ValueError("fit_data contains no feature rows")
    return matrices


def fit_parameters(fit_data: np.ndarray | Iterable[Any]) -> dict[str, Any]:
    """Fit transform parameters using only the explicitly supplied rows.

    ``fit_data`` may be one ``(N,412)`` matrix or an iterable of such matrices.
    For OOF use, pass only supervised node rows from that fold's MLP fit graphs.
    """
    matrices = _fit_matrices(fit_data)
    x = np.concatenate(matrices, axis=0).astype(np.float64, copy=True)
    # The count transform is applied before fitting its location and scale.
    x[:, NUMBER_OF_VALUES_INDEX] = np.log1p(x[:, NUMBER_OF_VALUES_INDEX])

    center = np.zeros(FEATURE_DIMENSION, dtype=np.float64)
    scale = np.ones(FEATURE_DIMENSION, dtype=np.float64)
    zero_variance_indices: list[int] = []

    for index in CONTINUOUS_STANDARDIZED_INDICES:
        values = x[:, index]
        if CONDITIONAL_STATS_SLICE.start <= index < CONDITIONAL_STATS_SLICE.stop:
            applicable_index = index + 10
            values = values[x[:, applicable_index] == 1.0]
        if values.size == 0:
            # A feature never applicable in this fit fold remains neutral.
            center[index] = 0.0
            scale[index] = 1.0
            zero_variance_indices.append(index)
            continue
        center[index] = float(values.mean())
        std = float(values.std(ddof=0))
        if not np.isfinite(std):
            raise ValueError(f"Could not fit finite scale for feature index {index}")
        if std <= SCALE_EPSILON:
            # Constant columns map to zero rather than amplifying roundoff.
            scale[index] = 1.0
            zero_variance_indices.append(index)
        else:
            scale[index] = std

    return {
        "format_version": FORMAT_VERSION,
        "feature_dimension": FEATURE_DIMENSION,
        "feature_names_sha256": _schema_signature(),
        "fit_row_count": int(x.shape[0]),
        "center": center.tolist(),
        "scale": scale.tolist(),
        "zero_variance_indices": zero_variance_indices,
        "transforms": {
            "name_embeddings": "row-wise L2 normalization; all-zero rows remain zero",
            "number_of_values": "log1p then standardize",
            "continuous_indices": list(CONTINUOUS_STANDARDIZED_INDICES),
            "conditional_statistics": "fit and standardize only where the matching applicability bit is 1; zero where not applicable",
            "one_hot_and_applicability": "unchanged",
            "scale_epsilon": SCALE_EPSILON,
        },
    }


def _validated_parameters(parameters: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    if parameters.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"Unsupported preprocessing format_version: {parameters.get('format_version')!r}")
    if parameters.get("feature_dimension") != FEATURE_DIMENSION:
        raise ValueError("Preprocessing parameters are not for 412-dimensional features")
    if parameters.get("feature_names_sha256") != _schema_signature():
        raise ValueError("Preprocessing parameters use a different node feature schema/order")
    center = np.asarray(parameters.get("center"), dtype=np.float64)
    scale = np.asarray(parameters.get("scale"), dtype=np.float64)
    if center.shape != (FEATURE_DIMENSION,) or scale.shape != (FEATURE_DIMENSION,):
        raise ValueError("center and scale parameters must each have shape (412,)")
    if not np.isfinite(center).all() or not np.isfinite(scale).all():
        raise ValueError("Preprocessing parameters contain NaN or Inf")
    if np.any(scale <= 0.0):
        raise ValueError("All preprocessing scales must be positive")
    return center, scale


def transform(features: Any, parameters: dict[str, Any]) -> np.ndarray:
    """Apply fitted parameters without fitting or mutating them."""
    x = _to_numpy(features)
    _validate_matrix(x, allow_empty=True)
    center, scale = _validated_parameters(parameters)
    result = x.astype(np.float64, copy=True)

    # Normalize only nonzero name vectors. Zero vectors are valid neutral inputs
    # and remain exactly zero rather than causing division by zero.
    embedding = result[:, EMBEDDING_SLICE]
    norms = np.linalg.norm(embedding, axis=1, keepdims=True)
    if not np.isfinite(norms).all():
        raise ValueError("name embedding norm overflowed or became non-finite")
    nonzero = norms[:, 0] > 0.0
    embedding[nonzero] /= norms[nonzero]

    # Count is known to be non-negative from _validate_matrix.
    result[:, NUMBER_OF_VALUES_INDEX] = np.log1p(result[:, NUMBER_OF_VALUES_INDEX])
    indices = np.asarray(CONTINUOUS_STANDARDIZED_INDICES, dtype=np.int64)
    result[:, indices] = (result[:, indices] - center[indices]) / scale[indices]

    # Inapplicable statistics are represented as neutral zeros after scaling.
    result[:, CONDITIONAL_STATS_SLICE] *= result[:, APPLICABILITY_SLICE]
    if not np.isfinite(result).all():
        raise ValueError("transformed features contain NaN or Inf")
    output = result.astype(np.float32)
    if output.shape != x.shape or output.shape[1] != FEATURE_DIMENSION:
        raise AssertionError(f"transform changed feature shape from {x.shape} to {output.shape}")
    if not np.isfinite(output).all():
        raise ValueError("transformed float32 features contain NaN or Inf")
    return output


def save_parameters(parameters: dict[str, Any], path: str | Path) -> None:
    """Validate and save fitted parameters as readable JSON."""
    _validated_parameters(parameters)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(parameters, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_parameters(path: str | Path) -> dict[str, Any]:
    """Load fitted parameters and reject files for a different feature schema."""
    try:
        parameters = json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Could not load preprocessing parameters from {path}: {exc}") from exc
    if not isinstance(parameters, dict):
        raise ValueError("Preprocessing parameter file must contain a JSON object")
    _validated_parameters(parameters)
    return parameters
