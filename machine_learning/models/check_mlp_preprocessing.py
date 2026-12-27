"""Focused checks for the schema-bound MLP feature preprocessing module."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from machine_learning.models.mlp_preprocessing import (
    APPLICABILITY_SLICE,
    CONDITIONAL_STATS_SLICE,
    EMBEDDING_SLICE,
    NUMBER_OF_VALUES_INDEX,
    TYPE_ONE_HOT_SLICE,
    fit_parameters,
    load_parameters,
    save_parameters,
    transform,
)


def _fixture(offset: float = 0.0) -> np.ndarray:
    x = np.zeros((6, 412), dtype=np.float32)
    x[1:, 0:3] = np.asarray(
        [[1, 2, 0], [0, 1, 2], [2, 0, 1], [1, 1, 0], [0, 2, 1]],
        dtype=np.float32,
    )
    x[np.arange(6), 384 + np.asarray([0, 1, 2, 3, 4, 0])] = 1.0
    x[:, 389] = np.asarray([0, .1, .2, .3, .4, .5], dtype=np.float32)
    x[:, 390] = np.asarray([.1, .2, .3, .4, .5, .6], dtype=np.float32)
    x[:, 391] = np.asarray([0, 1, 2, 3, 4, 5], dtype=np.float32) + offset
    numeric_rows = [0, 1, 5]
    text_rows = [2]
    x[numeric_rows, 402:409] = 1.0
    x[text_rows, 409:412] = 1.0
    for col in range(392, 399):
        x[numeric_rows, col] = np.asarray(numeric_rows, dtype=np.float32) * (col - 391) + offset
    for col in range(399, 402):
        x[text_rows, col] = np.asarray(text_rows, dtype=np.float32) * (col - 398) + offset
    return x


def _expect_value_error(function, message: str) -> None:
    try:
        function()
    except ValueError:
        return
    raise AssertionError(message)


def main() -> None:
    raw = _fixture()
    parameters = fit_parameters(raw)
    processed = transform(raw, parameters)
    assert processed.shape == raw.shape == (6, 412)
    assert processed.dtype == np.float32
    assert np.isfinite(processed).all()

    # Nonzero name vectors become unit length; an all-zero vector stays zero.
    norms = np.linalg.norm(processed[:, EMBEDDING_SLICE], axis=1)
    np.testing.assert_allclose(norms[1:], 1.0, rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(processed[0, EMBEDDING_SLICE], 0.0)

    # Type one-hot and applicability bits retain their original binary meaning.
    np.testing.assert_array_equal(processed[:, TYPE_ONE_HOT_SLICE], raw[:, TYPE_ONE_HOT_SLICE])
    np.testing.assert_array_equal(processed[:, APPLICABILITY_SLICE], raw[:, APPLICABILITY_SLICE])
    assert np.all(processed[:, TYPE_ONE_HOT_SLICE].sum(axis=1) == 1.0)
    assert set(np.unique(processed[:, APPLICABILITY_SLICE])).issubset({0.0, 1.0})
    inactive = raw[:, APPLICABILITY_SLICE] == 0.0
    np.testing.assert_array_equal(processed[:, CONDITIONAL_STATS_SLICE][inactive], 0.0)

    # JSON serialization round-trip preserves transform output.
    with tempfile.TemporaryDirectory() as temp_dir:
        parameter_path = Path(temp_dir) / "preprocessing.json"
        save_parameters(parameters, parameter_path)
        loaded = load_parameters(parameter_path)
        np.testing.assert_array_equal(transform(raw, loaded), processed)

    # Independent fold inputs produce independent fitted statistics.
    fold_a = fit_parameters(_fixture(offset=0.0))
    fold_b = fit_parameters(_fixture(offset=20.0))
    assert fold_a["center"] != fold_b["center"]
    assert np.asarray(fold_a["center"])[NUMBER_OF_VALUES_INDEX] != np.asarray(
        fold_b["center"]
    )[NUMBER_OF_VALUES_INDEX]

    # A constant standardized feature gets a safe unit scale and maps to zero.
    constant = _fixture()
    constant[:, 389] = 0.25
    constant_parameters = fit_parameters(constant)
    assert constant_parameters["scale"][389] == 1.0
    np.testing.assert_array_equal(transform(constant, constant_parameters)[:, 389], 0.0)

    nonfinite = raw.copy()
    nonfinite[0, 0] = np.nan
    _expect_value_error(lambda: fit_parameters(nonfinite), "fit_parameters accepted NaN")
    _expect_value_error(lambda: transform(nonfinite, parameters), "transform accepted NaN")

    negative_count = raw.copy()
    negative_count[0, NUMBER_OF_VALUES_INDEX] = -1.0
    _expect_value_error(
        lambda: fit_parameters(negative_count), "fit_parameters accepted a negative log1p input"
    )
    _expect_value_error(
        lambda: transform(negative_count, parameters), "transform accepted a negative log1p input"
    )
    _expect_value_error(lambda: transform(raw[:, :411], parameters), "transform accepted wrong width")

    # Conditional statistics must be fitted only from rows whose matching bit is 1.
    conditional = _fixture()
    conditional[:, 402:412] = 0.0
    conditional[:, 402] = np.asarray([1, 1, 0, 0, 0, 0], dtype=np.float32)
    conditional[:, 392] = np.asarray([10, 20, 1_000_000, -1_000_000, 5_000_000, -5_000_000])
    conditional_parameters = fit_parameters(conditional)
    assert conditional_parameters["center"][392] == 15.0
    assert conditional_parameters["scale"][392] == 5.0
    conditional_result = transform(conditional, conditional_parameters)
    np.testing.assert_array_equal(conditional_result[:2, 392], [-1.0, 1.0])
    np.testing.assert_array_equal(conditional_result[2:, 392], 0.0)

    infinite = raw.copy()
    infinite[0, 0] = np.inf
    _expect_value_error(lambda: fit_parameters(infinite), "fit_parameters accepted Inf")
    _expect_value_error(lambda: transform(infinite, parameters), "transform accepted Inf")

    out_of_range_ratio = raw.copy()
    out_of_range_ratio[0, 389] = 1.01
    _expect_value_error(
        lambda: fit_parameters(out_of_range_ratio), "fit_parameters accepted an out-of-range ratio"
    )
    _expect_value_error(
        lambda: transform(out_of_range_ratio, parameters), "transform accepted an out-of-range ratio"
    )

    nonbinary_one_hot = raw.copy()
    nonbinary_one_hot[0, 384] = 0.5
    _expect_value_error(
        lambda: fit_parameters(nonbinary_one_hot), "fit_parameters accepted non-binary one-hot data"
    )
    nonbinary_applicability = raw.copy()
    nonbinary_applicability[0, 402] = 0.5
    _expect_value_error(
        lambda: transform(nonbinary_applicability, parameters),
        "transform accepted non-binary applicability data",
    )

    print(
        "MLP preprocessing checks passed: schema dimensions, finite float32 output, "
        "embedding normalization/zero handling, safe scales, serialization, "
        "fold-local parameter independence, applicability-only fitting, and "
        "invalid Inf/ratio/one-hot/applicability rejection."
    )


if __name__ == "__main__":
    main()
