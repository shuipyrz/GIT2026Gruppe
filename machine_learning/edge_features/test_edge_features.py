"""Run edge feature extraction on a dataset and display/export the result.

Examples:
    python -m machine_learning.edge_features.test_edge_features
    python -m machine_learning.edge_features.test_edge_features data.geojson
    python -m machine_learning.edge_features.test_edge_features -o edges.csv
    python -m machine_learning.edge_features.test_edge_features --self-test
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from machine_learning.edge_features import EDGE_FEATURE_NAMES, extract_edge_features
from machine_learning.feature_extraction import extract_features

DEFAULT_SAMPLE = Path(
    r"C:\Users\28472\Desktop\ney way\Neues Leben\TU Dresden\Kurse\KI-basierte Geoinformationsdienste\WiSe\TestDaten\260703\Arbeislosigkeit.geojson"
)


def _self_test():
    """Check the schema and pair behavior on a tiny in-memory dataset."""
    frame = pd.DataFrame({"age": [1, 2, 3, 4], "height": [2, 4, 6, 8],
                          "city": ["a", "b", "a", "b"],
                          "uncorrelated": [1, -1, -1, 1]})
    matrix = np.zeros((4, 384), dtype=np.float32)
    matrix[0, 0] = matrix[1, 0] = 1
    matrix[2, 1] = matrix[3, 2] = 1
    names = list(frame.columns)
    types = {name: ("integer" if name != "city" else "string") for name in names}
    edge_index, edge_attr = extract_edge_features(frame, matrix, names, types)
    assert edge_index.shape == (2, 12)
    assert edge_attr.shape == (12, 6)
    positions = {(int(s), int(t)): k for k, (s, t) in enumerate(edge_index.T)}
    assert np.allclose(edge_attr[positions[(0, 1)]], [1, 1, 1, 1, 0, 0])
    assert np.allclose(edge_attr[positions[(0, 3)], 1:3], [0, 1])
    assert np.allclose(edge_attr[positions[(0, 2)], 1:], [0, 0, 0, 1, 0])
    for (source, target), index in positions.items():
        assert np.array_equal(edge_attr[index], edge_attr[positions[(target, source)]])
    print("Edge feature validation passed.")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Extract edge features and print the resulting edge matrix."
    )
    parser.add_argument("input", nargs="?", type=Path, default=DEFAULT_SAMPLE,
                        help="Input GeoJSON, JSON, or CSV (defaults to the sample GeoJSON).")
    parser.add_argument("-o", "--output", type=Path, default=None,
                        help="Optional CSV path for the edge matrix.")
    parser.add_argument("--self-test", action="store_true",
                        help="Run a quick in-memory validation instead of loading a file.")
    args = parser.parse_args(argv)

    if args.self_test:
        _self_test()
        return
    if not args.input.exists():
        raise FileNotFoundError(f"Input dataset was not found: {args.input}")

    X, names, _, types = extract_features(args.input)
    edge_index, edge_attr = extract_edge_features(
        args.input, X, field_names=names, field_types=types
    )
    rows = []
    for edge_number, (source_idx, target_idx) in enumerate(edge_index.T):
        rows.append({
            "source_index": int(source_idx),
            "source_field": names[source_idx],
            "target_index": int(target_idx),
            "target_field": names[target_idx],
            **dict(zip(EDGE_FEATURE_NAMES, edge_attr[edge_number].tolist())),
        })
    result = pd.DataFrame(rows)

    print(f"Input: {args.input}")
    print(f"Fields / nodes ({len(names)}): {names}")
    print(f"Inferred types: {types}")
    print(f"edge_index shape: {edge_index.shape}")
    print(f"edge_attr shape: {edge_attr.shape}")
    print("\nEdge feature matrix (one row per directed edge):")
    if result.empty:
        print("No edges: the dataset has fewer than two fields.")
    else:
        print(result.to_string(index=False, max_rows=None))

    if args.output:
        result.to_csv(args.output, index=False, encoding="utf-8-sig", float_format="%.8g")
        print(f"\nCSV saved to: {args.output.resolve()}")


if __name__ == "__main__":
    main()
