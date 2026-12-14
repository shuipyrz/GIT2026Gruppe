"""Extract per-dataset OSM tags and annotate only explicit exact-key rules."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from machine_learning.feature_extraction.feature_extraction import _load_table

PACKAGE_DIR = Path(__file__).resolve().parent
DEFAULT_RULES = PACKAGE_DIR / "rules.json"
ANNOTATION_FIELDS = [
    "dataset", "attribute", "frequency", "example_values", "label_id",
    "semantic_category", "annotation_status", "annotation_method", "annotation_notes",
]


def load_rules(path=DEFAULT_RULES):
    with Path(path).open(encoding="utf-8-sig") as handle:
        data = json.load(handle)
    key_map = {}
    for label_id, category in data.items():
        for key in category.get("keys", []):
            if key in key_map:
                raise ValueError(f"Attribute {key!r} occurs in multiple rule categories.")
            key_map[key] = (label_id, category["name"])
    return key_map


def _dataset_records(source, dataset_name=None, examples_per_key=3):
    source_path = Path(source) if isinstance(source, (str, Path)) else None
    dataset = dataset_name or (source_path.stem if source_path else "dataset")
    data = json.loads(source_path.read_text(encoding="utf-8-sig")) if source_path else source
    if not isinstance(data, dict):
        raise ValueError(f"{dataset}: expected a GeoJSON object.")
    if data.get("type") == "FeatureCollection":
        features = data.get("features", [])
    elif data.get("type") == "Feature":
        features = [data]
    else:
        # Reuse the project's existing JSON/GeoJSON property loader for validation
        # of ordinary property objects; OSM tags are required for this module.
        _load_table(data)
        features = []
    counts, examples = Counter(), defaultdict(list)
    for feature in features:
        props = (feature or {}).get("properties") or {}
        tags = props.get("tags") or {}
        if not isinstance(tags, dict):
            continue
        for key, value in tags.items():
            key = str(key)
            counts[key] += 1
            if value is not None and len(examples[key]) < examples_per_key:
                example = json.dumps(value, ensure_ascii=False, sort_keys=True) if isinstance(value, (dict, list)) else str(value)
                if example not in examples[key]:
                    examples[key].append(example)
    return dataset, counts, examples


def annotate_geojson(source, *, dataset_name=None, rules_path=DEFAULT_RULES, examples_per_key=3):
    dataset, counts, examples = _dataset_records(source, dataset_name, examples_per_key)
    key_map = load_rules(rules_path)
    rows = []
    for attribute in sorted(counts):
        match = key_map.get(attribute)
        rows.append({
            "dataset": dataset,
            "attribute": attribute,
            "frequency": counts[attribute],
            "example_values": " | ".join(examples[attribute]),
            "label_id": match[0] if match else "",
            "semantic_category": match[1] if match else "",
            "annotation_status": "Confirmed" if match else "Review",
            "annotation_method": "exact_key_rule" if match else "unmatched",
            "annotation_notes": "Exact key match in rules.json." if match else "No explicit rule; manual review required.",
        })
    return rows


def annotate_files(paths, *, rules_path=DEFAULT_RULES, examples_per_key=3):
    rows = []
    for path in paths:
        rows.extend(annotate_geojson(path, rules_path=rules_path, examples_per_key=examples_per_key))
    return rows


def build_statistics(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["dataset"]].append(row)
    result = []
    for dataset, dataset_rows in sorted(grouped.items()):
        total = len(dataset_rows)
        review_count = sum(row["annotation_status"] == "Review" for row in dataset_rows)
        category_counts = Counter(row["semantic_category"] or "Review" for row in dataset_rows)
        for category in ["Feature Classification", "Physical Characteristics", "Spatial / Location Information", "Identity / Naming", "Usage / Function", "Access / Restrictions", "Temporal Information", "Contact Information", "Provenance / Metadata", "Other / Unclassified", "Review"]:
            count = category_counts.get(category, 0)
            result.append({
                "dataset": dataset,
                "semantic_category": category,
                "field_count": count,
                "field_distribution": f"{count / total:.4f}" if total else "0.0000",
                "review_count": review_count,
            })
    return result


def write_outputs(rows, annotations_path, statistics_path):
    annotations_path, statistics_path = Path(annotations_path), Path(statistics_path)
    annotations_path.parent.mkdir(parents=True, exist_ok=True)
    statistics_path.parent.mkdir(parents=True, exist_ok=True)
    with annotations_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=ANNOTATION_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    stats = build_statistics(rows)
    with statistics_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["dataset", "semantic_category", "field_count", "field_distribution", "review_count"])
        writer.writeheader()
        writer.writerows(stats)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="*", type=Path, help="GeoJSON paths (default: ../rawdate/*.geojson)")
    parser.add_argument("--rules", type=Path, default=DEFAULT_RULES)
    parser.add_argument("--annotations", type=Path, default=PACKAGE_DIR / "semantic_annotations.csv")
    parser.add_argument("--statistics", type=Path, default=PACKAGE_DIR / "annotation_statistics.csv")
    args = parser.parse_args(argv)
    inputs = args.inputs or sorted((PACKAGE_DIR.parent / "rawdate").glob("*.geojson"))
    rows = annotate_files(inputs, rules_path=args.rules)
    write_outputs(rows, args.annotations, args.statistics)
    print(f"Annotated {len(rows)} dataset-attribute nodes from {len(inputs)} datasets.")
    print(f"Annotations: {args.annotations}\nStatistics: {args.statistics}")


if __name__ == "__main__":
    main()

