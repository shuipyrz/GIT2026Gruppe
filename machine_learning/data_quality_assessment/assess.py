"""Read-only data quality analysis for OSM GeoJSON training datasets."""

import argparse
import csv
import json
import math
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT_DIR = PACKAGE_DIR.parent / "rawdate"
OUTPUT_DIR = PACKAGE_DIR / "output"


def _is_nonempty(value):
    if value is None:
        return False
    if isinstance(value, str):
        return value.strip() != ""
    if isinstance(value, float) and math.isnan(value):
        return False
    return True


_IDENTIFIER_TOKENS = {
    "id", "identifier", "plz", "zip", "zipcode", "postcode", "postalcode",
    "uuid", "guid", "fid", "objectid", "globalid", "code", "ref", "reference", "identification",
    "kennziffer", "nummer", "nr",
}
_NUMBER_IDENTIFIER_SUBJECTS = {"house", "building", "parcel", "tree", "baum", "patenschaft", "account", "customer"}


def _is_identifier_key(key):
    """Detect conventional identifier fields before calculating continuous stats."""
    name = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(key)).lower()
    tokens = re.findall(r"[a-z0-9]+", name)
    if _IDENTIFIER_TOKENS.intersection(tokens):
        return True
    # Compound keys like house_number are identifiers; number_of_* fields are
    # counts and remain eligible for numeric summaries.
    if "number" in tokens and not name.startswith("number_of_") and _NUMBER_IDENTIFIER_SUBJECTS.intersection(tokens):
        return True
    return False


def _value_type(value):
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, (int, float)):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return type(value).__name__


def _json_value(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _load_features(path):
    with Path(path).open(encoding="utf-8-sig") as handle:
        data = json.load(handle)
    if data.get("type") == "FeatureCollection":
        return data.get("features", [])
    if data.get("type") == "Feature":
        return [data]
    raise ValueError(f"{path}: expected GeoJSON FeatureCollection or Feature")


def analyze_dataset(path, examples_per_key=5):
    path = Path(path)
    features = _load_features(path)
    dataset = path.stem
    counts_per_feature = []
    attribute_features = defaultdict(list)
    values_by_attribute = defaultdict(list)
    no_tags = one_tag = id_only = 0

    for feature in features:
        properties = feature.get("properties") or {}
        tags = properties.get("tags") or {}
        if not isinstance(tags, dict):
            tags = {}
        # Object IDs are not semantic OSM tags.
        valid_tags = {str(k): v for k, v in tags.items() if _is_nonempty(v)}
        count = len(valid_tags)
        counts_per_feature.append(count)
        no_tags += count == 0
        one_tag += count == 1
        id_only += count == 0 and properties.get("id") is not None
        for key, value in tags.items():
            key = str(key)
            attribute_features[key].append(value)
            if _is_nonempty(value):
                values_by_attribute[key].append(value)

    total = len(features)
    total_tags = sum(counts_per_feature)
    sorted_counts = sorted(counts_per_feature)
    summary = {
        "dataset": dataset,
        "total_features": total,
        "total_unique_attribute_keys": len(attribute_features),
        "total_tag_occurrences": total_tags,
        "average_tags_per_feature": f"{total_tags / total:.6f}" if total else "0",
        "median_tags_per_feature": statistics.median(sorted_counts) if sorted_counts else 0,
        "minimum_tags_per_feature": min(sorted_counts, default=0),
        "maximum_tags_per_feature": max(sorted_counts, default=0),
        "features_without_tags": no_tags,
        "features_only_one_tag": one_tag,
        "features_only_one_tag_ratio": f"{one_tag / total:.8f}" if total else "0",
        "features_id_only_no_tags": id_only,
    }

    attribute_rows, value_rows = [], []
    for key in sorted(attribute_features):
        occurrences = attribute_features[key]
        values = values_by_attribute[key]
        frequency = len(occurrences)
        unique = {_json_value(v) for v in values}
        examples = list(dict.fromkeys(_json_value(v) for v in values))[:examples_per_key]
        presence = len(values) / total if total else 0
        bucket = "1" if frequency == 1 else "2-5" if frequency <= 5 else "6-20" if frequency <= 20 else "21-100" if frequency <= 100 else ">100"
        attribute_rows.append({
            "dataset": dataset, "attribute_key": key, "frequency": frequency,
            "number_of_non_null_values": len(values),
            "presence_ratio": f"{presence:.8f}", "missing_ratio": f"{1 - presence:.8f}",
            "number_of_unique_values": len(unique), "example_values": " | ".join(examples),
            "frequency_bucket": bucket,
        })

        types = Counter(_value_type(v) for v in values)
        identifier_field = _is_identifier_key(key)
        numbers, unparseable, parseable_count = [], 0, 0
        for value in values:
            if isinstance(value, bool):
                unparseable += 1
                continue
            if isinstance(value, (int, float)):
                number = float(value)
            elif isinstance(value, str):
                try:
                    number = float(value.strip())
                except ValueError:
                    unparseable += 1
                    continue
            else:
                unparseable += 1
                continue
            if math.isfinite(number):
                parseable_count += 1
                if not identifier_field:
                    numbers.append(number)
            else:
                unparseable += 1
        value_rows.append({
            "dataset": dataset, "attribute_key": key,
            "number_of_non_null_values": len(values), "number_of_unique_values": len(unique),
            "unique_value_ratio": f"{len(unique) / len(values):.8f}" if values else "0.00000000",
            "value_type_distribution": json.dumps(dict(sorted(types.items())), ensure_ascii=False),
            "numeric_parseable_count": parseable_count, "numeric_unparseable_count": unparseable,
            "numeric_statistics_status": "excluded_identifier" if identifier_field else "calculated",
            "numeric_minimum": min(numbers) if numbers else "",
            "numeric_maximum": max(numbers) if numbers else "",
            "numeric_mean": f"{statistics.mean(numbers):.10g}" if numbers else "",
            "numeric_standard_deviation": f"{statistics.stdev(numbers):.10g}" if len(numbers) > 1 else ("0" if numbers else ""),
            "example_values": " | ".join(examples),
        })

    completeness = []
    for label, low, high in [("0", 0, 0), ("1", 1, 1), ("2-3", 2, 3), ("4-5", 4, 5), (">5", 6, None)]:
        count = sum(n >= low and (high is None or n <= high) for n in counts_per_feature)
        completeness.append({"dataset": dataset, "tag_count_range": label, "feature_count": count,
                             "feature_ratio": f"{count / total:.8f}" if total else "0.00000000", "total_features": total})
    return summary, attribute_rows, completeness, value_rows


def _write_csv(path, rows, columns):
    with Path(path).open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _write_report(path, datasets, attributes, completeness, values):
    lines = ["# OSM GeoJSON Data Quality Assessment", "",
             "本报告为只读统计。字段来自 `properties.tags`，`properties.id` 不视为 Tag。Frequency 按 key 出现的 Feature 计；Presence/Missing Ratio 按具有非空值的 Feature 计，Value 级指标排除 null、NaN、空字符串和纯空格。", "",
             "## Dataset Summary", "",
             "| Dataset | Features | Unique keys | Tag occurrences | Avg tags / feature | Median | Min–max | No tags | Exactly 1 tag | ID only, no tags |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in datasets:
        lines.append(f"| {r['dataset']} | {r['total_features']} | {r['total_unique_attribute_keys']} | {r['total_tag_occurrences']} | {r['average_tags_per_feature']} | {r['median_tags_per_feature']} | {r['minimum_tags_per_feature']}–{r['maximum_tags_per_feature']} | {r['features_without_tags']} | {r['features_only_one_tag']} ({float(r['features_only_one_tag_ratio']):.1%}) | {r['features_id_only_no_tags']} |")
    lines += ["", "## 属性频率与稀疏性", "", "稀疏字段按出现不超过 5 条 Feature 描述，不据此删除字段。"]
    for d in datasets:
        subset = [r for r in attributes if r["dataset"] == d["dataset"]]
        buckets = Counter(r["frequency_bucket"] for r in subset)
        sparse = buckets["1"] + buckets["2-5"]
        pct = sparse / len(subset) if subset else 0
        lines.append(f"- **{d['dataset']}**：{len(subset)} 个字段；稀疏字段 {sparse} 个（{pct:.1%}）；频率分布 once={buckets['1']}，2–5={buckets['2-5']}，6–20={buckets['6-20']}，21–100={buckets['21-100']}，>100={buckets['>100']}。")
    lines += ["", "## Feature Completeness", "", "| Dataset | 0 tags | 1 tag | 2–3 tags | 4–5 tags | >5 tags |", "|---|---:|---:|---:|---:|---:|"]
    for d in datasets:
        cells = {r["tag_count_range"]: f"{r['feature_count']} ({float(r['feature_ratio']):.1%})" for r in completeness if r["dataset"] == d["dataset"]}
        lines.append(f"| {d['dataset']} | {cells['0']} | {cells['1']} | {cells['2-3']} | {cells['4-5']} | {cells['>5']} |")
    lines += ["", "## 有效值与后续 Node Features", ""]
    for d in datasets:
        subset = [r for r in values if r["dataset"] == d["dataset"]]
        few = sum(int(r["number_of_non_null_values"]) < 5 for r in subset)
        repeated = sum(int(r["number_of_non_null_values"]) >= 20 and float(r["unique_value_ratio"]) <= 0.1 for r in subset)
        identifiers = [r["attribute_key"] for r in subset if r["numeric_statistics_status"] == "excluded_identifier"]
        excluded = f"；标识符字段不计算连续数值统计：{', '.join(identifiers)}" if identifiers else ""
        lines.append(f"- **{d['dataset']}**：{few} 个字段非空值少于 5 个；{repeated} 个字段至少有 20 个非空值但唯一值比例不高于 10%{excluded}。")
    lines += ["", "少量有效值会使均值、标准差或分位数不稳定或不可用；高缺失字段的统计特征可能由少数记录主导。低唯一值比例可能表示值集中或字段近似常量，降低节点统计特征的区分度。数据集属性丰富程度不同，也会导致各图中节点统计信息覆盖不均。数值统计仅采用有限数值和可解析的数字字符串，空值、布尔值及不能解析的值不参与，并通过 parseable/unparseable 计数保留审计信息。字段名表明为 ID、PLZ、邮编、代码或编号的字段保留 parseable 计数用于审计，但不计算最小值、最大值、均值和标准差；不会转换原始值或类型。", ""]
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def _make_plots(out, datasets, completeness, attributes):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return []
    names = [r["dataset"] for r in datasets]
    paths = []
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(names, [float(r["average_tags_per_feature"]) for r in datasets])
    ax.set_ylabel("Average non-empty tags per feature"); ax.set_title("Average tags by dataset")
    fig.tight_layout(); p = out / "average_tags_per_dataset.png"; fig.savefig(p, dpi=150); plt.close(fig); paths.append(p.name)
    fig, ax = plt.subplots(figsize=(9, 5)); bottom = [0] * len(names)
    for bucket in ["0", "1", "2-3", "4-5", ">5"]:
        vals = [next((int(r["feature_count"]) for r in completeness if r["dataset"] == name and r["tag_count_range"] == bucket), 0) for name in names]
        ax.bar(names, vals, bottom=bottom, label=bucket); bottom = [a + b for a, b in zip(bottom, vals)]
    ax.set_ylabel("Features"); ax.set_title("Feature completeness distribution"); ax.legend(title="Tag count")
    fig.tight_layout(); p = out / "feature_completeness.png"; fig.savefig(p, dpi=150); plt.close(fig); paths.append(p.name)
    order = ["1", "2-5", "6-20", "21-100", ">100"]
    fig, ax = plt.subplots(figsize=(9, 5))
    for name in names:
        counts = Counter(r["frequency_bucket"] for r in attributes if r["dataset"] == name)
        ax.plot(order, [counts[x] for x in order], marker="o", label=name)
    ax.set_ylabel("Attribute key count"); ax.set_xlabel("Feature frequency bucket"); ax.set_title("Attribute frequency distribution"); ax.legend()
    fig.tight_layout(); p = out / "attribute_frequency_distribution.png"; fig.savefig(p, dpi=150); plt.close(fig); paths.append(p.name)
    return paths


def run_analysis(inputs, output_dir=OUTPUT_DIR, make_plots=True):
    results = [analyze_dataset(path) for path in inputs]
    datasets = [x[0] for x in results]
    attributes = [row for x in results for row in x[1]]
    completeness = [row for x in results for row in x[2]]
    values = [row for x in results for row in x[3]]
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    _write_csv(out / "dataset_summary.csv", datasets, list(datasets[0]) if datasets else ["dataset"])
    _write_csv(out / "attribute_frequency.csv", attributes, ["dataset", "attribute_key", "frequency", "number_of_non_null_values", "presence_ratio", "missing_ratio", "number_of_unique_values", "example_values", "frequency_bucket"])
    _write_csv(out / "feature_completeness.csv", completeness, ["dataset", "tag_count_range", "feature_count", "feature_ratio", "total_features"])
    _write_csv(out / "value_statistics.csv", values, ["dataset", "attribute_key", "number_of_non_null_values", "number_of_unique_values", "unique_value_ratio", "value_type_distribution", "numeric_parseable_count", "numeric_unparseable_count", "numeric_statistics_status", "numeric_minimum", "numeric_maximum", "numeric_mean", "numeric_standard_deviation", "example_values"])
    _write_report(out / "data_quality_report.md", datasets, attributes, completeness, values)
    plots = _make_plots(out, datasets, completeness, attributes) if make_plots else []
    return {"datasets": datasets, "attributes": attributes, "completeness": completeness, "values": values, "plots": plots}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="*", type=Path, help="GeoJSON paths; default reads all *.geojson in ../rawdate")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args(argv)
    inputs = args.inputs or sorted(DEFAULT_INPUT_DIR.glob("*.geojson"))
    result = run_analysis(inputs, args.output_dir, not args.no_plots)
    print(f"Analyzed {len(result['datasets'])} datasets, {sum(r['total_features'] for r in result['datasets'])} features, and {len(result['attributes'])} dataset-attribute pairs.")
    print(f"Outputs: {args.output_dir}")
    if result["plots"]:
        print("Charts: " + ", ".join(result["plots"]))


if __name__ == "__main__":
    main()
