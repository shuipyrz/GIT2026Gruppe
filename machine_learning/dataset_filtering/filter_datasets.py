"""按简明规则初筛已校验数据集，并生成清单。"""

from __future__ import annotations

import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "machine_learning/dataset_discovery/output/dataset_manifest.csv"
OUTPUT_DIR = Path(__file__).resolve().parent / "output/revised"
REPORT = OUTPUT_DIR / "dataset_filter_report.csv"
EXCLUDED_LIST = OUTPUT_DIR / "excluded_dataset_list.csv"
CANDIDATE_LIST = OUTPUT_DIR / "training_candidate_list.csv"
SUMMARY = OUTPUT_DIR / "筛选结果摘要.md"

MISSING_VALUES = {"", "null", "nan"}
MINIMUM_ROWS = 20
MINIMUM_VALID_COLUMNS = 2
HIGH_MISSING_RATE = 0.90
HIGH_MISSING_COLUMN_SHARE = 0.50


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def is_missing(value: str | None) -> bool:
    return value is None or value.strip().casefold() in MISSING_VALUES


def assess_dataset(manifest_row: dict[str, str]) -> dict[str, object]:
    dataset_id = manifest_row.get("dataset_id", "").strip()
    relative_path = manifest_row.get("file_path", "").strip().replace("\\", "/")
    data_path = ROOT / relative_path if relative_path else None
    headers: list[str] = []
    records: list[dict[str, str]] = []
    if data_path is not None and data_path.is_file():
        with data_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            headers = list(reader.fieldnames or [])
            records = list(reader)

    row_count = len(records)
    total_columns = len(headers)
    non_missing_counts = {
        name: sum(not is_missing(record.get(name)) for record in records)
        for name in headers
    }
    valid_columns = sum(count > 0 for count in non_missing_counts.values())
    empty_columns = total_columns - valid_columns
    missing_ratios = [
        1.0 - non_missing_counts[name] / row_count
        for name in headers
    ] if row_count else []
    high_missing_columns = sum(rate > HIGH_MISSING_RATE for rate in missing_ratios)
    high_missing_share = high_missing_columns / total_columns if total_columns else 0.0

    reasons: list[str] = []
    if data_path is None or not data_path.is_file():
        reasons.append("数据文件缺失")
    if row_count < MINIMUM_ROWS:
        reasons.append(f"行数少于{MINIMUM_ROWS}（{row_count}）")
    if valid_columns < MINIMUM_VALID_COLUMNS:
        reasons.append(f"有效字段少于{MINIMUM_VALID_COLUMNS}（{valid_columns}）")
    if high_missing_share > HIGH_MISSING_COLUMN_SHARE:
        reasons.append(
            f"高缺失字段占总字段数超过{HIGH_MISSING_COLUMN_SHARE:.0%} "
            f"（{high_missing_columns}/{total_columns}，{high_missing_share:.1%}）"
        )

    return {
        "dataset_id": dataset_id,
        "dataset_name": manifest_row.get("dataset_name", ""),
        "row_count": row_count,
        "total_column_count": total_columns,
        "valid_column_count": valid_columns,
        "empty_column_count": empty_columns,
        "high_missing_column_count": high_missing_columns,
        "high_missing_column_ratio": f"{high_missing_share:.6f}",
        "decision": "排除" if reasons else "通过初筛",
        "reasons": "；".join(reasons) if reasons else "未触发排除规则",
    }


def write_report(path: Path, rows: list[dict[str, object]], columns: list[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    manifest_rows = [
        row for row in read_csv(MANIFEST)
        if row.get("validation_status", "").strip().casefold() == "success"
    ]
    results = [assess_dataset(row) for row in manifest_rows]
    excluded = [row for row in results if row["decision"] == "排除"]
    candidates = [row for row in results if row["decision"] == "通过初筛"]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    columns = [
        "dataset_id", "dataset_name", "row_count", "total_column_count",
        "valid_column_count", "empty_column_count", "high_missing_column_count",
        "high_missing_column_ratio", "decision", "reasons",
    ]
    write_report(REPORT, results, columns)
    write_report(EXCLUDED_LIST, excluded, columns)
    write_report(CANDIDATE_LIST, candidates, columns)

    trigger_counts = {
        "行数少于20": sum(int(row["row_count"]) < MINIMUM_ROWS for row in results),
        "有效字段少于2": sum(int(row["valid_column_count"]) < MINIMUM_VALID_COLUMNS for row in results),
        "高缺失字段占总字段数超过50%": sum(
            float(row["high_missing_column_ratio"]) > HIGH_MISSING_COLUMN_SHARE
            for row in results
        ),
    }
    SUMMARY.write_text(
        "# 166个数据集初筛结果\n\n"
        f"- 纳入初筛：{len(results)} 个（Manifest 中校验成功的数据集）。\n"
        f"- 排除：{len(excluded)} 个。\n"
        f"- 通过初筛：{len(candidates)} 个。\n\n"
        "各规则触发数量如下；同一数据集可能触发多条规则，因此各项不能相加作为排除总数：\n\n"
        + "\n".join(f"- {name}：{count} 个。" for name, count in trigger_counts.items())
        + "\n\n"
        f"全量结果见 `{REPORT.name}`；排除清单见 `{EXCLUDED_LIST.name}`；"
        f"通过初筛清单见 `{CANDIDATE_LIST.name}`。\n",
        encoding="utf-8",
    )
    print(f"Analyzed {len(results)} validated datasets")
    print(f"排除={len(excluded)}；通过初筛={len(candidates)}")
    print(f"Full report: {REPORT}")
    print(f"Excluded list: {EXCLUDED_LIST}")
    print(f"Candidate list: {CANDIDATE_LIST}")
    print(f"Summary: {SUMMARY}")


if __name__ == "__main__":
    main()
