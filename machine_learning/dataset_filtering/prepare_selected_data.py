"""复制通过初筛的 CSV，并生成仅含合格数据集的后续处理 Manifest。"""

from __future__ import annotations

import csv
import shutil
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
FILTER_OUTPUT = Path(__file__).resolve().parent / "output/revised"
CANDIDATES_CSV = FILTER_OUTPUT / "training_candidate_list.csv"
SOURCE_MANIFEST = ROOT / "machine_learning/dataset_discovery/output/dataset_manifest.csv"
SELECTED_DIR = FILTER_OUTPUT / "selected_data"
SELECTED_MANIFEST = SELECTED_DIR / "selected_dataset_manifest.csv"


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


def main() -> None:
    _, candidates = read_csv(CANDIDATES_CSV)
    manifest_fields, manifest_rows = read_csv(SOURCE_MANIFEST)
    manifest_by_id = {row["dataset_id"].strip(): row for row in manifest_rows}
    candidate_ids = [row["dataset_id"].strip() for row in candidates]
    if len(candidate_ids) != len(set(candidate_ids)):
        raise ValueError("Training candidate list contains duplicate dataset IDs.")

    prepared_rows: list[dict[str, str]] = []
    expected_names: set[str] = set()
    for candidate in candidates:
        dataset_id = candidate["dataset_id"].strip()
        row = manifest_by_id.get(dataset_id)
        if row is None or row.get("validation_status") != "Success":
            raise ValueError(f"No successfully validated Manifest row for {dataset_id}")
        source = ROOT / row["file_path"].replace("\\", "/")
        if not source.is_file():
            raise FileNotFoundError(f"Validated CSV not found for {dataset_id}: {source}")
        filename = source.name
        if filename in expected_names:
            raise ValueError(f"CSV filename collision: {filename}")
        expected_names.add(filename)

        selected = dict(row)
        selected["file_path"] = (SELECTED_DIR / filename).relative_to(ROOT).as_posix()
        # This is a new post-filter manifest: downstream annotation and graph
        # stages must process these eligible datasets, not reuse old stage state.
        selected["annotation_status"] = "Pending"
        selected["graph_status"] = "Pending"
        selected["annotation_suggested_count"] = "0"
        selected["annotation_review_count"] = "0"
        selected["annotation_confirmed_count"] = "0"
        selected["graph_input_hash"] = ""
        selected["graph_output_path"] = ""
        selected["error_message"] = ""
        prepared_rows.append(selected)

    SELECTED_DIR.mkdir(parents=True, exist_ok=True)
    existing_csvs = {path.name for path in SELECTED_DIR.glob("*.csv")
                     if path.name != SELECTED_MANIFEST.name}
    unexpected = existing_csvs - expected_names
    # These are generated copies; remove only stale CSV copies from this
    # selection folder. The original validated CSVs remain untouched.
    for filename in sorted(unexpected):
        (SELECTED_DIR / filename).unlink()

    for dataset_id, selected in zip(candidate_ids, prepared_rows):
        source_row = manifest_by_id[dataset_id]
        source = ROOT / source_row["file_path"].replace("\\", "/")
        target = ROOT / selected["file_path"]
        shutil.copy2(source, target)

    with SELECTED_MANIFEST.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=manifest_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(prepared_rows)

    (SELECTED_DIR / "README.md").write_text(
        "# 通过初筛的数据集\n\n"
        f"本目录包含 {len(prepared_rows)} 个通过初筛的 CSV 数据集副本。\n\n"
        "- `selected_dataset_manifest.csv` 只列出本目录中的合格数据集。\n"
        "- 后续标注、特征提取和图构建应使用该 Manifest。\n"
        "- 数据按 dataset_id 与原始 Manifest 对应；原始 CSV 保留在 dataset_discovery/output/validated_data/。\n"
        "- 本步骤只复制文件，不计算特征或生成图。\n"
        "\n## 后续步骤\n\n"
        "先标注：\n\n"
        "```powershell\n"
        "python -m machine_learning.pipeline --annotate --manifest "
        "machine_learning/dataset_filtering/output/revised/selected_data/selected_dataset_manifest.csv\n"
        "```\n\n"
        "再计算特征并构图（特征提取包含在图构建步骤中）：\n\n"
        "```powershell\n"
        "python -m machine_learning.graph_assembly.assemble_graphs --manifest "
        "machine_learning/dataset_filtering/output/revised/selected_data/selected_dataset_manifest.csv "
        "--output-dir machine_learning/dataset_filtering/output/revised/selected_graphs --project-root .\n"
        "```\n\n"
        f"- 生成时间：{datetime.now(timezone.utc).isoformat(timespec='seconds')}\n",
        encoding="utf-8",
    )
    print(f"Copied {len(prepared_rows)} eligible CSV files to {SELECTED_DIR}")
    print(f"Filtered Manifest: {SELECTED_MANIFEST}")


if __name__ == "__main__":
    main()
