"""Apply a narrow, evidence-based review pass to the current annotation template."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any

PACKAGE_DIR = Path(__file__).resolve().parent
TEMPLATE = PACKAGE_DIR / "annotation_template.csv"
RULES = PACKAGE_DIR / "rules.json"
STATS = PACKAGE_DIR.parent / "dataset_discovery" / "output" / "attribute_statistics.csv"
DATA_DIR = PACKAGE_DIR.parent / "dataset_discovery" / "output" / "validated_data"
OUTPUT = PACKAGE_DIR / "annotation_review.csv"

# Only the explicitly requested fields receive overrides. Two URL fields keep
# L09 but get more precise notes because they are resource references.
REVIEW_NOTES: dict[tuple[str, str], tuple[str, str]] = {
    ("Baumkataster, Stadt Leipzig", "ga_lang_wiss"): (
        "L01",
        "人工审核建议：实际值如 Fraxinus pennsylvanica 'Summit'、Gleditsia triacanthos 'Sunburst' 是树种/栽培品种分类，不是单株的专名；建议归入 Feature Classification。仍待人工确认。",
    ),
    ("Baumkataster, Stadt Leipzig", "ga_lang_deutsch"): (
        "L01",
        "人工审核建议：实际值如 Rot-Esche Summit、Gleditschie 'Sunburst'、Hänge-Weide 是树种/品种的德语分类名称，不是单株的专名；建议归入 Feature Classification。仍待人工确认。",
    ),
    ("Kindertageseinrichtungen, Stadt Leipzig", "traeg_name"): (
        "L04",
        "人工审核建议：实际值为 Outlaw、Berufsbildungswerk Leipzig、FAIRbund 等机构名称，表示该 Kita 的运营方身份，不是数据来源/编辑元数据；按运营机构名称归入 Identity / Naming。仍待人工确认。",
    ),
    ("Kindertageseinrichtungen, Stadt Leipzig", "frei_traeg"): (
        "L01",
        "人工审核建议：实际值为 ja/nein，表示是否属于 freie Trägerschaft，是运营方类别/类型标记；建议归入 Feature Classification。仍待人工确认。",
    ),
    ("Schulen", "TRAEGER"): (
        "L01",
        "人工审核建议：实际值 Frei、Kommunal、Land Sachsen 表示学校运营/主管主体类别，不是数据处理来源；建议归入 Feature Classification。仍待人工确认。",
    ),
    ("Hochwassermeldpegel", "Tendenz_Icon_URL"): (
        "L07",
        "人工审核建议：实际 URL 指向 gleichbleibend/steigend 等水位趋势图标，表达测站近期变化趋势；按 Temporal Information 标注，而非仅按 URL 类型归类。仍待人工确认。",
    ),
    ("Hochwassermeldpegel", "Wasserstand_Diagramm_URL"): (
        "L02",
        "人工审核建议：实际 URL 指向该测站水位变化图表，是水位物理测量值的可视化引用；按 Physical Characteristics 标注。该字段本身保存图表链接，不是原始水位数值。仍待人工确认。",
    ),
    ("Hochwassermeldpegel", "Durchfluss_Diagramm_URL"): (
        "L02",
        "人工审核建议：实际 URL 指向该测站流量变化图表，是流量物理测量值的可视化引用；按 Physical Characteristics 标注。该字段本身保存图表链接，不是原始流量数值。仍待人工确认。",
    ),
    ("Hochwassermeldpegel", "Pegel_Internetseite_URL"): (
        "L09",
        "人工审核复核：实际 URL 是每个 Pegel 的公开详情页面链接，属于关联网页资源引用，不是联系人字段或水位数值；保留 Provenance / Metadata。仍待人工确认。",
    ),
    ("Hochwassermeldpegel", "Metadaten_URL"): (
        "L09",
        "人工审核复核：实际 URL 指向 Geoportal 的元数据记录，是明确的元数据资源引用；保留 Provenance / Metadata。仍待人工确认。",
    ),
}


def safe_filename(dataset_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", dataset_id).strip("._") or "dataset"


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


def _actual_values(dataset_id: str, field_name: str) -> list[str]:
    path = DATA_DIR / f"{safe_filename(dataset_id)}.csv"
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if field_name not in (reader.fieldnames or []):
            raise ValueError(f"{field_name!r} is absent from {path.name}")
        values: list[str] = []
        for row in reader:
            value = row.get(field_name, "")
            if value and value not in values:
                values.append(value)
            if len(values) >= 5:
                break
    return values


def build_review(template_path: Path = TEMPLATE) -> tuple[list[str], list[dict[str, str]]]:
    fields, rows = _read_csv(template_path)
    labels = json.loads(RULES.read_text(encoding="utf-8-sig"))
    stats_rows = _read_csv(STATS)[1]
    stats_index = {(row["dataset_id"], row["field_name"]): row for row in stats_rows}
    seen: set[tuple[str, str]] = set()

    for row in rows:
        key = (row["dataset_name"], row["field_name"])
        if key not in REVIEW_NOTES:
            continue
        pair = (row["dataset_id"], row["field_name"])
        if pair not in stats_index:
            raise ValueError(f"Missing statistics input for {pair}")
        actual = _actual_values(row["dataset_id"], row["field_name"])
        if not actual:
            raise ValueError(f"No actual values available for {pair}; refusing to suggest a label")
        label_id, note = REVIEW_NOTES[key]
        row["semantic_label"] = f"{label_id} {labels[label_id]['name']}"
        row["review_status"] = "Suggested"
        row["annotation_note"] = note
        seen.add(key)

    missing = set(REVIEW_NOTES) - seen
    if missing:
        raise ValueError(f"Requested review fields were not present in the template: {sorted(missing)}")
    if len(rows) != 169 or len({(row["dataset_id"], row["field_name"]) for row in rows}) != 169:
        raise ValueError("Expected exactly 169 unique Dataset-Field rows")
    if any(row["review_status"] == "Confirmed" for row in rows):
        raise ValueError("Automated review must not mark any label Confirmed")
    return fields, rows


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", type=Path, default=TEMPLATE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args(argv)
    fields, rows = build_review(args.template)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Reviewed {len(REVIEW_NOTES)} target fields; wrote {len(rows)} rows to {args.output}.")
    print("All changes remain Suggested; no annotation was marked Confirmed.")


if __name__ == "__main__":
    main()
