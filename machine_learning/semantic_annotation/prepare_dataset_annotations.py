"""Prepare a human-review annotation template for validated spatial datasets."""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

PACKAGE_DIR = Path(__file__).resolve().parent
RULES_PATH = PACKAGE_DIR / "rules.json"
DEFAULT_STATS = PACKAGE_DIR.parent / "dataset_discovery" / "output" / "attribute_statistics.csv"
DEFAULT_DATA_DIR = PACKAGE_DIR.parent / "dataset_discovery" / "output" / "validated_data"
DEFAULT_TEMPLATE = PACKAGE_DIR / "annotation_template.csv"
DEFAULT_SUMMARY = PACKAGE_DIR / "annotation_summary.txt"

OUTPUT_FIELDS = [
    "dataset_id", "dataset_name", "field_name", "data_type", "example_values",
    "non_null_count", "missing_ratio", "semantic_label", "review_status", "annotation_note",
]

# Conservative, explicit field-name rules for the current ten validated
# datasets. The category definitions themselves always come from rules.json.
FIELD_LABELS = {
    "objectid": "L09", "globalid": "L09", "fid": "L09",
    "gattung": "L01", "gebietsart": "L01", "objektart": "L01",
    "pegelordnung": "L01", "hochwassermeldepegel": "L01", "status": "L01",
    "typ": "L01", "art": "L01", "standorttyp": "L01", "art_einr": "L01",
    "platz_kat": "L01", "traegertyp": "L01", "klass_netz": "L01",
    "kat_sstrgs": "L01", "sstrgsname": "L01", "kat_erschl": "L01",
    "ortsdurchf": "L01", "ortsd_text": "L01", "legende_status": "L01",

    "baumhoehe": "L02", "kr_durchm": "L02", "st_durchm": "L02", "st_umfang": "L02",
    "alarmstufe1_wasserstand_cm": "L02", "alarmstufe2_wasserstand_cm": "L02",
    "alarmstufe3_wasserstand_cm": "L02", "alarmstufe4_wasserstand_cm": "L02",
    "wasserstand": "L02", "wasserstand_einheit": "L02", "durchfluss": "L02",
    "durchfluss_einheit": "L02", "area_qm": "L02", "area_ha": "L02",
    "umfang": "L02", "laenge_m": "L02", "gesamtkap": "L02",

    "gebiet": "L03", "strasse": "L03", "ot": "L03", "zustaendiges_land": "L03",
    "gewaesser": "L03", "hauptflussgebiet": "L03", "landkreis": "L03",
    "einzugsgebiet": "L03", "sbz": "L03", "str": "L03", "von_str": "L03",
    "bis_str": "L03", "stadtbez": "L03", "strname": "L03", "hnr_alles": "L03",
    "plz": "L03", "ort": "L03", "ortsteil": "L03", "wgs84_lat": "L03",
    "wgs84_lon": "L03", "x": "L03", "y": "L03",

    "baumnummer": "L04", "ga_lang_wiss": "L04", "ga_lang_deutsch": "L04",
    "objektkuerzel": "L04", "patenschaftsnummer": "L04", "gml_id": "L04",
    "identifier": "L04", "geographicalname": "L04", "pronunciation": "L04",
    "localid": "L04", "text": "L04", "pegelkennziffer": "L04", "pegelname": "L04",
    "id": "L04", "gebnr": "L04", "gebietsname": "L04", "beschlussnr": "L04",
    "name": "L04", "wbz": "L04", "bwbz": "L04", "str_nr": "L04",
    "abs_nr17": "L04", "abs_nr": "L04", "von_str_nr": "L04", "bis_str_nr": "L04",
    "name_einr": "L04", "bezeichnung": "L04", "bezeichnungzusatz": "L04",
    "kurzbezeichnung": "L04", "bezugnr": "L04", "snummer": "L04",

    "sprachen": "L05",

    "schutzzone": "L06", "teilzone": "L06", "rechtsstatus": "L06", "beschluss": "L06",

    "pflanzjahr": "L07", "gefaellt_am": "L07", "standzeitraum": "L07",
    "letzte_bewaesserung": "L07", "beginlifespanversion": "L07", "digit_datum": "L07",
    "inkraftdat": "L07", "attribut_datum": "L07", "zeitstempel": "L07",
    "zeitzone": "L07", "tendenz": "L07", "tendenz_erlaeuterung": "L07",

    "telefon": "L08", "fax": "L08", "email": "L08", "www": "L08",
    "traeg_tel": "L08", "ap_anrede": "L08", "ap_vname": "L08",
    "ap_nname": "L08", "ap_tel": "L08", "ap_fax": "L08", "ap_email": "L08",

    "language": "L09", "sourceofname": "L09", "script": "L09", "namespace": "L09",
    "fme_tstamp": "L09", "digit_basis": "L09", "recht_url": "L09", "info_url": "L09",
    "tendenz_icon_url": "L09", "wasserstand_diagramm_url": "L09",
    "durchfluss_diagramm_url": "L09", "pegel_internetseite_url": "L09",
    "metadaten_url": "L09", "traeg_name": "L09", "traeger": "L09",
    "zustaendige_behoerde": "L09",
    "creationdate": "L09", "creator": "L09", "editdate": "L09", "editor": "L09",
    "kivan_id": "L09", "foto": "L09",
}

CONTEXT_LABELS = {
    ("kindertageseinrichtungen, stadt leipzig", "id"): "L09",
    ("schulen", "id"): "L04",
}

LABEL_NOTES = {
    "L01": "字段值表示要素类型、类别或状态分类。",
    "L02": "字段值表示物理属性、数量、面积、长度、容量或测量值/单位。",
    "L03": "字段值表示空间位置、地址、行政区域、坐标或地理实体。",
    "L04": "字段值表示要素标识、编号或名称。系统生成的对象 ID 单独按 L09 处理。",
    "L05": "字段值描述要素提供的用途或功能。",
    "L06": "字段值描述访问、保护、法律状态或限制条件。",
    "L07": "字段值表示事件日期、时间、期间或时间变化。",
    "L08": "字段值是电话、传真、电子邮件或联系人信息。",
    "L09": "字段值属于系统标识、来源、编辑/处理记录或其他数据元信息。",
}


def load_labels(path: Path = RULES_PATH) -> dict[str, str]:
    """Use the established L01-L10 IDs and names without redefining taxonomy."""
    rules = json.loads(path.read_text(encoding="utf-8-sig"))
    expected_ids = [f"L{i:02}" for i in range(1, 11)]
    if list(rules) != expected_ids:
        raise ValueError(f"Expected existing label IDs {expected_ids}; found {list(rules)}")
    return {key: value["name"] for key, value in rules.items()}


def _safe_data_filename(dataset_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", dataset_id).strip("._") or "dataset"


def _actual_fields(data_dir: Path, dataset_id: str) -> set[str]:
    path = data_dir / f"{_safe_data_filename(dataset_id)}.csv"
    if not path.exists():
        return set()
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return set(csv.reader(handle).__next__())


def _label_for(dataset_name: str, field_name: str) -> str:
    context_key = (dataset_name.strip().lower(), field_name.strip().lower())
    if context_key in CONTEXT_LABELS:
        return CONTEXT_LABELS[context_key]
    return FIELD_LABELS.get(field_name.strip().lower(), "")


def build_template(stats_path: Path = DEFAULT_STATS, data_dir: Path = DEFAULT_DATA_DIR,
                   rules_path: Path = RULES_PATH) -> tuple[list[dict[str, str]], dict[str, str]]:
    labels = load_labels(rules_path)
    with stats_path.open("r", encoding="utf-8-sig", newline="") as handle:
        stats = list(csv.DictReader(handle))
    rows = []
    for source in stats:
        dataset_id = source["dataset_id"]
        dataset_name = source["title"]
        field_name = source["field_name"]
        actual_fields = _actual_fields(data_dir, dataset_id)
        label_id = _label_for(dataset_name, field_name)
        field_present = field_name in actual_fields
        if not field_present:
            label_id = ""
        if label_id:
            label = f"{label_id} {labels[label_id]}"
            status = "Suggested"
            note = f"初步建议：{LABEL_NOTES[label_id]} 依据字段名与当前数据集背景提出，示例值用于复核；尚未人工确认。"
            if float(source["missing_ratio"] or 0) >= 0.8:
                note += " 缺失率较高，但字段语义仍可从字段名判断，因此保留建议。"
        else:
            label = ""
            status = "Review"
            note = "字段名或实际样例不足以可靠确定一级类别；请结合该数据集语义人工审核，不自动归入 L10。"
        if not field_present:
            note = "统计字段未在对应 validated_data 文件中找到；请先核对输入列名，再进行人工审核。"
            status = "Review"
            label = ""
        rows.append({
            "dataset_id": dataset_id,
            "dataset_name": dataset_name,
            "field_name": field_name,
            "data_type": source["data_type"],
            "example_values": source["example_values"],
            "non_null_count": source["non_null_count"],
            "missing_ratio": source["missing_ratio"],
            "semantic_label": label,
            "review_status": status,
            "annotation_note": note,
        })
    return rows, labels


def write_outputs(rows: list[dict[str, str]], labels: dict[str, str],
                  template_path: Path = DEFAULT_TEMPLATE, summary_path: Path = DEFAULT_SUMMARY) -> None:
    template_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with template_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    suggestions = Counter(row["semantic_label"].split(" ", 1)[0] for row in rows if row["semantic_label"])
    review_count = sum(row["review_status"] == "Review" for row in rows)
    lines = [
        "Semantic Annotation Review Summary", "",
        f"Dataset-Field records: {len(rows)}",
        f"Initial label suggestions: {len(rows) - review_count}",
        f"Review required: {review_count}", "",
        "Suggested counts by established category:",
    ]
    for label_id, name in labels.items():
        count = suggestions.get(label_id, 0)
        lines.append(f"  {label_id} {name}: {count}")
    lines += ["", "Review status counts:", f"  Suggested (not human-confirmed): {len(rows) - review_count}", f"  Review: {review_count}", "", "L10 is not assigned automatically. Suggestions are based on explicit field-name rules and dataset context; blank examples or high missing ratios do not remove a field. No values were downloaded or modified.", ""]
    summary_path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--statistics", type=Path, default=DEFAULT_STATS)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--rules", type=Path, default=RULES_PATH)
    parser.add_argument("--template", type=Path, default=DEFAULT_TEMPLATE)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    args = parser.parse_args(argv)
    rows, labels = build_template(args.statistics, args.data_dir, args.rules)
    write_outputs(rows, labels, args.template, args.summary)
    print(f"Prepared {len(rows)} Dataset-Field annotation rows.")
    print(f"Template: {args.template}")
    print(f"Summary: {args.summary}")


if __name__ == "__main__":
    main()
