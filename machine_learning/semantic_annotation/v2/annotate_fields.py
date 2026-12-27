"""半自动生成地理空间字段的两级语义标签候选。"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from dotenv import dotenv_values
from openai import OpenAI

from machine_learning.feature_extraction.data_type import infer_field_type


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MANIFEST = ROOT / "machine_learning/dataset_filtering/output/revised/selected_data/selected_dataset_manifest.csv"
GRAPH_METADATA = ROOT / "machine_learning/graph_assembly/output/graph_metadata.json"
PACKAGE_DIR = Path(__file__).resolve().parent
TAXONOMY_PATH = PACKAGE_DIR / "taxonomy.json"
RULES_PATH = PACKAGE_DIR / "rules.json"
OUTPUT_DIR = PACKAGE_DIR / "output"
CANDIDATES_PATH = OUTPUT_DIR / "semantic_annotation_candidates.csv"
FINAL_PATH = OUTPUT_DIR / "semantic_annotation_final.csv"
DISTRIBUTION_PATH = OUTPUT_DIR / "label_distribution.csv"
REVIEW_PATH = OUTPUT_DIR / "review_fields.csv"
SUMMARY_PATH = OUTPUT_DIR / "annotation_summary.md"
TAXONOMY_VERSION = "2.0"
MODEL_NAME = "deepseek-chat"
LLM_BATCH_SIZE = 12
SAMPLE_VALUE_LIMIT = 3
SAMPLE_VALUE_MAX_LENGTH = 100
LLM_SUGGESTED_THRESHOLD = 0.80
LLM_REVIEW_THRESHOLD = 0.45

CANDIDATE_FIELDS = [
    "dataset_id", "dataset_name", "graph_id", "node_id", "field_name", "data_type",
    "field_description", "sample_values", "unit", "dataset_description",
    "l1_code", "l1_name", "l2_code", "l2_name", "confidence", "explanation",
    "annotation_method", "review_status", "publisher", "source_format",
    "taxonomy_version", "source_hash",
]
FINAL_FIELDS = [field for field in CANDIDATE_FIELDS if field not in {"source_hash", "taxonomy_version"}]
DISTRIBUTION_FIELDS = [
    "level", "l1_code", "l1_name", "l2_code", "l2_name", "candidate_count",
    "suggested_count", "confirmed_count", "review_count", "rejected_count",
    "unlabeled_count", "percentage_of_confirmed",
]


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


def write_csv_atomic(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8-sig", newline="", dir=path.parent,
            prefix=f".{path.name}.", suffix=".tmp", delete=False,
        ) as handle:
            temp_path = Path(handle.name)
            writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        for attempt in range(8):
            try:
                os.replace(temp_path, path)
                break
            except PermissionError:
                if attempt == 7:
                    raise
                # Windows file scanners may briefly hold the prior checkpoint.
                time.sleep(0.5 * (attempt + 1))
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()


def normalize_field_name(name: str) -> str:
    value = str(name)
    value = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", value)
    value = value.translate(str.maketrans({"ä": "ae", "ö": "oe", "ü": "ue", "ß": "ss",
                                          "Ä": "Ae", "Ö": "Oe", "Ü": "Ue"}))
    value = value.casefold()
    value = re.sub(r"[^a-z0-9]+", "_", value).strip("_")
    return re.sub(r"_+", "_", value)


def load_taxonomy() -> tuple[dict[str, dict[str, str]], dict[str, dict[str, str]], list[str]]:
    data = json.loads(TAXONOMY_PATH.read_text(encoding="utf-8"))
    l1_map: dict[str, dict[str, str]] = {}
    l2_map: dict[str, dict[str, str]] = {}
    taxonomy_lines: list[str] = []
    for category in data["l1_categories"]:
        l1_code = category["code"]
        l1_map[l1_code] = {"name": category["name"], "name_zh": category["name_zh"]}
        taxonomy_lines.append(f"{l1_code} {category['name']} ({category['name_zh']})")
        for subcategory in category["subcategories"]:
            l2_code = subcategory["code"]
            if not l2_code.startswith(l1_code + "."):
                raise ValueError(f"L2 code {l2_code} does not belong to {l1_code}")
            l2_map[l2_code] = {
                "name": subcategory["name"], "name_zh": subcategory["name_zh"], "l1_code": l1_code,
            }
            taxonomy_lines.append(
                f"  {l2_code} {subcategory['name']} ({subcategory['name_zh']})"
            )
    if len(l1_map) != 17 or len(l2_map) != 97:
        raise ValueError(f"Taxonomy should contain 17 L1 and 97 L2 categories; got {len(l1_map)} and {len(l2_map)}")
    return l1_map, l2_map, taxonomy_lines


def load_rules(l2_map: dict[str, dict[str, str]]) -> dict[str, tuple[str, str]]:
    data = json.loads(RULES_PATH.read_text(encoding="utf-8"))
    rules: dict[str, tuple[str, str]] = {}
    for alias, codes in data.get("exact", {}).items():
        normalized = normalize_field_name(alias)
        l1_code, l2_code = codes
        if l2_code not in l2_map or l2_map[l2_code]["l1_code"] != l1_code:
            raise ValueError(f"Invalid rule for {alias}: {l1_code}, {l2_code}")
        if normalized in rules and rules[normalized] != (l1_code, l2_code):
            raise ValueError(f"Conflicting normalized rules for {alias}")
        rules[normalized] = (l1_code, l2_code)
    return rules


def source_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _truncate(value: str, limit: int = SAMPLE_VALUE_MAX_LENGTH) -> str:
    text = str(value).strip()
    return text if len(text) <= limit else text[:limit] + "…"


def extract_field_records(
    dataset: dict[str, str], graph_metadata: dict[str, Any],
) -> tuple[list[dict[str, Any]], str]:
    dataset_id = dataset["dataset_id"].strip()
    data_path = ROOT / dataset["file_path"].replace("\\", "/")
    if not data_path.is_file():
        raise FileNotFoundError(f"Selected CSV not found for {dataset_id}")
    metadata = graph_metadata.get("graphs", {}).get(dataset_id, {})
    metadata_names = list(metadata.get("field_names") or [])
    samples: dict[str, list[str]] = {}
    observed: dict[str, list[str]] = {}
    with data_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        csv_names = list(reader.fieldnames or [])
        if len(csv_names) != len(set(csv_names)):
            raise ValueError(f"Duplicate CSV field names in dataset {dataset_id}")
        for field in csv_names:
            samples[field] = []
            observed[field] = []
        for row in reader:
            for field in csv_names:
                raw = row.get(field)
                if raw is None or not raw.strip():
                    continue
                value = _truncate(raw)
                if len(observed[field]) < 300:
                    observed[field].append(value)
                if len(samples[field]) < SAMPLE_VALUE_LIMIT and value not in samples[field]:
                    samples[field].append(value)

    order_mismatch = ""
    if metadata_names and set(metadata_names) == set(csv_names) and len(metadata_names) == len(csv_names):
        field_order = metadata_names
    else:
        field_order = csv_names
        if metadata_names:
            order_mismatch = "Graph metadata field names differ from selected CSV; CSV header order used."

    file_digest = source_hash(data_path)
    result: list[dict[str, Any]] = []
    for node_id, field_name in enumerate(field_order):
        field_values = observed.get(field_name, [])
        try:
            data_type = infer_field_type(field_name, field_values)
        except Exception:
            data_type = "unknown"
        result.append({
            "dataset_id": dataset_id,
            "dataset_name": dataset.get("dataset_name", ""),
            "graph_id": dataset_id,
            "node_id": str(node_id),
            "field_name": field_name,
            "data_type": data_type,
            "field_description": "",
            "sample_values": json.dumps(samples.get(field_name, []), ensure_ascii=False),
            "unit": "",
            "dataset_description": "",
            "publisher": dataset.get("publisher", ""),
            "source_format": dataset.get("source_format", ""),
            "source_hash": file_digest,
            "taxonomy_version": TAXONOMY_VERSION,
        })
    return result, order_mismatch


def load_prior_candidates(path: Path) -> dict[tuple[str, str], dict[str, str]]:
    if not path.exists():
        return {}
    _, rows = read_csv(path)
    return {
        (row.get("dataset_id", ""), row.get("field_name", "")): row
        for row in rows if row.get("dataset_id") and row.get("field_name")
    }


def reusable_prior(
    previous: dict[str, str] | None, record: dict[str, Any], l2_map: dict[str, dict[str, str]],
) -> bool:
    if not previous or previous.get("taxonomy_version") != TAXONOMY_VERSION:
        return False
    if previous.get("source_hash") != record["source_hash"]:
        return False
    status = previous.get("review_status", "").upper()
    method = previous.get("annotation_method", "")
    if status in {"CONFIRMED", "REJECTED"}:
        return True
    if method in {"RULE", "LLM"} and status in {"SUGGESTED", "REVIEW", "UNLABELED"}:
        l2_code = previous.get("l2_code", "")
        return not l2_code or l2_code in l2_map
    return False


def finalize_record(
    record: dict[str, Any], result: dict[str, Any] | None,
    l1_map: dict[str, dict[str, str]], l2_map: dict[str, dict[str, str]],
) -> dict[str, Any]:
    row = dict(record)
    if result is None:
        row.update({
            "l1_code": "", "l1_name": "", "l2_code": "", "l2_name": "",
            "confidence": "", "explanation": "LLM did not return a result for this field.",
            "annotation_method": "LLM_ERROR", "review_status": "REVIEW",
        })
        return row

    l2_code = str(result.get("l2_code") or "").strip().upper()
    l1_code = str(result.get("l1_code") or "").strip().upper()
    explanation = str(result.get("explanation") or "").strip()
    try:
        confidence = float(result.get("confidence", 0))
    except (TypeError, ValueError):
        confidence = 0.0
    confidence = max(0.0, min(1.0, confidence))
    if l2_code not in l2_map or l1_code not in l1_map or l2_map[l2_code]["l1_code"] != l1_code:
        row.update({
            "l1_code": "", "l1_name": "", "l2_code": "", "l2_name": "",
            "confidence": f"{confidence:.2f}", "explanation": explanation or "No valid L1/L2 pair returned.",
            "annotation_method": "LLM", "review_status": "UNLABELED",
        })
        return row
    status = "SUGGESTED" if confidence >= LLM_SUGGESTED_THRESHOLD else (
        "REVIEW" if confidence >= LLM_REVIEW_THRESHOLD else "UNLABELED"
    )
    row.update({
        "l1_code": l1_code, "l1_name": l1_map[l1_code]["name"],
        "l2_code": l2_code, "l2_name": l2_map[l2_code]["name"],
        "confidence": f"{confidence:.2f}", "explanation": explanation,
        "annotation_method": "LLM", "review_status": status,
    })
    return row


def llm_client() -> OpenAI:
    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        api_key = str(dotenv_values(ROOT / ".env").get("DEEPSEEK_API_KEY") or "").strip()
    if not api_key or api_key.casefold() in {"your-api-key", "placeholder", "changeme"}:
        raise RuntimeError("DeepSeek API key is not configured in the environment or project .env.")
    return OpenAI(api_key=api_key, base_url="https://api.deepseek.com", timeout=60, max_retries=2)


def classify_batch(
    client: OpenAI, dataset: dict[str, str], batch: list[dict[str, Any]],
    taxonomy_lines: list[str],
) -> dict[str, dict[str, Any]]:
    system_prompt = (
        "You classify geospatial attribute fields using a fixed two-level taxonomy. "
        "Use only the supplied L1 and L2 codes. Do not invent categories. "
        "Use dataset context and sample values, but do not infer facts not present. "
        "When categories overlap or evidence is insufficient, return empty L1/L2 codes and explain the ambiguity. "
        "Return one JSON object only: {\"results\":[{\"node_id\":\"...\",\"l1_code\":\"Lxx or empty\","
        "\"l2_code\":\"Lxx.xx or empty\",\"confidence\":0.0,\"explanation\":\"short reason\"}]}"
    )
    field_payload = [{
        "node_id": row["node_id"], "field_name": row["field_name"],
        "data_type": row["data_type"], "sample_values": json.loads(row["sample_values"]),
    } for row in batch]
    user_payload = {
        "dataset": {
            "dataset_id": dataset.get("dataset_id", ""),
            "dataset_name": dataset.get("dataset_name", ""),
            "publisher": dataset.get("publisher", ""),
            "source_format": dataset.get("source_format", ""),
        },
        "taxonomy": taxonomy_lines,
        "fields": field_payload,
    }
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
        ],
        temperature=0,
        max_tokens=3000,
    )
    content = (response.choices[0].message.content or "").strip()
    content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content, flags=re.IGNORECASE)
    payload = json.loads(content)
    results = payload.get("results", [])
    return {str(item.get("node_id")): item for item in results if isinstance(item, dict)}


def write_outputs(rows: list[dict[str, Any]], l1_map: dict[str, dict[str, str]],
                  l2_map: dict[str, dict[str, str]], processed_count: int,
                  llm_call_count: int, api_errors: list[str], order_warnings: list[str]) -> None:
    write_csv_atomic(CANDIDATES_PATH, CANDIDATE_FIELDS, rows)
    final_rows = [
        {field: row.get(field, "") for field in FINAL_FIELDS}
        for row in rows if str(row.get("review_status", "")).upper() == "CONFIRMED"
    ]
    write_csv_atomic(FINAL_PATH, FINAL_FIELDS, final_rows)

    counts: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    status_counts = Counter(str(row.get("review_status", "")).upper() for row in rows)
    for row in rows:
        l1_code, l2_code = row.get("l1_code", ""), row.get("l2_code", "")
        status = str(row.get("review_status", "")).upper()
        if l1_code in l1_map:
            counts[("L1", l1_code)][status] += 1
        if l2_code in l2_map:
            counts[("L2", l2_code)][status] += 1

    confirmed_total = status_counts["CONFIRMED"]
    distribution: list[dict[str, str]] = []
    for l1_code, l1 in l1_map.items():
        c = counts[("L1", l1_code)]
        candidate_count = c["SUGGESTED"] + c["CONFIRMED"]
        distribution.append({
            "level": "L1", "l1_code": l1_code, "l1_name": l1["name"], "l2_code": "", "l2_name": "",
            "candidate_count": str(candidate_count), "suggested_count": str(c["SUGGESTED"]),
            "confirmed_count": str(c["CONFIRMED"]), "review_count": str(c["REVIEW"]),
            "rejected_count": str(c["REJECTED"]), "unlabeled_count": str(c["UNLABELED"]),
            "percentage_of_confirmed": f"{(100*c['CONFIRMED']/confirmed_total) if confirmed_total else 0:.2f}",
        })
        for l2_code, l2 in l2_map.items():
            if l2["l1_code"] != l1_code:
                continue
            sub = counts[("L2", l2_code)]
            sub_candidates = sub["SUGGESTED"] + sub["CONFIRMED"]
            distribution.append({
                "level": "L2", "l1_code": l1_code, "l1_name": l1["name"],
                "l2_code": l2_code, "l2_name": l2["name"],
                "candidate_count": str(sub_candidates), "suggested_count": str(sub["SUGGESTED"]),
                "confirmed_count": str(sub["CONFIRMED"]), "review_count": str(sub["REVIEW"]),
                "rejected_count": str(sub["REJECTED"]), "unlabeled_count": str(sub["UNLABELED"]),
                "percentage_of_confirmed": f"{(100*sub['CONFIRMED']/confirmed_total) if confirmed_total else 0:.2f}",
            })
    write_csv_atomic(DISTRIBUTION_PATH, DISTRIBUTION_FIELDS, distribution)

    review_rows = [row for row in rows if str(row.get("review_status", "")).upper() in {"REVIEW", "UNLABELED"}]
    write_csv_atomic(REVIEW_PATH, CANDIDATE_FIELDS, review_rows)
    rule_count = sum(row.get("annotation_method") == "RULE" for row in rows)
    llm_count = sum(row.get("annotation_method") == "LLM" for row in rows)
    lines = [
        "# 两级语义标注运行摘要", "",
        f"- 输入数据集：{processed_count} 个（来自筛选后的 Manifest）。",
        f"- 字段总数：{len(rows)}。",
        f"- 规则候选：{rule_count}。",
        f"- LLM 候选：{llm_count}。",
        f"- 需要人工复核：{status_counts['REVIEW']}。",
        f"- 暂未分类：{status_counts['UNLABELED']}。",
        f"- 已人工确认：{status_counts['CONFIRMED']}。",
        f"- 已人工拒绝：{status_counts['REJECTED']}。",
        f"- DeepSeek 请求数：{llm_call_count}。",
        f"- API/解析错误批次：{len(api_errors)}。",
        "- 自动生成的标签均未设为 CONFIRMED；最终标签文件只包含人工确认记录。",
        "- 旧 L01–L10 标注文件和图文件未读取或修改。",
        "", "## 输出文件", "",
        f"- 候选标注：`{CANDIDATES_PATH}`",
        f"- 人工确认最终标签：`{FINAL_PATH}`",
        f"- L1/L2 分布：`{DISTRIBUTION_PATH}`",
        f"- REVIEW/UNLABELED 字段：`{REVIEW_PATH}`",
    ]
    if order_warnings:
        lines += ["", "## 图节点顺序提示", ""] + [f"- {warning}" for warning in order_warnings]
    if api_errors:
        error_types = Counter(error.rsplit(": ", 1)[-1].split(" ")[0] for error in api_errors)
        lines += ["", "## 请求或解析错误", "", "错误类型汇总："]
        lines += [f"- {error_type}：{count} 批" for error_type, count in sorted(error_types.items())]
        lines += ["", "详细数据集与字段范围见候选表中的 `explanation` 列。"]
    SUMMARY_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(manifest_path: Path = DEFAULT_MANIFEST) -> None:
    l1_map, l2_map, taxonomy_lines = load_taxonomy()
    rules = load_rules(l2_map)
    _, manifest_rows = read_csv(manifest_path)
    selected_rows = [row for row in manifest_rows if row.get("validation_status") == "Success"]
    if not selected_rows:
        raise ValueError(f"No successfully validated datasets in selected Manifest: {manifest_path}")
    graph_metadata = json.loads(GRAPH_METADATA.read_text(encoding="utf-8"))
    prior = load_prior_candidates(CANDIDATES_PATH)
    client = llm_client()
    results: list[dict[str, Any]] = []
    api_errors: list[str] = []
    order_warnings: list[str] = []
    llm_call_count = 0

    for dataset_index, dataset in enumerate(selected_rows, start=1):
        try:
            records, warning = extract_field_records(dataset, graph_metadata)
        except Exception as exc:
            api_errors.append(f"{dataset.get('dataset_id','')}: input error {type(exc).__name__}")
            continue
        if warning:
            order_warnings.append(f"{dataset.get('dataset_id','')}: {warning}")

        pending: list[dict[str, Any]] = []
        dataset_results: list[dict[str, Any]] = []
        for record in records:
            key = (str(record["dataset_id"]), str(record["field_name"]))
            previous = prior.get(key)
            if reusable_prior(previous, record, l2_map):
                reused = {field: previous.get(field, record.get(field, "")) for field in CANDIDATE_FIELDS}
                dataset_results.append(reused)
                continue
            rule = rules.get(normalize_field_name(str(record["field_name"])))
            if rule:
                l1_code, l2_code = rule
                dataset_results.append({
                    **record, "l1_code": l1_code, "l1_name": l1_map[l1_code]["name"],
                    "l2_code": l2_code, "l2_name": l2_map[l2_code]["name"],
                    "confidence": "0.99",
                    "explanation": f"Exact normalized field-name rule matched: {normalize_field_name(str(record['field_name']))}.",
                    "annotation_method": "RULE", "review_status": "SUGGESTED",
                })
            else:
                pending.append(record)

        for start in range(0, len(pending), LLM_BATCH_SIZE):
            batch = pending[start:start + LLM_BATCH_SIZE]
            try:
                llm_call_count += 1
                batch_results = classify_batch(client, dataset, batch, taxonomy_lines)
                for record in batch:
                    result = batch_results.get(str(record["node_id"]))
                    dataset_results.append(finalize_record(record, result, l1_map, l2_map))
                time.sleep(0.15)
            except Exception as exc:
                api_errors.append(
                    f"{dataset.get('dataset_id','')} fields {batch[0]['node_id']}–{batch[-1]['node_id']}: {type(exc).__name__}"
                )
                for record in batch:
                    failed = finalize_record(record, None, l1_map, l2_map)
                    failed["explanation"] = f"DeepSeek batch failed ({type(exc).__name__}); retry or review manually."
                    dataset_results.append(failed)

        results.extend(dataset_results)
        prior.update({(str(row["dataset_id"]), str(row["field_name"])): row for row in dataset_results})
        write_csv_atomic(CANDIDATES_PATH, CANDIDATE_FIELDS, results)
        print(f"Dataset {dataset_index}/{len(selected_rows)} processed; fields written: {len(results)}")

    write_outputs(results, l1_map, l2_map, len(selected_rows), llm_call_count, api_errors, order_warnings)
    print(f"Fields processed: {len(results)}")
    print(f"DeepSeek requests: {llm_call_count}; API/parse errors: {len(api_errors)}")
    print(f"Summary: {SUMMARY_PATH}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    args = parser.parse_args(argv)
    run(args.manifest)


if __name__ == "__main__":
    main()
