"""Re-annotate the selected original and targeted datasets into a separate directory."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

from machine_learning.semantic_annotation.v2 import annotate_fields as original
from machine_learning.semantic_annotation.v2.prompt_experiment import run_prompt_comparison as prompt
from machine_learning.feature_extraction.data_type import is_identifier_field

ROOT = original.ROOT
HERE = Path(__file__).resolve().parent
COLLECTION = ROOT / "machine_learning/dataset_discovery/output/targeted_collection_v1"
OLD_MANIFEST = original.DEFAULT_MANIFEST
NEW_MANIFEST = COLLECTION / "selected_dataset_manifest.csv"
METADATA = ROOT / "machine_learning/dataset_discovery/output/sachsen_datasets.csv"
PREVIEW = HERE / "annotation_input_enhanced_preview.json"
OUT = HERE / "bulk_enhanced_224"
MODEL = "deepseek-flash"
BATCH = 6
LIMIT = 5.0
MISSING = {"", "null", "nan", "n/a", "-", "–", "—"}
VERSION = "bulk-enhanced-1"
LEGACY_SCRIPT_HASH = "178c9683d384360ec20ebd2df8af616b7ef24a5632de9726d18ae43c90fe7292"
EXTRA = ["origin", "supporting_evidence", "alternative_category", "needs_review",
         "evidence_validation", "evidence_normalizations", "evidence_errors"]


def read_csv(path):
    return prompt.read_csv(path)


def missing(value):
    return value is None or str(value).strip().casefold() in MISSING


def field_stats(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        names = list(reader.fieldnames or [])
        if len(names) != len(set(names)):
            raise ValueError(f"Duplicate field names: {path}")
        counts = Counter()
        examples = {n: [] for n in names}
        total = 0
        for row in reader:
            total += 1
            for name in names:
                v = row.get(name)
                if missing(v):
                    continue
                counts[name] += 1
                if len(examples[name]) < 5 and v not in examples[name]:
                    examples[name].append(v)
    return names, total, counts, examples


def typed_examples(name, values):
    if not values or is_identifier_field(name):
        return values
    pattern = r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?"
    if all(re.fullmatch(pattern, v.strip()) for v in values):
        return [float(v) if "." in v else int(v) for v in values]
    return values


def make_inputs():
    old, new = read_csv(OLD_MANIFEST), read_csv(NEW_MANIFEST)
    preview = {d["dataset_id"]: d for d in prompt.read_json(PREVIEW)["datasets"]}
    metadata = {r["dataset_id"]: r for r in read_csv(METADATA)}
    prior = defaultdict(dict)
    for r in read_csv(original.CANDIDATES_PATH):
        prior[r["dataset_id"]][r["field_name"]] = r
    inputs = []
    seen = set()
    for origin, manifest in (("original", old), ("new", new)):
        for entry in manifest:
            did = entry["dataset_id"]
            if did in seen:
                raise ValueError(f"Duplicate dataset ID {did}")
            seen.add(did)
            path = ROOT / entry["file_path"].replace("\\", "/")
            names, total, counts, examples = field_stats(path)
            if origin == "original":
                ds = preview[did]
                if set(prior[did]) != set(names):
                    raise ValueError(f"Original field identity mismatch: {did}")
                names = sorted(names, key=lambda n: int(prior[did][n]["node_id"]))
                node_ids = {n: prior[did][n]["node_id"] for n in names}
                types = {f["field_name"]: f["data_type"] for f in ds["fields"]}
            else:
                m = metadata.get(did, {})
                ds = {"dataset_name": entry["dataset_name"], "dataset_description": m.get("description", ""),
                      "publisher": entry.get("publisher", ""), "keywords": original_json_list(m.get("keywords", "")),
                      "source_format": entry.get("source_format", "")}
                node_ids = {n: str(i) for i, n in enumerate(names)}
                types = {}
            fields = []
            for name in names:
                values = typed_examples(name, examples[name])
                try:
                    dtype = types.get(name) or original.infer_field_type(name, values)
                except (ValueError, TypeError):
                    dtype = "unknown"
                fields.append({"node_id": node_ids[name], "field_name": name, "data_type": dtype,
                               "feature_count": total, "non_null_count": counts[name],
                               "missing_count": total - counts[name],
                               "missing_ratio": round((total - counts[name]) / total, 6) if total else 1.0,
                               "example_values": values})
            inputs.append({"dataset_id": did, "origin": origin, "dataset_name": entry["dataset_name"],
                           "source_hash": original.source_hash(path),
                           "dataset_description": ds.get("dataset_description", ""),
                           "publisher": ds.get("publisher", ""), "keywords": ds.get("keywords") or [],
                           "source_format": ds.get("source_format", ""), "schema_context": names, "fields": fields})
    return inputs


def original_json_list(value):
    return prompt.original.parse_json_list(value) if hasattr(prompt.original, "parse_json_list") else parse_list(value)


def parse_list(value):
    try:
        obj = json.loads(value or "[]")
    except ValueError:
        return [value] if value else []
    return obj if isinstance(obj, list) else [obj]


def make_batch(ds, fields, number):
    payload = {"dataset": {k: ds[k] for k in ("dataset_id", "dataset_name", "dataset_description",
                                              "publisher", "keywords", "source_format", "schema_context")},
               "taxonomy": TAXONOMY, "fields": fields}
    request = {"model": MODEL, "temperature": 0, "max_tokens": 3000,
               "extra_body": {"thinking": {"type": "disabled"}},
               "messages": [{"role": "system", "content": prompt.enhanced_system()},
                            {"role": "user", "content": prompt.dump(payload)}]}
    keys = [(ds["dataset_id"], f["node_id"], f["field_name"]) for f in fields]
    return {"arm": "enhanced", "batch_id": f"{number:05d}", "keys": keys, "request": request}


def peak_cost(usage):
    total = usage["prompt_tokens"]
    output = usage["completion_tokens"]
    hit = usage.get("prompt_cache_hit_tokens", 0) or 0
    if not isinstance(hit, int) or not 0 <= hit <= total:
        hit = 0
    return ((total - hit) * .30 + hit * .006 + output * 1.20) / 1e6


def prior_cost():
    folder = HERE / "prompt_experiment/output/run_dcc9739209c7"
    prior = prompt.read_json(folder / "prior_cost.json")["prior_peak_usd"]
    return prior + sum(r["reserved_or_peak_usd"] for r in prompt.read_json(folder / "usage_ledger.json"))


def write_table(path, fields, rows):
    retry_write(prompt.write_csv, path, fields, rows)


def retry_write(function, *args):
    for attempt in range(12):
        try:
            return function(*args)
        except PermissionError:
            if attempt == 11:
                raise
            time.sleep(0.5 * (attempt + 1))


def write_json(path, value):
    retry_write(prompt.write_json, path, value)


def sub_batch(batch, start, end, suffix):
    request = dict(batch["request"])
    messages = [dict(m) for m in request["messages"]]
    payload = json.loads(messages[1]["content"])
    payload["fields"] = payload["fields"][start:end]
    messages[1]["content"] = prompt.dump(payload)
    request["messages"] = messages
    return {**batch, "batch_id": batch["batch_id"] + suffix,
            "keys": batch["keys"][start:end], "request": request}


def json_recovery_batch(batch):
    request = dict(batch["request"])
    messages = [dict(m) for m in request["messages"]]
    messages[0]["content"] += ("\nReturn strictly valid JSON. Escape quotes and control characters in strings. "
                                "For supporting_evidence prefer short exact input values, such as field_name, "
                                "instead of copying long example strings.")
    request["messages"] = messages
    request["response_format"] = {"type": "json_object"}
    return {**batch, "batch_id": batch["batch_id"] + "_json", "request": request}


def run_batch(client, batch, l1, l2, ledger, ledger_path, log):
    bid = batch["batch_id"]
    checkpoint = OUT / "checkpoints" / (bid + ".json")
    fingerprint = prompt.digest(batch["request"])
    if checkpoint.exists():
        saved = prompt.read_json(checkpoint)
        if saved["prompt_hash"] != fingerprint:
            raise ValueError("Checkpoint request mismatch")
        if not any(r["batch_id"] == bid and r["status"] == "success" for r in log):
            attempt = max((r["attempt"] for r in ledger if r["batch_id"] == bid), default=1)
            log.append({"batch_id": bid, "attempt": attempt, "status": "success", "error": ""})
        return prompt.parse_response(saved["content"], batch, l1, l2)
    split_marker = OUT / "checkpoints" / (bid + ".split.json")
    json_marker = OUT / "checkpoints" / (bid + ".jsonfix.json")
    previous_truncation = False
    previous_bad_json = False
    for r in ledger:
        if r["batch_id"] == bid and r["state"] == "measured":
            raw_path = OUT / "raw_responses" / f"{bid}_{r['attempt']}.json"
            if raw_path.exists():
                choices = prompt.read_json(raw_path).get("choices") or []
                previous_truncation |= bool(choices and choices[0].get("finish_reason") == "length")
                if choices and choices[0].get("finish_reason") == "stop":
                    content = choices[0].get("message", {}).get("content") or ""
                    cleaned = re.sub(r"^\x60\x60\x60(?:json)?\s*|\s*\x60\x60\x60$", "", content.strip(), flags=re.I)
                    try:
                        json.loads(cleaned)
                    except json.JSONDecodeError:
                        previous_bad_json = True
    def split_and_run():
        if len(batch["keys"]) < 2:
            raise RuntimeError(f"Single-field output truncated: {bid}")
        if split_marker.exists() and prompt.read_json(split_marker)["prompt_hash"] != fingerprint:
            raise ValueError("Split checkpoint mismatch")
        write_json(split_marker, {"prompt_hash": fingerprint, "reason": "output_truncated"})
        mid = len(batch["keys"]) // 2
        return (run_batch(client, sub_batch(batch, 0, mid, "_a"), l1, l2, ledger, ledger_path, log)
                + run_batch(client, sub_batch(batch, mid, len(batch["keys"]), "_b"), l1, l2, ledger, ledger_path, log))
    if split_marker.exists() or previous_truncation:
        return split_and_run()
    def recover_json():
        if bid.endswith("_json"):
            raise RuntimeError(f"JSON recovery failed: {bid}")
        if json_marker.exists() and prompt.read_json(json_marker)["prompt_hash"] != fingerprint:
            raise ValueError("JSON recovery checkpoint mismatch")
        write_json(json_marker, {"prompt_hash": fingerprint})
        return run_batch(client, json_recovery_batch(batch), l1, l2, ledger, ledger_path, log)
    if json_marker.exists() or (previous_bad_json and not bid.endswith("_json")):
        return recover_json()
    for attempt in range(1, 4):
        request = batch["request"]
        reserve = ((len(prompt.dump(request["messages"]).encode("utf-8")) + 256) * .30
                   + request["max_tokens"] * 1.20) / 1e6
        committed = prior_cost() + sum(r["cost_or_reservation_usd"] for r in ledger)
        if committed + reserve > LIMIT:
            raise RuntimeError(f"Budget protection: ${committed + reserve:.4f} exceeds ${LIMIT:.2f}")
        record = {"batch_id": bid, "attempt": 1 + sum(r["batch_id"] == bid for r in ledger),
                  "state": "reserved", "cost_or_reservation_usd": reserve}
        ledger.append(record)
        write_json(ledger_path, ledger)
        raw = OUT / "raw_responses" / f"{bid}_{record['attempt']}.json"
        status, error = "", ""
        try:
            response = client.chat.completions.create(**request)
        except Exception as exc:
            status, error = "request_failed", type(exc).__name__
            if getattr(exc, "status_code", None) in {400, 401, 403, 404, 422}:
                log.append({"batch_id": bid, "attempt": record["attempt"], "status": status, "error": error})
                write_table(OUT / "request_log.csv", ["batch_id", "attempt", "status", "error"], log)
                raise RuntimeError("Non-retryable API error") from exc
        else:
            data = response.model_dump(mode="json")
            write_json(raw, data)
            usage = data.get("usage") or {}
            if not isinstance(usage.get("prompt_tokens"), int) or not isinstance(usage.get("completion_tokens"), int):
                raise RuntimeError("Missing usage; reservation retained")
            record.update(state="measured", usage=usage, cost_or_reservation_usd=peak_cost(usage), model=data.get("model"))
            write_json(ledger_path, ledger)
            if response.choices and response.choices[0].finish_reason == "length":
                log.append({"batch_id": bid, "attempt": record["attempt"], "status": "truncated", "error": "Output cap reached"})
                write_table(OUT / "request_log.csv", ["batch_id", "attempt", "status", "error"], log)
                return split_and_run()
            try:
                if not response.choices or response.choices[0].finish_reason != "stop":
                    raise ValueError("Incomplete response")
                content = response.choices[0].message.content or ""
                result = prompt.parse_response(content, batch, l1, l2)
            except (ValueError, TypeError, KeyError) as exc:
                status, error = "parse_failed", str(exc)
                if isinstance(exc, json.JSONDecodeError) and not bid.endswith("_json"):
                    log.append({"batch_id": bid, "attempt": record["attempt"], "status": status, "error": error})
                    write_table(OUT / "request_log.csv", ["batch_id", "attempt", "status", "error"], log)
                    return recover_json()
            else:
                write_json(checkpoint, {"prompt_hash": fingerprint, "content": content})
                log.append({"batch_id": bid, "attempt": record["attempt"], "status": "success", "error": ""})
                write_table(OUT / "request_log.csv", ["batch_id", "attempt", "status", "error"], log)
                return result
        log.append({"batch_id": bid, "attempt": record["attempt"], "status": status, "error": error})
        write_table(OUT / "request_log.csv", ["batch_id", "attempt", "status", "error"], log)
        if attempt < 3:
            time.sleep(2 ** (attempt - 1))
    raise RuntimeError(f"Batch {bid} failed; resume with the same inputs")


def final_row(ds, field, prediction, rules, l1, l2):
    name = field["field_name"]
    base = {"dataset_id": ds["dataset_id"], "dataset_name": ds["dataset_name"], "graph_id": ds["dataset_id"],
            "node_id": field["node_id"], "field_name": name, "data_type": field["data_type"],
            "field_description": "", "sample_values": prompt.dump(field["example_values"]), "unit": "",
            "dataset_description": ds["dataset_description"], "publisher": ds["publisher"],
            "source_format": ds["source_format"], "taxonomy_version": original.TAXONOMY_VERSION,
            "source_hash": ds["source_hash"], "origin": ds["origin"], "supporting_evidence": "[]",
            "alternative_category": "null", "needs_review": True, "evidence_validation": "",
            "evidence_normalizations": "[]", "evidence_errors": "[]"}
    if field["non_null_count"] == 0:
        return {**base, "l1_code": "", "l1_name": "", "l2_code": "", "l2_name": "", "confidence": "0",
                "explanation": "No non-missing values.", "annotation_method": "EMPTY", "review_status": "UNLABELED"}
    rule = rules.get(original.normalize_field_name(name))
    if rule:
        a, b = rule
        return {**base, "l1_code": a, "l1_name": l1[a]["name"], "l2_code": b, "l2_name": l2[b]["name"],
                "confidence": "0.99", "explanation": "Exact normalized field-name rule.",
                "annotation_method": "RULE", "review_status": "SUGGESTED", "needs_review": False}
    p = prediction
    a, b = p["l1_code"], p["l2_code"]
    status = p["status"]
    if status == "UNLABELED" or not p["supporting_evidence"] or not p["reasoning"].strip():
        a = b = ""
        status = "UNLABELED"
    elif p["needs_review"] or p["evidence_validation"] == "invalid":
        status = "REVIEW"
    return {**base, "l1_code": a, "l1_name": l1[a]["name"] if a else "", "l2_code": b,
            "l2_name": l2[b]["name"] if b else "", "confidence": p["confidence"],
            "explanation": p["reasoning"], "annotation_method": "LLM", "review_status": status,
            "supporting_evidence": prompt.dump(p["supporting_evidence"]),
            "alternative_category": prompt.dump(p["alternative_category"]), "needs_review": p["needs_review"],
            "evidence_validation": p["evidence_validation"],
            "evidence_normalizations": prompt.dump(p["evidence_normalizations"]),
            "evidence_errors": prompt.dump(p["evidence_errors"])}


def summarize(rows, l1, ledger, log):
    previous = read_csv(original.CANDIDATES_PATH)
    distribution = []
    for code in l1:
        groups = {}
        for origin in ("original", "new"):
            subset = [r for r in rows if r["origin"] == origin and r["l1_code"] == code]
            groups[origin] = (len(subset), len({r["dataset_id"] for r in subset}))
        prior = [r for r in previous if r["l1_code"] == code and r["review_status"] in {"SUGGESTED", "REVIEW", "CONFIRMED"}]
        distribution.append({"l1_code": code, "l1_name": l1[code]["name"],
                             "original_previous_fields": len(prior),
                             "original_new_fields": groups["original"][0], "original_datasets": groups["original"][1],
                             "added_fields": groups["new"][0], "added_datasets": groups["new"][1],
                             "total_fields": groups["original"][0] + groups["new"][0],
                             "total_datasets": len({r["dataset_id"] for r in rows if r["l1_code"] == code})})
    write_table(OUT / "class_distribution.csv", list(distribution[0]), distribution)
    counts = Counter(r["review_status"] for r in rows)
    measured = [r for r in ledger if r["state"] == "measured"]
    summary = {"datasets": len({r["dataset_id"] for r in rows}), "fields": len(rows),
               "effective_labels": sum(bool(r["l1_code"]) for r in rows), "statuses": dict(counts),
               "methods": dict(Counter(r["annotation_method"] for r in rows)),
               "api_attempts": len(ledger), "request_statuses": dict(Counter(r["status"] for r in log)),
               "input_tokens": sum(r["usage"]["prompt_tokens"] for r in measured),
               "output_tokens": sum(r["usage"]["completion_tokens"] for r in measured),
               "peak_cost_usd": sum(r["cost_or_reservation_usd"] for r in ledger),
               "prior_experiment_peak_usd": prior_cost(), "budget_usd": LIMIT}
    write_json(OUT / "summary.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="Run authorized DeepSeek annotation")
    args = parser.parse_args()
    global TAXONOMY
    tax = prompt.read_json(original.TAXONOMY_PATH)
    TAXONOMY = [{"L1_code": c["code"], "L1_name": c["name"],
                 "L2_categories": [{"L2_code": s["code"], "L2_name": s["name"]} for s in c["subcategories"]]}
                for c in tax["l1_categories"]]
    l1, l2, _ = original.load_taxonomy()
    rules = original.load_rules(l2)
    datasets = make_inputs()
    fingerprint_inputs = {"version": VERSION, "model": MODEL, "datasets": datasets,
                          "system": prompt.enhanced_system(), "taxonomy": tax, "rules": rules,
                          "script": original.source_hash(Path(__file__)),
                          "parser": original.source_hash(Path(prompt.__file__))}
    fingerprint = prompt.digest(fingerprint_inputs)
    plan, direct = [], {}
    for ds in datasets:
        pending = []
        for field in ds["fields"]:
            key = (ds["dataset_id"], field["node_id"])
            if field["non_null_count"] == 0 or original.normalize_field_name(field["field_name"]) in rules:
                direct[key] = final_row(ds, field, None, rules, l1, l2)
            else:
                pending.append(field)
        for i in range(0, len(pending), BATCH):
            plan.append(make_batch(ds, pending[i:i + BATCH], len(plan)))
    count = sum(len(d["fields"]) for d in datasets)
    print(json.dumps({"datasets": len(datasets), "fields": count, "direct": len(direct),
                      "planned_requests": len(plan), "prior_peak_usd": prior_cost()}, indent=2), flush=True)
    if not args.execute:
        return
    OUT.mkdir(parents=True, exist_ok=True)
    state = OUT / "run_manifest.json"
    if state.exists() and prompt.read_json(state)["fingerprint"] != fingerprint:
        legacy = prompt.digest({**fingerprint_inputs, "script": LEGACY_SCRIPT_HASH})
        if prompt.read_json(state)["fingerprint"] != legacy or prompt.read_json(OUT / "enhanced_input.json") != datasets:
            raise ValueError("Inputs changed; use a new output directory")
    write_json(state, {"fingerprint": fingerprint, "version": VERSION, "model": MODEL,
                              "temperature": 0, "thinking": "disabled", "batch_size": BATCH,
                              "budget_usd": LIMIT, "prior_peak_usd": prior_cost()})
    write_json(OUT / "enhanced_input.json", datasets)
    ledger_path = OUT / "usage_ledger.json"
    ledger = prompt.read_json(ledger_path) if ledger_path.exists() else []
    log_path = OUT / "request_log.csv"
    log = read_csv(log_path) if log_path.exists() else []
    client = original.llm_client().with_options(max_retries=0)
    predictions = {}
    for i, batch in enumerate(plan, 1):
        for row in run_batch(client, batch, l1, l2, ledger, ledger_path, log):
            predictions[(row["dataset_id"], row["node_id"])] = row
        if i % 20 == 0:
            write_table(log_path, ["batch_id", "attempt", "status", "error"], log)
            print(f"Completed {i}/{len(plan)} batches", flush=True)
    rows = []
    for ds in datasets:
        for field in ds["fields"]:
            key = (ds["dataset_id"], field["node_id"])
            rows.append(direct[key] if key in direct else final_row(ds, field, predictions[key], rules, l1, l2))
    write_table(OUT / "semantic_annotations.csv", original.CANDIDATE_FIELDS + EXTRA, rows)
    write_table(log_path, ["batch_id", "attempt", "status", "error"], log)
    write_table(OUT / "dataset_manifest.csv", ["dataset_id", "dataset_name", "origin", "field_count", "annotation_status"],
                [{"dataset_id": d["dataset_id"], "dataset_name": d["dataset_name"], "origin": d["origin"],
                  "field_count": len(d["fields"]), "annotation_status": "Automatic"} for d in datasets])
    summarize(rows, l1, ledger, log)


if __name__ == "__main__":
    main()
