"""Independent paired prompt experiment. Default: offline dry-run."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import shutil
import sys
import textwrap
import time
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
from machine_learning.semantic_annotation.v2 import annotate_fields as original

PREVIEW = HERE.parent / "annotation_input_enhanced_preview.json"
SAMPLE = HERE / "experiment_sample_manifest.csv"
PROMPT = HERE / "annotation_prompt_v2.md"
SELECTED = original.DEFAULT_MANIFEST
OUTPUT = HERE / "output"
PREVIOUS_RUN = OUTPUT / "run_cfe867a90350"
VERSION = "paired-prompt-v2-3-evidence-normalization"
MAX_ATTEMPTS = 3
USD_LIMIT = 1.0
FLASH_PEAK_INPUT = 0.30
FLASH_PEAK_OUTPUT = 1.20
FLASH_PEAK_HIT = 0.006


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def dump(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(dump(value).encode("utf-8")).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, columns, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def unique_index(rows, key, label):
    result = {}
    for row in rows:
        k = key(row)
        if k in result:
            raise ValueError(f"Duplicate {label}: {k}")
        result[k] = row
    return result


def field_key(row):
    return str(row["dataset_id"]), str(row["node_id"]), row["field_name"]


class CaptureClient:
    """Capture the production prompt builder without creating a network client."""
    def __init__(self):
        self.chat = SimpleNamespace(completions=self)
        self.request = None

    def create(self, **kwargs):
        self.request = kwargs
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='{"results":[]}'))])


def enhanced_system():
    doc = PROMPT.read_text(encoding="utf-8-sig")
    system = doc.split("## Proposed System Prompt", 1)[1].split("## Proposed User Payload", 1)[0]
    lines = [line for line in system.splitlines() if line.startswith("    ")]
    if not lines:
        raise ValueError("Cannot extract enhanced system prompt")
    # Preserve paragraph breaks in the indented Markdown block.
    block = re.search(r"(?m)^    You classify individual[\s\S]*", system)
    if not block:
        raise ValueError("Enhanced system prompt marker missing")
    prompt = textwrap.dedent(block.group(0)).strip()
    boundaries = doc.split("## Boundary guidance", 1)[1].split("## Proposed System Prompt", 1)[0]
    contract = """
Required response contract:
Return exactly one JSON object with a results array, one object per input field
in input order. Copy dataset_id from dataset and node_id and field_name from
the field exactly. Every result must contain all keys shown below.
L1_code and L2_code must be a matching pair from the supplied taxonomy, or
both null if evidence is insufficient. For null codes set needs_review=true
and use low confidence. confidence is a number from 0 to 1 inclusive.
reasoning is a string. supporting_evidence is an array of objects, never a
string. Each evidence object has source (an exact input key from dataset or
the current field), value (the actual supplied JSON value or an exact excerpt),
and interpretation (a string). Preserve JSON types. For an array, cite the
complete array or one of its original elements. Do not stringify arrays or
numbers. Use [] when no evidence supports an assignment.
alternative_category is null or an object with L1_code, L2_code and reason.
needs_review is a JSON boolean. Never invent evidence or category codes.
The following valid JSON illustrates the structure only. Copy the real IDs
and field name from the input, and classify using its evidence.
"""
    example = {"results": [{"dataset_id": "example_dataset", "node_id": "0",
                            "field_name": "example_field", "L1_code": None, "L2_code": None,
                            "confidence": 0.1, "reasoning": "The code meaning is undocumented.",
                            "supporting_evidence": [{"source": "field_name", "value": "example_field",
                                                     "interpretation": "The name alone is ambiguous."}],
                            "alternative_category": None, "needs_review": True}]}
    return (prompt + "\n\nBoundary guidance (proposed decision aids):\n" + boundaries.strip()
            + "\n\n" + contract.strip() + "\n" + json.dumps(example, ensure_ascii=False))


def build_plan(model):
    l1, l2, lines = original.load_taxonomy()
    rules = original.load_rules(l2)
    taxonomy = read_json(original.TAXONOMY_PATH)
    taxonomy_payload = [
        {"L1_code": cat["code"], "L1_name": cat["name"],
         "L2_categories": [{"L2_code": sub["code"], "L2_name": sub["name"]}
                           for sub in cat["subcategories"]]}
        for cat in taxonomy["l1_categories"]
    ]
    selected = {r["dataset_id"] for r in read_csv(SELECTED) if r.get("validation_status") == "Success"}
    preview = unique_index(read_json(PREVIEW)["datasets"], lambda r: r["dataset_id"], "preview dataset")
    candidates = unique_index(read_csv(original.CANDIDATES_PATH), field_key, "candidate key")
    sample = read_csv(SAMPLE)
    unique_index(sample, field_key, "sample key")
    unique_index(sample, lambda r: (r["dataset_id"], r["field_name"]), "sample field")
    if len(sample) != 120:
        raise ValueError(f"Expected 120 sample fields, got {len(sample)}")
    groups = defaultdict(list)
    for s in sample:
        key = field_key(s)
        if key[0] not in selected or key[0] not in preview or key not in candidates:
            raise ValueError(f"Unmatched or unselected sample: {key}")
        ds = preview[key[0]]
        fields = unique_index(ds["fields"], lambda r: r["field_name"], "preview field")
        if key[2] not in fields or key[2] not in ds["schema_context"]:
            raise ValueError(f"Missing preview field or schema entry: {key}")
        c, f = candidates[key], fields[key[2]]
        if original.normalize_field_name(key[2]) in rules or c["annotation_method"] == "RULE":
            raise ValueError(f"Sample would bypass original LLM via rule: {key}")
        groups[key[0]].append((c, f))
    system = enhanced_system()
    plan = []
    for dataset_id, pairs in groups.items():
        ds = preview[dataset_id]
        for start in range(0, len(pairs), original.LLM_BATCH_SIZE):
            batch = pairs[start:start + original.LLM_BATCH_SIZE]
            cap = CaptureClient()
            original.classify_batch(cap, ds, [c for c, _ in batch], lines)
            baseline = cap.request
            baseline["model"] = model
            fields = [{"node_id": c["node_id"], **{k: f[k] for k in (
                "field_name", "data_type", "feature_count", "non_null_count",
                "missing_count", "missing_ratio", "example_values")}} for c, f in batch]
            payload = {"dataset": {k: ds.get(k) for k in (
                "dataset_id", "dataset_name", "dataset_description", "publisher",
                "keywords", "source_format", "schema_context")},
                "taxonomy": taxonomy_payload, "fields": fields}
            enhanced = {"model": model, "temperature": baseline["temperature"],
                        "max_tokens": baseline["max_tokens"],
                        "messages": [{"role": "system", "content": system},
                                     {"role": "user", "content": dump(payload)}]}
            keys = [field_key(c) for c, _ in batch]
            for arm, request in (("baseline", baseline), ("enhanced", enhanced)):
                request["extra_body"] = {"thinking": {"type": "disabled"}}
                user = json.loads(request["messages"][1]["content"])
                if [f["node_id"] for f in user["fields"]] != [k[1] for k in keys] or \
                   [f["field_name"] for f in user["fields"]] != [k[2] for k in keys]:
                    raise ValueError(f"Field order mismatch in {arm}: {dataset_id}")
                plan.append({"arm": arm, "batch_id": f"{len(plan):04d}_{arm}",
                             "keys": keys, "request": request})
    for b, e in zip(plan[::2], plan[1::2]):
        if b["keys"] != e["keys"] or b["arm"] != "baseline" or e["arm"] != "enhanced":
            raise ValueError("Unpaired requests")
    sources = [PREVIEW, SAMPLE, PROMPT, SELECTED, original.CANDIDATES_PATH,
               original.TAXONOMY_PATH, original.RULES_PATH, Path(original.__file__), Path(__file__)]
    hashes = {str(p.relative_to(ROOT)): original.source_hash(p) for p in sources}
    fingerprint = digest({"version": VERSION, "sources": hashes, "plan": plan})
    return plan, fingerprint, hashes, sample, preview, l1, l2


def normalize_evidence_value(value, actual):
    """Return an exact input value and a normalization note, or reject it."""
    def same(a, b):
        return dump(a) == dump(b)

    if same(value, actual):
        return value, ""
    if isinstance(actual, list) and any(same(value, x) for x in actual):
        return value, ""
    if isinstance(actual, str) and isinstance(value, str) and value and value in actual:
        if not re.fullmatch(r"[+-]?[0-9]+(?:\.[0-9]+)?", actual):
            return value, ""
    if isinstance(value, str) and isinstance(actual, list) and value.lstrip().startswith("["):
        try:
            decoded = json.loads(value)
        except (ValueError, TypeError):
            decoded = None
        if isinstance(decoded, list) and same(decoded, actual):
            return decoded, "json_array_string"
    if isinstance(value, str) and isinstance(actual, (int, float)) and not isinstance(actual, bool):
        # Leading zeros, signs on zero and non-JSON number formats may be meaningful codes.
        if re.fullmatch(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?", value):
            if not (value.startswith("-") and Decimal(value).is_zero()) and Decimal(value) == Decimal(str(actual)):
                return actual, "numeric_string"
    raise ValueError("Evidence value not present in supplied input")


def parse_response(content, batch, l1, l2):
    cleaned = re.sub(r"^\x60\x60\x60(?:json)?\s*|\s*\x60\x60\x60$", "", content.strip(), flags=re.I)
    obj = json.loads(cleaned)
    results = obj.get("results") if isinstance(obj, dict) else None
    if not isinstance(results, list):
        raise ValueError("Expected results array")
    keys = [tuple(k) for k in batch["keys"]]
    expected = {k[1]: k for k in keys}
    if len(expected) != len(keys):
        raise ValueError("Duplicate node IDs in batch")
    seen = {}
    for item in results:
        if not isinstance(item, dict):
            raise ValueError("Result is not an object")
        node = str(item.get("node_id", ""))
        if node not in expected or node in seen:
            raise ValueError("Unexpected or duplicate node_id")
        key = expected[node]
        enhanced = batch["arm"] == "enhanced"
        if enhanced and not {"dataset_id", "node_id", "field_name", "L1_code", "L2_code",
                             "confidence", "reasoning", "supporting_evidence",
                             "alternative_category", "needs_review"}.issubset(item):
            raise ValueError("Missing required enhanced response keys")
        if enhanced and (item.get("dataset_id") != key[0] or item.get("field_name") != key[2]):
            raise ValueError("Enhanced field identity mismatch")
        a = item.get("L1_code" if enhanced else "l1_code") or ""
        b = item.get("L2_code" if enhanced else "l2_code") or ""
        if not isinstance(a, str) or not isinstance(b, str):
            raise ValueError("Invalid code type")
        a, b = a.strip().upper(), b.strip().upper()
        if (a or b) and (a not in l1 or b not in l2 or l2[b]["l1_code"] != a):
            raise ValueError("Invalid L1/L2 pair")
        confidence = item.get("confidence")
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not math.isfinite(confidence) or not 0 <= confidence <= 1:
            raise ValueError("Invalid confidence")
        reason = item.get("reasoning" if enhanced else "explanation")
        if not isinstance(reason, str):
            raise ValueError("Missing explanation")
        evidence = item.get("supporting_evidence", []) if enhanced else []
        alternative = item.get("alternative_category") if enhanced else None
        review = item.get("needs_review", True) if enhanced else None
        evidence_notes, evidence_errors, verified_evidence = [], [], []
        if enhanced:
            if not isinstance(review, bool):
                raise ValueError("Invalid review flag")
            supplied = json.loads(batch["request"]["messages"][1]["content"])
            field = next(f for f in supplied["fields"] if str(f["node_id"]) == node)
            if not isinstance(evidence, list):
                evidence_errors.append("Evidence must be an array")
                evidence = []
            if a and not evidence:
                evidence_errors.append("No evidence supplied for assigned label")
            for citation in evidence:
                if not isinstance(citation, dict) or not isinstance(citation.get("interpretation"), str):
                    evidence_errors.append("Invalid evidence citation")
                    continue
                source = citation.get("source")
                if not isinstance(source, str) or (source not in field and source not in supplied["dataset"]):
                    evidence_errors.append("Unknown evidence source")
                    continue
                actual = field[source] if source in field else supplied["dataset"][source]
                if "value" not in citation:
                    evidence_errors.append("Missing evidence value")
                    continue
                try:
                    value, note = normalize_evidence_value(citation["value"], actual)
                except ValueError as exc:
                    evidence_errors.append(f"{source}: {exc}")
                    continue
                verified_evidence.append({**citation, "value": value})
                if note:
                    evidence_notes.append({"source": source, "format": note})
            if alternative is not None:
                if not isinstance(alternative, dict):
                    raise ValueError("Invalid alternative")
                alt1, alt2 = alternative.get("L1_code"), alternative.get("L2_code")
                if alt1 not in l1 or alt2 not in l2 or l2[alt2]["l1_code"] != alt1:
                    raise ValueError("Invalid alternative taxonomy pair")
        normalized = original.finalize_record(
            {"dataset_id": key[0], "node_id": key[1], "field_name": key[2]},
            {"l1_code": a, "l2_code": b, "confidence": confidence, "explanation": reason}, l1, l2)
        seen[node] = {"dataset_id": key[0], "node_id": key[1], "field_name": key[2],
                      "l1_code": normalized["l1_code"], "l2_code": normalized["l2_code"],
                      "confidence": confidence, "reasoning": reason,
                      "supporting_evidence": verified_evidence if enhanced else evidence,
                      "evidence_validation": ("invalid" if evidence_errors else "valid") if enhanced else "",
                      "evidence_normalizations": evidence_notes, "evidence_errors": evidence_errors,
                      "alternative_category": alternative,
                      "needs_review": review, "status": normalized["review_status"]}
    if set(seen) != set(expected):
        raise ValueError("Missing results")
    return [seen[k[1]] for k in keys]


LOG_FIELDS = ["batch_id", "arm", "attempt", "status", "error", "raw_response", "prompt_hash"]
PRED_FIELDS = ["dataset_id", "node_id", "field_name", "l1_code", "l2_code", "confidence",
               "reasoning", "supporting_evidence", "alternative_category", "needs_review", "status",
               "evidence_validation", "evidence_normalizations", "evidence_errors"]
REVIEW_FIELDS = ["dataset_id", "dataset_name", "dataset_description", "field_name", "data_type",
                 "example_values", "schema_context", "baseline_l1", "baseline_l2",
                 "enhanced_l1", "enhanced_l2", "human_reference_l1", "human_reference_l2",
                 "review_notes", "selection_reason"]


def append_log(path, row):
    exists = path.exists() and path.stat().st_size > 0
    with path.open("a", encoding="utf-8" if exists else "utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=LOG_FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def import_previous_baseline(folder, plan, l1, l2):
    """Carry prior spend and reuse only identical, validated Baseline requests."""
    marker = folder / "prior_cost.json"
    if marker.exists():
        return
    old_plan = {b["batch_id"]: b for b in read_json(PREVIOUS_RUN / "request_plan.json")}
    old_ledger = read_json(PREVIOUS_RUN / "usage_ledger.json")
    old_log = read_csv(PREVIOUS_RUN / "request_log.csv")
    transferred = []
    for batch in plan:
        bid = batch["batch_id"]
        if batch["arm"] != "baseline":
            continue
        checkpoint = PREVIOUS_RUN / "checkpoints" / (bid + ".json")
        if not checkpoint.exists():
            continue
        old = old_plan.get(bid)
        if not old or old["keys"] != [list(k) for k in batch["keys"]] or digest(old["request"]) != digest(batch["request"]):
            continue
        saved = read_json(checkpoint)
        if saved["prompt_hash"] != digest(batch["request"]):
            continue
        parse_response(saved["content"], batch, l1, l2)
        success = next((r for r in reversed(old_log) if r["batch_id"] == bid and
                        r["status"] in {"success", "reused_success"}), None)
        measured = next((r for r in reversed(old_ledger) if r["batch_id"] == bid and r["state"] == "measured"), None)
        if not success or not measured or measured.get("model") != "deepseek-flash":
            continue
        raw_rel = success["raw_response"]
        raw_dest = folder / raw_rel
        raw_dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(PREVIOUS_RUN / raw_rel, raw_dest)
        write_json(folder / "checkpoints" / (bid + ".json"), saved)
        append_log(folder / "request_log.csv", {**success, "status": "reused_success"})
        transferred.append({**measured, "reused_from": PREVIOUS_RUN.name})
    earlier_peak = read_json(PREVIOUS_RUN / "prior_cost.json")["prior_peak_usd"]
    total_peak = earlier_peak + sum(r["reserved_or_peak_usd"] for r in old_ledger)
    prior_peak = total_peak - sum(r["reserved_or_peak_usd"] for r in transferred)
    write_json(folder / "usage_ledger.json", transferred)
    write_json(marker, {"source": PREVIOUS_RUN.name, "prior_peak_usd": prior_peak,
                        "prior_total_peak_usd": total_peak,
                        "reused_batches": [r["batch_id"] for r in transferred]})


def budget_reserve(folder, batch, attempt):
    """Persist a conservative reservation before sending, including unknown outcomes."""
    path = folder / "usage_ledger.json"
    ledger = read_json(path) if path.exists() else []
    req = batch["request"]
    # UTF-8 bytes provide a conservative token bound for these text prompts.
    input_bound = len(dump(req["messages"]).encode("utf-8")) + 256
    reserve = (input_bound * FLASH_PEAK_INPUT + req["max_tokens"] * FLASH_PEAK_OUTPUT) / 1e6
    prior = read_json(folder / "prior_cost.json")["prior_peak_usd"]
    committed = prior + sum(r["reserved_or_peak_usd"] for r in ledger)
    if committed + reserve > USD_LIMIT:
        raise RuntimeError(f"Budget protection stopped requests: ${committed + reserve:.4f} > ${USD_LIMIT:.2f}")
    ledger.append({"batch_id": batch["batch_id"], "attempt": attempt, "state": "reserved",
                   "reserved_or_peak_usd": reserve, "input_bound": input_bound})
    write_json(path, ledger)
    return len(ledger) - 1


def budget_usage(folder, index, response):
    path = folder / "usage_ledger.json"
    ledger = read_json(path)
    usage = response.usage.model_dump(mode="json") if response.usage else {}
    prompt = usage.get("prompt_tokens")
    completion = usage.get("completion_tokens")
    if not isinstance(prompt, int) or not isinstance(completion, int):
        raise RuntimeError("API usage missing; reservation retained. Inspect raw response before resuming.")
    hit = usage.get("prompt_cache_hit_tokens", 0) or 0
    if not isinstance(hit, int) or not 0 <= hit <= prompt:
        hit = 0
    peak = ((prompt - hit) * FLASH_PEAK_INPUT + hit * FLASH_PEAK_HIT + completion * FLASH_PEAK_OUTPUT) / 1e6
    offpeak = peak / 2
    ledger[index].update(state="measured", usage=usage, model=response.model,
                         finish_reasons=[c.finish_reason for c in response.choices],
                         peak_usd=peak, offpeak_usd=offpeak, reserved_or_peak_usd=peak)
    write_json(path, ledger)


def execute_batch(client, batch, folder, l1, l2):
    bid = batch["batch_id"]
    prompt_hash = digest(batch["request"])
    checkpoint = folder / "checkpoints" / (bid + ".json")
    if checkpoint.exists():
        saved = read_json(checkpoint)
        if saved["prompt_hash"] != prompt_hash:
            raise ValueError(f"Checkpoint hash mismatch: {bid}")
        return parse_response(saved["content"], batch, l1, l2)
    log = folder / "request_log.csv"
    raw_dir = folder / "raw_responses"
    raw_dir.mkdir(parents=True, exist_ok=True)
    previous = [int(r["attempt"]) for r in read_csv(log) if r["batch_id"] == bid] if log.exists() else []
    offset = max(previous, default=0)
    for local_attempt in range(1, MAX_ATTEMPTS + 1):
        attempt = offset + local_attempt
        # Preserve previous attempts across restarts without overwriting raw files.
        index = 1
        while (raw_dir / f"{bid}_{index}.json").exists():
            index += 1
        raw_path = raw_dir / f"{bid}_{index}.json"
        entry = {"batch_id": bid, "arm": batch["arm"], "attempt": attempt,
                 "status": "", "error": "", "raw_response": "", "prompt_hash": prompt_hash}
        reservation = budget_reserve(folder, batch, attempt)
        try:
            response = client.chat.completions.create(**batch["request"])
        except Exception as exc:
            entry.update(status="request_failed", error=type(exc).__name__)
            http_response = getattr(exc, "response", None)
            if http_response is not None:
                write_json(raw_path, {"status_code": http_response.status_code, "body": http_response.text})
                entry["raw_response"] = str(raw_path.relative_to(folder))
            append_log(log, entry)
            if getattr(exc, "status_code", None) in {400, 401, 403, 404, 422}:
                raise RuntimeError("Non-retryable API error; inspect request_log.csv before resuming") from exc
            if local_attempt < MAX_ATTEMPTS:
                time.sleep(2 ** (local_attempt - 1))
            continue
        # Local I/O failures must stop execution rather than trigger another paid call.
        write_json(raw_path, response.model_dump(mode="json"))
        entry["raw_response"] = str(raw_path.relative_to(folder))
        budget_usage(folder, reservation, response)
        content = response.choices[0].message.content or "" if response.choices else ""
        try:
            if not response.choices or response.choices[0].finish_reason != "stop":
                raise ValueError("Incomplete response or output truncation")
            predictions = parse_response(content, batch, l1, l2)
        except (ValueError, TypeError, KeyError) as exc:
            entry.update(status="parse_failed", error=str(exc))
            append_log(log, entry)
            if local_attempt < MAX_ATTEMPTS:
                time.sleep(2 ** (local_attempt - 1))
            continue
        write_json(checkpoint, {"prompt_hash": prompt_hash, "content": content})
        entry["status"] = "success"
        append_log(log, entry)
        return predictions
    return []


def estimate(plan, input_rate, output_rate):
    """Approximation without a tokenizer; assumes uncached inputs and full output caps."""
    counts = {}
    for arm in ("baseline", "enhanced"):
        requests = [p["request"] for p in plan if p["arm"] == arm]
        # UTF-8 bytes / 3 is a planning heuristic, including message framing.
        input_tokens = sum(math.ceil(len(dump(r["messages"]).encode("utf-8")) / 3) + 12 for r in requests)
        output_tokens = sum(r["max_tokens"] for r in requests)
        counts[arm] = {"requests": len(requests), "input_tokens_estimate": input_tokens,
                       "output_tokens_cap": output_tokens,
                       "cost_usd_estimate": round((input_tokens * input_rate + output_tokens * output_rate) / 1e6, 4)}
    return counts


def pilot_batches(plan):
    pairs = list(zip(plan[::2], plan[1::2]))
    # Larger batches exercise the response schema and output limit more thoroughly.
    pairs.sort(key=lambda pair: (-len(pair[0]["keys"]), pair[0]["batch_id"]))
    return [batch for pair in pairs[:2] for batch in pair]


def run_pilot(client, plan, folder, l1, l2, fingerprint):
    chosen = pilot_batches(plan)
    if len({b["keys"][0][0] for b in chosen}) != 2:
        raise ValueError("Pilot requires two distinct datasets")
    checks = []
    for batch in chosen:
        rows = execute_batch(client, batch, folder, l1, l2)
        if len(rows) != len(batch["keys"]):
            raise RuntimeError("Pilot failed validation; full experiment stopped")
        if any(not r["reasoning"].strip() for r in rows):
            raise RuntimeError("Pilot returned empty reasoning")
        checks.append({"batch_id": batch["batch_id"], "arm": batch["arm"], "fields": len(rows),
                       "valid_labels": sum(bool(r["l1_code"]) for r in rows),
                       "invalid_evidence": sum(r.get("evidence_validation") == "invalid" for r in rows),
                       "normalizations": sum(len(r.get("evidence_normalizations", [])) for r in rows)})
    ledger = read_json(folder / "usage_ledger.json")
    ids = {b["batch_id"] for b in chosen}
    measured = [r for r in ledger if r["batch_id"] in ids and r["state"] == "measured"]
    actual = sum(r["usage"]["prompt_tokens"] for r in measured)
    estimate_input = sum(math.ceil(len(dump(b["request"]["messages"]).encode("utf-8")) / 3) + 12
                         for b in chosen)
    report = {"passed": True, "fingerprint": fingerprint, "checks": checks,
              "prompt_tokens_actual": actual, "prompt_tokens_estimate": estimate_input,
              "completion_tokens_actual": sum(r["usage"]["completion_tokens"] for r in measured),
              "prompt_actual_to_estimate": actual / estimate_input,
              "peak_cost_usd": sum(r["peak_usd"] for r in measured)}
    if actual > estimate_input * 2 or actual < estimate_input * 0.4:
        report["passed"] = False
        write_json(folder / "pilot_report.json", report)
        raise RuntimeError("Pilot token usage deviates substantially from estimate")
    write_json(folder / "pilot_report.json", report)
    print(json.dumps(report, indent=2))


def review_rows(sample, preview, predictions):
    by_arm = {arm: {field_key(r): r for r in predictions[arm]} for arm in ("baseline", "enhanced")}
    ranked = []
    for s in sample:
        key = field_key(s)
        b, e = by_arm["baseline"].get(key, {}), by_arm["enhanced"].get(key, {})
        ds = preview[key[0]]
        f = next(f for f in ds["fields"] if f["field_name"] == key[2])
        disagree = bool(b and e and (b["l1_code"], b["l2_code"]) != (e["l1_code"], e["l2_code"]))
        weak = bool(e and e["confidence"] >= 0.8 and not e["supporting_evidence"])
        review = bool(e and (e["needs_review"] or e["alternative_category"]))
        equal = bool(b and e and not disagree)
        reason = ("prediction disagreement" if disagree else "high confidence without evidence" if weak else
                  "review or alternative" if review else
                  "agreement control" if equal else "planned sample: " + s["stratum"])
        priority = (0 if disagree else 1 if weak else 2 if review else
                    {"BOUNDARY": 3, "HOMONYM": 4, "REVIEW": 5, "UNLABELED": 5, "CONTROL": 6}.get(s["stratum"], 7))
        row = {"dataset_id": key[0], "dataset_name": ds.get("dataset_name"),
               "dataset_description": ds.get("dataset_description"), "field_name": key[2],
               "data_type": f["data_type"], "example_values": dump(f["example_values"]),
               "schema_context": dump(ds["schema_context"]),
               "baseline_l1": b.get("l1_code", ""), "baseline_l2": b.get("l2_code", ""),
               "enhanced_l1": e.get("l1_code", ""), "enhanced_l2": e.get("l2_code", ""),
               "human_reference_l1": "", "human_reference_l2": "", "review_notes": "", "selection_reason": reason}
        ranked.append((priority, digest(key), equal and not weak, row))
    ranked.sort(key=lambda x: (x[0], x[1]))
    # Reserve up to five agreement controls after actual predictions exist.
    controls = [r for r in ranked if r[2]][:5]
    if not any(predictions.values()):
        control_hashes = {digest(field_key(s)) for s in sample if s["stratum"] == "CONTROL"}
        controls = [r for r in ranked if r[1] in control_hashes][:5]
    control_keys = {r[1] for r in controls}
    chosen = [r for r in ranked if r[1] not in control_keys][:40 - len(controls)] + controls
    return [r[3] for r in chosen]


def publish(folder, sample, preview, predictions, create_review=True):
    for arm in ("baseline", "enhanced"):
        rows = [{**r, "supporting_evidence": dump(r["supporting_evidence"]),
                 "alternative_category": dump(r["alternative_category"]),
                 "evidence_normalizations": dump(r.get("evidence_normalizations", [])),
                 "evidence_errors": dump(r.get("evidence_errors", []))}
                for r in predictions[arm]]
        write_csv(folder / (arm + "_predictions.csv"), PRED_FIELDS, rows)
    indexed = {arm: {field_key(r): r for r in predictions[arm]} for arm in predictions}
    comparisons = []
    for s in sample:
        key = field_key(s)
        b, e = (indexed[arm].get(key, {}) for arm in ("baseline", "enhanced"))
        comparisons.append({"dataset_id": key[0], "node_id": key[1], "field_name": key[2],
                            "baseline_l1": b.get("l1_code", ""), "baseline_l2": b.get("l2_code", ""),
                            "enhanced_l1": e.get("l1_code", ""), "enhanced_l2": e.get("l2_code", ""),
                            "agreement": ("yes" if (b["l1_code"], b["l2_code"]) ==
                                          (e["l1_code"], e["l2_code"]) else "no") if b and e else ""})
    write_csv(folder / "prediction_comparison.csv",
              ["dataset_id", "node_id", "field_name", "baseline_l1", "baseline_l2",
               "enhanced_l1", "enhanced_l2", "agreement"], comparisons)
    review_path = folder / "human_review_template.csv"
    # Never overwrite a sheet that may already contain human work.
    if create_review and not review_path.exists():
        write_csv(review_path, REVIEW_FIELDS, review_rows(sample, preview, predictions))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Offline validation (default)")
    mode.add_argument("--execute", action="store_true", help="Authorize paid DeepSeek requests")
    parser.add_argument("--pilot", action="store_true", help="With --execute, run only the two-dataset pilot")
    parser.add_argument("--model", default=original.MODEL_NAME,
                        help="Model for both arms; default is the production annotator model")
    parser.add_argument("--input-usd-per-million", type=float, default=0.30,
                        help="Uncached input planning rate, USD per million tokens")
    parser.add_argument("--output-usd-per-million", type=float, default=1.20,
                        help="Output planning rate, USD per million tokens")
    args = parser.parse_args()
    if args.pilot and not args.execute:
        parser.error("--pilot requires --execute")
    if args.execute and args.model != "deepseek-flash":
        parser.error("Paid execution requires deepseek-flash for the configured price guard")
    rates = (args.input_usd_per_million, args.output_usd_per_million)
    if any(not math.isfinite(x) or x < 0 for x in rates):
        parser.error("Rates must be finite and nonnegative")
    if not args.model.strip():
        parser.error("Model must not be empty")
    plan, fingerprint, hashes, sample, preview, l1, l2 = build_plan(args.model)
    estimates = estimate(plan, *rates)
    if args.execute:
        bound = sum(((len(dump(p["request"]["messages"]).encode("utf-8")) + 256) * FLASH_PEAK_INPUT
                     + p["request"]["max_tokens"] * FLASH_PEAK_OUTPUT) / 1e6 for p in plan)
        if bound > USD_LIMIT:
            raise RuntimeError(f"Full-plan conservative cost ${bound:.4f} exceeds ${USD_LIMIT:.2f}")
    folder = OUTPUT / (("run_" if args.execute else "dry_run_") + fingerprint[:12])
    folder.mkdir(parents=True, exist_ok=True)
    manifest = {"version": VERSION, "fingerprint": fingerprint, "source_sha256": hashes,
                "model": args.model, "temperature": 0, "max_tokens": 3000,
                "thinking": "disabled", "budget_usd": USD_LIMIT,
                "batch_size": original.LLM_BATCH_SIZE, "rates_usd_per_million": rates,
                "estimates": estimates,
                "estimate_method": "UTF-8 message bytes / 3 plus framing; uncached input, full max_tokens output cap; no retries."}
    manifest_path = folder / "run_manifest.json"
    if manifest_path.exists() and read_json(manifest_path)["fingerprint"] != fingerprint:
        raise ValueError("Output directory fingerprint collision")
    write_json(manifest_path, manifest)
    write_json(folder / "request_plan.json", plan)
    predictions = {"baseline": [], "enhanced": []}
    if args.execute:
        import_previous_baseline(folder, plan, l1, l2)
        prior = read_json(folder / "prior_cost.json")["prior_peak_usd"]
        if bound + prior > USD_LIMIT:
            raise RuntimeError("Full-plan estimate including previous spend exceeds budget")
        # No client is constructed in dry-run. Disable SDK retries so attempts are logged here.
        client = original.llm_client().with_options(max_retries=0)
        if args.pilot:
            run_pilot(client, plan, folder, l1, l2, fingerprint)
            return
        gate = folder / "pilot_report.json"
        if not gate.exists() or not read_json(gate).get("passed") or read_json(gate)["fingerprint"] != fingerprint:
            raise RuntimeError("A passing pilot for this exact configuration is required")
        for batch in plan:
            predictions[batch["arm"]].extend(execute_batch(client, batch, folder, l1, l2))
        complete = all(len(p) == len(sample) for p in predictions.values())
        publish(folder, sample, preview, predictions, create_review=complete)
    else:
        publish(folder, sample, preview, predictions)
    log = folder / "request_log.csv"
    if not log.exists():
        write_csv(log, LOG_FIELDS, [])
    lines = ["# Paired prompt experiment", "",
             f"- Mode: {'execute' if args.execute else 'dry-run (no API calls)'}",
             f"- Input fingerprint: `{fingerprint}`",
             f"- Model: `{args.model}`; temperature 0; max output 3000.",
             f"- Fields: {len(sample)}; datasets: {len({s['dataset_id'] for s in sample})}.",
             "- Rates are configurable planning assumptions, not a billing quote.",
             "- Input uses UTF-8 bytes / 3 plus framing. Output assumes the full cap per request. "
             "Actual usage, caching, pricing and retries may differ.", ""]
    for arm, stats in estimates.items():
        lines.append(f"- {arm}: {stats['requests']} planned requests, "
                     f"~{stats['input_tokens_estimate']:,} input tokens, "
                     f"{stats['output_tokens_cap']:,} output-token cap, "
                     f"${stats['cost_usd_estimate']:.4f} estimated.")
        if args.execute:
            lines.append(f"  Validated predictions: {len(predictions[arm])}/{len(sample)}.")
    lines += ["", "Resume with the same command and unchanged inputs. Successful batches are "
              "loaded from hash-checked checkpoints; failed batches are retried on a later run.",
              "Human references are intentionally blank. Review selection is updated from predictions "
              "when a new run sheet is created. Existing review sheets are preserved."]
    if args.execute and any(len(p) != len(sample) for p in predictions.values()):
        lines.append("Some batches failed. Inspect request_log.csv and rerun to retry incomplete batches.")
    (folder / "experiment_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"mode": "execute" if args.execute else "dry-run", "output": str(folder),
                      "fields": len(sample), "estimates": estimates}, indent=2))
    if args.execute and any(len(p) != len(sample) for p in predictions.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
