"""Summarize a completed run locally and prepare paired human-review sheets."""
import argparse
import csv
import hashlib
import json
import statistics
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "output"
FOCUS = {"L02", "L03", "L04", "L05", "L06", "L07", "L08", "L12", "L14", "L16", "L17"}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_csv(path, columns, rows, preserve=False):
    if preserve and path.exists():
        return
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def key(row):
    return row["dataset_id"], row["node_id"], row["field_name"]


def stable(row):
    return hashlib.sha256(json.dumps(key(row)).encode()).hexdigest()


def label(row, level):
    return row[level + "_code"] or "UNLABELED"


def history(run):
    """Read each prior run once, excluding copied Baseline usage."""
    seen, entries, statuses = set(), [], Counter()
    while run not in seen:
        seen.add(run)
        entries.extend(r for r in read_json(run / "usage_ledger.json") if not r.get("reused_from"))
        statuses.update(r["status"] for r in read_csv(run / "request_log.csv") if r["status"] != "reused_success")
        prior = run / "prior_cost.json"
        if not prior.exists():
            return entries, statuses
        run = OUTPUT / read_json(prior)["source"]
    raise ValueError("Cycle in prior run history")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    if run.parent != OUTPUT.resolve():
        parser.error("Run must be inside the experiment output directory")
    arms = {a: read_csv(run / (a + "_predictions.csv")) for a in ("baseline", "enhanced")}
    indexes = {a: {key(r): r for r in rows} for a, rows in arms.items()}
    if any(len(rows) != 120 or len(indexes[a]) != 120 for a, rows in arms.items()):
        raise ValueError("Both arms must contain 120 unique core predictions")
    if set(indexes["baseline"]) != set(indexes["enhanced"]):
        raise ValueError("Unpaired predictions")
    preview = {d["dataset_id"]: d for d in read_json(HERE.parent / "annotation_input_enhanced_preview.json")["datasets"]}
    sample = {key(r): r for r in read_csv(HERE / "experiment_sample_manifest.csv")}
    pairs = [(indexes["baseline"][k], indexes["enhanced"][k]) for k in indexes["baseline"]]
    transitions = {}
    for level in ("l1", "l2"):
        counts = Counter((label(b, level), label(e, level)) for b, e in pairs)
        transitions[level] = counts
        rows = [{"baseline": b, "enhanced": e, "count": n} for (b, e), n in sorted(counts.items())]
        write_csv(run / (level + "_transitions.csv"), ["baseline", "enhanced", "count"], rows)
    distribution = []
    for level in ("l1", "l2"):
        b = Counter(label(r, level) for r in arms["baseline"])
        e = Counter(label(r, level) for r in arms["enhanced"])
        codes = sorted(set(b) | set(e) | ({f"L{i:02d}" for i in range(1, 18)} if level == "l1" else set()))
        distribution.extend({"level": level, "code": c, "baseline": b[c], "enhanced": e[c]} for c in codes)
    write_csv(run / "class_distribution.csv", ["level", "code", "baseline", "enhanced"], distribution)
    candidates = []
    for b, e in pairs:
        k = key(b)
        ds = preview[k[0]]
        field = next(f for f in ds["fields"] if f["field_name"] == k[2])
        different = (label(b, "l1"), label(b, "l2")) != (label(e, "l1"), label(e, "l2"))
        difficult = (e["needs_review"].lower() == "true" or e.get("evidence_validation") == "invalid"
                     or e.get("alternative_category") not in ("", "null")
                     or sample[k]["stratum"] in {"BOUNDARY", "HOMONYM"})
        context = {"dataset_id": k[0], "node_id": k[1], "dataset_name": ds.get("dataset_name"),
                   "dataset_description": ds.get("dataset_description"), "field_name": k[2],
                   "data_type": field["data_type"], "example_values": json.dumps(field["example_values"], ensure_ascii=False),
                   "schema_context": json.dumps(ds["schema_context"], ensure_ascii=False),
                   "human_reference_l1": "", "human_reference_l2": "", "review_notes": ""}
        comparison = {**context, "baseline_l1": b["l1_code"], "baseline_l2": b["l2_code"],
                      "enhanced_l1": e["l1_code"], "enhanced_l2": e["l2_code"]}
        candidates.append((different, difficult, stable(b), context, comparison))
    candidates.sort(key=lambda x: x[2])
    selected, used = [], set()
    for predicate, limit in ((lambda x: x[0], 20), (lambda x: x[1], 10), (lambda x: not x[0], 10)):
        taken = 0
        for item in candidates:
            if item[2] not in used and predicate(item) and taken < limit:
                selected.append(item)
                used.add(item[2])
                taken += 1
    for item in candidates:
        if len(selected) == 40:
            break
        if item[2] not in used:
            selected.append(item)
            used.add(item[2])
    selected.sort(key=lambda x: x[2])
    blind_cols = ["dataset_id", "node_id", "dataset_name", "dataset_description", "field_name", "data_type",
                  "example_values", "schema_context", "human_reference_l1", "human_reference_l2", "review_notes"]
    write_csv(run / "human_review_blind.csv", blind_cols, [x[3] for x in selected], preserve=True)
    write_csv(run / "human_review_comparison.csv", blind_cols + ["baseline_l1", "baseline_l2", "enhanced_l1", "enhanced_l2"],
              [x[4] for x in selected], preserve=True)
    lines = ["# Semantic annotation comparison", "", "Core predictions: 120 per arm. Changes do not establish accuracy.", ""]
    for level in ("l1", "l2"):
        same = sum(n for (b, e), n in transitions[level].items() if b == e)
        lines.append(f"- {level.upper()} agreement: {same}; disagreement: {120-same}. Includes matching abstentions.")
    for arm, rows in arms.items():
        conf = [float(r["confidence"]) for r in rows]
        bins = [sum(v < 0.45 for v in conf), sum(0.45 <= v < 0.8 for v in conf), sum(v >= 0.8 for v in conf)]
        missing = sum(not r["l1_code"] for r in rows)
        lines.append(f"- {arm}: assigned {120-missing}, unlabeled {missing}; confidence mean {statistics.mean(conf):.3f}, "
                     f"median {statistics.median(conf):.3f}; bins <0.45 / 0.45–<0.8 / >=0.8: {bins}.")
    invalid = sum(r.get("evidence_validation") == "invalid" for r in arms["enhanced"])
    normalized = sum(bool(json.loads(r.get("evidence_normalizations") or "[]")) for r in arms["enhanced"])
    lines += [f"- Enhanced invalid evidence fields: {invalid}; fields with normalized evidence: {normalized}.",
              "", "## Focus categories", "", "| L1 | Baseline | Enhanced |", "|---|---:|---:|"]
    for row in distribution:
        if row["level"] == "l1" and row["code"] in FOCUS:
            lines.append(f"| {row['code']} | {row['baseline']} | {row['enhanced']} |")
    lines += ["", "Focus transitions are listed below. Full L1/L2 transitions and distributions are in CSV files.", ""]
    lines.extend(f"- {b} -> {e}: {n}" for (b, e), n in sorted(transitions["l1"].items())
                 if b != e and (b in FOCUS or e in FOCUS))
    ledger = read_json(run / "usage_ledger.json")
    own = [r for r in ledger if not r.get("reused_from")]
    measured = [r for r in own if r["state"] == "measured"]
    prior = read_json(run / "prior_cost.json")["prior_peak_usd"]
    peak = prior + sum(r["reserved_or_peak_usd"] for r in ledger)
    all_entries, statuses = history(run)
    all_measured = [r for r in all_entries if r["state"] == "measured"]
    lines += ["", "## Requests and cost", "",
              f"- New measured API requests: {len(measured)}; input tokens: {sum(r['usage']['prompt_tokens'] for r in measured):,}; "
              f"output tokens: {sum(r['usage']['completion_tokens'] for r in measured):,}.",
              f"- Cumulative peak-rate cost including earlier pilots and outstanding reservations: USD {peak:.6f}.",
              f"- Current log statuses: {dict(Counter(r['status'] for r in read_csv(run / 'request_log.csv')))}.",
              f"- All actual requests including earlier pilots: {len(all_entries)}; statuses: {dict(statuses)}.",
              f"- Cumulative measured input tokens: {sum(r['usage']['prompt_tokens'] for r in all_measured):,}; "
              f"output tokens: {sum(r['usage']['completion_tokens'] for r in all_measured):,}.",
              f"- Cumulative off-peak-rate estimate: USD {sum(r['offpeak_usd'] for r in all_measured):.6f}.",
              "- Costs are usage-based estimates. Check usage_ledger.json and prior_cost.json for accounting.",
              "", "Human reference labels are blank. Use the blind sheet first. Agreement and confidence do not measure accuracy."]
    (run / "comparison_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(run / "comparison_report.md")


if __name__ == "__main__":
    main()
