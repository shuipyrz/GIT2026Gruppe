"""Collect a bounded, independent Sachsen training-data supplement."""
from __future__ import annotations

import csv
import argparse
import difflib
import hashlib
import io
import json
import re
import shutil
import tempfile
import time
import unicodedata
import warnings
import zipfile
from collections import Counter
from pathlib import Path

import requests

from machine_learning.dataset_discovery import filter_candidates as discovery
from machine_learning.dataset_discovery import validate_samples as validation
from machine_learning.dataset_filtering import filter_datasets as quality

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "output" / "targeted_collection_v1"
CATALOG = discovery.DEFAULT_INPUT
SELECTED = ROOT / "machine_learning/dataset_filtering/output/revised/selected_data/selected_dataset_manifest.csv"
EXCLUDED = ROOT / "machine_learning/dataset_filtering/output/revised/excluded_dataset_list.csv"
OLD_MANIFEST = ROOT / "machine_learning/dataset_discovery/output/dataset_manifest.csv"
TARGET = 100
MAX_ATTEMPTS = 750
FORMATS = ("GeoJSON", "GPKG", "SHP", "WFS", "CSV")

# Search terms identify dataset themes only. They are never field labels.
TERMS = {
    "L07": ("wirtschaft", "beschaeftigung", "arbeitsmarkt", "arbeitslos", "einkommen", "unternehmen",
            "gewerbe", "handel", "sozialstatistik", "soziale lage", "wirtschaftsleistung",
            "economy", "economic", "employment", "income", "business", "social statistics"),
    "L14": ("fernerkundung", "satellit", "sentinel", "landsat", "ndvi", "ndwi", "evi",
            "spektral", "luftbild", "orthophoto", "orthofoto", "remote sensing", "spectral",
            "satellite", "vegetation index"),
    "L03": ("landnutzung", "landbedeckung", "flaechennutzung", "landwirtschaft", "ackerland",
            "wald", "forst", "bodennutzung", "vegetationsbedeckung", "land use", "land cover",
            "agriculture", "forest cover"),
    "L04": ("gebaeude", "wohngebaeude", "bauwerk", "baujahr", "baumaterial", "gebaeudehoehe",
            "building", "built environment", "construction material"),
    "L06": ("bevoelkerung", "einwohner", "demografie", "demographie", "altersstruktur",
            "haushalt", "geburten", "bevoelkerungsentwicklung", "population", "demographic", "household"),
    "L05": ("verkehrszaehlung", "verkehrsaufkommen", "verkehrsfluss", "verkehrsbelastung",
            "strassennetz", "strassenverkehr", "nahverkehr", "haltestelle", "radverkehr",
            "verkehr", "transport", "traffic", "mobility", "public transit", "road network"),
    "L12": ("temperatur", "niederschlag", "windgeschwindigkeit", "windrichtung", "solarstrahlung",
            "sonnenscheindauer", "klima", "wetter", "meteorologie", "temperature", "precipitation",
            "wind speed", "solar radiation", "climate", "meteorology"),
}
REGIONAL = ("landkreis", "kreise", "kreisfreie", "gemeinde", "gemeinden", "stadtbezirk",
            "ortsteil", "statistische gebiete", "ags", "gemeindeschluessel", "district", "municipality")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        return list(reader.fieldnames or []), list(reader)


def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    for attempt in range(8):
        try:
            tmp.replace(path)
            break
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(0.5 * (attempt + 1))


def norm(text):
    text = str(text or "").casefold().replace("ä", "ae").replace("ö", "oe").replace("ü", "ue")
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))


def hits(text, terms):
    text = norm(text)
    return [t for t in terms if re.search(r"(?<![a-z0-9])" + re.escape(norm(t)), text)]


def topics(row):
    title = row.get("title", "")
    keywords = " ".join(map(str, discovery.parse_json_list(row.get("keywords", ""))))
    description = row.get("description", "")
    scores = {}
    for code, terms in TERMS.items():
        score = 4 * len(hits(title, terms)) + 2 * len(hits(keywords, terms)) + len(hits(description, terms))
        if score:
            scores[code] = score
    return scores


def resource_urls(row):
    urls = set()
    for dist in discovery.parse_json_list(row.get("distributions", "")):
        if isinstance(dist, dict):
            url = validation.source_url(dist)
            if url:
                # Preserve layer-identifying query parameters.
                from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
                p = urlsplit(url)
                query = sorted((k.lower(), v) for k, v in parse_qsl(p.query, keep_blank_values=True)
                               if k.lower() not in {"outputformat", "format_options"})
                urls.add(urlunsplit((p.scheme.lower(), p.netloc.lower(), p.path.rstrip("/"), urlencode(query), "")))
    return urls


def title_key(title):
    return discovery.normalize_title(norm(title))


def series_match(row, known):
    title = title_key(row.get("title", ""))
    if not title:
        return False
    publisher = norm(row.get("publisher"))
    for other_title, other_pub in known:
        if title == other_title:
            return True
        if publisher and publisher == other_pub and abs(len(title) - len(other_title)) <= max(3, len(title) // 8):
            if difflib.SequenceMatcher(None, title, other_title).ratio() >= 0.90:
                return True
    return False


def content_fingerprint(path):
    """Order-independent sample of the first 1,000 attribute rows."""
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        columns = sorted(reader.fieldnames or [])
        rows = []
        for i, row in enumerate(reader):
            if i == 1000:
                break
            data = [str(row.get(c) or "").strip() for c in columns]
            rows.append(hashlib.sha256(json.dumps(data, ensure_ascii=False).encode()).hexdigest())
    return hashlib.sha256(json.dumps([columns, sorted(rows)], ensure_ascii=False).encode()).hexdigest()


def available_formats(row):
    result = []
    for fmt in FORMATS:
        if not validation.distributions_for(row, fmt):
            continue
        if fmt == "CSV":
            text = " ".join((row.get("title", ""), row.get("description", ""), row.get("keywords", "")))
            if not (hits(text, discovery.GEOGRAPHIC_TERMS) or hits(text, REGIONAL)):
                continue
        result.append(fmt)
    return result


def read_tabular_download(payload, source_format):
    """Keep the existing spatial reader; handle common CSV delimiters and record JSON."""
    if source_format != "CSV":
        return ORIGINAL_READER(payload, source_format)
    if zipfile.is_zipfile(io.BytesIO(payload)):
        with tempfile.TemporaryDirectory(prefix="sachsen_csv_") as temporary:
            files = validation.safe_extract_zip(payload, Path(temporary))
            choices = sorted((p for p in files if p.suffix.lower() == ".csv"), key=lambda p: str(p))
            if not choices:
                raise ValueError("ZIP contains no CSV")
            return read_tabular_download(choices[0].read_bytes(), "CSV")
    try:
        text = payload.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = payload.decode("cp1252")
    start = text.lstrip()
    if start.startswith("<"):
        raise ValueError("Resource returned HTML/XML instead of CSV")
    if start.startswith("["):
        data = json.loads(text)
        if not isinstance(data, list) or not all(isinstance(x, dict) for x in data):
            raise ValueError("JSON resource is not a table of records")
        if any(isinstance(v, (dict, list)) for x in data for v in x.values()):
            raise ValueError("Nested JSON records are not a flat attribute table")
        return validation.pd.DataFrame(data[:100_000])
    try:
        delimiter = csv.Sniffer().sniff(text[:8192], delimiters=",;\t|").delimiter
    except csv.Error:
        delimiter = ","
    return validation.pd.read_csv(io.StringIO(text), sep=delimiter, nrows=100_000, low_memory=False)


ORIGINAL_READER = validation.read_downloaded


def unsafe_conversion_warning(message):
    text = str(message)
    if "parsed incompletely" not in text:
        return False
    match = re.search(r"Value '([^']*)'.*parsed incompletely to integer (-?[0-9]+)", text)
    return not match or match.group(1).strip() != match.group(2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true", help="Continue the existing targeted collection")
    args = parser.parse_args()
    if OUT.exists() and not args.resume:
        raise SystemExit(f"Output already exists; use --resume to continue: {OUT}")
    if args.resume and not (OUT / "summary.json").is_file():
        raise SystemExit("A completed collection summary is required to resume")
    _, catalog = read_csv(CATALOG)
    manifest_fields, old_manifest = read_csv(OLD_MANIFEST)
    _, selected = read_csv(SELECTED)
    _, excluded = read_csv(EXCLUDED)
    excluded_ids = {r["dataset_id"].strip() for r in selected + excluded}
    old_meta = {r["dataset_id"]: r for r in catalog if r["dataset_id"] in excluded_ids}
    known_titles = [(title_key(r.get("title") or r.get("dataset_name", "")), norm(r.get("publisher")))
                    for r in old_meta.values()]
    known_urls = set().union(*(resource_urls(r) for r in old_meta.values())) if old_meta else set()
    fingerprints = set()
    for row in old_manifest:
        if row["dataset_id"] in excluded_ids and row.get("file_path"):
            path = ROOT / row["file_path"].replace("\\", "/")
            if path.is_file():
                fingerprints.add(content_fingerprint(path))

    pools = {code: [] for code in TERMS}
    seen_ids = set()
    for row in catalog:
        did = row["dataset_id"].strip()
        if did in excluded_ids or did in seen_ids:
            continue
        seen_ids.add(did)
        scores = topics(row)
        if not scores:
            continue
        formats = available_formats(row)
        if not formats or resource_urls(row) & known_urls or series_match(row, known_titles):
            continue
        primary = max(scores, key=lambda k: (scores[k], -list(TERMS).index(k)))
        # Strong title matches and preferred formats rank first within each topic.
        score = scores[primary] * 10 + (len(FORMATS) - FORMATS.index(formats[0]))
        pools[primary].append((score, row, scores, formats))
    for pool in pools.values():
        pool.sort(key=lambda x: (-x[0], x[1].get("title", "").casefold(), x[1]["dataset_id"]))
    candidates = []
    # Interleave themes so a large catalog topic cannot consume the whole budget.
    for i in range(max(map(len, pools.values()), default=0)):
        for code, pool in pools.items():
            if i < len(pool):
                score, row, scores, formats = pool[i]
                candidates.append((code, score, row, scores, formats))

    OUT.mkdir(parents=True, exist_ok=True)
    data_dir = OUT / "data"
    data_dir.mkdir(exist_ok=True)
    candidate_fields = list(catalog[0]) + ["target_primary", "target_topics", "target_score", "usable_formats"]
    if not args.resume:
        write_csv(OUT / "candidates.csv", candidate_fields, [
            {**row, "target_primary": code, "target_topics": "|".join(scores),
             "target_score": score, "usable_formats": "|".join(formats)}
            for code, score, row, scores, formats in candidates])

    reports, accepted, accepted_meta = [], [], []
    attempts = 0
    attempted_ids = set()
    if args.resume:
        _, reports = read_csv(OUT / "validation_report.csv")
        _, accepted = read_csv(OUT / "selected_dataset_manifest.csv")
        _, accepted_meta = read_csv(OUT / "selected_topics.csv")
        catalog_by_id = {r["dataset_id"]: r for r in catalog}
        history = OUT / "validation_report_initial.csv"
        if not history.exists():
            shutil.copyfile(OUT / "validation_report.csv", history)
        attempted_ids = {r["dataset_id"] for r in reports if r["decision"] not in {"Duplicate", "Unavailable"}}
        attempts = len(attempted_ids)
        # Retry only tabular parser failures whose resources were not GenOnline pages.
        retry_ids = {r["dataset_id"] for r in reports
                     if r["decision"] == "Failed" and r["source_format"] == "CSV"
                     and r["reason"].startswith(("EmptyDataError", "ParserError"))
                     and not any("genonline/online" in u.lower()
                                 for u in resource_urls(catalog_by_id[r["dataset_id"]]))}
        reports = [r for r in reports if r["dataset_id"] not in retry_ids]
        for entry in accepted:
            row = catalog_by_id[entry["dataset_id"]]
            known_titles.append((title_key(row["title"]), norm(row.get("publisher"))))
            known_urls.update(resource_urls(row))
            fingerprints.add(content_fingerprint(ROOT / entry["file_path"]))
    processed = {r["dataset_id"] for r in reports}
    report_fields = ["dataset_id", "title", "target_primary", "target_topics", "source_format",
                     "download_status", "read_status", "decision", "reason", "row_count",
                     "total_column_count", "valid_column_count", "high_missing_column_ratio"]
    def save():
        write_csv(OUT / "validation_report.csv", report_fields, reports)
        write_csv(OUT / "selected_dataset_manifest.csv", manifest_fields, accepted)
        write_csv(OUT / "selected_topics.csv", ["dataset_id", "dataset_name", "target_primary", "target_topics"],
                  accepted_meta)

    validation.DATA_DIR = OUT / ".validation_tmp"
    validation.read_downloaded = read_tabular_download
    with requests.Session() as session:
        session.headers.update({"User-Agent": "SachsenTargetedCollection/1.0",
                                "Accept": "application/json, application/xml, text/xml, */*"})
        for code, score, row, scores, formats in candidates:
            if len(accepted) >= TARGET or attempts >= MAX_ATTEMPTS:
                break
            did = row["dataset_id"]
            if did in processed:
                continue
            report = {"dataset_id": did, "title": row["title"], "target_primary": code,
                      "target_topics": "|".join(scores), "source_format": formats[0],
                      "download_status": "Not started", "read_status": "Not started"}
            if formats == ["CSV"] and all("genonline/online" in u.lower() for u in resource_urls(row)):
                reports.append({**report, "decision": "Unavailable", "reason": "Catalog points to blocked GenOnline page"})
                continue
            if resource_urls(row) & known_urls or series_match(row, known_titles):
                reports.append({**report, "decision": "Duplicate", "reason": "Related title or resource URL"})
                continue
            if did not in attempted_ids:
                attempted_ids.add(did)
                attempts += 1
            print(f"[{attempts}/{MAX_ATTEMPTS}] {code} {did}", flush=True)
            result = None
            conversion_warnings = []
            for fmt in formats[:2]:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    result, stats = validation.validate_one(session, did, fmt, row["title"], row)
                conversion_warnings = [str(w.message) for w in caught if unsafe_conversion_warning(w.message)]
                report.update(source_format=fmt, download_status=result["download_status"],
                              read_status=result["read_status"])
                if result["read_status"] == "Success":
                    break
            safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", did).strip("._") or "dataset"
            downloaded = validation.DATA_DIR / f"{safe_id}.csv"
            if not result or result["read_status"] != "Success" or not downloaded.is_file():
                reports.append({**report, "decision": "Failed", "reason": (result or {}).get("error_message", "No readable file")})
                save()
                continue
            if conversion_warnings:
                reports.append({**report, "decision": "Quality rejected",
                                "reason": "Lossy numeric conversion: " + conversion_warnings[0][:250]})
                save()
                continue
            qc = quality.assess_dataset({"dataset_id": did, "dataset_name": row["title"], "file_path": str(downloaded)})
            report.update({k: qc[k] for k in ("row_count", "total_column_count", "valid_column_count",
                                               "high_missing_column_ratio")})
            if qc["decision"] != "通过初筛":
                reports.append({**report, "decision": "Quality rejected", "reason": qc["reasons"]})
                save()
                continue
            fp = content_fingerprint(downloaded)
            if fp in fingerprints:
                reports.append({**report, "decision": "Duplicate", "reason": "Attribute content fingerprint match"})
                save()
                continue
            target = data_dir / f"{safe_id}.csv"
            if target.exists():
                raise ValueError(f"Filename collision: {target}")
            shutil.copyfile(downloaded, target)
            fingerprints.add(fp)
            known_urls.update(resource_urls(row))
            known_titles.append((title_key(row["title"]), norm(row.get("publisher"))))
            prior = next((r for r in old_manifest if r["dataset_id"] == did), {})
            entry = {k: "" for k in manifest_fields}
            entry.update(prior)
            entry.update(dataset_id=did, source="Open Data Sachsen", source_dataset_id=did,
                         dataset_name=row["title"], publisher=row.get("publisher", ""),
                         file_path=target.relative_to(ROOT).as_posix(), file_format="CSV",
                         source_format=report["source_format"], download_status="Success",
                         validation_status="Success", annotation_status="Pending", graph_status="Pending",
                         annotation_suggested_count="0", annotation_review_count="0", annotation_confirmed_count="0",
                         validation_input_hash=validation._validation_fingerprint(row))
            accepted.append(entry)
            accepted_meta.append({"dataset_id": did, "dataset_name": row["title"], "target_primary": code,
                                  "target_topics": "|".join(scores)})
            reports.append({**report, "decision": "Accepted", "reason": "Passed existing quality thresholds"})
            save()
    save()
    summary = {"catalog_rows": len(catalog), "excluded_ids": len(excluded_ids), "candidates": len(candidates),
               "download_attempted_datasets": attempts,
               "read_success": sum(r["read_status"] == "Success" for r in reports),
               "accepted": len(accepted), "decisions": dict(Counter(r["decision"] for r in reports)),
               "primary_topics": dict(Counter(r["target_primary"] for r in accepted_meta)),
               "all_topic_matches": dict(Counter(t for r in accepted_meta for t in r["target_topics"].split("|")))}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    # Only the temporary validation copies created by this run are removed.
    if validation.DATA_DIR.exists():
        shutil.rmtree(validation.DATA_DIR)
    print(json.dumps(summary, indent=2, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
