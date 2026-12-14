"""Collect public DCAT Dataset metadata from the Sachsen Open Data API."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import time
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import requests

API_BASE = "https://register.opendata.sachsen.de"
SEARCH_URL = f"{API_BASE}/store/search"
DUMP_URL = f"{API_BASE}/all.rdf"
PAGE_SIZE = 100
TIMEOUT = (10, 60)
RETRIES = 3
FIELDS = [
    "dataset_id",
    "title",
    "description",
    "publisher",
    "keywords",
    "distributions",
    "format",
    "download_url",
    "access_url",
    "license",
    "issued",
    "modified",
]

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
LOG = logging.getLogger("dataset_discovery")


def _request_json(session: requests.Session, url: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    """GET JSON with bounded retries for transient network/server failures."""
    last_error: Exception | None = None
    for attempt in range(RETRIES):
        try:
            response = session.get(url, params=params, timeout=TIMEOUT)
            response.raise_for_status()
            payload = response.json()
            if not isinstance(payload, dict):
                raise ValueError(f"Expected a JSON object from {response.url}")
            if payload.get("error"):
                raise ValueError(f"API error from {response.url}: {payload['error']}")
            return payload
        except (requests.RequestException, ValueError) as exc:
            last_error = exc
            if attempt + 1 < RETRIES:
                time.sleep(2**attempt)
    raise RuntimeError(f"Request failed after {RETRIES} attempts: {url}: {last_error}") from last_error


def _values(metadata: Any, *names: str) -> list[Any]:
    """Read RDF/JSON values by predicate local name, tolerating common variants."""
    wanted = {name.lower() for name in names}
    found: list[Any] = []

    def visit(node: Any) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                local = str(key).rsplit("#", 1)[-1].rsplit("/", 1)[-1].rsplit(":", 1)[-1].lower()
                if local in wanted:
                    items = value if isinstance(value, list) else [value]
                    for item in items:
                        if isinstance(item, dict):
                            candidate = item.get("value", item.get("@id", item.get("id")))
                        else:
                            candidate = item
                        if candidate is not None and candidate != "" and candidate not in found:
                            found.append(candidate)
                visit(value)
        elif isinstance(node, list):
            for item in node:
                visit(item)

    visit(metadata)
    return found


def _strings(values: Iterable[Any]) -> list[str]:
    return [str(value) for value in values if value is not None and str(value).strip()]


def _entry_metadata(entry: dict[str, Any]) -> Any:
    return entry.get("metadata", {})


def _entry_uri(entry: dict[str, Any], metadata: Any) -> str:
    for key in ("uri", "id", "@id"):
        if entry.get(key):
            return str(entry[key])
    if isinstance(metadata, dict):
        # RDF/JSON commonly has the subject URI as its top-level key.
        for key in metadata:
            if isinstance(key, str) and "://" in key:
                return key
    identifier = _strings(_values(metadata, "identifier"))
    if identifier:
        return identifier[0]
    # Registry entry IDs are scoped by context; preserve both to avoid collisions.
    if entry.get("contextId") is not None and entry.get("entryId") is not None:
        return f"{entry['contextId']}:{entry['entryId']}"
    return str(entry.get("entryId", ""))


def _collect_entries(session: requests.Session) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    offset = 0
    total: int | None = None
    query = r"rdfType:http\://www.w3.org/ns/dcat#Dataset AND public:true"
    while total is None or offset < total:
        payload = _request_json(
            session,
            SEARCH_URL,
            {"type": "solr", "query": query, "limit": PAGE_SIZE, "offset": offset},
        )
        resource = payload.get("resource") or {}
        page = resource.get("children") or []
        try:
            total = int(payload.get("results", offset + len(page)))
        except (TypeError, ValueError):
            total = offset + len(page)
        entries.extend(entry for entry in page if isinstance(entry, dict))
        LOG.info("Fetched %d of %d datasets", min(offset + len(page), total), total)
        if not page or len(page) < PAGE_SIZE:
            break
        offset += len(page)
    return entries


def _load_dump_graph(session: requests.Session) -> dict[str, dict[str, list[Any]]]:
    """Load the official RDF/XML catalog dump once and index linked entities."""
    response = session.get(DUMP_URL, timeout=TIMEOUT, stream=True)
    response.raise_for_status()
    graph: dict[str, dict[str, list[Any]]] = {}
    stack: list[ET.Element] = []
    rdf_about = "{http://www.w3.org/1999/02/22-rdf-syntax-ns#}about"
    rdf_resource = "{http://www.w3.org/1999/02/22-rdf-syntax-ns#}resource"
    try:
        for event, element in ET.iterparse(response.raw, events=("start", "end")):
            if event == "start":
                stack.append(element)
                continue
            # Each direct child of rdf:RDF describes one subject. Its children
            # are still intact here, while completed descriptions can be freed.
            if len(stack) == 2:
                subject = element.attrib.get(rdf_about) or element.attrib.get("{http://www.w3.org/1999/02/22-rdf-syntax-ns#}nodeID")
                if subject:
                    properties: dict[str, list[Any]] = {}
                    for child in element:
                        local = child.tag.rsplit("}", 1)[-1]
                        value = child.attrib.get(rdf_resource)
                        if value is None:
                            value = "".join(child.itertext()).strip()
                        if value:
                            properties.setdefault(local, []).append(value)
                    graph[subject] = properties
                element.clear()
            stack.pop()
    finally:
        response.close()
    return graph


def _first(metadata: Any, *predicates: str) -> str:
    values = _strings(_values(metadata, *predicates))
    return values[0] if values else ""


def _dataset_row(entry: dict[str, Any], metadata: Any, graph: dict[str, dict[str, list[Any]]]) -> dict[str, str]:
    dataset_id = _entry_uri(entry, metadata)
    keywords = _strings(_values(metadata, "keyword", "keywords"))
    distribution_ids = _strings(_values(metadata, "distribution"))
    distributions = []
    for dist_id in distribution_ids:
        resource = graph.get(dist_id, {})
        distributions.append({
            "id": dist_id,
            "format": "; ".join(_strings(resource.get("format", []) + resource.get("mediaType", []))),
            "download_url": "; ".join(_strings(resource.get("downloadURL", []) + resource.get("downloadUrl", []))),
            "access_url": "; ".join(_strings(resource.get("accessURL", []) + resource.get("accessUrl", []))),
        })
    formats = list(dict.fromkeys(fmt for dist in distributions for fmt in dist["format"].split("; ") if fmt))
    downloads = list(dict.fromkeys(url for dist in distributions for url in dist["download_url"].split("; ") if url))
    accesses = list(dict.fromkeys(url for dist in distributions for url in dist["access_url"].split("; ") if url))

    def linked_value(*predicates: str) -> str:
        value = _first(metadata, *predicates)
        linked = graph.get(value)
        if linked:
            return _first(linked, "title", "name", "label", "prefLabel") or value
        return value
    return {
        "dataset_id": dataset_id,
        "title": _first(metadata, "title"),
        "description": _first(metadata, "description", "abstract"),
        "publisher": linked_value("publisher"),
        "keywords": json.dumps(keywords, ensure_ascii=False),
        "distributions": json.dumps(distributions, ensure_ascii=False),
        "format": json.dumps(formats, ensure_ascii=False),
        "download_url": json.dumps(downloads, ensure_ascii=False),
        "access_url": json.dumps(accesses, ensure_ascii=False),
        "license": linked_value("license"),
        "issued": _first(metadata, "issued"),
        "modified": _first(metadata, "modified", "updated"),
    }


def _write_outputs(rows: list[dict[str, str]], output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "sachsen_datasets.csv"
    report_path = output_dir / "sachsen_datasets_report.txt"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    formats: Counter[str] = Counter()
    for row in rows:
        try:
            for fmt in json.loads(row["format"]):
                formats[fmt or "(unspecified)"] += 1
        except (json.JSONDecodeError, TypeError):
            formats["(unspecified)"] += 1
    with report_path.open("w", encoding="utf-8") as handle:
        handle.write(f"Total number of datasets: {len(rows)}\n")
        handle.write(f"Number of datasets with downloadable resources: {sum(bool(row['download_url'] not in ('', '[]')) for row in rows)}\n")
        handle.write("Distribution of available data formats (per distribution):\n")
        if formats:
            for fmt, count in sorted(formats.items(), key=lambda item: item[0].lower()):
                handle.write(f"  {fmt}: {count}\n")
        else:
            handle.write("  (none reported)\n")
        missing = sum(not row["description"].strip() or row["download_url"] in ("", "[]") for row in rows)
        handle.write(f"Number of datasets with missing descriptions or download URLs: {missing}\n")
    return csv_path, report_path


def discover(output_dir: Path | None = None) -> tuple[Path, Path]:
    """Search the complete public dataset catalog and write CSV plus report."""
    target_dir = output_dir or Path(__file__).resolve().parent / "output"
    with requests.Session() as session:
        session.headers.update({"Accept": "application/json", "User-Agent": "SachsenDatasetDiscovery/1.0"})
        entries = _collect_entries(session)
        LOG.info("Loading the official RDF/XML dump once to resolve linked distributions")
        graph = _load_dump_graph(session)
        rows = []
        seen: set[str] = set()
        for entry in entries:
            metadata = _entry_metadata(entry)
            uri = _entry_uri(entry, metadata)
            # The dump is complete DCAT/RDF data. Use its direct subject first;
            # search metadata is the fallback for entries absent from the dump.
            metadata = graph.get(uri) or metadata
            row = _dataset_row(entry, metadata, graph)
            key = row["dataset_id"] or str(entry.get("entryId", ""))
            if key and key in seen:
                continue
            if key:
                seen.add(key)
            rows.append(row)
    return _write_outputs(rows, target_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="Output directory (default: this module's output directory).")
    args = parser.parse_args()
    csv_path, report_path = discover(args.output_dir)
    print(f"CSV: {csv_path}")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
