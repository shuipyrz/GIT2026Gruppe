"""Rule-based first-pass selection of geographic dataset candidates."""

from __future__ import annotations

import argparse
import csv
import difflib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

MODULE_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = MODULE_DIR / "output" / "sachsen_datasets.csv"
DEFAULT_OUTPUT = MODULE_DIR / "output" / "sachsen_candidates.csv"
NEW_FIELDS = ["relevance_score", "relevance_reason", "format_priority", "review_status"]

TOPICS: dict[str, tuple[str, ...]] = {
    "Buildings": ("building", "buildings", "gebaeude", "gebäude", "bauwerk", "wohngebaeude", "wohngebäude", "lod", "3d-stadtmodell"),
    "Transportation": ("verkehr", "transport", "strasse", "straße", "strassen", "straßen", "bahn", "schiene", "radweg", "radverkehr", "fahrrad", "haltestelle", "strassennetz", "straßennetz", "verkehrszaehlung", "verkehrszählung"),
    "Land Use": ("land use", "landnutzung", "flaechennutzung", "flächennutzung", "flaechennutzungsplan", "flächennutzungsplan", "bodenflaeche", "bodenfläche", "bebauungsplan", "nutzungskartierung"),
    "Natural Environment": ("natur", "umwelt", "wald", "baeume", "bäume", "baumkataster", "biotop", "vegetation", "gruenflaeche", "grünfläche", "schutzgebiet", "naturschutz", "artenschutz", "landschaft"),
    "Water and Hydrology": ("wasser", "gewaesser", "gewässer", "hochwasser", "hydrologie", "grundwasser", "pegel", "fluss", "bach", "see", "hochwasserschutz", "ueberschwemmung", "überschwemmung", "abwasser"),
    "Population": ("bevoelkerung", "bevölkerung", "einwohner", "demographie", "demografie", "haushalt", "altersstruktur", "sozialstruktur"),
    "Infrastructure": ("infrastruktur", "versorgung", "kanal", "abfall", "energie", "stromnetz", "fernwaerme", "fernwärme", "leitungsnetz", "glasfaser", "ladestation", "ladeinfrastruktur", "beleuchtung"),
    "Administrative Boundaries": ("gemeindegrenze", "gemeindegebiet", "landkreis", "kreisgrenze", "verwaltungsgebiet", "verwaltungsgrenze", "stadtbezirk", "ortsteil", "administrative boundary", "gewaessergrenze", "flurgrenze"),
    "Points of Interest": ("point of interest", "poi", "spielplatz", "schule", "kindergarten", "kita", "krankenhaus", "arzt", "museum", "denkmal", "parkplatz", "tourismus", "sehenswuerdigkeit", "sehenswürdigkeit", "sportstaette", "sportstätte"),
}

GEOGRAPHIC_TERMS = (
    "geodaten", "geodataset", "geodatenportal", "geoinformation", "geoinformationen", "geospatial", "geospatial data",
    "gis", "raumbezogen", "raumbezug", "raumdaten", "koordinaten", "georeferenziert", "georeferenz", "wgs84", "epsg",
    "shapefile", "feature collection", "featurecollection", "geojson", "vektorlayer", "vektordaten", "geodienst", "geodienste",
    "flurstueck", "flurstück", "gemarkung", "kataster", "lageplan", "kartendienst",
)

FORMAT_ALIASES = {
    "application/vnd.geo+json": "GeoJSON",
    "geojson": "GeoJSON",
    "json": "JSON",
    "gpkg": "GPKG",
    "shp": "SHP",
    "shapefile": "SHP",
    "kml": "KML",
    "wfs_srvc": "WFS",
    "wfs": "WFS",
    "csv": "CSV",
    "zip": "ZIP",
    "wms_srvc": "WMS",
    "wms": "WMS",
    "wmts_srvc": "WMTS",
    "wmts": "WMTS",
    "pdf": "PDF",
    "html": "HTML",
}
FORMAT_POINTS = {"GeoJSON": 42, "GPKG": 42, "SHP": 42, "KML": 39, "WFS": 38, "CSV": 17, "JSON": 17, "ZIP": 14}
PRIORITY_ORDER = ("GeoJSON", "GPKG", "SHP", "KML", "WFS", "CSV", "JSON", "ZIP")
BLOCKED_FORMATS = {"WMS", "WMTS", "PDF", "HTML"}


def parse_json_list(value: str) -> list[Any]:
    if not value:
        return []
    try:
        parsed = json.loads(value)
    except (json.JSONDecodeError, TypeError):
        return [value]
    return parsed if isinstance(parsed, list) else [parsed]


def normalize_format(value: Any) -> str:
    raw = str(value or "").strip().lower()
    tail = raw.rsplit("/", 1)[-1].rsplit("#", 1)[-1]
    if raw in FORMAT_ALIASES:
        return FORMAT_ALIASES[raw]
    if tail in FORMAT_ALIASES:
        return FORMAT_ALIASES[tail]
    # Account for MIME formats or URL-like format identifiers.
    for token, name in FORMAT_ALIASES.items():
        if token and (raw.endswith("/" + token) or raw.endswith("#" + token)):
            return name
    return tail.upper() if tail else ""


def dataset_formats(row: dict[str, str]) -> list[str]:
    formats = {normalize_format(value) for value in parse_json_list(row.get("format", ""))}
    for distribution in parse_json_list(row.get("distributions", "")):
        if not isinstance(distribution, dict):
            continue
        fmt = normalize_format(distribution.get("format"))
        if fmt:
            formats.add(fmt)
        # A ZIP may have an empty declared format while the distribution URL
        # identifies a useful archive. URLs are only inspected, never fetched.
        if not fmt:
            url = str(distribution.get("download_url") or distribution.get("access_url") or "").lower()
            for extension, name in ((".geojson", "GeoJSON"), (".gpkg", "GPKG"), (".shp", "SHP"), (".kml", "KML"), (".zip", "ZIP"), (".csv", "CSV"), (".json", "JSON")):
                if extension in url:
                    formats.add(name)
                    break
    return sorted(formats)


def combined_text(row: dict[str, str]) -> tuple[str, str, str, str]:
    title = row.get("title", "")
    description = row.get("description", "")
    keywords = " ".join(str(item) for item in parse_json_list(row.get("keywords", "")))
    all_text = " ".join((title, description, keywords)).lower()
    return title.lower(), description.lower(), keywords.lower(), all_text


def topic_hits(row: dict[str, str]) -> list[tuple[str, list[str]]]:
    title, description, keywords, all_text = combined_text(row)
    hits: list[tuple[str, list[str]]] = []
    for topic, terms in TOPICS.items():
        matched = [term for term in terms if term in all_text]
        if matched:
            hits.append((topic, matched))
    return hits


def score_row(row: dict[str, str]) -> dict[str, Any] | None:
    formats = dataset_formats(row)
    supported = [fmt for fmt in PRIORITY_ORDER if fmt in formats]
    # A dataset with only map-image/service formats or document formats cannot
    # supply ordinary feature properties for this first-pass review.
    if not supported:
        return None

    title, description, keywords, all_text = combined_text(row)
    themes = topic_hits(row)
    geo_terms = [term for term in GEOGRAPHIC_TERMS if term in all_text]
    primary = supported[0]
    score = FORMAT_POINTS[primary]
    reasons = [f"Preferred format: {primary}"]

    if primary in {"GeoJSON", "GPKG", "SHP", "KML", "WFS"}:
        reasons.append("directly usable spatial/vector data or feature service")
    if themes:
        # Award up to 30 points for topical alignment, with one category
        # counted once regardless of duplicated distributions or term repeats.
        topic_points = min(30, 8 + 5 * (len(themes) - 1))
        score += topic_points
        reasons.append("topic: " + ", ".join(topic for topic, _ in themes[:4]))
    if geo_terms:
        score += 12
        reasons.append("geographic signal: " + ", ".join(geo_terms[:3]))
    elif primary in {"CSV", "JSON", "ZIP"}:
        # Non-spatial-friendly tabular formats need an explicit geographic
        # signal in their metadata as well as a target topic.
        score -= 15
    if any(term in title for term in ("karte", "karte", "map", "kataster", "netz", "gebiet", "standort")):
        score += 3
    if not description.strip():
        score -= 4
    if len(formats) > 1 and any(fmt in formats for fmt in PRIORITY_ORDER[:5]):
        reasons.append("multiple distributions/formats retained as one dataset")

    score = max(0, min(100, score))
    # Requiring a theme match excludes generic technical feature services while
    # retaining topical CSV/JSON/ZIP only when also geographically signaled.
    if not themes:
        return None
    if primary in {"CSV", "JSON", "ZIP"} and not geo_terms:
        return None
    return {
        "relevance_score": score,
        "relevance_reason": "; ".join(reasons),
        "format_priority": primary,
        "topics": [topic for topic, _ in themes],
        "normalized_title": normalize_title(row.get("title", "")),
    }


def normalize_title(value: str) -> str:
    text = value.lower()
    text = re.sub(r"\b(20\d{2}|19\d{2})\b", "<year>", text)
    text = re.sub(r"\b(version|stand|ausgabe)\s*\d+(?:[.\-/]\d+)*", "<version>", text)
    return " ".join(re.findall(r"[a-z0-9äöüß]+", text))


def mark_similar(candidates: list[dict[str, Any]]) -> None:
    """Annotate near-identical titles as likely versions/related records."""
    for i, current in enumerate(candidates):
        title_a = current["normalized_title"]
        if not title_a:
            continue
        for other in candidates[i + 1:]:
            if not set(current["topics"]).intersection(other["topics"]):
                continue
            title_b = other["normalized_title"]
            if title_a == title_b or difflib.SequenceMatcher(None, title_a, title_b).ratio() >= 0.88:
                current["relevance_reason"] += "; possible related dataset/version"
                other["relevance_reason"] += "; possible related dataset/version"


def filter_candidates(input_path: Path = DEFAULT_INPUT, output_path: Path = DEFAULT_OUTPUT) -> tuple[list[dict[str, str]], Counter[str], Counter[str]]:
    with input_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"Input CSV has no header: {input_path}")
        source_fields = reader.fieldnames
        source_rows = list(reader)

    scored: list[tuple[dict[str, str], dict[str, Any]]] = []
    for row in source_rows:
        result = score_row(row)
        if result is not None:
            scored.append((row, result))

    # Keep a manageable first review batch when the broad rules produce more
    # than the requested 100–200 range. All retained rows stay score-ordered.
    scored.sort(key=lambda pair: (-pair[1]["relevance_score"], pair[1]["format_priority"], pair[0].get("title", "").lower()))
    if len(scored) > 200:
        scored = scored[:200]

    output_rows: list[dict[str, str]] = []
    for row, result in scored:
        output = dict(row)
        output.update({
            "relevance_score": str(result["relevance_score"]),
            "relevance_reason": result["relevance_reason"],
            "format_priority": result["format_priority"],
            "review_status": "Pending",
        })
        output_rows.append(output)
        result["output_row"] = output
    mark_similar([result for _, result in scored])
    for _, result in scored:
        result["output_row"]["relevance_reason"] = result["relevance_reason"]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=source_fields + NEW_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(output_rows)

    format_counts = Counter(row["format_priority"] for row in output_rows)
    topic_counts: Counter[str] = Counter()
    for row, result in scored:
        topic_counts.update(result["topics"])
    return output_rows, format_counts, topic_counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Source metadata CSV")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Candidate CSV output")
    args = parser.parse_args()
    rows, formats, topics = filter_candidates(args.input, args.output)
    print(f"Input datasets: {sum(1 for _ in csv.DictReader(args.input.open(encoding='utf-8-sig', newline='')))}")
    print(f"Selected candidates: {len(rows)}")
    print("Format distribution:")
    for name, count in formats.most_common():
        print(f"  {name}: {count}")
    print("Topic distribution (a dataset can match multiple topics):")
    for name, count in topics.most_common():
        print(f"  {name}: {count}")
    print(f"Output: {args.output}")


if __name__ == "__main__":
    main()
