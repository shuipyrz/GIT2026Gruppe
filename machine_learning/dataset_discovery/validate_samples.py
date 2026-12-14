"""Download and validate ten manually selected geographic dataset samples."""

from __future__ import annotations

import csv
import argparse
import hashlib
import io
import json
import re
import shutil
import tempfile
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
import xml.etree.ElementTree as ET

import geopandas as gpd
import pandas as pd
import requests
from shapely.geometry import mapping, shape

MODULE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = MODULE_DIR / "output"
INPUT_CSV = OUTPUT_DIR / "sachsen_candidates.csv"
REPORT_CSV = OUTPUT_DIR / "validation_report.csv"
STATS_CSV = OUTPUT_DIR / "attribute_statistics.csv"
QUALITY_REPORT = OUTPUT_DIR / "data_quality_report.md"
BATCH_REPORT_CSV = OUTPUT_DIR / "batch_validation_report.csv"
BATCH_SUMMARY = OUTPUT_DIR / "batch_validation_summary.txt"
DATA_DIR = OUTPUT_DIR / "validated_data"

CONNECT_TIMEOUT = 10
READ_TIMEOUT = 45
MAX_FILE_BYTES = 60 * 1024 * 1024
MAX_ARCHIVE_BYTES = 180 * 1024 * 1024
MAX_WFS_PAGE_BYTES = 12 * 1024 * 1024
WFS_PAGE_SIZE = 100
WFS_MAX_PAGES = 5

# Dataset ID, format to exercise, and a short note documenting sample coverage.
# IDs refer to distinct rows in sachsen_candidates.csv: distributions of one
# Dataset are never counted as separate samples.
SAMPLE_PLAN = [
    ("cee75d75-4b4e-4bea-9d24-8b5993b54479", "WFS", "Trees; Stadt Leipzig"),
    ("60c5d1ed-757b-4842-95f4-0b4edf9e18f6", "WFS", "Hydrology; GeoSN"),
    ("48d7b7e1-c0f9-4659-84d7-79513793a2c0", "WFS", "Water monitoring; LfULG"),
    ("474:6633", "GeoJSON", "Drinking water protection; Stadt Chemnitz"),
    ("eebf6dcb-6806-4c3f-8f25-d2763cae3da6", "GeoJSON", "Administrative districts; Stadt Leipzig"),
    ("fea13bec-d397-40d9-b3de-2bd3030fa248", "SHP", "Electoral boundaries; Stadt Leipzig"),
    ("74b342a9-7db7-45a3-8404-944442a24d51", "SHP", "Local districts; Stadt Leipzig"),
    ("6fa5c770-a671-4868-bdf9-770d4d8c21e0", "GPKG", "Road network; Stadt Leipzig"),
    ("794ae5bf-8a05-4faa-8133-951c26559456", "GPKG", "Childcare facilities; Stadt Leipzig"),
    ("474:6408", "CSV", "Schools; Stadt Chemnitz"),
]


def local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1].split(":")[-1]


def load_candidates(path: Path = INPUT_CSV) -> tuple[list[str], dict[str, dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        return fields, {row.get("dataset_id", ""): row for row in reader}


def distributions_for(row: dict[str, str], source_format: str) -> list[dict[str, Any]]:
    try:
        distributions = json.loads(row.get("distributions", "[]") or "[]")
    except json.JSONDecodeError:
        distributions = []
    matches = []
    for distribution in distributions:
        if not isinstance(distribution, dict):
            continue
        fmt = str(distribution.get("format", "")).rsplit("/", 1)[-1].upper()
        if source_format == "WFS" and (fmt in {"WFS", "WFS_SRVC"} or fmt.endswith("WFS_SRVC")):
            matches.append(distribution)
        elif source_format == "GeoJSON" and (fmt == "GEOJSON" or "VND.GEO+JSON" in fmt):
            matches.append(distribution)
        elif source_format == "SHP" and fmt == "SHP":
            matches.append(distribution)
        elif source_format == "GPKG" and fmt == "GPKG":
            matches.append(distribution)
        elif source_format == "CSV" and fmt == "CSV":
            matches.append(distribution)
    if not matches:
        # Some catalog records omit dct:format even though the resource URL is
        # explicit. Use the already-selected candidate format only when its
        # URL suffix identifies that same format.
        suffixes = {
            "GeoJSON": (".geojson", ".json"), "SHP": (".shp", ".zip"),
            "GPKG": (".gpkg",), "CSV": (".csv",), "KML": (".kml",),
        }.get(source_format, ())
        if suffixes:
            matches = [
                distribution for distribution in distributions
                if isinstance(distribution, dict)
                and not str(distribution.get("format", "")).strip()
                and urlsplit(source_url(distribution)).path.lower().endswith(suffixes)
            ]
    return matches


def source_url(distribution: dict[str, Any]) -> str:
    return str(distribution.get("download_url") or distribution.get("access_url") or "").strip()


def download_distribution(session: requests.Session, row: dict[str, str],
                          source_format: str, selected: dict[str, Any]) -> bytes:
    """Fetch one resource, bundling separately catalogued SHP sidecars when needed."""
    url = source_url(selected)
    if source_format != "SHP" or urlsplit(url).path.lower().endswith(".zip"):
        return bounded_get(session, url, MAX_FILE_BYTES)
    shp_path = urlsplit(url).path
    stem = PurePosixPath(shp_path).stem.casefold()
    allowed = {".shp", ".shx", ".dbf", ".prj", ".cpg"}
    try:
        distributions = json.loads(row.get("distributions", "[]") or "[]")
    except json.JSONDecodeError:
        distributions = []
    resources: list[tuple[str, str]] = []
    for distribution in distributions:
        if not isinstance(distribution, dict):
            continue
        resource_url = source_url(distribution)
        path = urlsplit(resource_url).path
        suffix = PurePosixPath(path).suffix.lower()
        if suffix in allowed and PurePosixPath(path).stem.casefold() == stem:
            resources.append((suffix, resource_url))
    if not any(suffix == ".shp" for suffix, _ in resources):
        resources.insert(0, (".shp", url))
    # Keep one URL per sidecar extension and don't repeat the selected .shp URL.
    unique: dict[str, str] = {}
    for suffix, resource_url in resources:
        unique.setdefault(suffix, resource_url)
    if not {".shx", ".dbf"}.issubset(unique):
        raise ValueError("SHP resource is missing catalogued .shx or .dbf sidecars")
    archive = io.BytesIO()
    expanded = 0
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for suffix, resource_url in unique.items():
            body = bounded_get(session, resource_url, MAX_FILE_BYTES)
            expanded += len(body)
            if expanded > MAX_ARCHIVE_BYTES:
                raise ValueError("SHP sidecars exceed 180 MiB combined size limit")
            bundle.writestr(stem + suffix, body)
    return archive.getvalue()


def bounded_get(session: requests.Session, url: str, max_bytes: int = MAX_FILE_BYTES) -> bytes:
    response = session.get(url, timeout=(CONNECT_TIMEOUT, READ_TIMEOUT), stream=True)
    try:
        if response.status_code >= 400:
            detail = response.text[:600].replace("\n", " ").strip()
            raise requests.HTTPError(f"HTTP {response.status_code} for {response.url}: {detail}", response=response)
        length = response.headers.get("Content-Length")
        if length and int(length) > max_bytes:
            raise ValueError(f"Response exceeds {max_bytes // (1024 * 1024)} MiB download limit")
        body = bytearray()
        for chunk in response.iter_content(chunk_size=64 * 1024):
            if not chunk:
                continue
            body.extend(chunk)
            if len(body) > max_bytes:
                raise ValueError(f"Response exceeded {max_bytes // (1024 * 1024)} MiB download limit")
        return bytes(body)
    finally:
        response.close()


def safe_extract_zip(payload: bytes, root: Path) -> list[Path]:
    archive_path = root / "download.zip"
    archive_path.write_bytes(payload)
    extracted: list[Path] = []
    expanded = 0
    with zipfile.ZipFile(archive_path) as archive:
        for info in archive.infolist():
            if info.is_dir():
                continue
            relative = PurePosixPath(info.filename)
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"Unsafe path in ZIP archive: {info.filename}")
            if info.file_size < 0:
                raise ValueError(f"Invalid file size in ZIP archive: {info.filename}")
            expanded += info.file_size
            if expanded > MAX_ARCHIVE_BYTES:
                raise ValueError("ZIP expanded size exceeds 180 MiB limit")
            target = root.joinpath(*relative.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info) as source, target.open("wb") as destination:
                shutil.copyfileobj(source, destination)
            extracted.append(target)
    return extracted


def read_downloaded(payload: bytes, source_format: str) -> gpd.GeoDataFrame | pd.DataFrame:
    with tempfile.TemporaryDirectory(prefix="sachsen_validation_") as temporary:
        root = Path(temporary)
        if zipfile.is_zipfile(io.BytesIO(payload)):
            files = safe_extract_zip(payload, root)
            extensions = {"SHP": (".shp",), "GPKG": (".gpkg",), "GeoJSON": (".geojson", ".json"), "CSV": (".csv",), "KML": (".kml",)}
            candidates = [p for p in files if p.suffix.lower() in extensions.get(source_format, ())]
            if not candidates and source_format == "GeoJSON":
                candidates = [p for p in files if p.suffix.lower() == ".json"]
            if not candidates:
                raise ValueError(f"ZIP contains no {source_format} data file")
            selected = sorted(candidates, key=lambda p: (len(p.parts), p.name.lower()))[0]
            if source_format == "CSV":
                return pd.read_csv(selected, nrows=100_000, low_memory=False)
            return gpd.read_file(selected)

        suffix = {"GeoJSON": ".geojson", "SHP": ".shp", "GPKG": ".gpkg", "KML": ".kml", "CSV": ".csv"}.get(source_format, ".dat")
        local_path = root / ("dataset" + suffix)
        local_path.write_bytes(payload)
        if source_format == "CSV":
            return pd.read_csv(local_path, nrows=100_000, low_memory=False)
        return gpd.read_file(local_path)


def clean_wfs_url(url: str) -> str:
    parts = urlsplit(url)
    kept = [(key, value) for key, value in parse_qsl(parts.query, keep_blank_values=True)
            if key.lower() not in {"service", "request", "version", "typename", "typenames", "outputformat", "count", "maxfeatures", "startindex", "srsname"}]
    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(kept), parts.fragment))


def fetch_capabilities(session: requests.Session, url: str) -> tuple[str, str, bytes]:
    base = clean_wfs_url(url)
    body = bounded_get(session, base + ("&" if "?" in base else "?") + urlencode({"service": "WFS", "request": "GetCapabilities"}), MAX_WFS_PAGE_BYTES)
    root = ET.fromstring(body)
    version = root.attrib.get("version", "2.0.0")
    candidates: list[tuple[str, str]] = []
    for element in root.iter():
        if local_name(element.tag) != "FeatureType":
            continue
        name, title = "", ""
        for child in element:
            if local_name(child.tag) == "Name":
                name = (child.text or "").strip()
            elif local_name(child.tag) == "Title":
                title = (child.text or "").strip()
        if name:
            candidates.append((name, title))
    if not candidates:
        raise ValueError("WFS GetCapabilities returned no FeatureType layers")
    return base, version, json.dumps(candidates, ensure_ascii=False).encode("utf-8")


def fetch_wfs_features(session: requests.Session, url: str, target_metadata: str) -> tuple[list[dict[str, Any]], str, bool]:
    base, version, packed = fetch_capabilities(session, url)
    layers: list[tuple[str, str]] = json.loads(packed.decode("utf-8"))
    # Prefer the layer whose title/name best matches the dataset title; for a
    # single-layer service this naturally chooses that only feature type.
    def tokens(value: str) -> set[str]:
        normalized = value.lower().translate(str.maketrans({"ä": "ae", "ö": "oe", "ü": "ue", "ß": "ss"}))
        return set(re.findall(r"[a-z0-9]+", normalized))

    words = tokens(target_metadata)
    def layer_score(pair: tuple[str, str]) -> int:
        layer_words = tokens(pair[0] + " " + pair[1])
        exact = len(words.intersection(layer_words))
        prefixes = sum(1 for word in words if len(word) >= 5 and any(layer_word.startswith(word) or word.startswith(layer_word) for layer_word in layer_words))
        return exact * 3 + prefixes

    typename = max(layers, key=layer_score)[0]
    features: list[dict[str, Any]] = []
    previous_page: str | None = None
    truncation_possible = False
    known_total: int | None = None
    for page_number in range(WFS_MAX_PAGES):
        offset = page_number * WFS_PAGE_SIZE
        params = {
            "service": "WFS", "version": version, "request": "GetFeature",
            "outputFormat": "application/json", "startIndex": offset,
            ("typeNames" if version.startswith("2") else "typeName"): typename,
        }
        params["count" if version.startswith("2") else "maxFeatures"] = WFS_PAGE_SIZE
        page_url = base + ("&" if "?" in base else "?") + urlencode(params)
        used_gml = False
        try:
            page_body = bounded_get(session, page_url, MAX_WFS_PAGE_BYTES)
            if b"ExceptionReport" in page_body[:2048]:
                payload = None
            else:
                payload = json.loads(page_body.decode("utf-8-sig"))
        except requests.HTTPError:
            # Several Sachsen WFS endpoints publish GML but reject GeoJSON.
            params["outputFormat"] = "application/gml+xml; version=3.2"
            page_url = base + ("&" if "?" in base else "?") + urlencode(params)
            page_body = bounded_get(session, page_url, MAX_WFS_PAGE_BYTES)
            payload = None
            used_gml = True
        except (UnicodeDecodeError, json.JSONDecodeError):
            payload = None
        if payload is None and not used_gml:
            params["outputFormat"] = "application/gml+xml; version=3.2"
            page_url = base + ("&" if "?" in base else "?") + urlencode(params)
            page_body = bounded_get(session, page_url, MAX_WFS_PAGE_BYTES)
        if payload is None:
            # GML requires a file suffix for GDAL's GML driver.
            with tempfile.TemporaryDirectory(prefix="sachsen_wfs_") as temporary:
                gml_path = Path(temporary) / "features.gml"
                gml_path.write_bytes(page_body)
                try:
                    xml_root = ET.fromstring(page_body)
                except ET.ParseError:
                    xml_root = None
                if xml_root is not None:
                    if local_name(xml_root.tag) == "ExceptionReport":
                        if features:
                            break
                        detail = " ".join((node.text or "").strip() for node in xml_root.iter() if local_name(node.tag) in {"ExceptionText", "Exception"})
                        raise ValueError(f"WFS returned an exception: {detail[:500]}")
                    returned = xml_root.attrib.get("numberReturned")
                    matched = xml_root.attrib.get("numberMatched")
                    if matched and matched.isdigit():
                        known_total = int(matched)
                    if returned is not None and returned.isdigit() and int(returned) == 0:
                        break
                    has_members = any(local_name(node.tag) in {"member", "featureMember", "featureMembers"} for node in xml_root.iter())
                    if not has_members and features:
                        break
                try:
                    frame = gpd.read_file(gml_path)
                except Exception as exc:
                    raise ValueError(f"WFS GetFeature did not return readable GeoJSON/GML: {exc}") from exc
                if isinstance(frame, gpd.GeoDataFrame) and frame.crs:
                    frame = frame.to_crs("EPSG:4326")
                page_features = []
                geometry_column = frame.geometry.name if isinstance(frame, gpd.GeoDataFrame) else None
                for _, record in frame.iterrows():
                    geometry = record.get(geometry_column) if geometry_column else None
                    properties = {str(column): value_json(record[column]) for column in frame.columns if column != geometry_column}
                    page_features.append({"type": "Feature", "geometry": mapping(geometry) if geometry is not None else None, "properties": properties})
                features.extend(page_features)
                if len(features) >= 500:
                    features = features[:500]
                    truncation_possible = known_total is None or known_total > len(features)
                    break
                if len(page_features) < WFS_PAGE_SIZE:
                    break
                continue
        if not isinstance(payload, dict) or "features" not in payload:
            message = payload.get("message", payload.get("ExceptionText", "Unexpected WFS GetFeature response")) if isinstance(payload, dict) else "Unexpected WFS response"
            raise ValueError(str(message)[:500])
        page_features = payload.get("features") or []
        if not page_features:
            break
        signature = json.dumps(page_features[:2], sort_keys=True, ensure_ascii=False, default=str)
        if signature == previous_page:
            break  # Service ignored startIndex; avoid duplicating the first page.
        previous_page = signature
        features.extend(page_features)
        number_matched = payload.get("numberMatched")
        try:
            if number_matched not in (None, "unknown", "*"):
                known_total = int(number_matched)
        except (TypeError, ValueError):
            pass
        if len(features) >= 500:
            features = features[:500]
            truncation_possible = known_total is None or known_total > len(features)
            break
        returned = len(page_features)
        try:
            if (number_matched not in (None, "unknown", "*")) and offset + returned >= int(number_matched):
                break
        except (TypeError, ValueError):
            pass
        if page_number == WFS_MAX_PAGES - 1 and returned >= WFS_PAGE_SIZE:
            truncation_possible = known_total is None or known_total > len(features)
        if returned < WFS_PAGE_SIZE:
            break
    return features, typename, truncation_possible


def frame_from_wfs(features: list[dict[str, Any]]) -> gpd.GeoDataFrame:
    rows = []
    for feature in features:
        properties = dict(feature.get("properties") or {})
        geometry = feature.get("geometry")
        properties["geometry"] = shape(geometry) if geometry else None
        rows.append(properties)
    return gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:4326")


def property_columns(frame: pd.DataFrame) -> list[str]:
    geometry_names = {str(getattr(frame, "geometry", pd.Series()).name).lower()} if isinstance(frame, gpd.GeoDataFrame) else set()
    geometry_names.update({"geometry", "geom", "the_geom", "shape", "wkb_geometry"})
    return [str(column) for column in frame.columns if str(column).lower() not in geometry_names]


def geometry_type(frame: pd.DataFrame) -> str:
    if not isinstance(frame, gpd.GeoDataFrame) or frame.geometry.name not in frame.columns:
        return "N/A (tabular)"
    types = sorted({str(value) for value in frame.geometry.geom_type.dropna().unique() if str(value)})
    return "; ".join(types) if types else "Unknown/empty"


def value_json(value: Any) -> Any:
    if _is_missing(value):
        return None
    if hasattr(value, "item"):
        try:
            return value.item()
        except (ValueError, AttributeError):
            pass
    return value if isinstance(value, (str, int, float, bool)) else str(value)


def _is_missing(value: Any) -> bool:
    """Treat null, NaN, and blank/whitespace strings as missing, but keep zero."""
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    try:
        missing = pd.isna(value)
    except (TypeError, ValueError):
        return False
    # pd.isna(list-like) returns an array; list values are not scalar nulls.
    if hasattr(missing, "__len__"):
        return False
    return bool(missing)


def save_attribute_outputs(dataset_id: str, title: str, frame: pd.DataFrame,
                           dtype_overrides: dict[str, str] | None = None,
                           write_values: bool = True) -> list[dict[str, Any]]:
    columns = property_columns(frame)
    attributes = frame[columns].copy()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", dataset_id).strip("._") or "dataset"
    if write_values:
        attributes.to_csv(DATA_DIR / f"{safe_id}.csv", index=False, encoding="utf-8-sig")
    statistics = []
    total = len(attributes)
    for column in columns:
        series = attributes[column]
        missing_mask = series.map(_is_missing)
        non_null_values = series.loc[~missing_mask]
        non_null = int(len(non_null_values))
        missing = total - non_null
        examples = [value_json(item) for item in non_null_values.head(5).tolist()]
        statistics.append({
            "dataset_id": dataset_id,
            "title": title,
            "field_name": str(column),
            "data_type": (dtype_overrides or {}).get(str(column), str(series.dtype)),
            "feature_count": total,
            "non_null_count": non_null,
            "missing_count": missing,
            "missing_ratio": round(missing / total, 6) if total else "",
            "example_values": json.dumps(examples, ensure_ascii=False, default=str),
        })
    return statistics


def _restore_cached_dtype(series: pd.Series, dtype_name: str) -> pd.Series:
    """Restore the dtype recorded before CSV serialization for stats-only runs."""
    if dtype_name in {"str", "object", "string"}:
        return series.astype(str if dtype_name == "str" else object)
    if dtype_name.startswith("datetime64"):
        utc = ", UTC" in dtype_name or dtype_name.endswith(", UTC]")
        converted = pd.to_datetime(series.replace("", pd.NA), errors="coerce", utc=utc)
        try:
            return converted.astype(dtype_name)
        except (TypeError, ValueError):
            return converted
    if dtype_name.startswith(("int", "uint", "float")):
        converted = pd.to_numeric(series.replace("", pd.NA), errors="coerce")
        try:
            return converted.astype(dtype_name)
        except (TypeError, ValueError):
            return converted
    if dtype_name in {"bool", "boolean"}:
        return series.str.lower().map({"true": True, "false": False, "1": True, "0": False})
    return series.astype(object)


def write_data_quality_report(old_rows: list[dict[str, Any]], new_rows: list[dict[str, Any]],
                              validation_rows: list[dict[str, str]]) -> None:
    old = {(row["dataset_id"], row["field_name"]): row for row in old_rows}
    new = {(row["dataset_id"], row["field_name"]): row for row in new_rows}
    changed = []
    for key, current in new.items():
        previous = old.get(key)
        if previous is None:
            continue
        before_missing = int(previous["missing_count"])
        after_missing = int(current["missing_count"])
        if before_missing != after_missing:
            changed.append((current, previous, before_missing, after_missing))
    before_missing_total = sum(int(row["missing_count"]) for row in old_rows)
    after_missing_total = sum(int(row["missing_count"]) for row in new_rows)
    before_non_null_total = sum(int(row["non_null_count"]) for row in old_rows)
    after_non_null_total = sum(int(row["non_null_count"]) for row in new_rows)
    features = sum(int(row.get("feature_count") or 0) for row in validation_rows)
    lines = [
        "# Dataset Sample Data Quality Statistics", "",
        f"Validated datasets: {len(validation_rows)}  ",
        f"Feature rows: {features}  ",
        f"Dataset-field cells with missing values: {before_missing_total:,} → {after_missing_total:,}  ",
        f"Non-missing values: {before_non_null_total:,} → {after_non_null_total:,}", "",
        "Missing-value rule: `None`, NaN, empty strings, and strings containing only whitespace are missing. Numeric `0` and string `\"0\"` remain valid. Source attribute values and stored field types are not modified.", "",
        "## Changed fields", "",
        "| Dataset | Field | Non-missing before → after | Missing before → after |",
        "|---|---|---:|---:|",
    ]
    if changed:
        for current, previous, before_missing, after_missing in changed:
            lines.append(f"| {current['title']} | `{current['field_name']}` | {previous['non_null_count']} → {current['non_null_count']} | {before_missing} → {after_missing} |")
    else:
        lines.append("| (none) | | | |")
    lines += ["", "## Numeric identifier handling", "", "`attribute_statistics.csv` reports the original field dtype and descriptive missing-value statistics; it does not coerce fields to numeric. The separate OSM Data Quality Assessment module excludes identifier-like fields from continuous numeric summaries.", ""]
    QUALITY_REPORT.write_text("\n".join(lines), encoding="utf-8")


def regenerate_statistics_from_saved_data() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Refresh sample statistics offline from the saved real attribute rows."""
    with STATS_CSV.open("r", encoding="utf-8-sig", newline="") as handle:
        previous_rows = list(csv.DictReader(handle))
    previous_types: dict[str, dict[str, str]] = {}
    for row in previous_rows:
        previous_types.setdefault(row["dataset_id"], {})[row["field_name"]] = row["data_type"]
    with REPORT_CSV.open("r", encoding="utf-8-sig", newline="") as handle:
        validation_rows = list(csv.DictReader(handle))

    updated: list[dict[str, Any]] = []
    for row in validation_rows:
        safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", row["dataset_id"]).strip("._") or "dataset"
        data_path = DATA_DIR / f"{safe_id}.csv"
        if row.get("read_status") != "Success" or not data_path.exists():
            continue
        raw = pd.read_csv(data_path, dtype=str, keep_default_na=False)
        types = previous_types.get(row["dataset_id"], {})
        restored = raw.copy()
        for column in restored.columns:
            restored[column] = _restore_cached_dtype(restored[column], types.get(column, "str"))
        updated.extend(save_attribute_outputs(row["dataset_id"], row["title"], restored,
                                             dtype_overrides=types, write_values=False))

    fields = ["dataset_id", "title", "field_name", "data_type", "feature_count", "non_null_count", "missing_count", "missing_ratio", "example_values"]
    with STATS_CSV.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(updated)
    write_data_quality_report(previous_rows, updated, validation_rows)
    return previous_rows, updated


def validate_one(session: requests.Session, dataset_id: str, source_format: str, coverage: str,
                 row: dict[str, str]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    base_report = {
        "dataset_id": dataset_id,
        "title": row.get("title", ""),
        "publisher": row.get("publisher", ""),
        "source_format": source_format,
        "download_status": "Not started",
        "read_status": "Not started",
        "feature_count": 0,
        "attribute_count": 0,
        "geometry_type": "",
        "field_names": "[]",
        "possible_wfs_truncation": "False",
        "error_message": "",
    }
    stats: list[dict[str, Any]] = []
    try:
        options = distributions_for(row, source_format)
        if not options:
            raise ValueError(f"No {source_format} distribution found for this dataset")
        url = source_url(options[0])
        if not url:
            raise ValueError(f"{source_format} distribution has no download/access URL")
        if source_format == "WFS":
            base_report["download_status"] = "Requesting WFS capabilities/features"
            try:
                keywords = json.loads(row.get("keywords", "[]") or "[]")
            except json.JSONDecodeError:
                keywords = []
            target_metadata = " ".join((row.get("title", ""), row.get("description", ""), " ".join(map(str, keywords))))
            features, layer_name, truncation_possible = fetch_wfs_features(session, url, target_metadata)
            if not features:
                raise ValueError(f"WFS layer {layer_name!r} returned no Features")
            frame = frame_from_wfs(features)
            base_report["possible_wfs_truncation"] = str(truncation_possible)
            base_report["download_status"] = "Success (WFS feature pages; possible truncation at 500)" if truncation_possible else "Success (WFS feature pages)"
        else:
            base_report["download_status"] = "Downloading"
            # Some harvested Sachsen WFS download URLs double-encode the colon
            # in typeName (OpenData%253Alayer); decode that layer separator once.
            if source_format == "GPKG":
                url = re.sub(r"%25(3[aA])", r"%\1", url)
            payload = download_distribution(session, row, source_format, options[0])
            base_report["download_status"] = f"Success ({len(payload)} bytes)"
            frame = read_downloaded(payload, source_format)
        if frame.empty:
            raise ValueError("The resource was read successfully but contained zero features/rows")
        base_report["read_status"] = "Success"
        base_report["feature_count"] = int(len(frame))
        columns = property_columns(frame)
        base_report["attribute_count"] = len(columns)
        base_report["geometry_type"] = geometry_type(frame)
        base_report["field_names"] = json.dumps(columns, ensure_ascii=False)
        stats = save_attribute_outputs(dataset_id, row.get("title", ""), frame)
        if source_format == "WFS":
            truncation_note = "; possible truncation at 500 features" if base_report["possible_wfs_truncation"] == "True" else "; at most 500 features fetched"
            base_report["download_status"] = f"Success (WFS layer {layer_name}{truncation_note})"
    except Exception as exc:
        message = f"{type(exc).__name__}: {exc}"
        base_report["error_message"] = (base_report["error_message"] + "; " + message).strip("; ")[:1500]
        if base_report["download_status"] in {"Not started", "Downloading", "Requesting WFS capabilities"}:
            base_report["download_status"] = "Failed"
        else:
            base_report["download_status"] += "; failed"
        base_report["read_status"] = "Failed"
    return base_report, stats


def run_validation() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    old_statistics: list[dict[str, Any]] = []
    if STATS_CSV.exists():
        with STATS_CSV.open("r", encoding="utf-8-sig", newline="") as handle:
            old_statistics = list(csv.DictReader(handle))
    _, candidates = load_candidates()
    reports: list[dict[str, Any]] = []
    all_statistics: list[dict[str, Any]] = []
    selected_ids = [dataset_id for dataset_id, _, _ in SAMPLE_PLAN]
    if len(set(selected_ids)) != len(selected_ids):
        raise ValueError("Sample plan contains a dataset more than once")
    with requests.Session() as session:
        session.headers.update({"User-Agent": "SachsenOpenDataSmallSampleValidation/1.0", "Accept": "application/json, application/xml, text/xml, */*"})
        for index, (dataset_id, source_format, coverage) in enumerate(SAMPLE_PLAN, 1):
            row = candidates.get(dataset_id)
            if row is None:
                report = {
                    "dataset_id": dataset_id, "title": "", "publisher": "", "source_format": source_format,
                    "download_status": "Failed", "read_status": "Failed", "feature_count": 0,
                    "attribute_count": 0, "geometry_type": "", "field_names": "[]",
                    "error_message": "Dataset ID is not present in sachsen_candidates.csv",
                }
                stats = []
            else:
                print(f"[{index}/{len(SAMPLE_PLAN)}] {source_format}: {dataset_id}")
                report, stats = validate_one(session, dataset_id, source_format, coverage, row)
                print(f"  {report['read_status']}: {report['feature_count']} features; {report['attribute_count']} attributes")
                if report["read_status"] != "Success":
                    print(f"  Reason: {report['error_message']}")
            reports.append(report)
            all_statistics.extend(stats)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    report_fields = ["dataset_id", "title", "publisher", "source_format", "download_status", "read_status", "feature_count", "attribute_count", "geometry_type", "field_names", "possible_wfs_truncation", "error_message"]
    with REPORT_CSV.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=report_fields)
        writer.writeheader()
        writer.writerows(reports)
    stats_fields = ["dataset_id", "title", "field_name", "data_type", "feature_count", "non_null_count", "missing_count", "missing_ratio", "example_values"]
    with STATS_CSV.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=stats_fields)
        writer.writeheader()
        writer.writerows(all_statistics)
    write_data_quality_report(old_statistics, all_statistics, reports)
    return reports, all_statistics


def _validation_fingerprint(candidate: dict[str, str]) -> str:
    payload = json.dumps(candidate, sort_keys=True, ensure_ascii=False,
                         separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _relative_project_path(path: Path, project_root: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(project_root.resolve()))
    except ValueError:
        return str(resolved)


def write_batch_validation_outputs(candidates: dict[str, dict[str, str]],
                                   report_rows: dict[str, dict[str, str]],
                                   manifest_path: Path | None = None) -> dict[str, int]:
    """Write a candidate-scoped report and its aggregate counts."""
    from machine_learning.dataset_discovery.manifest import DEFAULT_MANIFEST, DatasetManifest

    manifest = DatasetManifest(manifest_path or DEFAULT_MANIFEST)
    supported = {"WFS", "GeoJSON", "GPKG", "SHP", "KML", "CSV"}
    rows: list[dict[str, str]] = []
    for dataset_id, candidate in candidates.items():
        record = manifest.get_dataset(dataset_id) or {}
        report = report_rows.get(dataset_id, {})
        fmt = record.get("source_format") or candidate.get("format_priority", "")
        error = report.get("error_message", record.get("error_message", ""))
        download_status = report.get("download_status", "Pending")
        read_status = report.get("read_status", "Not started")
        validation_status = record.get("validation_status", "Pending")
        read_status = report.get("read_status", "Not started")
        feature_count = report.get("feature_count", "0")
        attribute_count = report.get("attribute_count", "0")
        if fmt not in supported:
            category = "Unsupported format"
        elif "No " + fmt + " distribution found" in error:
            category = "Unsupported / no matching distribution"
        elif ("zero features/rows" in error.casefold()
              or "emptydataerror" in error.casefold()
              or (int(feature_count or 0) > 0 and int(attribute_count or 0) == 0)):
            category = "Empty or no attributes"
        elif not download_status.startswith("Success") and "failed" in download_status.casefold():
            category = "Download failed"
        elif validation_status == "Failed" and download_status.startswith("Success"):
            category = "Read failed"
        elif validation_status == "Success":
            category = "Success"
        else:
            category = validation_status
        rows.append({
            "dataset_id": dataset_id,
            "title": candidate.get("title", record.get("dataset_name", "")),
            "publisher": candidate.get("publisher", record.get("publisher", "")),
            "source_format": fmt,
            "download_status": download_status,
            "read_status": read_status,
            "validation_status": validation_status,
            "outcome_category": category,
            "file_path": record.get("file_path", ""),
            "feature_count": str(feature_count),
            "attribute_count": str(attribute_count),
            "possible_wfs_truncation": report.get("possible_wfs_truncation") or str(
                fmt == "WFS" and "max 500" in report.get("download_status", "").casefold()
            ),
            "error_message": error,
        })

    fields = ["dataset_id", "title", "publisher", "source_format", "download_status", "read_status",
              "validation_status", "outcome_category", "file_path", "feature_count",
              "attribute_count", "possible_wfs_truncation", "error_message"]
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with BATCH_REPORT_CSV.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    counts = {
        "candidate_total": len(rows),
        # A successful HTTP response with an empty body is not a successful
        # dataset download, even though its status text starts with Success.
        "download_success": sum(
            row["download_status"].startswith("Success")
            and not re.search(r"\(\s*0 bytes\s*\)", row["download_status"], re.IGNORECASE)
            for row in rows
        ),
        "validation_success": sum(row["validation_status"] == "Success" for row in rows),
        "download_failed": sum(row["outcome_category"] == "Download failed" for row in rows),
        "read_failed": sum(row["outcome_category"] == "Read failed" for row in rows),
        "unsupported": sum(row["outcome_category"].startswith("Unsupported") for row in rows),
        "empty_or_no_attributes": sum(row["outcome_category"] == "Empty or no attributes" for row in rows),
        "possible_wfs_truncation": sum(row["possible_wfs_truncation"].casefold() == "true" for row in rows),
    }
    success_rows = [row for row in rows if row["validation_status"] == "Success"]
    summary = [
        "Sachsen Open Data batch validation summary",
        f"Candidate datasets: {counts['candidate_total']}",
        f"Downloaded successfully: {counts['download_success']}",
        f"Validated successfully: {counts['validation_success']}",
        f"Download failures: {counts['download_failed']}",
        f"Downloaded but not readable: {counts['read_failed']}",
        f"Unsupported formats or distributions: {counts['unsupported']}",
        f"Empty datasets or datasets without attributes: {counts['empty_or_no_attributes']}",
        f"WFS datasets with possible truncation at the 500-feature cap: {counts['possible_wfs_truncation']}",
        "",
        "Successful datasets (dataset_id | features | attributes):",
    ]
    summary.extend(f"{row['dataset_id']} | {row['feature_count']} | {row['attribute_count']}" for row in success_rows)
    BATCH_SUMMARY.write_text("\n".join(summary) + "\n", encoding="utf-8")
    return counts


def run_manifest_validation(*, manifest_path: Path | None = None,
                             candidates_path: Path = INPUT_CSV,
                             dataset_ids: set[str] | None = None,
                             retry_failed: bool = False) -> list[dict[str, str]]:
    """Validate pending/changed Manifest datasets using the existing validate_one reader.

    A successful pre-Manifest validation with an existing local attribute CSV is
    adopted on first run by recording the candidate metadata fingerprint, avoiding
    an unnecessary re-download. Later runs skip it while the candidate metadata and
    local file remain unchanged.
    """
    from machine_learning.dataset_discovery.manifest import DEFAULT_MANIFEST, DatasetManifest, PROJECT_DIR

    manifest = DatasetManifest(manifest_path or DEFAULT_MANIFEST)
    _, candidates = load_candidates(candidates_path)
    old_reports = []
    old_statistics = []
    if REPORT_CSV.exists():
        with REPORT_CSV.open("r", encoding="utf-8-sig", newline="") as handle:
            old_reports = list(csv.DictReader(handle))
    if STATS_CSV.exists():
        with STATS_CSV.open("r", encoding="utf-8-sig", newline="") as handle:
            old_statistics = list(csv.DictReader(handle))
    reports_by_id = {row.get("dataset_id", ""): row for row in old_reports}
    statistics_by_id: dict[str, list[dict[str, Any]]] = {}
    for row in old_statistics:
        statistics_by_id.setdefault(row.get("dataset_id", ""), []).append(row)

    outcomes: list[dict[str, str]] = []
    manifest_updates: dict[str, dict[str, str]] = {}
    outputs_changed = False
    selected = 0
    with requests.Session() as session:
        session.headers.update({
            "User-Agent": "SachsenOpenDataBatchValidation/1.0",
            "Accept": "application/json, application/xml, text/xml, */*",
        })
        for dataset_id, record in manifest.records.items():
            if dataset_ids is not None and dataset_id not in dataset_ids:
                continue
            if record.get("validation_status") == "Failed" and not retry_failed:
                outcomes.append({"dataset_id": dataset_id, "status": "Skipped: failed; use --retry-failed", "error_message": ""})
                continue
            candidate = candidates.get(dataset_id)
            if candidate is None:
                outputs_changed = True
                message = "Dataset ID is missing from sachsen_candidates.csv"
                row = {
                    "dataset_id": dataset_id, "title": record.get("dataset_name", ""),
                    "publisher": record.get("publisher", ""), "source_format": record.get("source_format", ""),
                    "download_status": "Failed", "read_status": "Failed", "feature_count": 0,
                    "attribute_count": 0, "geometry_type": "", "field_names": "[]", "error_message": message,
                }
                reports_by_id[dataset_id] = row
                manifest_updates[dataset_id] = {
                    "validation_status": "Failed", "download_status": "Failed",
                    "input_hash": "", "error_message": message,
                }
                outcomes.append({"dataset_id": dataset_id, "status": "Failed", "error_message": message})
                selected += 1
                continue

            fingerprint = _validation_fingerprint(candidate)
            safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", dataset_id).strip("._") or "dataset"
            local_path = DATA_DIR / f"{safe_id}.csv"
            if record.get("validation_status") == "Success" and local_path.is_file():
                if record.get("validation_input_hash") == fingerprint:
                    outcomes.append({"dataset_id": dataset_id, "status": "Skipped: unchanged", "error_message": ""})
                    continue
                if not record.get("validation_input_hash"):
                    # Existing validation predates fingerprints; adopt it instead of
                    # repeating a network download on the first orchestrated run.
                    manifest_updates[dataset_id] = {
                        "validation_status": "Success", "download_status": "Success",
                        "input_hash": fingerprint,
                        "file_path": _relative_project_path(local_path, PROJECT_DIR),
                        "file_format": "CSV", "source_format": record.get("source_format", ""),
                        "publisher": record.get("publisher", ""),
                        "dataset_name": record.get("dataset_name", ""), "error_message": "",
                    }
                    outcomes.append({"dataset_id": dataset_id, "status": "Skipped: adopted existing validation", "error_message": ""})
                    continue

            source_format = record.get("source_format", "").strip() or candidate.get("format_priority", "").strip()
            if not source_format:
                try:
                    formats = json.loads(candidate.get("format", "[]") or "[]")
                    source_format = str(formats[0]) if formats else ""
                except (json.JSONDecodeError, TypeError, IndexError):
                    source_format = ""
            selected += 1
            print(f"[validate {selected}] {dataset_id}: {source_format}")
            try:
                report, new_stats = validate_one(
                    session, dataset_id, source_format, candidate.get("title", ""), candidate,
                )
            except Exception as exc:
                message = f"{type(exc).__name__}: {exc}"
                report = {
                    "dataset_id": dataset_id, "title": candidate.get("title", ""),
                    "publisher": candidate.get("publisher", ""), "source_format": source_format,
                    "download_status": "Failed", "read_status": "Failed", "feature_count": 0,
                    "attribute_count": 0, "geometry_type": "", "field_names": "[]", "error_message": message,
                }
                new_stats = []
            outputs_changed = True
            reports_by_id[dataset_id] = report
            if report.get("read_status") == "Success" and local_path.is_file():
                statistics_by_id[dataset_id] = new_stats
                validation_status = "Success"
                error = ""
                file_path = _relative_project_path(local_path, PROJECT_DIR)
                file_format = "CSV"
            else:
                validation_status = "Failed"
                error = report.get("error_message", "Validation did not produce a readable local attribute file")
                file_path = ""
                file_format = ""
            download_status = "Success" if str(report.get("download_status", "")).startswith("Success") else "Failed"
            manifest_updates[dataset_id] = {
                "validation_status": validation_status,
                "download_status": download_status,
                "input_hash": fingerprint,
                "file_path": file_path,
                "file_format": file_format,
                "source_format": source_format,
                "publisher": candidate.get("publisher", ""),
                "dataset_name": candidate.get("title", ""),
                "error_message": error,
            }
            outcomes.append({"dataset_id": dataset_id, "status": validation_status, "error_message": error})

    if not manifest_updates:
        write_batch_validation_outputs(candidates, reports_by_id, manifest_path)
        return outcomes

    manifest.update_validation_results(manifest_updates)

    if not outputs_changed:
        return outcomes

    report_fields = ["dataset_id", "title", "publisher", "source_format", "download_status", "read_status",
                     "feature_count", "attribute_count", "geometry_type", "field_names",
                     "possible_wfs_truncation", "error_message"]
    merged_reports = list(reports_by_id.values())
    all_statistics = [row for rows in statistics_by_id.values() for row in rows]
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with REPORT_CSV.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=report_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(merged_reports)
    stats_fields = ["dataset_id", "title", "field_name", "data_type", "feature_count", "non_null_count",
                    "missing_count", "missing_ratio", "example_values"]
    with STATS_CSV.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=stats_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_statistics)
    write_data_quality_report(old_statistics, all_statistics, merged_reports)
    write_batch_validation_outputs(candidates, reports_by_id, manifest_path)
    return outcomes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--statistics-only", action="store_true", help="Recalculate statistics from saved sample attribute CSVs without downloading data again.")
    args = parser.parse_args()
    if args.statistics_only:
        old_rows, new_rows = regenerate_statistics_from_saved_data()
        print(f"Updated statistics for {len(new_rows)} dataset-field rows from saved samples; no data was downloaded.")
        print(f"Missing values: {sum(int(row['missing_count']) for row in old_rows)} -> {sum(int(row['missing_count']) for row in new_rows)}")
        print(f"Statistics: {STATS_CSV}")
        print(f"Report: {QUALITY_REPORT}")
        return
    reports, statistics = run_validation()
    successes = sum(report["read_status"] == "Success" for report in reports)
    print(f"\nRead successfully: {successes}/{len(reports)}")
    print(f"Report: {REPORT_CSV}")
    print(f"Attribute statistics: {STATS_CSV} ({len(statistics)} dataset-field rows)")
    print(f"Data quality report: {QUALITY_REPORT}")
    print(f"Attribute values: {DATA_DIR}")


if __name__ == "__main__":
    main()
