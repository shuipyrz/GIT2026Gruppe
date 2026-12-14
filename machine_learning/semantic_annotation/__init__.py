"""Rule-based semantic annotation for OSM GeoJSON properties.tags."""

__all__ = ["annotate_files", "annotate_geojson", "write_outputs"]


def __getattr__(name):
    if name in __all__:
        from . import annotator
        return getattr(annotator, name)
    raise AttributeError(name)
