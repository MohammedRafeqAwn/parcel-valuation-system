import warnings
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from rasterio.crs import CRS
from shapely.geometry import Point

from src.ml.preprocessing import (
    ALL_FEATURE_COLUMNS,
    CATEGORICAL_FEATURES,
    validate_required_columns,
)

WGS84_CRS = "EPSG:4326"
METRIC_CRS = "EPSG:32635"
DEFAULT_LAYERS_DIR = "data/local_layers"

RASTER_LAYER_FILES: dict[str, str] = {
    "ndvi_100m": "ndvi_100m.tif",
    "ndbi_100m": "ndbi_100m.tif",
    "mndwi_100m": "mndwi_100m.tif",
    "night_light_500m": "night_light_500m.tif",
    "elevation_m": "elevation_m.tif",
    "slope_deg": "slope_deg.tif",
    "builtup_share_500m": "builtup_share_500m.tif",
    "builtup_change_500m": "builtup_change_500m.tif",
    "land_cover": "land_cover.tif",
}

DISTANCE_LAYER_FILES: dict[str, str] = {
    "dist_city_center_m": "city_center.gpkg",
    "dist_main_road_m": "main_roads.gpkg",
    "dist_public_transport_m": "public_transport.gpkg",
    "dist_school_m": "schools.gpkg",
    "dist_hospital_m": "hospitals.gpkg",
    "dist_park_m": "parks.gpkg",
    "dist_water_m": "water.gpkg",
}

NEIGHBOURHOOD_LAYER_FILE = "neighbourhoods.gpkg"

DEFAULT_FEATURE_VALUES: dict[str, Any] = {
    "ndvi_100m": 0.25,
    "ndbi_100m": 0.05,
    "mndwi_100m": -0.15,
    "night_light_500m": 25.0,
    "elevation_m": 60.0,
    "slope_deg": 4.5,
    "builtup_share_500m": 0.45,
    "builtup_change_500m": 0.03,
    "land_cover": 50,
    "dist_city_center_m": 4500.0,
    "dist_main_road_m": 250.0,
    "dist_public_transport_m": 600.0,
    "dist_school_m": 700.0,
    "dist_hospital_m": 2200.0,
    "dist_park_m": 500.0,
    "dist_water_m": 2500.0,
}

# Aligned with Zaki's English categorical schema and grid_predictor.py defaults.
# Uses dataset mode (Shared: 162/302); Emsal and Gabari remain NaN until provided by the user.
DEFAULT_PARCEL_INPUTS: dict[str, Any] = {
    "area_m2": 500.0,
    "floor_area_ratio": np.nan,
    "max_height_m": np.nan,
    "zoning_status": "Residential",
    "title_deed_status": "Shared",
    "seller_type": "Real estate agency",
}


def get_layers_status(layers_dir: str | Path = DEFAULT_LAYERS_DIR) -> dict[str, bool]:
    """Check which local GIS raster and vector files exist in layers_dir."""
    base_dir = Path(layers_dir)
    all_files = {
        **RASTER_LAYER_FILES,
        **DISTANCE_LAYER_FILES,
        "neighbourhood": NEIGHBOURHOOD_LAYER_FILE,
    }
    return {
        feature: (base_dir / filename).exists()
        for feature, filename in all_files.items()
    }


def project_to_metric(latitude: float, longitude: float) -> tuple[float, float]:
    """Convert WGS84 (latitude, longitude) to metric UTM coordinates (x, y) in meters."""
    if not (-90.0 <= latitude <= 90.0 and -180.0 <= longitude <= 180.0):
        raise ValueError(
            f"Invalid WGS84 coordinates: latitude={latitude}, longitude={longitude}"
        )

    transformer = Transformer.from_crs(WGS84_CRS, METRIC_CRS, always_xy=True)
    x_metric, y_metric = transformer.transform(longitude, latitude)
    return round(float(x_metric), 2), round(float(y_metric), 2)


def _sample_raster_value(
    tif_path: Path, latitude: float, longitude: float
) -> float | None:
    """Read a single pixel value from a local GeoTIFF raster at (latitude, longitude)."""
    if not tif_path.exists():
        return None

    with rasterio.open(tif_path) as src:
        x_coord, y_coord = longitude, latitude
        if src.crs and src.crs != CRS.from_epsg(4326):
            transformer = Transformer.from_crs(
                WGS84_CRS, src.crs.to_wkt(), always_xy=True
            )
            x_coord, y_coord = transformer.transform(longitude, latitude)

        inside_x = src.bounds.left <= x_coord <= src.bounds.right
        inside_y = src.bounds.bottom <= y_coord <= src.bounds.top
        if not (inside_x and inside_y):
            return None

        sampled = next(src.sample([(x_coord, y_coord)]))[0]
        value = float(sampled)

        if not np.isfinite(value):
            return None
        if src.nodata is not None and np.isclose(value, float(src.nodata)):
            return None
        if value <= -9999.0 or (tif_path.name == "land_cover.tif" and value == 0.0):
            return None
        return round(value, 4)


def _load_metric_geodataframe(vector_path: Path) -> gpd.GeoDataFrame | None:
    """Load a local vector file, remove empty geometries, and project to METRIC_CRS."""
    if not vector_path.exists():
        return None

    gdf = gpd.read_file(vector_path)
    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty]
    if gdf.empty:
        return None

    if gdf.crs is None:
        gdf = gdf.set_crs(WGS84_CRS)
    if gdf.crs.to_epsg() == 32635:
        return gdf
    return gdf.to_crs(METRIC_CRS)


def _compute_nearest_distance_m(vector_path: Path, point_metric: Point) -> float | None:
    """Compute shortest distance in meters from a metric point to a local vector layer."""
    gdf_metric = _load_metric_geodataframe(vector_path)
    if gdf_metric is None:
        return None

    min_dist = float(gdf_metric.distance(point_metric).min())
    return round(min_dist, 2) if np.isfinite(min_dist) else None


def _detect_neighbourhood(polygon_path: Path, point_metric: Point) -> str:
    """Find the neighbourhood name containing the clicked point from local polygons."""
    gdf_metric = _load_metric_geodataframe(polygon_path)
    if gdf_metric is None:
        return "Unknown"

    candidate_cols = ["neighbourhood", "mahalle", "MAHALLE", "name", "NAME"]
    name_col = next((col for col in candidate_cols if col in gdf_metric.columns), None)
    if name_col is None:
        return "Unknown"

    matches = gdf_metric[gdf_metric.intersects(point_metric)]
    if matches.empty:
        return "Unknown"
    return str(matches.iloc[0][name_col])


def _apply_parcel_overrides(
    features: dict[str, Any],
    parcel_overrides: dict[str, Any] | None,
) -> None:
    """Validate and apply user-provided parcel attributes over default values."""
    if not parcel_overrides:
        return

    cleaned = {
        k: v
        for k, v in parcel_overrides.items()
        if v is not None and not (isinstance(v, str) and v.strip() == "")
    }

    if "area_m2" in cleaned and not pd.isna(cleaned["area_m2"]):
        area_val = float(cleaned["area_m2"])
        if area_val <= 0:
            raise ValueError("area_m2 must be greater than zero.")
        cleaned["area_m2"] = area_val

    if "floor_area_ratio" in cleaned and not pd.isna(cleaned["floor_area_ratio"]):
        far_val = float(cleaned["floor_area_ratio"])
        if far_val < 0:
            raise ValueError("floor_area_ratio cannot be negative.")
        cleaned["floor_area_ratio"] = far_val

    if "max_height_m" in cleaned and not pd.isna(cleaned["max_height_m"]):
        height_val = float(cleaned["max_height_m"])
        if height_val <= 0:
            raise ValueError("max_height_m must be greater than zero.")
        cleaned["max_height_m"] = height_val

    for key, value in cleaned.items():
        if key in ALL_FEATURE_COLUMNS:
            features[key] = value


def extract_features_for_point(
    latitude: float,
    longitude: float,
    layers_dir: str | Path = DEFAULT_LAYERS_DIR,
    parcel_overrides: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Build a single-row 27-feature DataFrame for a clicked coordinate using local GIS layers."""
    base_dir = Path(layers_dir)
    x_metric, y_metric = project_to_metric(latitude, longitude)
    point_metric = Point(x_metric, y_metric)
    fallback_features: list[str] = []

    features: dict[str, Any] = {
        "latitude": float(latitude),
        "longitude": float(longitude),
        "x": x_metric,
        "y": y_metric,
        "neighbourhood": _detect_neighbourhood(
            base_dir / NEIGHBOURHOOD_LAYER_FILE, point_metric
        ),
    }

    for feat_name, filename in RASTER_LAYER_FILES.items():
        sampled = _sample_raster_value(base_dir / filename, latitude, longitude)
        if sampled is not None:
            features[feat_name] = sampled
        else:
            features[feat_name] = DEFAULT_FEATURE_VALUES[feat_name]
            fallback_features.append(feat_name)

    for feat_name, filename in DISTANCE_LAYER_FILES.items():
        dist = _compute_nearest_distance_m(base_dir / filename, point_metric)
        if dist is not None:
            features[feat_name] = dist
        else:
            features[feat_name] = DEFAULT_FEATURE_VALUES[feat_name]
            fallback_features.append(feat_name)

    if fallback_features:
        warnings.warn(
            "Local GIS fallback defaults were used for: "
            f"{', '.join(fallback_features)} (layers_dir='{base_dir}').",
            UserWarning,
            stacklevel=2,
        )

    for feat_name, default_val in DEFAULT_PARCEL_INPUTS.items():
        features[feat_name] = default_val

    _apply_parcel_overrides(features, parcel_overrides)
    features["land_cover"] = int(float(features["land_cover"]))

    ordered_row = {col: features[col] for col in ALL_FEATURE_COLUMNS}
    df = pd.DataFrame([ordered_row])
    for col in CATEGORICAL_FEATURES:
        df[col] = df[col].astype("object")

    validate_required_columns(df, require_target=False)
    return df
