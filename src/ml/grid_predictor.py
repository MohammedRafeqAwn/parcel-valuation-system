from pathlib import Path
from typing import Any

import geopandas as gpd
import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.ml.preprocessing import (
    ALL_FEATURE_COLUMNS,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    validate_required_columns,
)

# Reference-parcel assumptions applied only when grid_features.csv lacks parcel columns.
# Uses dataset mode (Shared: 162/302); Emsal and Gabari remain NaN and are imputed inside the pipeline.
DEFAULT_PARCEL_ASSUMPTIONS: dict[str, Any] = {
    "area_m2": 500.0,
    "floor_area_ratio": np.nan,
    "max_height_m": np.nan,
    "neighbourhood": "Unknown",
    "zoning_status": "Residential",
    "title_deed_status": "Shared",
    "seller_type": "Real estate agency",
}


def compute_price_index(
    predicted_prices: np.ndarray,
    study_area_median: float,
) -> np.ndarray:
    """Convert predicted TL/m2 values into a relative index where study-area median = 100."""
    if study_area_median <= 0:
        raise ValueError("Study-area median must be greater than zero.")
    return np.round((predicted_prices / study_area_median) * 100.0, 2)


def classify_value_tier(price_index: float) -> str:
    """Assign a human-readable value class based on the land price index."""
    if price_index < 80.0:
        return "Low (< 80)"
    elif price_index < 95.0:
        return "Below Median (80-95)"
    elif price_index <= 105.0:
        return "Median Tier (95-105)"
    elif price_index <= 125.0:
        return "Above Median (105-125)"
    else:
        return "High (> 125)"


def predict_on_grid(
    grid_df: pd.DataFrame,
    pipeline: Pipeline,
    study_area_median: float | None = None,
) -> pd.DataFrame:
    """Predict TL/m2, Price Index (median=100), and value class for a spatial grid."""
    work_df = grid_df.copy()

    for col, default_val in DEFAULT_PARCEL_ASSUMPTIONS.items():
        if col not in work_df.columns:
            work_df[col] = default_val

    validate_required_columns(work_df, require_target=False)

    X_grid = work_df[ALL_FEATURE_COLUMNS].copy()
    for col in NUMERIC_FEATURES:
        X_grid[col] = pd.to_numeric(X_grid[col], errors="coerce")
    for col in CATEGORICAL_FEATURES:
        X_grid[col] = X_grid[col].astype("object")

    preds = np.maximum(pipeline.predict(X_grid), 0.0)
    work_df["predicted_tl_m2"] = np.round(preds, 2)

    median_val = study_area_median if study_area_median else float(np.median(preds))
    work_df["price_index"] = compute_price_index(preds, median_val)
    work_df["value_class"] = work_df["price_index"].apply(classify_value_tier)
    return work_df


def generate_grid_valuation_map(
    grid_csv_path: str | Path,
    model_path: str | Path = "models/best_model.pkl",
    metadata_path: str | Path = "models/model_metadata.json",
    output_gpkg_path: str | Path = "models/predictions/grid_predictions.gpkg",
) -> gpd.GeoDataFrame:
    """Load trained model and grid features, compute valuation map, and save as GeoPackage."""
    grid_path = Path(grid_csv_path)
    if not grid_path.exists():
        raise FileNotFoundError(f"Grid feature file not found at: {grid_path}")

    model_file = Path(model_path)
    if not model_file.exists():
        raise FileNotFoundError(f"Trained model not found at: {model_file}")

    pipeline: Pipeline = joblib.load(model_file)

    # Normalize against the predicted grid median so study-area median equals 100.0 on the map.
    _ = Path(metadata_path)
    grid_df = pd.read_csv(grid_path)
    result_df = predict_on_grid(grid_df, pipeline, study_area_median=None)

    if "longitude" not in result_df.columns or "latitude" not in result_df.columns:
        raise ValueError(
            "Grid dataset must include 'longitude' and 'latitude' columns."
        )

    gdf = gpd.GeoDataFrame(
        result_df,
        geometry=gpd.points_from_xy(result_df["longitude"], result_df["latitude"]),
        crs="EPSG:4326",
    )

    out_path = Path(output_gpkg_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_file(out_path, driver="GPKG")
    return gdf
