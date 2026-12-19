import json
from pathlib import Path
from typing import Any

import geopandas as gpd
import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.backend.spatial_extractor import (
    DEFAULT_LAYERS_DIR,
    WGS84_CRS,
    extract_features_for_point,
)
from src.ml.grid_predictor import classify_value_tier, compute_price_index
from src.ml.preprocessing import (
    ALL_FEATURE_COLUMNS,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    validate_required_columns,
)

ADVISORY_DISCLAIMER = (
    "Advisory Notice: This valuation is an automated machine learning estimate for "
    "decision-support purposes only and does not constitute an official real estate appraisal."
)


def load_model_and_metadata(
    model_path: str | Path = "models/best_model.pkl",
    metadata_path: str | Path = "models/model_metadata.json",
) -> tuple[Pipeline, dict[str, Any]]:
    """Load the trained model pipeline and its metadata dictionary from disk."""
    model_file = Path(model_path)
    if not model_file.exists():
        raise FileNotFoundError(f"Trained model not found at: {model_file}")

    pipeline: Pipeline = joblib.load(model_file)
    metadata: dict[str, Any] = {}

    meta_file = Path(metadata_path)
    if meta_file.exists():
        with open(meta_file, "r", encoding="utf-8") as f:
            metadata = json.load(f)

    return pipeline, metadata


def _predict_single_row(
    pipeline: Pipeline,
    features_df: pd.DataFrame,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    """Run valuation prediction and compute price index and RMSE interval for a single parcel."""
    validate_required_columns(features_df, require_target=False)

    predict_df = features_df[ALL_FEATURE_COLUMNS].copy()
    for col in NUMERIC_FEATURES:
        predict_df[col] = pd.to_numeric(predict_df[col], errors="coerce")
    for col in CATEGORICAL_FEATURES:
        predict_df[col] = predict_df[col].astype("object")

    area_raw = predict_df.iloc[0]["area_m2"]
    if pd.isna(area_raw) or not np.isfinite(float(area_raw)) or float(area_raw) <= 0:
        raise ValueError("area_m2 must be a finite number greater than zero.")
    area_m2 = float(area_raw)

    raw_pred = float(pipeline.predict(predict_df)[0])
    pred_tl_m2 = round(max(raw_pred, 0.0), 2)
    total_estimated_tl = round(pred_tl_m2 * area_m2, 2)

    raw_median = metadata.get("study_area_median_tl_m2")
    study_median = (
        float(raw_median)
        if raw_median is not None and float(raw_median) > 0
        else max(pred_tl_m2, 1.0)
    )
    price_index = float(compute_price_index(np.array([pred_tl_m2]), study_median)[0])
    value_class = classify_value_tier(price_index)

    rmse = float(metadata.get("rmse_tl_m2") or 0.0)
    lower_bound = round(max(0.0, pred_tl_m2 - rmse), 2)
    upper_bound = round(pred_tl_m2 + rmse, 2)

    return {
        "predicted_tl_m2": pred_tl_m2,
        "total_estimated_tl": total_estimated_tl,
        "price_index": price_index,
        "value_class": value_class,
        "confidence_interval_tl_m2": {
            "lower": lower_bound,
            "upper": upper_bound,
            "rmse": round(rmse, 2),
        },
    }


def evaluate_point(
    latitude: float,
    longitude: float,
    parcel_overrides: dict[str, Any] | None = None,
    layers_dir: str | Path = DEFAULT_LAYERS_DIR,
    model_path: str | Path = "models/best_model.pkl",
    metadata_path: str | Path = "models/model_metadata.json",
) -> dict[str, Any]:
    """Extract local GIS features for a clicked coordinate and return full parcel valuation."""
    features_df = extract_features_for_point(
        latitude=latitude,
        longitude=longitude,
        layers_dir=layers_dir,
        parcel_overrides=parcel_overrides,
    )
    pipeline, metadata = load_model_and_metadata(
        model_path=model_path, metadata_path=metadata_path
    )
    valuation = _predict_single_row(pipeline, features_df, metadata)
    row_dict = features_df.iloc[0].to_dict()

    return {
        "coordinates": {
            "latitude": float(row_dict["latitude"]),
            "longitude": float(row_dict["longitude"]),
            "x_utm": float(row_dict["x"]),
            "y_utm": float(row_dict["y"]),
        },
        "neighbourhood": str(row_dict["neighbourhood"]),
        **valuation,
        "model_info": {
            "model_name": metadata.get("model_name", "Unknown"),
            "version": metadata.get("version", "v1.0"),
            "r2": metadata.get("r2"),
            "study_area_median_tl_m2": metadata.get("study_area_median_tl_m2"),
        },
        "extracted_features": row_dict,
        "disclaimer": ADVISORY_DISCLAIMER,
    }


def check_fair_price(
    asking_tl_m2: float,
    predicted_tl_m2: float,
    tolerance: float = 0.15,
) -> dict[str, Any]:
    """Evaluate whether an asking price per m2 is underpriced, fair, or overpriced."""
    if not np.isfinite(asking_tl_m2) or asking_tl_m2 <= 0:
        raise ValueError("asking_tl_m2 must be a finite number greater than zero.")
    if not np.isfinite(predicted_tl_m2) or predicted_tl_m2 <= 0:
        raise ValueError("predicted_tl_m2 must be a finite number greater than zero.")
    if not np.isfinite(tolerance) or not (0.0 < tolerance < 1.0):
        raise ValueError("tolerance must be between 0 and 1 (e.g., 0.15 for 15%).")

    diff_tl_m2 = round(asking_tl_m2 - predicted_tl_m2, 2)
    diff_percent = round(
        ((asking_tl_m2 - predicted_tl_m2) / predicted_tl_m2) * 100.0, 2
    )
    threshold_pct = tolerance * 100.0

    if diff_percent < -threshold_pct:
        verdict = "Underpriced (Good Deal)"
    elif diff_percent > threshold_pct:
        verdict = "Overpriced"
    else:
        verdict = "Fair Price"

    return {
        "asking_tl_m2": round(float(asking_tl_m2), 2),
        "predicted_tl_m2": round(float(predicted_tl_m2), 2),
        "diff_tl_m2": diff_tl_m2,
        "diff_percent": diff_percent,
        "tolerance_percent": round(threshold_pct, 1),
        "fair_range_tl_m2": {
            "min": round(predicted_tl_m2 * (1.0 - tolerance), 2),
            "max": round(predicted_tl_m2 * (1.0 + tolerance), 2),
        },
        "verdict": verdict,
    }


def _validate_scenario_changes(scenario_changes: dict[str, Any]) -> dict[str, Any]:
    """Validate feature names and numeric bounds for What-If scenario simulation."""
    if not scenario_changes:
        raise ValueError("scenario_changes cannot be empty.")

    unknown = sorted(set(scenario_changes.keys()) - set(ALL_FEATURE_COLUMNS))
    if unknown:
        raise ValueError(
            f"Unknown feature columns in scenario_changes: {', '.join(unknown)}"
        )

    validated = dict(scenario_changes)

    if "area_m2" in validated:
        if validated["area_m2"] is None or pd.isna(validated["area_m2"]):
            raise ValueError("area_m2 must be a finite number greater than zero.")
        area_val = float(validated["area_m2"])
        if not np.isfinite(area_val) or area_val <= 0:
            raise ValueError("area_m2 must be greater than zero.")
        validated["area_m2"] = area_val

    if "floor_area_ratio" in validated:
        if validated["floor_area_ratio"] is None or pd.isna(
            validated["floor_area_ratio"]
        ):
            validated["floor_area_ratio"] = np.nan
        else:
            far_val = float(validated["floor_area_ratio"])
            if not np.isfinite(far_val) or far_val < 0:
                raise ValueError("floor_area_ratio cannot be negative.")
            validated["floor_area_ratio"] = far_val

    if "max_height_m" in validated:
        if validated["max_height_m"] is None or pd.isna(validated["max_height_m"]):
            validated["max_height_m"] = np.nan
        else:
            height_val = float(validated["max_height_m"])
            if not np.isfinite(height_val) or height_val <= 0:
                raise ValueError("max_height_m must be greater than zero.")
            validated["max_height_m"] = height_val

    for key, val in list(validated.items()):
        if key.startswith("dist_"):
            if val is None or pd.isna(val):
                raise ValueError(f"{key} must be a finite non-negative number.")
            dist_val = float(val)
            if not np.isfinite(dist_val) or dist_val < 0:
                raise ValueError(f"{key} cannot be negative.")
            validated[key] = dist_val

    if (
        "land_cover" in validated
        and validated["land_cover"] is not None
        and not pd.isna(validated["land_cover"])
    ):
        validated["land_cover"] = int(float(validated["land_cover"]))

    return validated


def simulate_scenario(
    base_features_df: pd.DataFrame,
    scenario_changes: dict[str, Any],
    model_path: str | Path = "models/best_model.pkl",
    metadata_path: str | Path = "models/model_metadata.json",
) -> dict[str, Any]:
    """Compare baseline parcel valuation against modified What-If parcel/spatial parameters."""
    if len(base_features_df) != 1:
        raise ValueError("base_features_df must contain exactly one parcel row.")

    validated_changes = _validate_scenario_changes(scenario_changes)
    pipeline, metadata = load_model_and_metadata(
        model_path=model_path, metadata_path=metadata_path
    )

    baseline_df = base_features_df.copy()
    scenario_df = base_features_df.copy()

    for col in NUMERIC_FEATURES:
        if col in baseline_df.columns:
            baseline_df[col] = pd.to_numeric(baseline_df[col], errors="coerce").astype(
                float
            )
            scenario_df[col] = pd.to_numeric(scenario_df[col], errors="coerce").astype(
                float
            )
    for col in CATEGORICAL_FEATURES:
        if col in baseline_df.columns:
            baseline_df[col] = baseline_df[col].astype("object")
            scenario_df[col] = scenario_df[col].astype("object")

    applied_changes: dict[str, dict[str, Any]] = {}
    for key, new_val in validated_changes.items():
        old_val = baseline_df.iloc[0][key]
        scenario_df.loc[scenario_df.index[0], key] = new_val
        applied_changes[key] = {"before": old_val, "after": new_val}

    baseline_val = _predict_single_row(pipeline, baseline_df, metadata)
    scenario_val = _predict_single_row(pipeline, scenario_df, metadata)

    base_price = baseline_val["predicted_tl_m2"]
    scen_price = scenario_val["predicted_tl_m2"]
    delta_tl_m2 = round(scen_price - base_price, 2)
    delta_total_tl = round(
        scenario_val["total_estimated_tl"] - baseline_val["total_estimated_tl"], 2
    )
    delta_percent = (
        round((delta_tl_m2 / base_price) * 100.0, 2) if base_price > 0 else 0.0
    )

    return {
        "baseline": baseline_val,
        "scenario": scenario_val,
        "delta_tl_m2": delta_tl_m2,
        "delta_total_tl": delta_total_tl,
        "delta_percent": delta_percent,
        "applied_changes": applied_changes,
    }


def _apply_categorical_filter(
    df: pd.DataFrame,
    column: str,
    allowed: str | list[str] | None,
) -> pd.DataFrame:
    """Filter DataFrame rows where column matches allowed string value(s) case-insensitively."""
    if allowed is None or column not in df.columns:
        return df

    values = [allowed] if isinstance(allowed, str) else list(allowed)
    cleaned = [str(v).strip().lower() for v in values if str(v).strip()]
    if not cleaned:
        return df

    series_lower = df[column].astype(str).str.strip().str.lower()
    return df[series_lower.isin(cleaned)]


def _apply_range_filter(
    df: pd.DataFrame,
    column: str,
    min_val: float | None,
    max_val: float | None,
) -> pd.DataFrame:
    """Filter DataFrame rows where numeric column falls within [min_val, max_val]."""
    if column not in df.columns:
        return df

    numeric_col = pd.to_numeric(df[column], errors="coerce")
    if min_val is not None:
        df = df[numeric_col >= float(min_val)]
        numeric_col = numeric_col.loc[df.index]
    if max_val is not None:
        df = df[numeric_col <= float(max_val)]
    return df


def filter_valuation_dataset(
    df: pd.DataFrame,
    neighbourhood: str | list[str] | None = None,
    zoning_status: str | list[str] | None = None,
    value_class: str | list[str] | None = None,
    min_price_tl_m2: float | None = None,
    max_price_tl_m2: float | None = None,
    min_price_index: float | None = None,
    max_price_index: float | None = None,
    min_area_m2: float | None = None,
    max_area_m2: float | None = None,
) -> pd.DataFrame:
    """Filter parcel or grid valuation records by location, zoning, value tier, and numeric ranges."""
    filtered = df.copy()
    filtered = _apply_categorical_filter(filtered, "neighbourhood", neighbourhood)
    filtered = _apply_categorical_filter(filtered, "zoning_status", zoning_status)
    filtered = _apply_categorical_filter(filtered, "value_class", value_class)

    price_col = (
        "predicted_tl_m2" if "predicted_tl_m2" in filtered.columns else "unit_tl_m2"
    )
    filtered = _apply_range_filter(
        filtered, price_col, min_price_tl_m2, max_price_tl_m2
    )
    filtered = _apply_range_filter(
        filtered, "price_index", min_price_index, max_price_index
    )
    filtered = _apply_range_filter(filtered, "area_m2", min_area_m2, max_area_m2)
    return filtered.reset_index(drop=True)


def summarize_valuation_subset(df: pd.DataFrame) -> dict[str, Any]:
    """Compute summary statistics for a filtered parcel or grid dataset."""
    if df.empty:
        return {
            "count": 0,
            "mean_tl_m2": 0.0,
            "median_tl_m2": 0.0,
            "min_tl_m2": 0.0,
            "max_tl_m2": 0.0,
        }

    price_col = "predicted_tl_m2" if "predicted_tl_m2" in df.columns else "unit_tl_m2"
    prices = pd.to_numeric(df[price_col], errors="coerce").dropna()

    summary: dict[str, Any] = {
        "count": len(df),
        "mean_tl_m2": round(float(prices.mean()), 2) if not prices.empty else 0.0,
        "median_tl_m2": round(float(prices.median()), 2) if not prices.empty else 0.0,
        "min_tl_m2": round(float(prices.min()), 2) if not prices.empty else 0.0,
        "max_tl_m2": round(float(prices.max()), 2) if not prices.empty else 0.0,
    }

    if "price_index" in df.columns:
        idx_series = pd.to_numeric(df["price_index"], errors="coerce").dropna()
        summary["mean_price_index"] = (
            round(float(idx_series.mean()), 2) if not idx_series.empty else 0.0
        )

    if "value_class" in df.columns:
        summary["value_class_counts"] = df["value_class"].value_counts().to_dict()

    return summary


def export_valuation_results(
    df: pd.DataFrame,
    export_format: str = "csv",
    output_path: str | Path | None = None,
) -> str:
    """Serialize valuation records to CSV or GeoJSON string and optionally write to disk."""
    fmt = export_format.strip().lower()
    if fmt == "csv":
        export_df = df.drop(columns=["geometry"], errors="ignore")
        content = export_df.to_csv(index=False)
    elif fmt == "geojson":
        if isinstance(df, gpd.GeoDataFrame):
            gdf = df.to_crs(WGS84_CRS) if df.crs else df.set_crs(WGS84_CRS)
        else:
            if "longitude" not in df.columns or "latitude" not in df.columns:
                raise ValueError(
                    "DataFrame must contain 'longitude' and 'latitude' for GeoJSON export."
                )
            gdf = gpd.GeoDataFrame(
                df,
                geometry=gpd.points_from_xy(df["longitude"], df["latitude"]),
                crs=WGS84_CRS,
            )
        content = gdf.to_json()
    else:
        raise ValueError("export_format must be either 'csv' or 'geojson'.")

    if output_path is not None:
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(content, encoding="utf-8")

    return content
