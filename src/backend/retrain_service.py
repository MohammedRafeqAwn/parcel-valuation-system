import json
import re
import shutil
from pathlib import Path
from typing import Any, BinaryIO

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import Transformer

from src.backend.spatial_extractor import METRIC_CRS, WGS84_CRS
from src.ml.explainer import generate_shap_explanations
from src.ml.grid_predictor import generate_grid_valuation_map
from src.ml.preprocessing import (
    ALL_FEATURE_COLUMNS,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
    load_and_prepare_dataset,
    sanitize_for_public_release,
    validate_required_columns,
)
from src.ml.trainer import run_training_pipeline

MIN_TRAINING_SAMPLES = 12


def _read_uploaded_table(
    source: str | Path | BinaryIO,
    filename: str | None = None,
) -> pd.DataFrame:
    """Read an uploaded CSV, GeoPackage, or GeoJSON file into a plain DataFrame."""
    if hasattr(source, "seek"):
        source.seek(0)

    detected_name = (
        filename
        or (
            Path(source).name
            if isinstance(source, (str, Path))
            else getattr(source, "name", None)
        )
        or "upload.csv"
    )
    suffix = Path(detected_name).suffix.lower()

    if suffix == ".csv":
        try:
            return pd.read_csv(source)
        except pd.errors.EmptyDataError as exc:
            raise ValueError(
                "Uploaded CSV file is empty or contains no readable columns."
            ) from exc

    if suffix in {".gpkg", ".geojson", ".json"}:
        gdf = gpd.read_file(source)
        if gdf.crs is not None and gdf.crs.to_epsg() != 4326:
            gdf_wgs84 = gdf.to_crs(WGS84_CRS)
        else:
            gdf_wgs84 = gdf

        df = pd.DataFrame(gdf_wgs84.drop(columns=["geometry"], errors="ignore"))
        if (
            "geometry" in gdf_wgs84.columns
            and not gdf_wgs84.geometry.isna().all()
            and gdf_wgs84.geometry.geom_type.dropna().isin(["Point"]).all()
        ):
            if "longitude" not in df.columns:
                df["longitude"] = gdf_wgs84.geometry.x.to_numpy()
            if "latitude" not in df.columns:
                df["latitude"] = gdf_wgs84.geometry.y.to_numpy()
        return df

    raise ValueError(
        f"Unsupported file format '{suffix}'. Expected .csv, .gpkg, or .geojson."
    )


def _ensure_projected_coordinates(df: pd.DataFrame) -> pd.DataFrame:
    """Populate missing metric UTM (x, y) coordinates from valid WGS84 (latitude, longitude)."""
    work_df = df.copy()
    has_latlon = "latitude" in work_df.columns and "longitude" in work_df.columns
    if not has_latlon:
        return work_df

    lat_arr = pd.to_numeric(work_df["latitude"], errors="coerce").to_numpy(dtype=float)
    lon_arr = pd.to_numeric(work_df["longitude"], errors="coerce").to_numpy(dtype=float)

    valid_mask = (
        np.isfinite(lat_arr)
        & (lat_arr >= -90.0)
        & (lat_arr <= 90.0)
        & np.isfinite(lon_arr)
        & (lon_arr >= -180.0)
        & (lon_arr <= 180.0)
    )

    x_proj = np.full(len(work_df), np.nan, dtype=float)
    y_proj = np.full(len(work_df), np.nan, dtype=float)
    if valid_mask.any():
        transformer = Transformer.from_crs(WGS84_CRS, METRIC_CRS, always_xy=True)
        tx, ty = transformer.transform(lon_arr[valid_mask], lat_arr[valid_mask])
        x_proj[valid_mask] = np.round(tx, 2)
        y_proj[valid_mask] = np.round(ty, 2)

    x_series = pd.Series(x_proj, index=work_df.index)
    y_series = pd.Series(y_proj, index=work_df.index)

    if "x" not in work_df.columns:
        work_df["x"] = x_series
    else:
        work_df["x"] = pd.to_numeric(work_df["x"], errors="coerce").fillna(x_series)

    if "y" not in work_df.columns:
        work_df["y"] = y_series
    else:
        work_df["y"] = pd.to_numeric(work_df["y"], errors="coerce").fillna(y_series)

    return work_df


def validate_uploaded_parcels(
    source: str | Path | BinaryIO,
    filename: str | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Sanitize private columns, validate schema and coordinates, and filter invalid rows."""
    raw_df = _read_uploaded_table(source, filename=filename)
    total_rows = len(raw_df)
    if total_rows == 0:
        raise ValueError("Uploaded dataset is empty.")

    clean_df = sanitize_for_public_release(raw_df)
    clean_df = _ensure_projected_coordinates(clean_df)
    validate_required_columns(clean_df, require_target=True)

    lat_arr = pd.to_numeric(clean_df["latitude"], errors="coerce").to_numpy(dtype=float)
    lon_arr = pd.to_numeric(clean_df["longitude"], errors="coerce").to_numpy(
        dtype=float
    )
    x_arr = pd.to_numeric(clean_df["x"], errors="coerce").to_numpy(dtype=float)
    y_arr = pd.to_numeric(clean_df["y"], errors="coerce").to_numpy(dtype=float)
    target_arr = pd.to_numeric(clean_df[TARGET_COLUMN], errors="coerce").to_numpy(
        dtype=float
    )

    valid_coord_mask = (
        np.isfinite(lat_arr)
        & (lat_arr >= -90.0)
        & (lat_arr <= 90.0)
        & np.isfinite(lon_arr)
        & (lon_arr >= -180.0)
        & (lon_arr <= 180.0)
        & np.isfinite(x_arr)
        & np.isfinite(y_arr)
    )
    valid_target_mask = np.isfinite(target_arr) & (target_arr > 0.0)
    valid_mask = valid_coord_mask & valid_target_mask

    invalid_coord_count = int((~valid_coord_mask).sum())
    invalid_target_count = int((~valid_target_mask).sum())

    if not valid_mask.any():
        raise ValueError(
            "No valid rows remain after validation "
            f"(invalid coordinates: {invalid_coord_count}, "
            f"missing or non-positive {TARGET_COLUMN}: {invalid_target_count})."
        )

    clean_df = clean_df.loc[valid_mask].copy()
    clean_df[TARGET_COLUMN] = target_arr[valid_mask]

    for col in NUMERIC_FEATURES:
        clean_df[col] = pd.to_numeric(clean_df[col], errors="coerce")
    for col in CATEGORICAL_FEATURES:
        clean_df[col] = clean_df[col].astype("object")

    ordered_cols = [*ALL_FEATURE_COLUMNS, TARGET_COLUMN]
    clean_df = clean_df[ordered_cols].reset_index(drop=True)

    report: dict[str, Any] = {
        "total_uploaded_rows": total_rows,
        "valid_rows": len(clean_df),
        "rejected_rows": total_rows - len(clean_df),
        "rejected_invalid_coordinates": invalid_coord_count,
        "rejected_invalid_target": invalid_target_count,
        "status": "valid",
    }
    return clean_df, report


def _compute_next_version(current_version: str | None) -> str:
    """Increment semantic model version string (e.g., 'v1.0' -> 'v1.1')."""
    if not current_version:
        return "v1.0"

    match = re.fullmatch(r"v(\d+)\.(\d+)", current_version.strip())
    if not match:
        return "v1.1"

    major, minor = int(match.group(1)), int(match.group(2))
    return f"v{major}.{minor + 1}"


def _archive_model_version(
    models_dir: Path,
    version: str,
    metadata: dict[str, Any],
) -> Path:
    """Copy trained model artifacts into models/versions/<version> and update history log."""
    version_dir = models_dir / "versions" / version
    version_dir.mkdir(parents=True, exist_ok=True)

    for fname in ("best_model.pkl", "model_comparison.csv", "model_metadata.json"):
        src_file = models_dir / fname
        if src_file.exists():
            shutil.copy2(src_file, version_dir / fname)

    shap_dir = models_dir / "shap"
    if shap_dir.exists():
        shutil.copytree(shap_dir, version_dir / "shap", dirs_exist_ok=True)

    registry_path = models_dir / "model_versions.json"
    history: list[dict[str, Any]] = []
    if registry_path.exists():
        with open(registry_path, "r", encoding="utf-8") as f:
            history = json.load(f)

    history = [entry for entry in history if entry.get("version") != version]
    history.append(metadata)
    with open(registry_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)

    return version_dir


def list_model_versions(models_dir: str | Path = "models") -> list[dict[str, Any]]:
    """Return archived model version metadata entries ordered from oldest to newest."""
    registry_path = Path(models_dir) / "model_versions.json"
    if not registry_path.exists():
        return []

    with open(registry_path, "r", encoding="utf-8") as f:
        return json.load(f)


def retrain_with_new_data(
    uploaded_source: str | Path | BinaryIO,
    filename: str | None = None,
    dataset_path: str | Path = "data/processed/regression_dataset.csv",
    models_dir: str | Path = "models",
    grid_csv_path: str | Path | None = "data/processed/grid_features.csv",
    merge_with_existing: bool = True,
) -> dict[str, Any]:
    """Validate uploaded parcels, update training dataset, retrain models, and archive version."""
    new_df, validation_report = validate_uploaded_parcels(
        uploaded_source, filename=filename
    )

    target_csv = Path(dataset_path)
    target_csv.parent.mkdir(parents=True, exist_ok=True)
    ordered_cols = [*ALL_FEATURE_COLUMNS, TARGET_COLUMN]

    if merge_with_existing and target_csv.exists():
        existing_df = sanitize_for_public_release(pd.read_csv(target_csv))
        validate_required_columns(existing_df, require_target=True)
        combined_df = pd.concat([existing_df[ordered_cols], new_df], ignore_index=True)
        combined_df = combined_df.drop_duplicates(
            subset=["latitude", "longitude", "area_m2", TARGET_COLUMN]
        )
    else:
        combined_df = new_df

    for col in NUMERIC_FEATURES:
        combined_df[col] = pd.to_numeric(combined_df[col], errors="coerce")
    for col in CATEGORICAL_FEATURES:
        combined_df[col] = combined_df[col].astype("object")
    combined_df[TARGET_COLUMN] = pd.to_numeric(
        combined_df[TARGET_COLUMN], errors="coerce"
    )

    if len(combined_df) < MIN_TRAINING_SAMPLES:
        raise ValueError(
            f"At least {MIN_TRAINING_SAMPLES} valid parcels are required for spatial retraining; "
            f"got {len(combined_df)}."
        )

    had_existing_file = target_csv.exists()
    previous_csv_text = (
        target_csv.read_text(encoding="utf-8") if had_existing_file else None
    )
    combined_df.to_csv(target_csv, index=False)

    try:
        out_models_dir = Path(models_dir)
        existing_meta: dict[str, Any] = {}
        current_version: str | None = None
        meta_file = out_models_dir / "model_metadata.json"
        if meta_file.exists():
            with open(meta_file, "r", encoding="utf-8") as f:
                existing_meta = json.load(f)
            current_version = existing_meta.get("version")
            if (
                current_version
                and not (out_models_dir / "model_versions.json").exists()
            ):
                _archive_model_version(out_models_dir, current_version, existing_meta)

        next_version = _compute_next_version(current_version)
        comparison_df, metadata = run_training_pipeline(
            dataset_path=target_csv,
            models_dir=out_models_dir,
            version=next_version,
        )

        X_full, _ = load_and_prepare_dataset(target_csv)
        _, shap_paths = generate_shap_explanations(
            model_path=out_models_dir / "best_model.pkl",
            X=X_full,
            output_dir=out_models_dir / "shap",
        )

        grid_updated = False
        if grid_csv_path is not None and Path(grid_csv_path).exists():
            generate_grid_valuation_map(
                grid_csv_path=grid_csv_path,
                model_path=out_models_dir / "best_model.pkl",
                metadata_path=out_models_dir / "model_metadata.json",
                output_gpkg_path=out_models_dir
                / "predictions"
                / "grid_predictions.gpkg",
            )
            grid_updated = True

        archive_dir = _archive_model_version(out_models_dir, next_version, metadata)
    except Exception:
        if had_existing_file and previous_csv_text is not None:
            target_csv.write_text(previous_csv_text, encoding="utf-8")
        elif not had_existing_file and target_csv.exists():
            target_csv.unlink()
        raise

    return {
        "version": next_version,
        "archive_dir": str(archive_dir),
        "validation": validation_report,
        "total_training_rows": len(combined_df),
        "previous_metadata": existing_meta or None,
        "metadata": metadata,
        "comparison_table": comparison_df.to_dict(orient="records"),
        "shap_artifacts": shap_paths,
        "grid_map_updated": grid_updated,
    }
