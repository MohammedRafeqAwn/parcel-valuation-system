import json
import tempfile
from pathlib import Path

import pandas as pd

from src.backend.retrain_service import list_model_versions, retrain_with_new_data
from src.backend.spatial_extractor import extract_features_for_point, get_layers_status
from src.backend.valuation_service import (
    ADVISORY_DISCLAIMER,
    check_fair_price,
    evaluate_point,
    export_valuation_results,
    filter_valuation_dataset,
    simulate_scenario,
    summarize_valuation_subset,
)
from src.ml.preprocessing import sanitize_for_public_release
from src.ml.trainer import run_training_pipeline
from tests.test_ml_pipeline import create_synthetic_dataset


def test_point_valuation_and_fair_price(models_dir: Path, layers_dir: Path) -> None:
    """Verify map-click valuation, advisory disclaimer, and fair-price check."""
    layers_map = get_layers_status(layers_dir)
    assert len(layers_map) == 17

    result = evaluate_point(
        latitude=40.82,
        longitude=29.30,
        parcel_overrides={"area_m2": 600.0, "zoning_status": "Konut"},
        layers_dir=layers_dir,
        model_path=models_dir / "best_model.pkl",
        metadata_path=models_dir / "model_metadata.json",
    )
    assert result["predicted_tl_m2"] > 0
    assert result["total_estimated_tl"] == round(result["predicted_tl_m2"] * 600.0, 2)
    assert result["disclaimer"] == ADVISORY_DISCLAIMER

    fair_res = check_fair_price(
        asking_tl_m2=result["predicted_tl_m2"] * 1.25,
        predicted_tl_m2=result["predicted_tl_m2"],
    )
    assert fair_res["verdict"] == "Overpriced"


def test_what_if_scenario(models_dir: Path, layers_dir: Path) -> None:
    """Verify What-If parameter simulation compares baseline and scenario prices."""
    base_df = extract_features_for_point(40.82, 29.30, layers_dir=layers_dir)
    sim_res = simulate_scenario(
        base_features_df=base_df,
        scenario_changes={"floor_area_ratio": 2.2, "dist_public_transport_m": 120.0},
        model_path=models_dir / "best_model.pkl",
        metadata_path=models_dir / "model_metadata.json",
    )
    assert "floor_area_ratio" in sim_res["applied_changes"]
    assert sim_res["scenario"]["predicted_tl_m2"] >= 0


def test_filtering_summary_and_export(sample_df: pd.DataFrame) -> None:
    """Verify dataset filtering, summary metrics, and CSV/GeoJSON serialization."""
    filtered = filter_valuation_dataset(
        sample_df,
        zoning_status="Konut",
        min_area_m2=250.0,
    )
    summary = summarize_valuation_subset(filtered)
    assert summary["count"] == len(filtered)

    csv_text = export_valuation_results(filtered, export_format="csv")
    assert "unit_tl_m2" in csv_text

    geojson_text = export_valuation_results(filtered, export_format="geojson")
    parsed_geojson = json.loads(geojson_text)
    assert parsed_geojson["type"] == "FeatureCollection"
    assert len(parsed_geojson["features"]) == len(filtered)


def test_retrain_and_versioning(
    upload_csv: Path,
    reg_csv: Path,
    models_dir: Path,
    grid_csv: Path,
) -> None:
    """Verify uploaded parcel sanitization, retraining, grid refresh, and version history."""
    retrain_res = retrain_with_new_data(
        uploaded_source=upload_csv,
        dataset_path=reg_csv,
        models_dir=models_dir,
        grid_csv_path=grid_csv,
        merge_with_existing=True,
    )
    assert retrain_res["version"] == "v1.1"
    assert retrain_res["validation"]["valid_rows"] == 15
    assert retrain_res["grid_map_updated"] is True

    updated_df = pd.read_csv(reg_csv)
    assert "ilan_no" not in updated_df.columns
    assert "url" not in updated_df.columns

    versions = list_model_versions(models_dir)
    assert [v["version"] for v in versions] == ["v1.0", "v1.1"]


def run_all_backend_tests() -> None:
    """Execute full end-to-end backend verification inside a temporary directory."""
    raw_df = create_synthetic_dataset(n_rows=45, seed=42)
    base_clean_df = sanitize_for_public_release(raw_df.iloc[:30].copy())
    new_upload_df = raw_df.iloc[30:].copy()

    with tempfile.TemporaryDirectory() as tmp_dir:
        base = Path(tmp_dir)
        reg_csv = base / "regression_dataset.csv"
        grid_csv = base / "grid_features.csv"
        upload_csv = base / "new_listings.csv"
        models_dir = base / "models"
        layers_dir = base / "layers"

        base_clean_df.to_csv(reg_csv, index=False)
        base_clean_df.drop(columns=["unit_tl_m2"]).head(8).to_csv(grid_csv, index=False)
        new_upload_df.to_csv(upload_csv, index=False)

        run_training_pipeline(reg_csv, models_dir=models_dir, version="v1.0")

        test_point_valuation_and_fair_price(models_dir, layers_dir)
        test_what_if_scenario(models_dir, layers_dir)
        test_filtering_summary_and_export(base_clean_df)
        test_retrain_and_versioning(upload_csv, reg_csv, models_dir, grid_csv)

        print("ALL BACKEND TESTS PASSED!")
        print(
            "Verified: Map Click Valuation, Fair Price, Scenarios, Filters, Export, Retraining & Versioning (v1.0 -> v1.1)"
        )


if __name__ == "__main__":
    run_all_backend_tests()
