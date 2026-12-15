import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.ml.explainer import generate_shap_explanations
from src.ml.grid_predictor import generate_grid_valuation_map
from src.ml.preprocessing import load_and_prepare_dataset, sanitize_for_public_release
from src.ml.spatial_cv import get_spatial_cv_splits
from src.ml.trainer import run_training_pipeline


def create_synthetic_dataset(n_rows: int = 50, seed: int = 42) -> pd.DataFrame:
    """Create a realistic 27-feature synthetic dataset matching the project schema."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "ilan_no": range(1000, 1000 + n_rows),
            "url": [f"https://example.com/item/{i}" for i in range(n_rows)],
            "area_m2": rng.uniform(200, 1500, n_rows),
            "floor_area_ratio": rng.uniform(0.5, 2.0, n_rows),
            "max_height_m": rng.uniform(6.5, 18.5, n_rows),
            "latitude": rng.uniform(40.80, 40.90, n_rows),
            "longitude": rng.uniform(29.25, 29.40, n_rows),
            "x": rng.uniform(435000, 450000, n_rows),
            "y": rng.uniform(4515000, 4530000, n_rows),
            "ndvi_100m": rng.uniform(-0.1, 0.6, n_rows),
            "ndbi_100m": rng.uniform(-0.3, 0.4, n_rows),
            "mndwi_100m": rng.uniform(-0.5, 0.2, n_rows),
            "night_light_500m": rng.uniform(5, 60, n_rows),
            "elevation_m": rng.uniform(10, 250, n_rows),
            "slope_deg": rng.uniform(0, 20, n_rows),
            "builtup_share_500m": rng.uniform(0.05, 0.9, n_rows),
            "builtup_change_500m": rng.uniform(-0.05, 0.2, n_rows),
            "dist_city_center_m": rng.uniform(500, 12000, n_rows),
            "dist_main_road_m": rng.uniform(20, 1500, n_rows),
            "dist_public_transport_m": rng.uniform(50, 2500, n_rows),
            "dist_school_m": rng.uniform(100, 3000, n_rows),
            "dist_hospital_m": rng.uniform(200, 6000, n_rows),
            "dist_park_m": rng.uniform(50, 2000, n_rows),
            "dist_water_m": rng.uniform(100, 8000, n_rows),
            "neighbourhood": rng.choice(["Aydintepe", "Icmeler", "Postane"], n_rows),
            "zoning_status": rng.choice(["Konut", "Ticari"], n_rows),
            "title_deed_status": rng.choice(["Mustakil Tapu", "Hisseli Tapu"], n_rows),
            "seller_type": rng.choice(["Sahibinden", "Emlak"], n_rows),
            "land_cover": rng.choice([10, 30, 50], n_rows),
            "unit_tl_m2": rng.uniform(3000, 15000, n_rows),
        }
    )


def test_privacy_and_spatial_cv(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Verify private columns removal and spatial CV coordinate fallback."""
    clean_df = sanitize_for_public_release(raw_df)
    assert "ilan_no" not in clean_df.columns
    assert "url" not in clean_df.columns

    fallback_df = clean_df.copy()
    fallback_df["x"] = np.nan
    fallback_df["y"] = np.nan
    splits = get_spatial_cv_splits(
        fallback_df, clean_df["unit_tl_m2"], n_splits=5, n_bins=4
    )
    assert len(splits) >= 2
    return clean_df


def test_full_ml_workflow(clean_df: pd.DataFrame) -> None:
    """Run training, SHAP explainability, and grid valuation inside a temporary folder."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        base = Path(tmp_dir)
        reg_csv = base / "regression_dataset.csv"
        grid_csv = base / "grid_features.csv"
        models_dir = base / "models"

        clean_df.to_csv(reg_csv, index=False)
        clean_df.drop(columns=["unit_tl_m2"]).head(10).to_csv(grid_csv, index=False)

        comparison_df, metadata = run_training_pipeline(reg_csv, models_dir=models_dir)
        assert len(comparison_df) == 3
        assert (models_dir / "best_model.pkl").exists()

        X, _ = load_and_prepare_dataset(reg_csv)
        importance_df, plot_paths = generate_shap_explanations(
            models_dir / "best_model.pkl",
            X,
            output_dir=models_dir / "shap",
        )
        assert Path(plot_paths["summary_plot"]).exists()
        assert Path(plot_paths["bar_plot"]).exists()

        grid_gdf = generate_grid_valuation_map(
            grid_csv,
            model_path=models_dir / "best_model.pkl",
            metadata_path=models_dir / "model_metadata.json",
            output_gpkg_path=models_dir / "predictions" / "grid_predictions.gpkg",
        )
        assert len(grid_gdf) == 10

        print("ALL ML TESTS PASSED!")
        print("Winner Model:", metadata["model_name"], "| R2:", metadata["r2"])
        print("Top SHAP Feature:", importance_df.loc[0, "Feature"])


if __name__ == "__main__":
    raw = create_synthetic_dataset()
    public_df = test_privacy_and_spatial_cv(raw)
    test_full_ml_workflow(public_df)
