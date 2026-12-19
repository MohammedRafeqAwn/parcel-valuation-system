import argparse
import json
import shutil
from pathlib import Path
from typing import Any

from src.ml.explainer import generate_shap_explanations
from src.ml.grid_predictor import generate_grid_valuation_map
from src.ml.preprocessing import load_and_prepare_dataset, sanitize_for_public_release
from src.ml.trainer import run_training_pipeline


def _resolve_raw_dataset(raw_dir: Path) -> Path:
    """Locate Zaki's real dataset inside data/raw/ without picking an ambiguous file."""
    candidates = [
        raw_dir / "regression_dataset.csv",
        raw_dir / "raw_listings.csv",
        raw_dir / "raw_listings.xlsx",
        raw_dir / "CME434_Dataset_filled_final.xlsx",
        raw_dir / "CME434_Dataset_Template_Final.xlsx",
    ]
    for path in candidates:
        if path.exists():
            return path

    found = sorted(
        p
        for p in list(raw_dir.glob("*.xlsx")) + list(raw_dir.glob("*.csv"))
        if not p.name.startswith("~$")
    )
    if len(found) == 1:
        return found[0]
    if len(found) > 1:
        names = ", ".join(p.name for p in found)
        raise ValueError(
            f"Multiple datasets found in '{raw_dir}' ({names}). "
            "Keep only the intended training file or name it 'regression_dataset.csv'."
        )

    raise FileNotFoundError(
        f"No dataset found in '{raw_dir}'. Place Zaki's file there or run with --demo."
    )


def _prepare_demo_inputs(processed_dir: Path) -> tuple[Path, Path]:
    """Generate synthetic regression and grid datasets for immediate UI testing."""
    from tests.test_ml_pipeline import create_synthetic_dataset

    raw_demo_df = create_synthetic_dataset(n_rows=60, seed=42)
    clean_demo_df = sanitize_for_public_release(raw_demo_df)

    reg_csv = processed_dir / "regression_dataset.csv"
    grid_csv = processed_dir / "grid_features.csv"

    clean_demo_df.to_csv(reg_csv, index=False)
    clean_demo_df.drop(columns=["unit_tl_m2"]).head(25).to_csv(grid_csv, index=False)
    return reg_csv, grid_csv


def _prepare_real_inputs(
    raw_dir: Path, processed_dir: Path
) -> tuple[Path, Path | None]:
    """Sanitize Zaki's raw dataset into data/processed/ and locate grid_features.csv."""
    raw_file = _resolve_raw_dataset(raw_dir)
    print(f"Using real dataset source: {raw_file}")

    reg_csv = processed_dir / "regression_dataset.csv"
    X_clean, _ = load_and_prepare_dataset(raw_file, output_clean_csv=reg_csv)
    print(
        f"Sanitized dataset saved to {reg_csv} ({len(X_clean)} rows, {X_clean.shape[1]} features)"
    )

    grid_csv = processed_dir / "grid_features.csv"
    return reg_csv, (grid_csv if grid_csv.exists() else None)


def _clean_previous_artifacts(models_dir: Path) -> None:
    """Remove stale model, SHAP, prediction, and version artifacts before a production run."""
    for fname in (
        "best_model.pkl",
        "model_comparison.csv",
        "model_metadata.json",
        "model_versions.json",
    ):
        file_path = models_dir / fname
        if file_path.exists():
            file_path.unlink()

    for dirname in ("shap", "predictions", "versions"):
        dir_path = models_dir / dirname
        if dir_path.exists():
            shutil.rmtree(dir_path, ignore_errors=True)


def _register_initial_version(
    models_dir: Path, metadata: dict[str, Any], clean_previous: bool = False
) -> None:
    """Archive v1.0 artifacts and initialize model_versions.json history log."""
    versions_root = models_dir / "versions"
    if clean_previous and versions_root.exists():
        shutil.rmtree(versions_root, ignore_errors=True)

    version = str(metadata.get("version", "v1.0"))
    version_dir = versions_root / version
    version_dir.mkdir(parents=True, exist_ok=True)

    for fname in ("best_model.pkl", "model_comparison.csv", "model_metadata.json"):
        src_file = models_dir / fname
        if src_file.exists():
            shutil.copy2(src_file, version_dir / fname)

    shap_dir = models_dir / "shap"
    if shap_dir.exists():
        shutil.copytree(shap_dir, version_dir / "shap", dirs_exist_ok=True)

    registry_path = models_dir / "model_versions.json"
    with open(registry_path, "w", encoding="utf-8") as f:
        json.dump([metadata], f, indent=2, ensure_ascii=False)


def execute_pipeline(
    demo: bool = False,
    raw_dir: Path = Path("data/raw"),
    processed_dir: Path = Path("data/processed"),
    models_dir: Path = Path("models"),
) -> None:
    """Run full preprocessing, spatial training, SHAP explainability, and grid mapping."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    mode_label = "DEMO (Synthetic)" if demo else "PRODUCTION (Zaki Dataset)"
    print(f"Starting Parcel Valuation Pipeline [{mode_label}]...")

    if demo:
        reg_csv, grid_csv = _prepare_demo_inputs(processed_dir)
    else:
        _clean_previous_artifacts(models_dir)
        reg_csv, grid_csv = _prepare_real_inputs(raw_dir, processed_dir)

    comparison_df, metadata = run_training_pipeline(
        dataset_path=reg_csv,
        models_dir=models_dir,
        version="v1.0",
    )
    print(
        f"Best model selected: {metadata['model_name']} "
        f"(R2 = {metadata['r2']}, RMSE = {metadata['rmse_tl_m2']} TL/m2, "
        f"n = {metadata['n_samples']})"
    )

    shap_dir = models_dir / "shap"
    X_full, _ = load_and_prepare_dataset(reg_csv)
    generate_shap_explanations(
        model_path=models_dir / "best_model.pkl",
        X=X_full,
        output_dir=shap_dir,
    )
    print(f"SHAP importance tables and plots saved to {shap_dir}")

    if grid_csv is not None and grid_csv.exists():
        grid_output_path = models_dir / "predictions" / "grid_predictions.gpkg"
        generate_grid_valuation_map(
            grid_csv_path=grid_csv,
            model_path=models_dir / "best_model.pkl",
            metadata_path=models_dir / "model_metadata.json",
            output_gpkg_path=grid_output_path,
        )
        print(f"Grid valuation map saved to {grid_output_path}")
    else:
        print(
            f"[WARNING] grid_features.csv not found in '{processed_dir}'. "
            "Skipping grid valuation map generation."
        )

    _register_initial_version(models_dir, metadata, clean_previous=(not demo))
    print(
        f"Pipeline completed successfully! Artifacts ready in {models_dir}/ (version v1.0)."
    )
    print(comparison_df.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Execute CME434 Parcel Valuation ML & GIS Pipeline."
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Generate synthetic demo dataset and initial v1.0 artifacts for UI testing.",
    )
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    args = parser.parse_args()

    execute_pipeline(
        demo=args.demo,
        raw_dir=args.raw_dir,
        processed_dir=args.processed_dir,
        models_dir=args.models_dir,
    )


if __name__ == "__main__":
    main()
