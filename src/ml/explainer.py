from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline

from src.ml.preprocessing import validate_required_columns


def extract_model_and_transformed_data(
    pipeline: Pipeline,
    X: pd.DataFrame,
) -> tuple[object, np.ndarray, list[str]]:
    """Extract inner tree estimator, transformed feature matrix, and clean feature names."""
    validate_required_columns(X, require_target=False)

    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]

    X_transformed = preprocessor.transform(X)
    raw_names = preprocessor.get_feature_names_out()
    clean_names = [name.split("__", 1)[-1] for name in raw_names]
    return model, X_transformed, clean_names


def compute_shap_values(
    model: object,
    X_transformed: np.ndarray,
    feature_names: list[str],
) -> tuple[np.ndarray, pd.DataFrame]:
    """Compute SHAP values and return a ranked feature importance DataFrame."""
    explainer = shap.TreeExplainer(model)
    shap_values = np.asarray(explainer.shap_values(X_transformed))
    if shap_values.ndim == 3:
        shap_values = shap_values[:, :, 0]

    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    importance_df = (
        pd.DataFrame(
            {
                "Feature": feature_names,
                "Mean_Abs_SHAP": np.round(mean_abs_shap, 2),
            }
        )
        .sort_values(by="Mean_Abs_SHAP", ascending=False)
        .reset_index(drop=True)
    )
    return shap_values, importance_df


def save_shap_plots(
    shap_values: np.ndarray,
    X_transformed: np.ndarray,
    feature_names: list[str],
    output_dir: Path,
    max_display: int = 15,
) -> dict[str, str]:
    """Generate and save SHAP beeswarm and bar summary plots as PNG files."""
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "shap_summary.png"
    bar_path = output_dir / "shap_importance_bar.png"

    plt.figure(figsize=(10, 6))
    shap.summary_plot(
        shap_values,
        X_transformed,
        feature_names=feature_names,
        max_display=max_display,
        show=False,
    )
    plt.tight_layout()
    plt.savefig(summary_path, dpi=300, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(10, 6))
    shap.summary_plot(
        shap_values,
        X_transformed,
        feature_names=feature_names,
        plot_type="bar",
        max_display=max_display,
        show=False,
    )
    plt.tight_layout()
    plt.savefig(bar_path, dpi=300, bbox_inches="tight")
    plt.close()

    return {
        "summary_plot": str(summary_path),
        "bar_plot": str(bar_path),
    }


def generate_shap_explanations(
    model_path: str | Path,
    X: pd.DataFrame,
    output_dir: str | Path = "models/shap",
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Load saved best model pipeline and generate SHAP plots and importance table."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Trained model not found at: {path}")

    pipeline: Pipeline = joblib.load(path)
    out_path = Path(output_dir)

    model, X_transformed, feature_names = extract_model_and_transformed_data(
        pipeline, X
    )
    shap_values, importance_df = compute_shap_values(
        model, X_transformed, feature_names
    )

    out_path.mkdir(parents=True, exist_ok=True)
    csv_path = out_path / "shap_feature_importance.csv"
    importance_df.to_csv(csv_path, index=False)

    plot_paths = save_shap_plots(shap_values, X_transformed, feature_names, out_path)
    plot_paths["importance_csv"] = str(csv_path)
    return importance_df, plot_paths
