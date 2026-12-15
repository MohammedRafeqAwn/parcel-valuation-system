import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from src.ml.preprocessing import (
    ALL_FEATURE_COLUMNS,
    build_preprocessor,
    load_and_prepare_dataset,
)
from src.ml.spatial_cv import get_spatial_cv_splits


def get_model_configs() -> dict[str, tuple[Any, dict[str, list[Any]]]]:
    """Return candidate regression models and their hyperparameter search spaces."""
    return {
        "Random Forest": (
            RandomForestRegressor(random_state=42, n_jobs=-1),
            {
                "model__n_estimators": [100, 200, 300],
                "model__max_depth": [None, 8, 12, 16],
                "model__min_samples_split": [2, 5, 10],
            },
        ),
        "XGBoost": (
            XGBRegressor(random_state=42, n_jobs=-1),
            {
                "model__n_estimators": [100, 200, 300],
                "model__max_depth": [3, 5, 7],
                "model__learning_rate": [0.03, 0.05, 0.1],
                "model__subsample": [0.8, 1.0],
            },
        ),
        "LightGBM": (
            LGBMRegressor(random_state=42, verbose=-1),
            {
                "model__n_estimators": [100, 200, 300],
                "model__max_depth": [-1, 6, 10],
                "model__learning_rate": [0.03, 0.05, 0.1],
                "model__num_leaves": [15, 31, 63],
            },
        ),
    }


def evaluate_predictions(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    """Compute R2 and RMSE (TL/m2) evaluation metrics."""
    r2 = float(r2_score(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    return {"r2": round(r2, 4), "rmse": round(rmse, 2)}


def _build_search(
    estimator: Any,
    param_grid: dict[str, list[Any]],
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
    n_iter: int,
) -> RandomizedSearchCV:
    """Create a RandomizedSearchCV pipeline for a single candidate model."""
    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("model", estimator),
        ]
    )
    return RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=param_grid,
        n_iter=n_iter,
        cv=cv_splits,
        scoring="r2",
        random_state=42,
        n_jobs=-1,
        refit=True,
    )


def train_and_compare_models(
    X: pd.DataFrame,
    y: pd.Series,
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
    n_iter: int = 8,
) -> tuple[str, Pipeline, pd.DataFrame]:
    """Evaluate models via Nested Spatial CV and fit the winning model on the full dataset."""
    configs = get_model_configs()
    results: list[dict[str, Any]] = []

    for model_name, (estimator, param_grid) in configs.items():
        oof_predictions = np.zeros(len(y), dtype=float)

        for train_idx, test_idx in cv_splits:
            X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
            X_test = X.iloc[test_idx]

            inner_splits = get_spatial_cv_splits(X_train, y_train, n_splits=3, n_bins=3)
            inner_search = _build_search(
                estimator, param_grid, inner_splits, n_iter=n_iter
            )
            inner_search.fit(X_train, y_train)
            oof_predictions[test_idx] = inner_search.predict(X_test)

        metrics = evaluate_predictions(y, oof_predictions)
        results.append(
            {
                "Model": model_name,
                "R2": metrics["r2"],
                "RMSE_TL_m2": metrics["rmse"],
            }
        )

    comparison_df = (
        pd.DataFrame(results)
        .sort_values(by="R2", ascending=False)
        .reset_index(drop=True)
    )
    winner_name = str(comparison_df.loc[0, "Model"])

    winner_estimator, winner_grid = configs[winner_name]
    final_search = _build_search(
        winner_estimator, winner_grid, cv_splits, n_iter=n_iter
    )
    final_search.fit(X, y)

    comparison_df["Best_Params"] = ""
    comparison_df.loc[0, "Best_Params"] = json.dumps(final_search.best_params_)
    return winner_name, final_search.best_estimator_, comparison_df


def save_training_artifacts(
    winner_name: str,
    winner_pipeline: Pipeline,
    comparison_df: pd.DataFrame,
    y: pd.Series,
    models_dir: str | Path = "models",
    version: str = "v1.0",
) -> dict[str, Any]:
    """Save best model pipeline, comparison table, and metadata JSON to disk."""
    out_dir = Path(models_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model_path = out_dir / "best_model.pkl"
    comparison_path = out_dir / "model_comparison.csv"
    metadata_path = out_dir / "model_metadata.json"

    joblib.dump(winner_pipeline, model_path)
    comparison_df.to_csv(comparison_path, index=False)

    winner_row = comparison_df.iloc[0]
    metadata: dict[str, Any] = {
        "model_name": winner_name,
        "version": version,
        "trained_at": datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "r2": float(winner_row["R2"]),
        "rmse_tl_m2": float(winner_row["RMSE_TL_m2"]),
        "study_area_median_tl_m2": round(float(y.median()), 2),
        "n_samples": len(y),
        "feature_columns": ALL_FEATURE_COLUMNS,
    }

    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    return metadata


def run_training_pipeline(
    dataset_path: str | Path = "data/processed/regression_dataset.csv",
    models_dir: str | Path = "models",
    version: str = "v1.0",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Execute end-to-end spatial ML training, evaluation, and artifact saving."""
    X, y = load_and_prepare_dataset(dataset_path)
    cv_splits = get_spatial_cv_splits(X, y, n_splits=5, n_bins=4)
    winner_name, winner_pipeline, comparison_df = train_and_compare_models(
        X, y, cv_splits
    )
    metadata = save_training_artifacts(
        winner_name=winner_name,
        winner_pipeline=winner_pipeline,
        comparison_df=comparison_df,
        y=y,
        models_dir=models_dir,
        version=version,
    )
    return comparison_df, metadata
