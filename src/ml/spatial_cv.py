import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold


def _extract_valid_coordinates(
    X: pd.DataFrame,
    x_col: str,
    y_col: str,
) -> tuple[pd.Series, pd.Series] | None:
    """Return numeric (x, y) series if both columns exist and are not completely empty."""
    if x_col not in X.columns or y_col not in X.columns:
        return None

    x_vals = pd.to_numeric(X[x_col], errors="coerce")
    y_vals = pd.to_numeric(X[y_col], errors="coerce")

    if x_vals.isna().all() or y_vals.isna().all():
        return None

    return x_vals, y_vals


def assign_spatial_blocks(X: pd.DataFrame, n_bins: int = 4) -> np.ndarray:
    """Divide the study area into an n_bins x n_bins grid and return a block ID per parcel."""
    if n_bins < 1:
        raise ValueError("n_bins must be at least 1.")

    coords = _extract_valid_coordinates(X, "x", "y") or _extract_valid_coordinates(
        X, "longitude", "latitude"
    )
    if coords is None:
        raise ValueError(
            "Dataset must contain valid ('x', 'y') or ('longitude', 'latitude') coordinates."
        )

    x_vals, y_vals = coords
    x_vals = x_vals.fillna(x_vals.median())
    y_vals = y_vals.fillna(y_vals.median())

    col_bins = (
        np.zeros(len(x_vals), dtype=int)
        if x_vals.nunique() <= 1
        else pd.cut(x_vals, bins=n_bins, labels=False).to_numpy(dtype=int)
    )
    row_bins = (
        np.zeros(len(y_vals), dtype=int)
        if y_vals.nunique() <= 1
        else pd.cut(y_vals, bins=n_bins, labels=False).to_numpy(dtype=int)
    )

    return row_bins * n_bins + col_bins


def get_spatial_cv_splits(
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int = 5,
    n_bins: int = 4,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Generate (train_indices, test_indices) splits grouped by spatial grid blocks."""
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2.")
    if len(X) != len(y):
        raise ValueError("X and y must have the same number of rows.")

    groups = assign_spatial_blocks(X, n_bins=n_bins)
    unique_blocks = len(np.unique(groups))

    if unique_blocks < 2:
        raise ValueError(
            "At least 2 distinct spatial blocks are required for Spatial CV."
        )

    actual_splits = min(n_splits, unique_blocks)
    splitter = GroupKFold(n_splits=actual_splits)
    return list(splitter.split(X, y, groups=groups))
