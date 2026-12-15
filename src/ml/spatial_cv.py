import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold


def assign_spatial_blocks(X: pd.DataFrame, n_bins: int = 4) -> np.ndarray:
    """Divide the study area into an n_bins x n_bins grid and return a block ID per parcel."""
    if n_bins < 1:
        raise ValueError("n_bins must be at least 1.")

    if "x" in X.columns and "y" in X.columns:
        x_col, y_col = "x", "y"
    elif "longitude" in X.columns and "latitude" in X.columns:
        x_col, y_col = "longitude", "latitude"
    else:
        raise ValueError(
            "Dataset must contain either ('x', 'y') or ('longitude', 'latitude')."
        )

    x_vals = pd.to_numeric(X[x_col], errors="coerce")
    y_vals = pd.to_numeric(X[y_col], errors="coerce")

    if x_vals.isna().all() or y_vals.isna().all():
        raise ValueError("Coordinate columns cannot be completely empty.")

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
    groups = assign_spatial_blocks(X, n_bins=n_bins)
    unique_blocks = len(np.unique(groups))

    if unique_blocks < 2:
        raise ValueError(
            "At least 2 distinct spatial blocks are required for Spatial CV."
        )

    actual_splits = min(n_splits, unique_blocks)
    splitter = GroupKFold(n_splits=actual_splits)
    return list(splitter.split(X, y, groups=groups))
