import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold


def assign_spatial_blocks(X: pd.DataFrame, n_bins: int = 4) -> np.ndarray:
    """Divide the study area into an n_bins x n_bins grid and return a block ID per parcel."""
    if "x" in X.columns and "y" in X.columns:
        x_col, y_col = "x", "y"
    else:
        x_col, y_col = "longitude", "latitude"

    x_vals = X[x_col].fillna(X[x_col].median())
    y_vals = X[y_col].fillna(X[y_col].median())

    col_bins = pd.cut(x_vals, bins=n_bins, labels=False)
    row_bins = pd.cut(y_vals, bins=n_bins, labels=False)

    block_ids = (row_bins * n_bins + col_bins).to_numpy(dtype=int)
    return block_ids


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
