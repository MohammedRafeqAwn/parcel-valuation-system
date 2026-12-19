from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

TARGET_COLUMN = "unit_tl_m2"

PRIVATE_COLUMNS = [
    "id",
    "point_id",
    "ilan_no",
    "url",
    "ada_no",
    "parsel_no",
    "tkgm_file",
    "listing_date",
    "collection_date",
    "price_tl",
    "location_how",
    "location_note",
    "coord_source",
    "osm_neighbourhood",
]

NUMERIC_FEATURES = [
    "area_m2",
    "floor_area_ratio",
    "max_height_m",
    "latitude",
    "longitude",
    "x",
    "y",
    "ndvi_100m",
    "ndbi_100m",
    "mndwi_100m",
    "night_light_500m",
    "elevation_m",
    "slope_deg",
    "builtup_share_500m",
    "builtup_change_500m",
    "dist_city_center_m",
    "dist_main_road_m",
    "dist_public_transport_m",
    "dist_school_m",
    "dist_hospital_m",
    "dist_park_m",
    "dist_water_m",
]

CATEGORICAL_FEATURES = [
    "neighbourhood",
    "zoning_status",
    "title_deed_status",
    "seller_type",
    "land_cover",
]

ALL_FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def sanitize_for_public_release(df: pd.DataFrame) -> pd.DataFrame:
    """Remove private listing identifiers and metadata before saving processed datasets."""
    cols_to_drop = [col for col in PRIVATE_COLUMNS if col in df.columns]
    return df.drop(columns=cols_to_drop)


def validate_required_columns(df: pd.DataFrame, require_target: bool = True) -> None:
    """Ensure all expected feature columns (and optionally target) exist in the DataFrame."""
    required = set(ALL_FEATURE_COLUMNS)
    if require_target:
        required.add(TARGET_COLUMN)

    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")


def split_features_and_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separate clean feature matrix X from target vector y without target leakage."""
    validate_required_columns(df, require_target=True)

    clean_df = df.copy()
    clean_df[TARGET_COLUMN] = pd.to_numeric(clean_df[TARGET_COLUMN], errors="coerce")
    clean_df = clean_df.dropna(subset=[TARGET_COLUMN])
    clean_df = clean_df[clean_df[TARGET_COLUMN] > 0]

    X = clean_df[ALL_FEATURE_COLUMNS].copy()
    for col in NUMERIC_FEATURES:
        X[col] = pd.to_numeric(X[col], errors="coerce")
    for col in CATEGORICAL_FEATURES:
        X[col] = X[col].astype("object")

    y = clean_df[TARGET_COLUMN].astype(float)
    return X, y


def build_preprocessor() -> ColumnTransformer:
    """Create a leak-free scikit-learn ColumnTransformer for numeric and categorical features."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )
    return preprocessor


def _read_tabular_file(path: Path) -> pd.DataFrame:
    """Read a CSV or Excel dataset file into a DataFrame."""
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    raise ValueError(
        f"Unsupported dataset format '{suffix}'. Expected .csv, .xlsx, or .xls."
    )


def load_and_prepare_dataset(
    csv_path: str | Path,
    output_clean_csv: str | Path | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Load dataset from disk, optionally export sanitized CSV, and return (X, y)."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found at: {path}")

    raw_df = _read_tabular_file(path)
    sanitized_df = sanitize_for_public_release(raw_df)
    X, y = split_features_and_target(sanitized_df)

    if output_clean_csv is not None:
        clean_export = X.copy()
        clean_export[TARGET_COLUMN] = y.to_numpy()
        out_path = Path(output_clean_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        clean_export.to_csv(out_path, index=False)

    return X, y
