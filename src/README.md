# Backend & Machine Learning Pipeline (`src/`)

**Course:** CME434 Geographic Information Systems — Department of Computer Engineering, Karabük University  
**Project Title:** A GIS and ML-Based Land Parcel Valuation System for Decision Support  
**Supervisor:** Dr. Öğr. Üyesi Sohaib K. M. Abujayyab  
**Section Owner:** Mohammed Rafeq Ali Awn (Mohammed Awn) — Backend, ML Pipeline & GitHub Management  
**Collaborators:** Mohamed Zaki (Data Collection & Local GIS Layers) · Qutaiba (Frontend, Integration & Final Report)  
**Target Deadline:** December 20, 2026  

---

## 1. Purpose & Architecture

This directory contains the standalone Python backend and spatial machine learning pipeline that powers parcel valuation, price index mapping, fair-price checks, What-If scenario simulation, data validation, local retraining, and result exports — **without any external API calls at runtime** (no Google Earth Engine or Google Maps API calls during app execution).

```text
src/
├── README.md                  # This documentation
├── ml/
│   ├── preprocessing.py       # Schema validation, privacy sanitization, leak-free ColumnTransformer
│   ├── spatial_cv.py          # Spatial grid blocking (GroupKFold) preventing coordinate leakage
│   ├── trainer.py             # Nested Spatial Block CV, tuning & comparison (RF, XGBoost, LightGBM)
│   ├── explainer.py           # SHAP TreeExplainer importance table & plots
│   └── grid_predictor.py      # Full-grid prediction, Price Index (median = 100.0) & GPKG export
└── backend/
    ├── __init__.py            # Public exports for Frontend integration
    ├── spatial_extractor.py   # Local raster/vector feature extraction (EPSG:4326 -> EPSG:32635)
    ├── valuation_service.py   # Single-point valuation, fair-price check, What-If, filtering, export
    └── retrain_service.py     # Upload validation, atomic retraining, versioning & rollback
```

Orchestration entry point: `scripts/run_pipeline.py` (supports `--demo` for synthetic smoke tests and production mode by default).

---

## 2. Dataset & Local GIS Layers

### 2.1 Training Dataset (Kept Local — Not Published to GitHub)
- Raw source: `data/raw/regression_dataset.csv` (ignored via `.gitignore`).
- Sanitized local copy: `data/processed/regression_dataset.csv` (untracked via `git rm --cached` and ignored via `.gitignore`).
- Total listings collected: **311** (`valid_inside`: **302**, `distinct_coordinates`: **268**).
- Sanitized modeling shape: **`(302, 28)`** — **27 features** (22 numeric + 5 categorical) + **1 target** (`unit_tl_m2`).
- Missing values in the joined/sanitized 28-column dataset:
  - `floor_area_ratio` (`Emsal`): **154** missing
  - `max_height_m` (`Gabari`): **218** missing
  - All other 26 columns: **0** missing *(compared to 8 missing coordinates and 11 missing RS/GIS rows prior to spatial join)*.
  - Missing values are left as `NaN` in the dataset and imputed **only inside the ML pipeline** via `SimpleImputer(strategy="median")` to avoid leakage or fabricated values.
- **English Categorical Schema (actual dataset distributions):**
  - `zoning_status` (15 classes): `Residential` (117), `Villa` (76), `Farmland` (38), `Residential+Commercial` (24), `Commercial` (13), `Warehouse` (9), `Land` (6), `Industrial` (6), `Unspecified` (4), `Vineyard & Garden` (3), `Sports area` (2), `Mass Housing` (1), `Cultural facility` (1), `Tourism+Commercial` (1), `Education` (1).
  - `title_deed_status`: `Shared` (162 — **53.6%**, mode), `Individual` (137 — 45.4%), `No deed record` (3 — 1.0%).
  - `seller_type`: `Real estate agency` (278 — **92.1%**), `Owner` (24 — 7.9%).
  - `land_cover` (integer codes): `30` (137), `50` (92), `40` (35), `10` (35), `20` (2), `60` (1).

### 2.2 Public Spatial Grid & Local Layers (Committed to GitHub)
- **`data/processed/grid_features.csv`**: **139,153** cells × **22** columns (`grid_id` + 21 spatial features), **0** nulls, **28.79 MB**, `grid_without_neighbourhood: 0`.
- **`data/local_layers/`** (**19 files** total; `17 / 17` feature layers verified locally by `get_layers_status()`):
  - **9 feature rasters (`.tif`)**: `ndvi_100m`, `ndbi_100m`, `mndwi_100m`, `night_light_500m`, `elevation_m`, `slope_deg`, `builtup_share_500m`, `builtup_change_500m` (`NoData = -9999.0`), and `land_cover` (`NoData = 0.0`). Each has **376,092** valid cells.
  - **1 RGB reference raster**: `sentinel2_rgb_raw.tif`.
  - **9 vector layers (`.gpkg`)**: `city_center` (1 feature; operational municipal town-hall footprint centroid), `main_roads` (10,963), `public_transport` (6,791), `schools` (1,259), `hospitals` (140), `parks` (1,683), `water` (278), `neighbourhoods.gpkg`, and `study_area.gpkg`.
- Coordinate Reference Systems: `EPSG:4326` (WGS84 for inputs, GeoJSON, and GPKG outputs) and `EPSG:32635` (projected metric CRS for distance and spatial calculations).

### 2.3 The 27 Model Features
- **Numeric (22):** `area_m2`, `floor_area_ratio`, `max_height_m`, `latitude`, `longitude`, `x`, `y`, `ndvi_100m`, `ndbi_100m`, `mndwi_100m`, `night_light_500m`, `elevation_m`, `slope_deg`, `builtup_share_500m`, `builtup_change_500m`, `dist_city_center_m`, `dist_main_road_m`, `dist_public_transport_m`, `dist_school_m`, `dist_hospital_m`, `dist_park_m`, `dist_water_m`.
- **Categorical (5):** `neighbourhood`, `zoning_status`, `title_deed_status`, `seller_type`, `land_cover`.
- **Target:** `unit_tl_m2` (`TL/m²`).
- **Encoded feature count:** **65** features after `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`.

---

## 3. ML Training, Spatial CV & Results (`v1.0`)

- **Pipeline:** `ColumnTransformer` (median imputation for numeric; `"Unknown"` constant imputation + One-Hot encoding for categorical) chained with the estimator inside a scikit-learn `Pipeline`.
- **Spatial Validation:** Nested Spatial Block CV via `GroupKFold` on spatial coordinate bins (`outer: n_splits=5, n_bins=4`; `inner: n_splits=3, n_bins=3`), keeping duplicate coordinates (302 listings vs. 268 distinct coordinates) inside the same block to eliminate spatial leakage.
- **Hyperparameter Tuning:** `RandomizedSearchCV(n_iter=8, scoring="r2", random_state=42)` executed for **all three candidate models**. The winning pipeline is then refit on the full dataset via outer CV search.
- **Trained At:** `2026-12-19 07:26:56 UTC` · **Version:** `v1.0` · **Samples (`n`):** `302` · **Listing Median:** `21,810.81 TL/m²`

### Model Comparison (`models/model_comparison.csv`)

| Model | Spatial CV `R²` | Spatial CV `RMSE (TL/m²)` | Logged `Best_Params` |
| :--- | :---: | :---: | :--- |
| **Random Forest (Selected)** | **0.5519** | **16,040.36** | `{"model__n_estimators": 200, "model__min_samples_split": 5, "model__max_depth": 8}` |
| XGBoost | 0.5148 | 16,691.02 | *(not logged — CSV saves winner params only)* |
| LightGBM | 0.4972 | 16,990.50 | *(not logged — CSV saves winner params only)* |

> **Note:** All three models were tuned with `RandomizedSearchCV`; `model_comparison.csv` currently writes `Best_Params` only for the winning model (`Random Forest`).

### SHAP Explainability (`models/shap/`)
Generated with `shap.TreeExplainer` on the winning Random Forest model. Top 10 features by `Mean_Abs_SHAP` (`TL/m²`):

| Rank | Feature | Mean \|SHAP\| (`TL/m²`) |
| :---: | :--- | :---: |
| 1 | `title_deed_status_Shared` | 6,205.46 |
| 2 | `dist_hospital_m` | 4,407.86 |
| 3 | `elevation_m` | 1,959.61 |
| 4 | `dist_city_center_m` | 1,613.45 |
| 5 | `title_deed_status_Individual` | 1,518.10 |
| 6 | `longitude` | 1,442.10 |
| 7 | `x` | 1,227.47 |
| 8 | `dist_public_transport_m` | 696.96 |
| 9 | `mndwi_100m` | 676.34 |
| 10 | `floor_area_ratio` | 627.52 |

> **Note:** Both `longitude` and projected `x` appear in the top 10 because they capture the same east–west geographic gradient across the study area.

### Generated Artifacts (`models/`)
- `models/best_model.pkl` (`2.2 MB`)
- `models/model_comparison.csv`
- `models/model_metadata.json`
- `models/model_versions.json`
- `models/shap/shap_feature_importance.csv`, `shap_summary.png` (`0.3 MB`), `shap_importance_bar.png` (`0.13 MB`)
- `models/predictions/grid_predictions.gpkg` (`50.52 MB`)
- `models/versions/v1.0/` (archived copy of model, comparison CSV, metadata JSON, and SHAP outputs)

---

## 4. Grid Valuation Map & Price Index (`median = 100.0`)

Because `grid_features.csv` provides only spatial features (no parcel attributes), predictions on the **139,153** grid cells apply a documented **reference parcel** aligned across both `grid_predictor.py` and `spatial_extractor.py`:

- `area_m2`: `500.0`
- `zoning_status`: `"Residential"` (most frequent class: `117/302`)
- `title_deed_status`: `"Shared"` (dataset mode: `162/302`)
- `seller_type`: `"Real estate agency"` (most frequent class: `278/302`)
- `floor_area_ratio` & `max_height_m`: kept as **`NaN`** (`139,153 / 139,153` null in output) and imputed inside the ML pipeline at prediction time only.

**Why `"Shared"` and grid-median normalization?**  
`title_deed_status_Shared` is the top SHAP driver (`6,205.46 TL/m²`). Using `"Individual"` as the uniform grid default inflated the full-grid median to `41,346.31 TL/m²` and placed `87.4%` (`121,615 / 139,153`) of cells into `High (> 125)` against the listing median (`21,810.81 TL/m²`). Sensitivity testing on a 5,000-cell sample confirmed this effect:
- `(Individual, Residential)`: median `41,028.76` · idx median `188.11` · `>125`: `86.9%`
- `(Individual, Farmland)`: median `40,022.55` · idx median `183.5` · `>125`: `86.5%`
- `(Shared, Residential)`: median `20,764.34` · idx median `95.2` · `>125`: `36.7%`
- `(Shared, Farmland)`: median `20,452.93` · idx median `93.78` · `>125`: `33.4%`

Switching the default reference deed to the mode (`"Shared"`) and normalizing `grid_predictions.gpkg` by the **predicted grid median (`20,689.11 TL/m²`)** yields an exact **`price_index` median of `100.0`** on the map.

### Final Grid Map Statistics (`models/predictions/grid_predictions.gpkg`)
- **Rows / Columns:** `139,153` rows × `32` columns (`0` null predictions)
- **Predicted Unit Price (`TL/m²`):** min `6,047.23` · median **`20,689.11`** · max `82,258.11`
- **Price Index (`median = 100.0`):** min `29.23` · median **`100.0`** · max `397.59`
- **Value Class Distribution:**
  - `High (> 125)`: `54,243` (`38.98%`)
  - `Above Median (105-125)`: `10,770` (`7.74%`)
  - `Median Tier (95-105)`: `10,926` (`7.85%`)
  - `Below Median (80-95)`: `10,506` (`7.55%`)
  - `Low (< 80)`: `52,708` (`37.88%`)
- **Grid vs. Click Parity Check:** Verified exact match (`18,482.96 TL/m²` on the grid vs. `18,482.96 TL/m²` via `evaluate_point()`).

> **Note:** The bipolar distribution (~39% High, ~38% Low, ~23% middle tiers) reflects spatial contrast across serviced/central vs. peripheral/rural portions of the study area.

---

## 5. Backend API Surface (`from src.backend import ...`)

All public symbols are exported from `src/backend/__init__.py` without modifying function names or return schemas:

- **Spatial Extraction (`spatial_extractor.py`)**
  - `get_layers_status(layers_dir="data/local_layers")` → verifies availability of all 17 local feature layers.
  - `project_to_metric(latitude, longitude)` → validates WGS84 range and projects to `EPSG:32635`.
  - `extract_features_for_point(latitude, longitude, layers_dir="data/local_layers", parcel_overrides=None)` → builds a 1-row 27-feature DataFrame from local rasters/vectors (guards against `NaN`/`inf`/`<= -9999.0` and `land_cover == 0.0`, skips redundant `to_crs` when already `EPSG:32635`, and emits a `UserWarning` if any fallback default is ever used).
- **Valuation Services (`valuation_service.py`)**
  - `ADVISORY_DISCLAIMER` → mandatory non-appraisal guidance notice.
  - `load_model_and_metadata(model_path, metadata_path)`
  - `evaluate_point(latitude, longitude, parcel_overrides=None, layers_dir="data/local_layers", ...)` → returns `coordinates`, `neighbourhood`, `predicted_tl_m2`, `total_estimated_tl`, `price_index`, `value_class`, `confidence_interval_tl_m2` (`± RMSE`), `model_info`, `extracted_features`, and `disclaimer`.
  - `check_fair_price(asking_tl_m2, predicted_tl_m2, tolerance=0.15)` → labels `Underpriced (Good Deal)`, `Fair Price`, or `Overpriced` with `np.isfinite()` checks.
  - `simulate_scenario(base_features_df, scenario_changes, ...)` → What-If delta analysis across any of the 27 features (allows `Emsal`/`Gabari` as `NaN`/`None`).
  - `filter_valuation_dataset(df, neighbourhood, zoning_status, value_class, min_price_tl_m2, max_price_tl_m2, min_price_index, max_price_index, min_area_m2, max_area_m2)`
  - `summarize_valuation_subset(df)`
  - `export_valuation_results(df, export_format="csv", output_path=None)` → exports CSV or GeoJSON (`EPSG:4326`).
- **Validation & Retraining (`retrain_service.py`)**
  - `validate_uploaded_parcels(source, filename=None)` → supports `.csv`, `.gpkg`, `.geojson`, `.json`; catches empty CSVs; extracts `longitude`/`latitude` from `Point` geometries if missing; sanitizes private columns; validates WGS84/UTM coordinate bounds and positive finite `unit_tl_m2`; reports `rejected_invalid_coordinates` and `rejected_invalid_target`.
  - `retrain_with_new_data(uploaded_source, ..., merge_with_existing=True)` → enforces `MIN_TRAINING_SAMPLES = 12`, backs up and rolls back `regression_dataset.csv` if training fails, increments version (`v1.0` → `v1.1`), updates model/SHAP/grid map/archive, and returns `previous_metadata` alongside `metadata` for before/after comparison.
  - `list_model_versions(models_dir="models")`

---

## 6. Privacy & Data-Leakage Safeguards

Public repositories and Zenodo archives must **not** expose raw listing identifiers (`ilan_no`, `url`, etc.). Enforcement is double-layered:

1. **Blocklist (`PRIVATE_COLUMNS` in `preprocessing.py`):** drops `id`, `point_id`, `ilan_no`, `url`, `ada_no`, `parsel_no`, `tkgm_file`, `listing_date`, `collection_date`, `price_tl`, `location_how`, `location_note`, `coord_source`, and `osm_neighbourhood`.
2. **Allowlist:** `split_features_and_target()` and `validate_uploaded_parcels()` keep strictly the 27 model features plus `unit_tl_m2` (any extra uploaded column such as seller name or phone number is automatically dropped).
3. **Git Separation:** `data/raw/` and `data/processed/regression_dataset.csv` are excluded via `.gitignore` (and `regression_dataset.csv` was removed from Git tracking with `git rm --cached`). Keep `ilan_no` and `url` strictly in the private report appendix.
4. **Verified Privacy Audit (December 19, 2026):** `0` sensitive columns or tokens found in `grid_predictions.gpkg`, `model_metadata.json`, `best_model.pkl` (65 encoded features), and local `data/processed/regression_dataset.csv` (28 columns).

> **Note on assignment wording:** While page 2 mentions `ilan_no` in `regression_dataset.csv`, page 4 explicitly forbids publishing raw listings, `URLs`, or `İlan No` on GitHub/Zenodo and directs teams to keep them in the private report appendix. This repository follows page 4 strictly.

---

## 7. Key Methodological Notes & Integration Checklist for Frontend / Report

1. **Price Index Denominator Difference (5.14%):**
   - `grid_predictions.gpkg` normalizes `price_index` against the **predicted grid median (`20,689.11 TL/m²`)**, ensuring the map satisfies `study-area median = 100.0`.
   - `evaluate_point()` in `valuation_service.py` normalizes against the **actual listing median (`21,810.81 TL/m²`)** stored in `model_metadata.json`.
   - Difference: `1,121.70 TL/m²` (`5.14%`). Example: at `18,482.96 TL/m²`, map index = `89.34` vs. click index = `84.74` (both `Below Median (80-95)`). Near cutoff thresholds (e.g., `20,000.00 TL/m²`), tier labels can differ (`96.67` `Median Tier` on map vs. `91.70` `Below Median` on click). Document both reference medians clearly in the UI legend/tooltip and final report.
2. **Row 0 In-Sample Sensitivity Check:** For Row 0 (`Tepeören`, actual `5,405.41 TL/m²`, `Farmland`, `Shared`), calling `evaluate_point()` with coordinate-only defaults (prior `Individual`/`Residential` setting) predicted `29,048.85 TL/m²` (`price_index = 133.19`), whereas supplying real parcel attributes predicted `11,309.77 TL/m²`. *(In-sample diagnostic only — Spatial CV remains the valid evaluation metric.)*
3. **Zoning Categories in Listings:** The collected `"Satılık Arsa"` dataset includes `Farmland` (38) and `Vineyard & Garden` (3) in `zoning_status`; document this transparently in the report.
4. **Uniform Grid Zoning Filter:** `grid_predictions.gpkg` assumes uniform `zoning_status = "Residential"`, so multi-zoning filtering applies meaningfully only to parcel/listing tables, not the grid layer.
5. **Total Budget Search & Best-Value Ranking:** `filter_valuation_dataset()` filters by unit price (`TL/m²`), area (`m²`), zoning, neighbourhood, value class, and price index. Total budget filtering (`predicted_tl_m2 * area_m2 <= max_budget_tl`) and sorting by best value (lowest `price_index`) should be implemented in the Frontend.
6. **Hosting & Retraining Note:** Because `data/processed/regression_dataset.csv` is excluded from public GitHub, calling `retrain_with_new_data()` on a cloud host without that file will train solely on the newly uploaded dataset (requires `>= 12` valid rows).
7. **Export Safety:** `export_valuation_results()` exports whichever DataFrame the caller passes; Frontend code must pass only sanitized or grid DataFrames.
8. **Mandatory Rubric Elements for Frontend, Root README & Report:**
   - Project title, all student names + student numbers, and `"Supervisor: Dr. Öğr. Üyesi Sohaib K. M. Abujayyab"` on every page, root `README.md`, report cover page, and Zenodo archive.
   - Display `ADVISORY_DISCLAIMER` prominently, provide a clear Price Index legend (`median = 100`), provide a downloadable upload template (`.csv`/`.geojson`), show before/after retraining metrics with version and date, and keep any online basemap optional.
   - Include `data_dictionary.md`, `value_points` layers (sanitized if public), Global Moran's I / LISA outputs, Sentinel-2 RGB date annotation, listing collection dates, grid cell size, and data-access instructions in the team's data/report deliverables.
   - Merge Frontend packages into `requirements.txt` prior to cloud deployment.
9. **GitHub File Size Notice:** `models/predictions/grid_predictions.gpkg` is `50.52 MB`, which triggers GitHub's 50 MB advisory warning but remains safely under the 100 MB hard limit.

---

## 8. Running & Reproducing Locally

Tested on **Python 3.14.7** with all 15 pinned Backend/ML dependencies in `requirements.txt` (`pandas`, `numpy`, `scikit-learn`, `xgboost`, `lightgbm`, `joblib`, `shap`, `matplotlib`, `geopandas`, `shapely`, `pyproj`, `rasterio`, `scipy`, `openpyxl`, `ipykernel`).

```powershell
# Run full production pipeline (reads data/raw/regression_dataset.csv and data/processed/grid_features.csv)
python -m scripts.run_pipeline

# Run synthetic demo pipeline for UI testing without private data
python -m scripts.run_pipeline --demo

# Regenerate only grid_predictions.gpkg without retraining v1.0
python -c "from src.ml.grid_predictor import generate_grid_valuation_map; generate_grid_valuation_map('data/processed/grid_features.csv')"
```

**Verified Test Summary (December 19, 2026):**
- `get_layers_status()`: `17 / 17` local layers present; `Fallback warnings: []`.
- `check_fair_price()` (+25% asking): `Overpriced`.
- `simulate_scenario()` (`floor_area_ratio=1.5`, `dist_park_m=100.0`): `+2,697.08 TL/m²` (`+9.28%`).
- `validate_uploaded_parcels()` (`latitude=999.0`): rejected cleanly (`invalid coordinates: 2`).
- `export_valuation_results(..., "geojson")`: `True`.
- Temporary `retrain_with_new_data()` reproducibility check (`250 + 52 = 302` rows): reproduced **`R² = 0.5519`** identically.
- Minor harmless warning observed during training: `sklearn.utils.parallel.delayed` `UserWarning` from scikit-learn/joblib parallel execution (does not affect results).