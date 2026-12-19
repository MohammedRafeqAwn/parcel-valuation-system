
# LandScope

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25420913.svg)](https://doi.org/10.5281/zenodo.25420913)
[![Streamlit](https://img.shields.io/badge/Streamlit-Live%20Application-FF4B4B)](https://landscope-cme434.streamlit.app)
[![Release](https://img.shields.io/badge/Release-v1.0.0-blue)](https://github.com/MohammedRafeqAwn/parcel-valuation-system/releases/tag/v1.0.0)
[![License](https://img.shields.io/badge/Code%20License-MIT-green)](LICENSE)

## A GIS and ML-Based Land Parcel Valuation System for Decision Support

**Course:** CME434 Geographic Information Systems, Karabük University  
**Department:** Computer Engineering  
**Supervisor:** Dr. Öğr. Üyesi Sohaib K. M. Abujayyab

### Team Members

| Name | Student Number |
| --- | --- |
| Mohammed Rafeq Ali Awn | 2310213504 |
| Mohammed Zaki | 2310213507 |
| Qutaiba Almokaddam | 2210213597 |

### Project Resources

| Project Resource | Link |
| --- | --- |
| Source Code | [GitHub Repository](https://github.com/MohammedRafeqAwn/parcel-valuation-system) |
| Hosted Application | [Live Streamlit Application](https://landscope-cme434.streamlit.app) |
| Final Release | [GitHub Release v1.0.0](https://github.com/MohammedRafeqAwn/parcel-valuation-system/releases/tag/v1.0.0) |
| Zenodo Record | [Archived Software](https://zenodo.org/records/25420913) |
| Version DOI | [10.5281/zenodo.25420913](https://doi.org/10.5281/zenodo.25420913) |
| Concept DOI | [10.5281/zenodo.25420912](https://doi.org/10.5281/zenodo.25420912) |
| Code License | [MIT License](LICENSE) |
| GIS Data Licenses | [Licenses and Attribution](docs/gis/LICENSES_AND_ATTRIBUTION.md) |

## 1. Project Overview

LandScope is a web-based Geographic Information System (GIS) and machine learning decision-support application for land parcel valuation in Türkiye. It combines land parcel characteristics, spatial accessibility and environmental features to estimate land prices in Turkish lira per square metre (TL/m²).

The system is designed for land buyers, appraisers, municipalities and urban planners. Users can explore estimated land values on a map, compare asking prices with model predictions, search for suitable parcels and examine possible changes in land value under different planning scenarios.

The system also supports the analysis of valuation patterns relevant to urban planning, taxation and expropriation decisions.

> **Advisory Notice:** Model predictions are provided for decision-support purposes only. They do not constitute an official real estate appraisal by a licensed valuation expert.
>
> **Current Model:** Random Forest v1.0 is trained on real land listing data from Tuzla, İstanbul. Predictions are based on asking prices, not verified transaction prices.

## 2. Application Features

| Page | Function |
| --- | --- |
| Overview | Displays summary statistics, project information and valuation indicators. |
| Interactive Map | Provides interactive GIS maps, parcel exploration, predicted values and spatial information. |
| Fair Price | Compares the asking price with the estimated value and classifies it as Underpriced, Fair or Overpriced. |
| Land Search | Filters available prediction locations or authorized listing data by budget, area, zoning status and value class. |
| Scenarios | Examines changes in predicted land value when planning inputs such as Emsal or proximity to a park or transport station change. |
| Price Index | Displays relative land values using the median grid prediction as the reference index of 100. |
| Data Management | Supports data upload, validation, session retraining, model version information and performance comparison. |
| About | Presents project details, methodology, privacy limitations and local GIS layer availability. |

The application provides downloadable public grid valuation results. Manual location input and spatial prediction are available without access to the private regression dataset.

The public application is accessible through:

https://landscope-cme434.streamlit.app

No local Python installation is required to use the hosted application.

## 3. GIS and Data Preparation

The study area is Tuzla, İstanbul, Türkiye.

The original dataset was collected manually from publicly visible land-for-sale advertisements. Parcel attributes were combined with remote sensing and spatial accessibility features.

### Dataset Summary

| Property | Value |
| --- | --- |
| Study Area | Tuzla, İstanbul, Türkiye |
| Collected Records | 311 |
| Training Observations | 302 |
| Distinct Training Locations | 268 |
| Model Feature Schema | 27 Predictors |
| Required Local GIS Layers | 17 |
| Prediction Grid Resolution | 30 m |
| Prediction Grid Cells | 139,153 |
| Geographic Coordinate System | EPSG:4326 |
| Projected Coordinate System | EPSG:32635 |

### GIS Methodology

The GIS preparation follows the course methodology:

1. Select a study area with sufficient land listings.
2. Collect land-for-sale listings manually during a documented period.
3. Record parcel coordinates, area, asking price, zoning information and relevant parcel attributes.
4. Visualize a recent Sentinel-2 RGB image and document its acquisition date.
5. Prepare valuation features using parcel attributes, remote sensing and GIS accessibility.
6. Combine the features into a spatial regression dataset.
7. Document data sources, dates, units, resolutions and processing methods.
8. Examine spatial autocorrelation using Global Moran's I and Local Indicators of Spatial Association (LISA).
9. Prepare a regular spatial prediction grid for land value mapping.

### Target Variable

The regression target is the unit asking price of land:

**Unit Land Price (TL/m²) = Total Asking Price (TL) / Parcel Area (m²)**

### Remote Sensing Features

| Feature | Description |
| --- | --- |
| NDVI | Vegetation conditions within a 100 m buffer. |
| NDBI | Built-up characteristics within a 100 m buffer. |
| MNDWI | Water-related characteristics within a 100 m buffer. |
| Night Lights | Nighttime light intensity within a 500 m buffer. |
| Elevation | Terrain elevation in metres. |
| Slope | Terrain slope in degrees. |
| Land Cover | Dominant land-cover category. |
| Built-up Share | Built-up fraction within a 500 m buffer. |
| Built-up Change | Change in built-up characteristics within a 500 m buffer. |

Google Earth Engine is used during GIS data preparation.

The selected Sentinel-2 RGB image is dated December 14, 2026.

Runtime feature extraction and valuation use locally stored raster and vector layers.

### Spatial Accessibility Features

| Feature | Description |
| --- | --- |
| Distance to City Centre | Distance to the selected city centre reference location. |
| Distance to Main Roads | Distance to the nearest relevant main road. |
| Distance to Public Transport | Distance to the nearest relevant public transport feature. |
| Distance to Schools | Distance to the nearest school feature. |
| Distance to Hospitals | Distance to the nearest hospital feature. |
| Distance to Parks | Distance to the nearest park feature. |
| Distance to Water | Distance to the nearest relevant water feature. |
| Neighbourhoods | Administrative neighbourhood polygons. |

Spatial distances are calculated using the projected coordinate system EPSG:32635.

### Local GIS Layers

The application uses the following 17 required local GIS layers.

| No. | File | Type |
| --- | --- | --- |
| 1 | `ndvi_100m.tif` | Raster |
| 2 | `ndbi_100m.tif` | Raster |
| 3 | `mndwi_100m.tif` | Raster |
| 4 | `night_light_500m.tif` | Raster |
| 5 | `elevation_m.tif` | Raster |
| 6 | `slope_deg.tif` | Raster |
| 7 | `land_cover.tif` | Raster |
| 8 | `builtup_share_500m.tif` | Raster |
| 9 | `builtup_change_500m.tif` | Raster |
| 10 | `city_center.gpkg` | Vector |
| 11 | `main_roads.gpkg` | Vector |
| 12 | `public_transport.gpkg` | Vector |
| 13 | `schools.gpkg` | Vector |
| 14 | `hospitals.gpkg` | Vector |
| 15 | `parks.gpkg` | Vector |
| 16 | `water.gpkg` | Vector |
| 17 | `neighbourhoods.gpkg` | Vector |

Additional supporting files include:

- `study_area.gpkg`
- `sentinel2_rgb_raw.tif`

All required runtime GIS layers are stored in `data/local_layers/`.

Additional GIS documentation is available in [docs/gis/](docs/gis/).

### Data Deliverables

| File | Purpose |
| --- | --- |
| `value_points.csv` | Parcel point records and attributes. |
| `value_points.gpkg` | Spatial parcel dataset in GeoPackage format. |
| `value_points.shp` | Spatial parcel dataset in Shapefile format. |
| `regression_dataset.csv` | Private feature table and target variable for model training. |
| `grid_features.csv` | Public spatial prediction grid features. |
| `grid_predictions.gpkg` | Public grid predictions and price index information. |
| `data_dictionary.md` | Column descriptions, measurement units and data sources. |
| `sentinel2_rgb_dated.png` | Dated Sentinel-2 RGB image. |
| `gee_metadata.csv` | Remote sensing extraction metadata. |

The private regression dataset and listing-level GIS deliverables are maintained separately by the project team and are not included in the public repository.

The public runtime uses:

- `data/processed/grid_features.csv`
- `data/local_layers/`
- `models/predictions/grid_predictions.gpkg`

Access to additional private datasets requires authorization from the project team.

## 4. Machine Learning

The backend supports the comparison of three regression algorithms.

| Algorithm | Description |
| --- | --- |
| Random Forest | Ensemble regression based on multiple decision trees. |
| XGBoost | Gradient-boosted tree regression. |
| LightGBM | Efficient gradient-boosted tree regression. |

The evaluation methodology includes hyperparameter tuning and spatial block cross-validation.

The models are evaluated using the coefficient of determination (R²) and Root Mean Square Error (RMSE).

SHAP is used to explain the selected model and examine the influence of its input features.

### Selected Model

| Metric | Result |
| --- | --- |
| Algorithm | Random Forest |
| Model Version | v1.0 |
| Training Date | December 19, 2026 |
| Training Observations | 302 |
| Distinct Training Locations | 268 |
| Feature Schema | 27 Predictors |
| Spatial Validation R² | 0.5519 |
| Spatial Validation RMSE | 16,040.36 TL/m² |

The feature schema contains 27 predictors, with 154 missing Emsal values and 218 missing Gabari values in the training dataset.

Missing values are handled by the model pipeline. Unknown original values are not invented.

The reported model performance reflects spatial validation. It does not guarantee the accuracy of an individual parcel estimate.

See [Backend and Machine Learning Documentation](src/README.md) for additional information.

### Prediction Grid

The trained model generates predictions for individual parcel locations and a regular spatial grid.

| Grid Statistic | Value |
| --- | --- |
| Grid Resolution | 30 m |
| Number of Prediction Cells | 139,153 |
| Minimum Predicted Unit Price | 6,047.23 TL/m² |
| Maximum Predicted Unit Price | 82,258.11 TL/m² |
| Median Predicted Unit Price | 20,689.11 TL/m² |
| Median Grid Price Index | 100.00 |

### Reference Parcel Assumptions

| Attribute | Reference Value |
| --- | --- |
| Parcel Area | 500 m² |
| Zoning Status | Residential |
| Title Deed Status | Shared |
| Seller Type | Real estate agency |
| Emsal | Missing |
| Gabari | Missing |

Grid cells represent hypothetical reference-parcel prediction locations. They are not actual land-for-sale advertisements.

The default Residential zoning used in the prediction grid does not indicate the actual zoning classification of every location.

### Price Index

The price index expresses predicted unit land values relative to their reference median.

**Price Index = (Predicted Unit Price / Reference Median Unit Price) × 100**

| Value Class | Price Index |
| --- | --- |
| Low | Below 80 |
| Below Median | 80–95 |
| Median Tier | 95–105 |
| Above Median | 105–125 |
| High | Above 125 |

Two reference values are used:

| Reference | Unit Price |
| --- | --- |
| Grid Prediction Median | 20,689.11 TL/m² |
| Individual Point Reference | 21,810.81 TL/m² |

The grid reference is 5.14% lower than the individual point reference, relative to the individual point reference.

The two indices are relative to their respective reference values and are not interchangeable.

These statistics describe model v1.0. Session retraining may produce updated values.

### Fair Price Classification

| Classification | Difference from Predicted Price |
| --- | --- |
| Underpriced | Below −15% |
| Fair | Within ±15% |
| Overpriced | Above +15% |

The classification compares the asking price against the model estimate. It does not replace a professional property valuation.

## 5. System Architecture

The frontend and backend are maintained as separate modules.

Streamlit handles the user interface, while the backend performs valuation, spatial processing and machine learning operations.

~~~text
Streamlit User Interface
           |
           v
Frontend Integration
(frontend/service.py)
           |
           v
Public Backend Interface
(src/backend/__init__.py)
           |
           +-- Spatial Feature Extraction
           |       |
           |       +-- Local Raster Layers
           |       +-- Local Vector Layers
           |
           +-- Machine Learning Prediction
           |
           +-- Fair Price Evaluation
           |
           +-- Scenario Simulation
           |
           +-- Data Validation and Retraining
           |
           +-- Spatial Grid Predictions
~~~

The frontend imports backend functions directly through the official public interface, without a separate HTTP API.

Model inference and spatial feature extraction run locally within the Python application environment.

The online OpenStreetMap basemap is optional. Disabling it does not prevent local GIS processing or valuation.

## 6. Repository Structure

~~~text
parcel-valuation-system/
│
├── .streamlit/
│   └── config.toml
│
├── assets/
│   └── theme.css
│
├── data/
│   ├── local_layers/
│   └── processed/
│       └── grid_features.csv
│
├── docs/
│   └── gis/
│       ├── CME434_GEE_Tuzla.js
│       ├── LICENSES_AND_ATTRIBUTION.md
│       ├── README.md
│       └── analysis_and_docs/
│
├── frontend/
│   ├── views/
│   │   ├── about.py
│   │   ├── explore.py
│   │   ├── fair.py
│   │   ├── index.py
│   │   ├── management.py
│   │   ├── overview.py
│   │   ├── scenarios.py
│   │   └── search.py
│   ├── components.py
│   ├── logic.py
│   ├── maps.py
│   ├── service.py
│   └── README.md
│
├── models/
│   ├── predictions/
│   ├── shap/
│   ├── versions/
│   ├── best_model.pkl
│   ├── model_comparison.csv
│   ├── model_metadata.json
│   └── model_versions.json
│
├── scripts/
│   └── run_pipeline.py
│
├── src/
│   ├── backend/
│   ├── ml/
│   └── README.md
│
├── tests/
│   ├── test_backend_pipeline.py
│   └── test_ml_pipeline.py
│
├── .gitignore
├── .python-version
├── .zenodo.json
├── app.py
├── config.py
├── LICENSE
├── requirements.txt
└── README.md
~~~

### Module Responsibilities

| Module | Responsibility |
| --- | --- |
| `app.py` | Streamlit application entry point and navigation. |
| `config.py` | Shared project identity and configuration. |
| `frontend/` | User interface, interactive maps and backend integration. |
| `src/backend/` | Spatial extraction, valuation, validation and retraining services. |
| `src/ml/` | Model preprocessing, training, evaluation and explanation. |
| `models/` | Trained models, model versions and prediction outputs. |
| `data/local_layers/` | Local raster and vector GIS layers. |
| `data/processed/` | Public processed spatial grid data. |
| `docs/gis/` | GIS extraction code, metadata and source attribution. |
| `scripts/` | Model pipeline execution scripts. |
| `tests/` | Backend and machine learning tests. |
| `.zenodo.json` | Academic publication metadata. |
| `LICENSE` | MIT license for the original source code. |

## 7. Technologies

| Area | Technologies |
| --- | --- |
| Programming Language | Python |
| Web Interface | Streamlit |
| Interactive GIS Maps | Folium, Streamlit-Folium |
| Spatial Processing | GeoPandas, Shapely, PyProj, Rasterio |
| Data Preparation | Pandas, NumPy, SciPy |
| Machine Learning | Scikit-learn, XGBoost, LightGBM |
| Model Explanation | SHAP, Matplotlib |
| Remote Sensing | Google Earth Engine, Sentinel-2 |
| Spatial Data | OpenStreetMap |
| Version Control | Git, GitHub |
| Cloud Deployment | Streamlit Community Cloud |
| Academic Archiving | Zenodo |

All shared Python dependencies are defined in `requirements.txt`.

## 8. Installation and Execution

### Option 1: Online Application

The easiest way to use LandScope is through the publicly hosted application:

https://landscope-cme434.streamlit.app

No installation is required.

### Option 2: Local Execution

#### Prerequisites

- Git
- Python 3.14.7, used for model training and the tested development environment
- The repository's trained model artifacts
- The supplied local GIS layers and prediction grid

### Windows PowerShell

Clone the repository:

~~~powershell
git clone https://github.com/MohammedRafeqAwn/parcel-valuation-system.git
cd parcel-valuation-system
~~~

Create a virtual environment:

~~~powershell
py -3.14 -m venv .venv
~~~

Install the required packages:

~~~powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
~~~

Start the application:

~~~powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
~~~

Open the local address displayed in the terminal, normally:

http://localhost:8501

To stop the local server, press `Ctrl + C`.

The installed Python dependencies remain in the virtual environment and do not need to be installed every time the application is opened.

### Working With Data and Models

The public application uses the supplied grid and trained model artifacts without requiring:

- `data/raw/`
- `data/processed/regression_dataset.csv`

Manual point valuation, land search and scenarios work without the private regression dataset.

Retraining uses an isolated temporary workspace. In public mode, the system trains on authorized uploaded observations rather than the original private training dataset.

Retraining requires at least 12 valid observations and sufficient spatial blocks.

Only authorized and sanitized datasets should be uploaded.

The public grid download excludes raw listing identifiers.

All 17 required runtime GIS layers are provided in `data/local_layers/`.

Keep the model's compatible training dependencies. Changing package versions without checking model compatibility may prevent the saved model from loading correctly.

See [Frontend Documentation](frontend/README.md) for additional application details.

## 9. Collaboration and Version Control

The shared repository uses Git to preserve the development history of the project.

GIS, machine learning, backend and frontend modules are developed separately and integrated through documented interfaces.

### Team Contributions

| Contributor | Responsibility |
| --- | --- |
| Mohammed Rafeq Ali Awn | Machine learning, model training, backend services, repository management and academic publication. |
| Mohammed Zaki | Manual data collection, GIS data preparation, remote sensing, spatial features and spatial documentation. |
| Qutaiba Almokaddam | Streamlit frontend, interface design, backend integration, deployment coordination and project documentation. |

The development history is available through the [GitHub Commit History](https://github.com/MohammedRafeqAwn/parcel-valuation-system/commits/main/).

### Additional Documentation

| Document | Description |
| --- | --- |
| [Frontend README](frontend/README.md) | Frontend structure, application pages and integration. |
| [Backend README](src/README.md) | Backend services, model methodology and evaluation. |
| [GIS README](docs/gis/README.md) | Spatial data preparation and GIS documentation. |
| [Data Dictionary](docs/gis/analysis_and_docs/data_dictionary.md) | Spatial data fields, units and sources. |
| [GIS Licensing and Attribution](docs/gis/LICENSES_AND_ATTRIBUTION.md) | Third-party data sources and licenses. |

## 10. Data Privacy and Limitations

### Data Privacy

- Original real estate listings were collected manually.
- Automated scraping was not used for listing collection.
- Raw listing files are excluded from the public repository and Zenodo archive.
- Advertisement URLs and listing identifiers (İlan No) are excluded from public datasets.
- Seller names and phone numbers must not be collected or published.
- The private regression dataset is maintained separately from the public repository.
- Listing references are retained in the private project materials and authorized report appendix.
- Only permitted spatial layers, derived features, trained model artifacts and public grid outputs are included in the public software release.

### Project Limitations

- Asking prices are not verified transaction prices.
- Model accuracy depends on training data coverage and feature quality.
- The model is developed for the Tuzla study area.
- Missing Emsal and Gabari values are handled by the model pipeline.
- The dataset includes Farmland and Vineyard & Garden listings within the Satılık Arsa category.
- Grid predictions use a standardized reference parcel and do not represent verified property listings.
- Scenario results are model-based estimates rather than causal forecasts.
- Spatial distances represent geometric accessibility measures rather than complete road-network travel times.
- Prediction uncertainty must be considered when interpreting individual estimates.
- The reported RMSE-based range is not a statistical confidence interval.

## 11. Licensing and Data Attribution

The original project source code is licensed under the MIT License.

See:

[MIT License](LICENSE)

Third-party spatial datasets are not automatically covered by the software's MIT License. They remain subject to their original source licenses and attribution requirements.

The GIS preparation uses data obtained from sources including:

- OpenStreetMap contributors
- Copernicus Sentinel-2
- Google Earth Engine data catalogues
- ESA WorldCover
- VIIRS nighttime light products
- SRTM elevation data
- Global Human Settlement Layer (GHSL)

Source-specific licensing and attribution details are available in:

[GIS Licenses and Attribution](docs/gis/LICENSES_AND_ATTRIBUTION.md)

## 12. Final Release and Academic Publication

LandScope v1.0.0 was released on December 19, 2026.

The application is publicly hosted on Streamlit Community Cloud. The final software release is archived on Zenodo through GitHub integration.

| Publication Detail | Information |
| --- | --- |
| Software Name | LandScope |
| Release Version | v1.0.0 |
| Publication Date | December 19, 2026 |
| Publisher | Zenodo |
| Resource Type | Computer Software |
| Access | Open |
| Original Source Code License | MIT |

### Official Release

https://github.com/MohammedRafeqAwn/parcel-valuation-system/releases/tag/v1.0.0

### Zenodo Record

https://zenodo.org/records/25420913

### Version DOI

https://doi.org/10.5281/zenodo.25420913

This DOI identifies the specific published software version 1.0.0.

### Concept DOI

https://doi.org/10.5281/zenodo.25420912

The Concept DOI represents all published versions of the project and resolves to the latest version.

### Citation

If you use or reference this project, please cite the published software release:

Awn, M. R. A., Zaki, M., & Almokaddam, Q. (2026). *A GIS and ML-Based Land Parcel Valuation System for Decision Support* (Version 1.0.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.25420913

### Acknowledgment

This project was developed as part of the CME434 Geographic Information Systems course in the Department of Computer Engineering at Karabük University.

**Supervisor:** Dr. Öğr. Üyesi Sohaib K. M. Abujayyab

---

**LandScope — CME434 Geographic Information Systems**

**Karabük University | Department of Computer Engineering | 2026**
