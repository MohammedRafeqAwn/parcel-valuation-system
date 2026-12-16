# LandScope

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

| Project resource | Status / Link |
| --- | --- |
| Source code | [GitHub repository](https://github.com/MohammedRafeqAwn/parcel-valuation-system) |
| Hosted web application | Pending deployment |
| Zenodo archive and DOI | Pending final release |

## 1. Project Overview

LandScope is a web-based Geographic Information System (GIS) and machine learning decision-support application for land parcel valuation in Türkiye. It combines land parcel characteristics, spatial accessibility and environmental features to estimate land prices in Turkish lira per square metre (TL/m²).

The system is designed for land buyers, appraisers, municipalities and urban planners. Users can explore estimated land values on a map, compare asking prices with model predictions, search for suitable parcels and examine possible changes in land value under different planning scenarios. The system also supports the analysis of valuation patterns relevant to planning, taxation and expropriation decisions.

> **Advisory notice:** Model predictions are provided for decision-support purposes only. They do not constitute an official real estate appraisal by a licensed valuation expert.
>
> **Current development status:** The supplied demonstration dataset, prediction grid and initial model use synthetic data. They are intended for software integration and testing, not actual market valuations. Final results require the real study-area dataset, verified GIS layers and trained models.

## 2. Application Features

| Page | Function |
| --- | --- |
| Overview | Displays summary statistics, project information and valuation indicators. |
| Explore | Provides interactive GIS maps, parcel exploration, predicted values and filters. |
| Fair Price | Compares the asking price with the estimated value and classifies it as underpriced, fair or overpriced. |
| Search | Filters parcels by budget, area and zoning status. |
| Scenarios | Examines potential changes in predicted value when planning inputs such as floor area ratio or proximity to a park or transport station change. |
| Price Index | Displays relative land values using the study-area median as the index reference (100). |
| Data Management | Supports data upload, validation and test retraining, with model version and performance information. |
| About | Presents project details and local GIS layer availability. |

The application provides downloadable valuation results. The project title, team members, supervisor and advisory notice are shared across the interface.

## 3. GIS and Data Preparation

The final dataset is designed to represent a selected study area in Türkiye. The course methodology requires the following workflow:

1. Select a province or district with sufficient land listings.
2. Collect at least 300 publicly visible land-for-sale listings manually during a documented period.
3. Record parcel coordinates, area, asking price, zoning information and other relevant parcel attributes.
4. Visualize a recent Sentinel-2 RGB image and document its acquisition date.
5. Prepare at least 15 valuation features using parcel attributes, remote sensing and GIS accessibility.
6. Join all features into a spatial regression dataset and record their sources, dates, units and resolutions.
7. Examine spatial autocorrelation using Global Moran's I and Local Indicators of Spatial Association (LISA).

Examples of relevant features include parcel area, zoning status, floor area ratio (Emsal), distance to roads, public transport, schools and parks, NDVI, elevation and slope.

The regression target is calculated as:

**Unit land price (TL/m²) = Total asking price (TL) / Parcel area (m²)**

Google Earth Engine may be used during GIS data preparation. Runtime feature extraction and valuation must use the locally stored raster and vector layers.

### Expected Data Deliverables

| File | Purpose |
| --- | --- |
| value_points.csv | Parcel point records and attributes. |
| value_points.gpkg / value_points.shp | Spatial parcel dataset with attributes. |
| regression_dataset.csv | Feature table and target for model training. |
| data_dictionary.md | Column descriptions, measurement units and data sources. |

These are the course's expected deliverables; availability of the final GIS dataset and layers will be confirmed as integration progresses.

### Data Privacy

- Listing collection must be manual and comply with the source websites' terms of use.
- Seller names and phone numbers must not be collected.
- Raw listing copies, listing URLs and listing identifiers (İlan No) must not be published in the repository or Zenodo.
- Listing references should remain in the private report appendix.
- Only permitted, model-relevant variables are intended for the public processed datasets.

## 4. Machine Learning

The backend supports the comparison of three regression algorithms:

| Algorithm | Role |
| --- | --- |
| Random Forest | Ensemble regression based on multiple decision trees. |
| XGBoost | Gradient-boosted tree regression. |
| LightGBM | Efficient gradient-boosted tree regression. |

The evaluation methodology includes hyperparameter tuning and spatial block cross-validation, with R² and RMSE (TL/m²) used to compare model performance. SHAP is used to explain the selected model and examine the influence of its input features.

The selected model generates predictions for parcel locations and a regular spatial grid. The grid predictions support land value mapping and price index visualization.

The repository currently contains initial synthetic model artifacts, comparison results, a prediction grid and SHAP outputs. Evaluation metrics from this demonstration must not be interpreted as evidence of real-market accuracy.

## 5. System Architecture

The frontend and backend are maintained as separate modules. Streamlit handles the user interface, while the backend performs valuation, spatial processing and model-related operations.

~~~text
Streamlit user interface
         |
         v
Frontend integration (frontend/service.py)
         |
         v
Public backend interface (src/backend/__init__.py)
         |
         +-- Spatial feature extraction and local GIS layers
         +-- Machine learning prediction and fair-price checks
         +-- Scenario simulation and data validation
         +-- Model retraining and updated prediction outputs
~~~

The frontend imports backend functions directly through the official public interface, without a separate HTTP API. Model inference and data processing run locally in Python. An online basemap is optional and can be disabled without preventing local processing.

## 6. Repository Structure

~~~text
parcel-valuation-system/
├── .streamlit/              # Streamlit configuration
├── assets/                  # Frontend styling
├── data/                    # Processed data and local GIS layers
├── frontend/
│   ├── views/               # Application pages
│   ├── components.py        # Reusable UI components
│   ├── logic.py             # Frontend data and presentation logic
│   ├── maps.py              # Interactive maps
│   ├── service.py           # Frontend-to-backend integration
│   └── README.md            # Frontend-specific documentation
├── models/                  # Trained models and prediction artifacts
├── scripts/                 # Pipeline execution scripts
├── src/
│   ├── backend/             # Public interface and backend services
│   └── ml/                  # Machine learning pipeline
├── tests/                   # Backend and ML tests
├── app.py                   # Application entry point
├── config.py                # Shared project identity and configuration
├── requirements.txt         # Shared Python dependencies
└── README.md                # Main project documentation
~~~

## 7. Technologies

| Area | Technologies |
| --- | --- |
| Programming | Python |
| Web interface | Streamlit |
| Interactive GIS maps | Folium, Streamlit-Folium |
| Spatial processing | GeoPandas, Shapely, PyProj, Rasterio |
| Data preparation | Pandas, NumPy, SciPy |
| Machine learning | Scikit-learn, XGBoost, LightGBM |
| Model explanation | SHAP, Matplotlib |
| Collaboration | Git and GitHub |

All shared dependencies are defined in requirements.txt.

## 8. Installation and Execution

### Prerequisites

- Git
- A Python version compatible with the dependencies in requirements.txt
- The repository's model artifacts and required local data

### Windows (PowerShell)

Clone the repository and enter its root directory:

~~~powershell
git clone https://github.com/MohammedRafeqAwn/parcel-valuation-system.git
cd parcel-valuation-system
~~~

Create a virtual environment and install the shared dependencies:

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
~~~

Start the application:

~~~powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
~~~

Open the local address displayed in the terminal (normally http://localhost:8501).

To stop the local server, press Ctrl+C in the terminal. Installed dependencies remain in the virtual environment; they do not need to be installed again every time the application is opened.

### Working With Data and Models

The demonstration uses the supplied processed data and model artifacts. Test retraining through the frontend operates on temporary copies rather than replacing tracked datasets or model files. Full study-area operation requires valid local GIS layers and compatible model artifacts. See [frontend documentation](frontend/README.md) for additional interface details.

## 9. Collaboration and Version Control

The shared repository uses Git to preserve the development history of the project. GIS, machine learning, backend and frontend modules can be developed separately and integrated through documented interfaces.

| Contributor | Project area |
| --- | --- |
| Mohammed Rafeq Ali Awn | Machine learning and backend services |
| Mohammed Zaki | GIS and spatial data preparation |
| Qutaiba Almokaddam | Streamlit frontend, integration and deployment |

The [commit history](https://github.com/MohammedRafeqAwn/parcel-valuation-system/commits/main/) records the contributions to the shared repository.

## 10. Final Delivery

The final project delivery will include the source code, processed public datasets or download instructions, GIS methodology and outputs, model evaluation and SHAP results, a comprehensive project report, a publicly hosted web application and a Zenodo archive.

The hosted application URL and Zenodo DOI badge will be added to this README after deployment and DOI registration. All team members will be listed as authors of the final Zenodo record, together with the supervisor acknowledgment.

---

**CME434 Geographic Information Systems — Karabük University**
