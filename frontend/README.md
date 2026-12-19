## Frontend File Descriptions

| File | Description |
| --- | --- |
| `app.py` | Application entry point and page navigation. |
| `config.py` | Project title, team members, and supervisor information. |
| `frontend/service.py` | Direct integration with backend functions. |
| `frontend/components.py` | Reusable user interface components. |
| `frontend/logic.py` | Data preparation and presentation logic. |
| `frontend/maps.py` | Interactive GIS map implementation. |
| `frontend/views/overview.py` | Main dashboard and summary statistics. |
| `frontend/views/explore.py` | Interactive land parcel exploration. |
| `frontend/views/fair.py` | Fair price comparison interface. |
| `frontend/views/search.py` | Land search and filtering. |
| `frontend/views/scenarios.py` | Planning scenario simulation. |
| `frontend/views/index.py` | Land price index visualization. |
| `frontend/views/management.py` | Data upload and session retraining interface. |
| `frontend/views/about.py` | Project information and GIS layer status. |
| `assets/theme.css` | Application visual styling. |
| `.streamlit/config.toml` | Streamlit application settings. |
| `requirements.txt` | Shared project dependencies. |

# LandScope — Streamlit Frontend

Qutaiba Almokaddam (2210213597) · CME434, Karabük University.

The frontend provides eight views: overview, interactive map, fair price, search, scenarios, price index, data management and about. The entry point is app.py; shared identity is in config.py, styling is in assets/theme.css, and the frontend connects through the official public backend exports in frontend/service.py. Basemap tiles are optional. The interactive map itself can also be hidden while using coordinates and tables.

Run from the cloned repository root with its environment active:

```powershell
python -m streamlit run app.py
```

The public runtime does not require the private regression dataset. It reads the real 139,153-cell grid from `models/predictions/grid_predictions.gpkg` and accesses all 17 GIS layers in `data/local_layers/`. Points and scenarios are evaluated locally via `from src.backend import ...`. Missing GIS coverage is reported instead of accepting the backend's fallback values. Emsal and Gabari may be blank; all categorical inputs use the English training schema.

The grid map uses a single nearest-neighbour categorical raster image rather than 139,153 individual markers. The full grid values are retained for search and downloads. Basemap tiles are optional and off by default. The index uses the stored grid reference, while point predictions use the training median. The search budget is predicted unit price × area; the grid assumes a 500 m² Residential reference parcel.

Data management accepts CSV or WGS84 Point GeoJSON with the model feature columns plus the target. It validates coordinates and categories, keeps retraining in an isolated session workspace, and updates the grid and metrics without modifying the repository. Without an authorized private dataset, retraining uses the upload alone. The downloadable template contains headers only; downloads contain public grid fields, not private listings.

Python 3.14.7 is the tested runtime. The 15 training package pins are preserved. Use the same Python minor version on the hosting platform. The upload size limit is 25 MB.

## Local integration verification

On 19 December 2026, all eight pages passed Streamlit AppTest with the private regression file absent. Manual valuation, fair price, Emsal scenario, grid search and index were exercised. All 17 feature layers were found, and all 139,153 grid predictions loaded (min 6,047.23, max 82,258.11, median 20,689.11 TL/m²; median index 100.00). The five map colours are rendered with nearest-neighbour reprojection in one PNG overlay; the full source grid is used for calculations and CSV exports. A local upload/retraining check with the authorized 302-row regression table reproduced v1.1, R² 0.5519, RMSE 16,040.36 TL/m² and the 139,153-cell grid. The original tracked model and data were unchanged. Hosting-provider acceptance and browser rendering on the actual deployment still require verification.

Selecting a map point (or a local listing when available) evaluates the parcel automatically. Search highlights the ten lowest-index matches, while the full matching grid remains visible. Uploaded projected coordinates are checked against WGS84 within 1 m; missing x/y are computed. Invalid categories and land-cover codes are rejected. The public data upload must contain authorized non-identifying observations only.
