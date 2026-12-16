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
| `frontend/views/management.py` | Data upload and test retraining interface. |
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

The current workspace is for synthetic demonstration only. Test retraining uses temporary files outside the clone. It does not change tracked datasets or model artifacts. The reference grid is read from the supplied local GeoPackage. The original repository's backend and ML files, data, scripts, tests and model artifacts must not be replaced by frontend files.
