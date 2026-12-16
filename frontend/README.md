# LandScope — Streamlit Frontend

Qutaiba Almokaddam (2210213597) · CME434, Karabük University.

The frontend provides eight views: overview, interactive map, fair price, search, scenarios, price index, data management and about. The entry point is app.py; shared identity is in config.py, styling is in assets/theme.css, and the frontend connects through the official public backend exports in frontend/service.py. Basemap tiles are optional. The interactive map itself can also be hidden while using coordinates and tables.

Run from the cloned repository root with its environment active:

```powershell
python -m streamlit run app.py
```

The current workspace is for synthetic demonstration only. Test retraining uses temporary files outside the clone. It does not change tracked datasets or model artifacts. The reference grid is read from the supplied local GeoPackage. The original repository's backend and ML files, data, scripts, tests and model artifacts must not be replaced by frontend files.
