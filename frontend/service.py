import io
import json
import math
import shutil
import tempfile
import warnings
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import streamlit as st
from shapely.geometry import Point

from config import ROOT
from frontend.logic import DEEDS, GRID_COLUMNS, SELLERS, ZONES, price_index
from src.backend import (
    check_fair_price,
    evaluate_point,
    get_layers_status,
    load_model_and_metadata,
    project_to_metric,
    retrain_with_new_data,
    simulate_scenario,
    validate_uploaded_parcels,
)

ORIGINAL_DATA = ROOT / 'data' / 'processed'
ORIGINAL_MODELS = ROOT / 'models'
LAYERS = ROOT / 'data' / 'local_layers'


def listing_frame(dataset_path, model_path, metadata_path):
    model, meta = load_model_and_metadata(model_path, metadata_path)
    records = pd.read_csv(dataset_path)
    columns = meta['feature_columns']
    predictions = model.predict(records[columns])
    result = records[['latitude', 'longitude', 'area_m2', 'floor_area_ratio',
                      'max_height_m', 'zoning_status', 'title_deed_status', 'seller_type']].copy()
    result['parcel_id'] = [f'Local parcel {i:04}' for i in range(1, len(result) + 1)]
    result['predicted_tl_m2'] = predictions.round(2)
    result['price_tl'] = records['unit_tl_m2'] * records['area_m2']
    if (result.predicted_tl_m2 <= 0).any():
        raise ValueError('Model returned a non-positive estimate.')
    return result


@st.cache_data(show_spinner=False, max_entries=4)
def grid_frame(path, revision):
    return gpd.read_file(path, columns=GRID_COLUMNS, ignore_geometry=True)


@st.cache_data(show_spinner=False)
def study_boundary():
    return gpd.read_file(LAYERS / 'study_area.gpkg').to_crs('EPSG:4326').geometry.union_all()


def _revision(*paths):
    return tuple(Path(path).stat().st_mtime_ns for path in paths)


class FrontendService:
    def __init__(self, workspace=None):
        self.workspace = Path(workspace) if workspace else None
        self.data = self.workspace / 'data' if workspace else ORIGINAL_DATA
        self.models = self.workspace / 'models' if workspace else ORIGINAL_MODELS
        self.model_path = self.models / 'best_model.pkl'
        self.meta_path = self.models / 'model_metadata.json'
        self.dataset_path = self.data / 'regression_dataset.csv'
        self.grid_path = self.models / 'predictions' / 'grid_predictions.gpkg'
        self.meta = json.loads(self.meta_path.read_text(encoding='utf-8'))

    def listings(self):
        paths = self.dataset_path, self.model_path, self.meta_path
        if not self.dataset_path.exists():
            return pd.DataFrame()
        return price_index(listing_frame(*paths),
                           self.grid().predicted_tl_m2.median())

    def grid(self):
        return grid_frame(self.grid_path, _revision(self.grid_path))

    def metadata(self):
        return {**self.meta, 'date': self.meta.get('trained_at'),
                'rmse': self.meta.get('rmse_tl_m2')}

    def _point(self, latitude, longitude, attributes):
        if not math.isfinite(latitude) or not math.isfinite(longitude):
            raise ValueError('Coordinates must be finite numbers.')
        if not all(self.layers_status().values()):
            raise ValueError('Local GIS layers are incomplete; prediction is unavailable.')
        if not study_boundary().covers(Point(longitude, latitude)):
            raise ValueError('Select a location inside the Tuzla study area.')
        area = attributes.get('area_m2')
        if area is None or not math.isfinite(area) or area <= 0:
            raise ValueError('Area must be greater than zero.')
        with warnings.catch_warnings():
            warnings.filterwarnings('error', message='Local GIS fallback defaults were used.*')
            try:
                return evaluate_point(latitude, longitude, attributes, LAYERS,
                                      self.model_path, self.meta_path)
            except UserWarning as exc:
                raise ValueError('Local GIS coverage is incomplete at this coordinate. Choose another point.') from exc

    def predict(self, latitude, longitude, attributes):
        result = self._point(latitude, longitude, attributes)
        return {**result, 'unit_tl_m2': result['predicted_tl_m2']}

    def fair_price(self, asking, area, predicted, threshold=.15):
        if area is None or area <= 0 or asking is None or asking <= 0:
            raise ValueError('Enter positive area and asking price.')
        result = check_fair_price(asking / area, predicted, threshold)
        labels = {'Underpriced (Good Deal)': 'Underpriced',
                  'Fair Price': 'Fair', 'Overpriced': 'Overpriced'}
        return result['diff_percent'] / 100, labels[result['verdict']]

    def scenario(self, latitude, longitude, attributes, changes):
        base = self._point(latitude, longitude, attributes)
        features = pd.DataFrame([base['extracted_features']])
        updates = {}
        if changes.get('emsal') is not None:
            updates['floor_area_ratio'] = float(changes['emsal'])
        x, y = project_to_metric(latitude, longitude)
        for kind, feature in (('metro', 'dist_public_transport_m'), ('park', 'dist_park_m')):
            if kind in changes:
                point = changes[kind]
                if not study_boundary().covers(Point(point['longitude'], point['latitude'])):
                    raise ValueError('Hypothetical facilities must be inside the study area.')
                px, py = project_to_metric(point['latitude'], point['longitude'])
                updates[feature] = min(float(features.iloc[0][feature]), math.hypot(x - px, y - py))
        if not updates:
            raise ValueError('Enter a new Emsal or add a hypothetical facility.')
        result = simulate_scenario(features, updates, self.model_path, self.meta_path)
        return {'before': result['baseline']['predicted_tl_m2'],
                'after': result['scenario']['predicted_tl_m2'], **result}

    def upload_columns(self):
        return [*self.meta['feature_columns'], 'unit_tl_m2']

    def validate_upload(self, rows):
        missing = set(self.upload_columns()) - set(rows.columns)
        if missing:
            raise ValueError('Missing required columns: ' + ', '.join(sorted(missing)))
        rows = rows[self.upload_columns()].copy()
        optional = {'floor_area_ratio', 'max_height_m', 'x', 'y'}
        numeric = set(self.upload_columns()) - {'neighbourhood', 'zoning_status', 'title_deed_status', 'seller_type'}
        for column in numeric:
            raw = rows[column]
            parsed = pd.to_numeric(raw, errors='coerce')
            bad = raw.notna() & ~np.isfinite(parsed)
            if bad.any() or (column not in optional and parsed.isna().any()):
                raise ValueError(f'Missing or invalid numeric values in {column}.')
            rows[column] = parsed
        if rows.empty:
            raise ValueError('Upload at least one observation.')
        if rows.neighbourhood.isna().any() or rows.neighbourhood.astype(str).str.strip().eq('').any():
            raise ValueError('Missing neighbourhood values.')
        clean, report = validate_uploaded_parcels(
            io.BytesIO(rows.to_csv(index=False).encode('utf-8')), filename='upload.csv')
        if report['rejected_rows']:
            raise ValueError(f"{report['rejected_rows']} rows have invalid coordinates or target prices.")
        boundary = study_boundary()
        if not all(boundary.covers(Point(lon, lat)) for lat, lon in zip(clean.latitude, clean.longitude)):
            raise ValueError('One or more coordinates fall outside the Tuzla study area.')
        if not (np.isfinite(clean.area_m2) & (clean.area_m2 > 0)).all():
            raise ValueError('Area must be finite and greater than zero.')
        for column, valid in [('zoning_status', ZONES), ('title_deed_status', DEEDS), ('seller_type', SELLERS)]:
            if not clean[column].isin(valid).all():
                raise ValueError(f'Invalid English category in {column}.')
        for column, min_value in [('floor_area_ratio', 0), ('max_height_m', 0)]:
            values = clean[column].dropna()
            if not np.isfinite(values).all() or (values < min_value).any() or (column == 'max_height_m' and (values == 0).any()):
                raise ValueError(f'Invalid values in {column}.')
        if not clean.land_cover.isin([10, 20, 30, 40, 50, 60, 80, 90]).all():
            raise ValueError('Invalid numeric land-cover code.')
        metric = np.asarray([project_to_metric(lat, lon) for lat, lon in zip(clean.latitude, clean.longitude)])
        provided = rows[['x', 'y']].to_numpy(dtype=float)
        if (np.isfinite(provided) & (np.abs(provided - metric) > 1.0)).any():
            raise ValueError('Projected x/y must match latitude/longitude in EPSG:32635 within 1 metre.')
        clean[['x', 'y']] = metric
        return clean, report

    def retrain(self, rows):
        clean, _ = self.validate_upload(rows)
        # Train on a temporary copy so the tracked backend files remain untouched.
        owner = tempfile.TemporaryDirectory(prefix='landscope-')
        stage = Path(owner.name)
        try:
            data, models = stage / 'data', stage / 'models'
            shutil.copytree(self.data, data)
            shutil.copytree(self.models, models)
            report = retrain_with_new_data(
                io.BytesIO(clean.to_csv(index=False).encode('utf-8')),
                filename='upload.csv', dataset_path=data / 'regression_dataset.csv',
                models_dir=models, grid_csv_path=data / 'grid_features.csv')
            candidate = FrontendService(stage)
            if not report['grid_map_updated'] or candidate.grid().empty:
                raise ValueError('Updated grid was not produced.')
            report.update(before=self.metadata(), after=candidate.metadata())
        except Exception:
            owner.cleanup()
            raise
        old = self.workspace
        st.session_state['training_workspace'] = str(stage)
        previous_owner = st.session_state.get('training_tempdir')
        st.session_state['training_tempdir'] = owner
        if previous_owner is not None:
            previous_owner.cleanup()
        if old is not None:
            shutil.rmtree(old, ignore_errors=True)
        return report

    def layers_status(self):
        return get_layers_status(LAYERS)
