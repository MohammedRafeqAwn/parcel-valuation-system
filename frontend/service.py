import io
import json
import math
import shutil
import tempfile
from pathlib import Path

import geopandas as gpd
import pandas as pd
import streamlit as st

from config import ROOT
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
LAYERS = ROOT / 'data' / 'layers'


@st.cache_data(show_spinner=False)
def listing_frame(dataset_path, model_path, metadata_path, revision):
    model, meta = load_model_and_metadata(model_path, metadata_path)
    records = pd.read_csv(dataset_path)
    columns = meta['feature_columns']
    predictions = model.predict(records[columns])
    result = records[['latitude', 'longitude', 'area_m2', 'floor_area_ratio', 'zoning_status']].copy()
    result = result.rename(columns={'floor_area_ratio': 'emsal', 'zoning_status': 'imar_durumu'})
    result['parcel_id'] = [f'P-{i:04}' for i in range(1, len(result) + 1)]
    result['predicted_tl_m2'] = predictions.round(2)
    result['price_tl'] = records['unit_tl_m2'] * records['area_m2']
    if (result.predicted_tl_m2 <= 0).any():
        raise ValueError('Model returned a non-positive estimate.')
    return result


@st.cache_data(show_spinner=False)
def grid_frame(path, revision):
    grid = gpd.read_file(path)
    if grid.crs is not None:
        grid = grid.to_crs('EPSG:4326')
    if 'latitude' not in grid or 'longitude' not in grid:
        grid['latitude'] = grid.geometry.y
        grid['longitude'] = grid.geometry.x
    return pd.DataFrame(grid[['latitude', 'longitude', 'zoning_status', 'predicted_tl_m2']]).rename(
        columns={'zoning_status': 'imar_durumu'}
    )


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
        return listing_frame(*paths, _revision(*paths))

    def grid(self):
        return grid_frame(self.grid_path, _revision(self.grid_path))

    def metadata(self):
        return {**self.meta, 'date': self.meta.get('trained_at'),
                'rmse': self.meta.get('rmse_tl_m2')}

    def _point(self, latitude, longitude, attributes):
        records = pd.read_csv(self.dataset_path)
        matches = records[(records.latitude - latitude).abs().le(1e-6)
                          & (records.longitude - longitude).abs().le(1e-6)]
        overrides = matches.iloc[0][self.meta['feature_columns']].to_dict() if len(matches) else {}
        overrides.update(area_m2=float(attributes['area_m2']),
                         floor_area_ratio=float(attributes['emsal']),
                         zoning_status=str(attributes['imar_durumu']))
        return evaluate_point(latitude, longitude, overrides, LAYERS,
                              self.model_path, self.meta_path)

    def predict(self, latitude, longitude, attributes):
        result = self._point(latitude, longitude, attributes)
        return {**result, 'unit_tl_m2': result['predicted_tl_m2']}

    def fair_price(self, asking, area, predicted, threshold=.15):
        result = check_fair_price(asking / area, predicted, threshold)
        labels = {'Underpriced (Good Deal)': 'Underpriced',
                  'Fair Price': 'Fair', 'Overpriced': 'Overpriced'}
        return result['diff_percent'] / 100, labels[result['verdict']]

    def scenario(self, latitude, longitude, attributes, changes):
        base = self._point(latitude, longitude, attributes)
        features = pd.DataFrame([base['extracted_features']])
        updates = {'floor_area_ratio': float(changes.get('emsal', attributes['emsal']))}
        x, y = project_to_metric(latitude, longitude)
        for kind, feature in (('metro', 'dist_public_transport_m'), ('park', 'dist_park_m')):
            if kind in changes:
                point = changes[kind]
                px, py = project_to_metric(point['latitude'], point['longitude'])
                updates[feature] = min(float(features.iloc[0][feature]), math.hypot(x - px, y - py))
        result = simulate_scenario(features, updates, self.model_path, self.meta_path)
        return {'before': result['baseline']['predicted_tl_m2'],
                'after': result['scenario']['predicted_tl_m2'], **result}

    def upload_columns(self):
        return [*self.meta['feature_columns'], 'unit_tl_m2']

    def validate_upload(self, rows):
        clean, report = validate_uploaded_parcels(
            io.BytesIO(rows.to_csv(index=False).encode('utf-8')), filename='upload.csv')
        if not (clean.latitude.between(-90, 90) & clean.longitude.between(-180, 180)).all():
            raise ValueError('Invalid WGS84 coordinates.')
        if (clean.area_m2 <= 0).any() or (clean.floor_area_ratio < 0).any():
            raise ValueError('Invalid area or floor area ratio.')
        return clean, report

    def retrain(self, rows):
        clean, _ = self.validate_upload(rows)
        # Train on a temporary copy so the tracked backend files remain untouched.
        stage = Path(tempfile.mkdtemp(prefix='landscope-'))
        try:
            data, models = stage / 'data', stage / 'models'
            shutil.copytree(self.data, data)
            shutil.copytree(self.models, models)
            report = retrain_with_new_data(
                io.BytesIO(clean.to_csv(index=False).encode('utf-8')),
                filename='upload.csv', dataset_path=data / 'regression_dataset.csv',
                models_dir=models, grid_csv_path=data / 'grid_features.csv')
            candidate = FrontendService(stage)
            candidate.listings()
            candidate.grid()
            report.update(before=self.metadata(), after=candidate.metadata())
        except Exception:
            shutil.rmtree(stage, ignore_errors=True)
            raise
        old = self.workspace
        st.session_state['training_workspace'] = str(stage)
        if old is not None:
            shutil.rmtree(old, ignore_errors=True)
        return report

    def layers_status(self):
        return get_layers_status(LAYERS)
