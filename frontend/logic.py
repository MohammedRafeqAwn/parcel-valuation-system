import json

import pandas as pd


PUBLIC_COLUMNS = (
    'parcel_id', 'latitude', 'longitude', 'area_m2', 'price_tl', 'imar_durumu',
    'emsal', 'predicted_tl_m2', 'price_index', 'price_gap', 'value_class',
    'asking_tl', 'classification', 'unit_tl_m2',
)


def public_rows(rows):
    return rows.loc[:, [name for name in PUBLIC_COLUMNS if name in rows.columns]].copy()


def price_index(grid):
    result = grid.copy()
    median = result.predicted_tl_m2.median()
    if pd.isna(median) or median <= 0:
        raise ValueError('A positive grid median is required.')
    result['price_index'] = 100 * result.predicted_tl_m2 / median
    return result


def read_upload(file):
    if file.name.lower().endswith('.csv'):
        return pd.read_csv(file)
    raw = json.load(file)
    if raw.get('type') != 'FeatureCollection':
        raise ValueError('Expected a GeoJSON FeatureCollection.')
    records = []
    for feature in raw['features']:
        geometry = feature.get('geometry') or {}
        if geometry.get('type') != 'Point':
            raise ValueError('Only Point geometries are supported.')
        longitude, latitude, *_ = geometry['coordinates']
        records.append({**feature.get('properties', {}), 'longitude': longitude, 'latitude': latitude})
    return pd.DataFrame(records)
