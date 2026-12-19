import json

import numpy as np
import pandas as pd

VALUE_CLASSES = {
    'Low (< 80)': '#2166ac',
    'Below Median (80-95)': '#67a9cf',
    'Median Tier (95-105)': '#d9ef8b',
    'Above Median (105-125)': '#fdae61',
    'High (> 125)': '#b2182b',
}
ZONES = ['Residential', 'Villa', 'Farmland', 'Residential+Commercial', 'Commercial',
         'Warehouse', 'Land', 'Industrial', 'Unspecified', 'Vineyard & Garden',
         'Sports area', 'Mass Housing', 'Cultural facility', 'Tourism+Commercial', 'Education']
DEEDS = ['Shared', 'Individual', 'No deed record']
SELLERS = ['Real estate agency', 'Owner']
GRID_COLUMNS = ['latitude', 'longitude', 'x', 'y', 'area_m2', 'zoning_status',
                'predicted_tl_m2', 'price_index', 'value_class', 'neighbourhood']


def classify(index):
    return np.select([index < 80, index < 95, index <= 105, index <= 125],
                     list(VALUE_CLASSES)[:-1], default=list(VALUE_CLASSES)[-1])


def price_index(rows, median=None):
    result = rows.copy()
    if result.empty:
        return result.assign(price_index=pd.Series(dtype=float), value_class=pd.Series(dtype=str))
    if median is None and {'price_index', 'value_class'} <= set(result):
        return result
    median = result.predicted_tl_m2.median() if median is None else median
    if not np.isfinite(median) or median <= 0:
        raise ValueError('A positive reference median is required.')
    result['price_index'] = (100 * result.predicted_tl_m2 / median).round(2)
    result['value_class'] = classify(result.price_index)
    return result


def public_rows(rows):
    return rows.loc[:, [c for c in GRID_COLUMNS if c in rows]].copy()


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
            raise ValueError('Only WGS84 Point geometries are supported.')
        longitude, latitude, *_ = geometry['coordinates']
        records.append({**(feature.get('properties') or {}), 'longitude': longitude, 'latitude': latitude})
    return pd.DataFrame(records)
