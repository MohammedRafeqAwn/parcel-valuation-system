import streamlit as st

from frontend.logic import public_rows
from src.backend import export_valuation_results


def location(df, key):
    parcel = st.selectbox('Select parcel', df.parcel_id, key=f'{key}_parcel')
    row = df.loc[df.parcel_id == parcel].iloc[0]
    left, right = st.columns(2)
    lat = left.number_input('Latitude', -90.0, 90.0, float(row.latitude), format='%.6f', key=f'{key}_lat_{parcel}')
    lon = right.number_input('Longitude', -180.0, 180.0, float(row.longitude), format='%.6f', key=f'{key}_lon_{parcel}')
    return row, lat, lon


def attrs(row, key):
    key = f'{key}_{row.parcel_id}'
    a, b, c = st.columns(3)
    return {
        'area_m2': a.number_input('Area (m²)', min_value=1.0, value=float(row.area_m2), key=f'{key}_area'),
        'imar_durumu': b.text_input('Zoning / İmar', str(row.imar_durumu), key=f'{key}_imar'),
        'emsal': c.number_input('Emsal', min_value=0.0, value=float(row.emsal), key=f'{key}_emsal'),
    }


def download(rows, key):
    st.download_button('Download valuation CSV', export_valuation_results(public_rows(rows), export_format='csv'), 'valuation_results.csv', 'text/csv', key=key)
