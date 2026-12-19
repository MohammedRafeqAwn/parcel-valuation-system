import pandas as pd
import streamlit as st

from frontend.logic import DEEDS, SELLERS, ZONES, public_rows


def location(df, key, grid, click=None):
    options = ['Manual location'] + (df.parcel_id.tolist() if not df.empty else [])
    parcel = st.selectbox('Location source', options, key=f'{key}_parcel')
    row = None if parcel == options[0] else df.loc[df.parcel_id == parcel].iloc[0]
    center = grid.iloc[len(grid) // 2]
    lat, lon = (row.latitude, row.longitude) if row is not None else (center.latitude, center.longitude)
    left, right = st.columns(2)
    lat = left.number_input('Latitude', -90.0, 90.0, float(lat), format='%.8f', key=f'{key}_lat_{parcel}')
    lon = right.number_input('Longitude', -180.0, 180.0, float(lon), format='%.8f', key=f'{key}_lon_{parcel}')
    if click and row is None and st.checkbox('Use clicked map location', value=True, key=f'{key}_click'):
        lat, lon = click['lat'], click['lng']
        st.caption(f'Selected coordinates: {lat:.7f}, {lon:.7f}')
    return row, lat, lon


def attrs(row, key):
    key = f'{key}_{row.parcel_id if row is not None else "manual"}'

    def value(column, default):
        v = row.get(column, default) if row is not None else default
        return None if pd.isna(v) else v

    def category(column, options, label, container):
        v = value(column, options[0])
        return container.selectbox(label, options, index=options.index(v) if v in options else 0,
                                   key=f'{key}_{column}')

    a, b, c = st.columns(3)
    d, e, f = st.columns(3)
    return {
        'area_m2': a.number_input('Area (m²)', min_value=0.0, value=float(value('area_m2', 500)),
                                  key=f'{key}_area'),
        'zoning_status': category('zoning_status', ZONES, 'Zoning', b),
        'floor_area_ratio': c.number_input('Emsal (optional)', min_value=0.0,
                                          value=value('floor_area_ratio', None), key=f'{key}_emsal'),
        'max_height_m': d.number_input('Gabari (optional, m)', min_value=0.0,
                                      value=value('max_height_m', None), key=f'{key}_gabari'),
        'title_deed_status': category('title_deed_status', DEEDS, 'Title deed', e),
        'seller_type': category('seller_type', SELLERS, 'Seller type', f),
    }


def layers(service):
    status = service.layers_status()
    total = sum(status.values())
    st.metric('Local GIS layers', f'{total}/{len(status)}')
    with st.expander('Layer availability'):
        st.dataframe(pd.DataFrame([{'Layer': name, 'Status': 'Available' if present else 'Missing'}
                                   for name, present in status.items()]), hide_index=True)


@st.cache_data(show_spinner=False, max_entries=4)
def grid_csv(rows):
    return public_rows(rows).to_csv(index=False).encode('utf-8')


def download(rows, key):
    st.download_button('Download public grid CSV', grid_csv(rows), 'grid_evaluation.csv', 'text/csv', key=key)
