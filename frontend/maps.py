from html import escape

import folium
import numpy as np
import streamlit as st
from branca.element import MacroElement, Template
from rasterio.transform import from_origin, array_bounds
from rasterio.warp import calculate_default_transform, reproject, Resampling, transform_bounds
from streamlit_folium import st_folium

from frontend.logic import VALUE_CLASSES


def set_map_attribution(map_object):
    attribution = MacroElement()
    attribution._template = Template("""
        {% macro script(this, kwargs) %}
        {{ this._parent.get_name() }}.attributionControl.setPrefix(
            '<a href="https://leafletjs.com" title="Leaflet" target="_blank" rel="noopener">Leaflet</a>'
        );
        {% endmacro %}
    """)
    attribution.add_to(map_object)


@st.cache_data(show_spinner=False, max_entries=8)
def grid_image(x, y, categories):
    # One raster overlay instead of one Leaflet object for each 30 m cell.
    cell = 30
    west, north = x.min() - cell / 2, y.max() + cell / 2
    col = np.rint((x - west) / cell - .5).astype(int)
    row = np.rint((north - y) / cell - .5).astype(int)
    source = np.zeros((row.max() + 1, col.max() + 1), dtype=np.uint8)
    source[row, col] = categories
    transform = from_origin(west, north, cell, cell)
    bounds = array_bounds(*source.shape, transform)
    dst_transform, width, height = calculate_default_transform(
        'EPSG:32635', 'EPSG:3857', source.shape[1], source.shape[0], *bounds)
    destination = np.zeros((height, width), dtype=np.uint8)
    reproject(source, destination, src_transform=transform, src_crs='EPSG:32635',
              dst_transform=dst_transform, dst_crs='EPSG:3857',
              src_nodata=0, dst_nodata=0, resampling=Resampling.nearest)
    palette = np.array([[0, 0, 0, 0]] + [
        [*bytes.fromhex(color[1:]), 230] for color in VALUE_CLASSES.values()], dtype=np.uint8)
    w, s, e, n = transform_bounds(
        'EPSG:3857', 'EPSG:4326', *array_bounds(height, width, dst_transform))
    return palette[destination], [[s, w], [n, e]]


def map_view(df, key, value='price_index', clickable=False, highlights=None):
    if not st.checkbox('Show interactive map', value=True, key=f'{key}_map'):
        return None
    center = [float(df.latitude.mean()), float(df.longitude.mean())] if len(df) else [40.84, 29.32]
    m = folium.Map(location=center, zoom_start=12, tiles=None, control_scale=True)
    set_map_attribution(m)
    if st.checkbox('Optional online basemap (OpenStreetMap)', key=f'{key}_tiles'):
        folium.TileLayer('OpenStreetMap').add_to(m)
    if len(df):
        if {'x', 'y'} <= set(df):
            classes = df.value_class.map({name: i for i, name in enumerate(VALUE_CLASSES, 1)})
            if classes.isna().any():
                raise ValueError('Unrecognized grid value class.')
            rgba, bounds = grid_image(df.x.to_numpy(), df.y.to_numpy(), classes.to_numpy(dtype=np.uint8))
            folium.raster_layers.ImageOverlay(rgba, bounds, origin='upper', mercator_project=False,
                                              opacity=.9, pixelated=True).add_to(m)
            m.fit_bounds(bounds)
        else:
            for row in df.to_dict('records'):
                color = VALUE_CLASSES[row['value_class']]
                folium.CircleMarker([row['latitude'], row['longitude']], radius=5, color=color,
                                    fill=True, fill_opacity=.9,
                                    tooltip=f"{escape(str(row.get('parcel_id', 'Parcel')))} | {row[value]:,.2f}").add_to(m)
            m.fit_bounds([[df.latitude.min(), df.longitude.min()], [df.latitude.max(), df.longitude.max()]])
        if highlights is not None:
            for rank, record in enumerate(highlights.itertuples(index=False), 1):
                label = (f'Rank {rank} · Index {record.price_index:.2f} · '
                         f'{record.predicted_tl_m2:,.2f} TL/m² · '
                         f'{record.estimated_total_tl:,.2f} TL estimated')
                folium.CircleMarker([record.latitude, record.longitude], radius=8,
                                    color='#173b40', weight=2, fill=True,
                                    fill_color='#ffffff', fill_opacity=1,
                                    tooltip=label).add_to(m)
        st.markdown('**Price index legend** — ' + ' · '.join(
            f'<span style="color:{color}">■</span> {escape(name)}' for name, color in VALUE_CLASSES.items()),
            unsafe_allow_html=True)
    else:
        st.info('No matching locations.')
    result = st_folium(m, height=460, use_container_width=True, key=key,
                       returned_objects=['last_clicked'] if clickable else [])
    return result.get('last_clicked') if clickable and result else None
