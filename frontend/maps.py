from html import escape

import folium
import streamlit as st
from branca.element import MacroElement, Template
from streamlit_folium import st_folium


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


def map_view(df, key, value='predicted_tl_m2', clickable=False):
    if not st.checkbox('Show interactive map', value=True, key=f'{key}_map'):
        return None
    center = [float(df.latitude.mean()), float(df.longitude.mean())] if len(df) else [39, 35]
    m = folium.Map(location=center, zoom_start=12, tiles=None, control_scale=True)
    set_map_attribution(m)
    if st.checkbox('Show optional online basemap', key=f'{key}_tiles'):
        folium.TileLayer('OpenStreetMap').add_to(m)
    if len(df):
        lo, hi = float(df[value].min()), float(df[value].max())
        for row in df.to_dict('records'):
            v = float(row[value])
            q = (v - lo) / max(hi - lo, 1e-9)
            color = '#%02x%02x%02x' % (int(30 + 190*q), int(115 + 45*q), int(145 - 105*q))
            title = escape(str(row.get('parcel_id', 'Prediction sample')))
            folium.CircleMarker([row['latitude'], row['longitude']], radius=6, color=color,
                                weight=1, fill=True, fill_opacity=.85,
                                tooltip=f'{title} | {v:,.2f}').add_to(m)
        if len(df) > 1:
            m.fit_bounds([[df.latitude.min(), df.longitude.min()], [df.latitude.max(), df.longitude.max()]])
        st.markdown(f'<div style="height:8px;border-radius:8px;background:linear-gradient(90deg,#1e7391,#dca028)"></div>', unsafe_allow_html=True)
        st.caption(f'Lower {lo:,.2f}  —  Higher {hi:,.2f} · {"Index (median = 100)" if value == "price_index" else "TL/m²"}')
    else:
        st.info('No matching locations.')
    result = st_folium(m, height=460, use_container_width=True, key=key,
                       returned_objects=['last_clicked'] if clickable else [])
    return result.get('last_clicked') if clickable else None
