import streamlit as st
import pandas as pd
from frontend.maps import map_view
from frontend.components import location, attrs, download


def render(service, df, grid, mode):
    st.header('Explore parcel values')
    click = map_view(df, 'explore', clickable=True)
    row, lat, lon = location(df, 'map')
    attributes = attrs(row, 'map')
    st.dataframe(pd.DataFrame([row.drop(labels=['url', 'ilan_no'], errors='ignore')]), hide_index=True)
    if click:
        st.caption(f"Clicked location: {click['lat']:.6f}, {click['lng']:.6f}")
    use_click = st.checkbox('Predict at clicked location', disabled=not click)
    if st.button('Predict value'):
        if use_click and click:
            lat, lon = (click['lat'], click['lng'])
        p = service.predict(lat, lon, attributes)['unit_tl_m2']
        st.metric('Predicted TL/m²', f'{p:,.2f}')
        download(pd.DataFrame([{**attributes, 'latitude': lat, 'longitude': lon, 'predicted_tl_m2': p}]), 'map_dl')
