import streamlit as st
import pandas as pd
from frontend.components import location, attrs, download


def render(service, df, grid, mode):
    st.header('Fair price checker')
    row, lat, lon = location(df, 'fair')
    attributes = attrs(row, 'fair')
    asking = st.number_input('Asking price (TL)', min_value=1.0, value=float(row.price_tl), key=f"asking_{row.parcel_id}")
    threshold = st.slider('Tolerance (%)', 5, 30, 15) / 100
    if st.button('Compare prices', type='primary'):
        p = service.predict(lat, lon, attributes)['unit_tl_m2']
        delta, label = service.fair_price(asking, attributes['area_m2'], p, threshold)
        st.metric(label, f'{delta:+.1%}')
        st.metric('Estimated total (TL)', f"{p * attributes['area_m2']:,.0f}")
        download(pd.DataFrame([{'latitude': lat, 'longitude': lon, 'asking_tl': asking, 'predicted_tl_m2': p, 'classification': label}]), 'fair_dl')
