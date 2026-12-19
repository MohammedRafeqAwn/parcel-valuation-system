import streamlit as st

from frontend.components import layers


def render(service, df, grid, mode):
    st.header('About LandScope')
    st.write('Study area: Tuzla, İstanbul. Land sale advertisements were manually collected; local remote sensing and OpenStreetMap features were combined with parcel attributes.')
    st.subheader('Methodology')
    st.write('The model uses 27 features and spatial validation. Local rasters and vector distances supply point features; the reference grid uses 30 m cells. Price indices express relative predicted unit prices, not recorded sale prices.')
    st.write('The training data includes Farmland and Vineyard & Garden listings within the Satılık Arsa category. Land cover is coded numerically (observed training codes: 10, 20, 30, 40, 50, 60).')
    st.subheader('Limitations and privacy')
    st.write('Asking prices are not transaction prices. Estimates depend on data coverage, model uncertainty, and the reference parcel assumptions. Missing Emsal and Gabari are not invented. Scenarios are model-based estimates, not causal forecasts.')
    st.write('For privacy and source restrictions, raw listings, ilan_no, URL and the private regression dataset are excluded from the public repository. No external service is used for runtime feature extraction. The online basemap is optional.')
    layers(service)
