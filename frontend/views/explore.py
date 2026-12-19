import pandas as pd
import streamlit as st

from frontend.components import attrs, layers, location
from frontend.maps import map_view


def render(service, df, grid, mode):
    st.header('Explore parcel values')
    click = map_view(grid, 'explore', clickable=True)
    if df.empty:
        st.caption('Private listing data is not available. Select a map point or enter coordinates manually.')
    row, lat, lon = location(df, 'map', grid, click)
    attributes = attrs(row, 'map')
    use_map = click is not None and row is None and st.session_state.get('map_click', False)
    requested = st.button('Predict value', type='primary')
    signature = (service.model_path, service.meta_path, lat, lon, tuple(attributes.items()))
    previous = st.session_state.get('explore_result')
    if requested or ((use_map or row is not None) and (previous is None or previous[0] != signature)):
        try:
            result = service.predict(lat, lon, attributes)
            st.session_state['explore_result'] = (signature, result)
        except ValueError as exc:
            st.session_state.pop('explore_result', None)
            st.warning(str(exc))
    previous = st.session_state.get('explore_result')
    if previous is not None and previous[0] == signature:
        result = previous[1]
        a, b, c = st.columns(3)
        a.metric('Predicted TL/m²', f"{result['predicted_tl_m2']:,.2f}")
        b.metric('Estimated total TL', f"{result['total_estimated_tl']:,.2f}")
        c.metric('Price index', f"{result['price_index']:.2f}")
        st.write(result['neighbourhood'], '·', result['value_class'])
        interval = result['confidence_interval_tl_m2']
        st.caption(f"RMSE-based range (not a statistical confidence interval): {interval['lower']:,.2f}–{interval['upper']:,.2f} TL/m²")
        st.caption(f"Point index reference: {service.metadata()['study_area_median_tl_m2']:,.2f} TL/m²")
        with st.expander('Extracted parcel and GIS features'):
            st.dataframe(pd.DataFrame([result['extracted_features']]), hide_index=True)
    layers(service)
