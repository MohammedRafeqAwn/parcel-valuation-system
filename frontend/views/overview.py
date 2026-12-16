import streamlit as st
from frontend.maps import map_view


def render(service, df, grid, mode):
    st.markdown('''<div class="hero"><small>EXPLORE · COMPARE · DECIDE</small>
    <h2>Understand the value of land.</h2><p>Explore spatial patterns, compare asking prices and test planning scenarios in one decision-support workspace.</p></div>''', unsafe_allow_html=True)
    a, b, c = st.columns(3)
    a.metric('Sample parcels', f'{len(df):,}')
    b.metric('Median estimate · TL/m²', f'{grid.predicted_tl_m2.median():,.0f}')
    c.metric('Prediction locations', f'{len(grid):,}')
    left, right = st.columns([2, 1])
    with left:
        st.subheader('Spatial overview')
        map_view(df, 'overview')
    with right:
        st.subheader('Zoning distribution')
        st.bar_chart(df.imar_durumu.value_counts(), color='#087F79')
        st.subheader('Model status')
        meta = service.metadata()
        st.write('Version:', meta.get('version') or 'Unavailable')
        st.write('Evaluation:', 'Pending' if meta.get('r2') is None else f'R² {meta["r2"]:.3f}')
        st.caption('Use the sidebar to open the valuation, search or planning tools.')
