import streamlit as st

from frontend.maps import map_view


def render(service, df, grid, mode):
    st.markdown('''<div class="hero"><h2>Understand the value of land.</h2>
    <p>Explore spatial patterns, compare asking prices and test planning scenarios.</p></div>''', unsafe_allow_html=True)
    a, b, c = st.columns(3)
    a.metric('Training observations', f"{service.metadata()['n_samples']:,}")
    b.metric('Median estimate · TL/m²', f'{grid.predicted_tl_m2.median():,.2f}')
    c.metric('Prediction locations', f'{len(grid):,}')
    left, right = st.columns([2, 1])
    with left:
        st.subheader('Spatial overview')
        map_view(grid, 'overview')
    with right:
        st.subheader('Model status')
        meta = service.metadata()
        st.write(meta['model_name'], '·', meta['version'])
        st.metric('Spatial validation R²', f"{meta['r2']:.4f}")
        st.metric('RMSE · TL/m²', f"{meta['rmse']:,.2f}")
        st.caption(f"Trained: {meta['date']}")
        if not df.empty:
            st.subheader('Local zoning distribution')
            st.bar_chart(df.zoning_status.value_counts(), color='#087F79')
        else:
            st.caption('Public mode: the private regression dataset is not included.')
