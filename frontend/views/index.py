import streamlit as st

from frontend.components import download
from frontend.logic import VALUE_CLASSES
from frontend.maps import map_view


def render(service, df, grid, mode):
    st.header('Land price index')
    median = grid.predicted_tl_m2.median()
    reference = service.metadata()['study_area_median_tl_m2']
    a, b, c = st.columns(3)
    a.metric('Grid cells', f'{len(grid):,}')
    b.metric('Median index', f'{grid.price_index.median():.2f}')
    c.metric('Median TL/m²', f'{median:,.2f}')
    st.write(f'Range: {grid.predicted_tl_m2.min():,.2f}–{grid.predicted_tl_m2.max():,.2f} TL/m²')
    st.caption('Reference parcel: 500 m² · Residential · Shared · Real estate agency · Emsal and Gabari missing.')
    difference = (reference - median) / reference
    direction = 'below' if difference >= 0 else 'above'
    st.caption(f'Grid reference {median:,.2f} TL/m²; individual point reference {reference:,.2f} TL/m². '
               f'Grid median is {abs(difference):.2%} {direction} the point reference (relative to the point reference). '
               'Index values are relative to their own reference, not interchangeable.')
    groups = st.multiselect('Value classes', list(VALUE_CLASSES), default=list(VALUE_CLASSES))
    g = grid[grid.value_class.isin(groups)]
    map_view(g, 'index')
    download(g, 'index_dl')
