import streamlit as st
from frontend.maps import map_view
from frontend.components import download


def render(service, df, grid, mode):
    st.header('Land price index')
    st.caption('Study-area median = 100. Index calculated before filtering.')
    zones = st.multiselect('Grid zoning', sorted(grid.imar_durumu.unique()), default=sorted(grid.imar_durumu.unique()))
    group = st.selectbox('Index class', ['All', 'Below 80', '80–95', '95–105', '105–125', 'Above 125'])
    g = grid[grid.imar_durumu.isin(zones)]
    index = g.price_index
    g = g.copy()
    g['value_class'] = 'Median Tier (95–105)'
    g.loc[index < 80, 'value_class'] = 'Low (<80)'
    g.loc[(index >= 80) & (index < 95), 'value_class'] = 'Below Median (80–95)'
    g.loc[(index > 105) & (index <= 125), 'value_class'] = 'Above Median (105–125)'
    g.loc[index > 125, 'value_class'] = 'High (>125)'
    filters = {
        'Below 80': index < 80,
        '80–95': (index >= 80) & (index < 95),
        '95–105': index.between(95, 105),
        '105–125': (index > 105) & (index <= 125),
        'Above 125': index > 125,
    }
    if group in filters:
        g = g[filters[group]]
    map_view(g, 'index', 'price_index')
    download(g, 'index_dl')
