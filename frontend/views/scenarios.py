import pandas as pd
import streamlit as st

from frontend.components import attrs, location


def render(service, df, grid, mode):
    st.header('Scenario simulation')
    row, lat, lon = location(df, 'scenario', grid)
    attributes = attrs(row, 'scenario')
    changes = {'emsal': st.number_input('New Emsal (optional)', min_value=0.0, value=None)}
    for kind in ['metro', 'park']:
        if st.checkbox('Add hypothetical ' + kind):
            a, b = st.columns(2)
            changes[kind] = {'latitude': a.number_input(kind + ' latitude', -90., 90., lat, format='%.8f'),
                             'longitude': b.number_input(kind + ' longitude', -180., 180., lon, format='%.8f')}
    st.caption('Hypothetical facilities change straight-line distance to the nearest relevant feature; this is not a causal forecast.')
    if st.button('Run scenario', type='primary'):
        r = service.scenario(lat, lon, attributes, changes)
        a, b, c = st.columns(3)
        a.metric('Before · TL/m²', f"{r['before']:,.2f}")
        b.metric('After · TL/m²', f"{r['after']:,.2f}")
        c.metric('Difference · TL/m²', f"{r['delta_tl_m2']:+,.2f}", f"{r['delta_percent']:+.2f}%")
        st.write(f"Estimated total difference: {r['delta_total_tl']:+,.2f} TL")
        st.dataframe(pd.DataFrame(r['applied_changes']).T)
