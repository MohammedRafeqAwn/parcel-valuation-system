import streamlit as st
from frontend.components import location, attrs


def render(service, df, grid, mode):
    st.header('Scenario simulation')
    row, lat, lon = location(df, 'scenario')
    attributes = attrs(row, 'scenario')
    changes = {'emsal': st.number_input('New Emsal', min_value=0.0, value=float(row.emsal), key='new_emsal')}
    for kind in ['metro', 'park']:
        if st.checkbox('Add hypothetical ' + kind):
            changes[kind] = {'latitude': st.number_input(kind + ' latitude', value=lat, format='%.6f'), 'longitude': st.number_input(kind + ' longitude', value=lon, format='%.6f')}
    if st.button('Run scenario'):
        r = service.scenario(lat, lon, attributes, changes)
        st.metric('New predicted TL/m²', f"{r['after']:,.2f}", f"{r['after'] - r['before']:+,.2f}")
        st.write('Baseline:', r['before'])
