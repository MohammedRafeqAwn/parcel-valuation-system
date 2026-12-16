import pandas as pd
import streamlit as st


def render(service, df, grid, mode):
    st.header('About LandScope')
    st.write('Decision support for land valuation, spatial exploration and planning scenarios.')
    st.subheader('Local GIS layers')
    status = service.layers_status()
    st.dataframe(pd.DataFrame([{'Feature': name, 'Status': 'Present' if present else 'Pending'}
                               for name, present in status.items()]), hide_index=True)
    st.caption('Missing layers use demonstration defaults from the supplied service.')
