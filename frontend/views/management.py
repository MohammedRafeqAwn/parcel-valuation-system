import shutil

import pandas as pd
import streamlit as st

from frontend.components import download
from frontend.logic import price_index, read_upload
from frontend.maps import map_view


def render(service, df, grid, mode):
    st.header('Upload and update')
    meta = service.metadata()
    a, b, c = st.columns(3)
    a.metric('Model version', meta.get('version', 'Unavailable'))
    b.metric('R²', meta.get('r2', 'Pending'))
    c.metric('RMSE · TL/m²', meta.get('rmse', 'Pending'))
    st.caption(f"Model date: {meta.get('date') or 'Pending'}")
    template = pd.DataFrame(columns=service.upload_columns())
    st.download_button('Download CSV template', template.to_csv(index=False), 'template.csv')
    st.caption('Test retraining uses a temporary local copy; tracked data and models are never overwritten.')
    file = st.file_uploader('CSV or GeoJSON', type=['csv', 'geojson'])
    if file:
        try:
            rows, report = service.validate_upload(read_upload(file))
            st.success(f"{report['valid_rows']} valid rows; {report['rejected_rows']} rejected.")
            confirmed = st.checkbox('I confirm these are synthetic test rows.')
            if st.button('Retrain and refresh', disabled=not confirmed):
                with st.spinner('Training models and updating the test map...'):
                    st.session_state['training_report'] = service.retrain(rows)
                st.rerun()
        except Exception as exc:
            st.error(str(exc))
    if 'training_report' in st.session_state:
        report = st.session_state['training_report']
        st.subheader('Before and after retraining')
        st.dataframe(pd.DataFrame([
            {'Stage': name, 'Version': row['version'], 'R²': row['r2'], 'RMSE TL/m²': row['rmse']}
            for name, row in [('Before', report['before']), ('After', report['after'])]
        ]), hide_index=True)
        st.caption('Metrics refer to their respective spatial validation datasets.')
        st.dataframe(pd.DataFrame(report['comparison_table']), hide_index=True)
        updated = price_index(service.grid())
        map_view(updated, 'updated', 'price_index')
        download(updated, 'updated_dl')
        if st.button('Reset to supplied model'):
            workspace = st.session_state.pop('training_workspace', None)
            st.session_state.pop('training_report', None)
            if workspace:
                shutil.rmtree(workspace, ignore_errors=True)
            st.rerun()
