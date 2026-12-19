import shutil

import pandas as pd
import streamlit as st

from frontend.components import download, layers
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
    st.caption('Use WGS84 latitude/longitude and EPSG:32635 x/y (metres; x/y may be blank and will be calculated). Emsal and Gabari may be blank. Use the English model categories and numeric land-cover codes.')
    st.caption('Retraining uses an isolated temporary workspace. In public mode it trains on the uploaded observations only; the original private dataset is not available. At least 12 valid observations and enough spatial blocks are required.')
    layers(service)
    download(grid, 'current_grid')
    file = st.file_uploader('CSV or GeoJSON', type=['csv', 'geojson'])
    if file:
        try:
            uploaded = read_upload(file)
            if set(uploaded.columns) - set(service.upload_columns()):
                st.warning('Extra columns are ignored. Do not upload raw listing identifiers or personal information.')
            rows, report = service.validate_upload(uploaded)
            st.success(f"{report['valid_rows']} valid rows; {report['rejected_rows']} rejected.")
            confirmed = st.checkbox('I have permission to use these observations and have removed private identifiers.')
            if st.button('Retrain and refresh', disabled=not confirmed):
                with st.spinner('Training models and updating the reference grid...'):
                    st.session_state['training_report'] = service.retrain(rows)
                st.rerun()
        except Exception as exc:
            st.error(str(exc))
    if 'training_report' in st.session_state:
        report = st.session_state['training_report']
        st.subheader('Before and after retraining')
        st.dataframe(pd.DataFrame([
            {'Stage': name, 'Version': row['version'], 'R²': row['r2'], 'RMSE TL/m²': row['rmse'], 'Trained at': row['date']}
            for name, row in [('Before', report['before']), ('After', report['after'])]
        ]), hide_index=True)
        st.metric('Updated grid median index', f"{grid.price_index.median():.2f}")
        st.caption('Metrics refer to their respective spatial validation datasets.')
        comparison = pd.DataFrame(report['comparison_table'])
        st.dataframe(comparison, hide_index=True)
        st.download_button('Download aggregate model evaluation CSV', comparison.to_csv(index=False),
                           'model_evaluation.csv', 'text/csv')
        updated = price_index(service.grid())
        map_view(updated, 'updated', 'price_index')
        download(updated, 'updated_dl')
        if st.button('Reset to supplied model'):
            workspace = st.session_state.pop('training_workspace', None)
            st.session_state.pop('training_report', None)
            owner = st.session_state.pop('training_tempdir', None)
            if owner is not None:
                owner.cleanup()
            if workspace:
                shutil.rmtree(workspace, ignore_errors=True)
            st.rerun()
