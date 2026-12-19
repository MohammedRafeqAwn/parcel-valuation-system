import streamlit as st

from frontend.components import download
from frontend.logic import VALUE_CLASSES
from frontend.maps import map_view


def render(service, df, grid, mode):
    st.header('Find land')
    sources = ['Public reference grid'] + (['Local listings'] if not df.empty else [])
    source = st.radio('Search source', sources, horizontal=True)
    is_grid = source == sources[0]
    data = grid if is_grid else df
    if is_grid:
        st.info('Grid predictions use a 500 m² Residential reference parcel. Grid cells are not sale listings. Multiple zoning types can be searched only in the local listing table when available.')
    else:
        st.caption('Local listing results are not downloadable. Ranking uses the full grid median.')
    a, b, c = st.columns(3)
    budget = a.number_input('Maximum estimated budget (TL)', min_value=0.0,
                            value=float((data.predicted_tl_m2 * data.area_m2).max()))
    low = b.number_input('Minimum area (m²)', min_value=0.0, value=0.0)
    high = c.number_input('Maximum area (m²)', min_value=0.0, value=float(data.area_m2.max()))
    if low > high:
        st.error('Maximum area must be at least the minimum area.')
        return
    available = sorted(data.zoning_status.unique())
    zones = st.multiselect('Zoning status', available, default=available)
    classes = st.multiselect('Value class', list(VALUE_CLASSES), default=list(VALUE_CLASSES))
    total = data.predicted_tl_m2 * data.area_m2
    result = data[(total <= budget) & data.area_m2.between(low, high) &
                  data.zoning_status.isin(zones) & data.value_class.isin(classes)].copy()
    result['estimated_total_tl'] = (result.predicted_tl_m2 * result.area_m2).round(2)
    result = result.sort_values('price_index')
    st.metric('Matching locations', f'{len(result):,}')
    st.caption('Best value ranking: lowest price index first; a low index does not guarantee a bargain.')
    cols = ['latitude', 'longitude', 'area_m2', 'zoning_status', 'predicted_tl_m2',
            'estimated_total_tl', 'price_index', 'value_class']
    st.dataframe(result[cols].head(100), hide_index=True)
    st.caption('White markers identify the ten lowest-index matching locations.')
    map_view(result, 'search', highlights=result.head(10))
    if is_grid:
        download(result, 'search_dl')
