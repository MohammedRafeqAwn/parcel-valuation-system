import streamlit as st
from frontend.maps import map_view
from frontend.components import download


def render(service, df, grid, mode):
    st.header('Find land')
    budget = st.number_input('Maximum budget (TL)', min_value=1.0, value=float(df.price_tl.max()))
    area = st.number_input('Minimum area (m²)', min_value=0.0, value=0.0)
    zones = st.multiselect('Imar durumu', sorted(df.imar_durumu.unique()), default=sorted(df.imar_durumu.unique()))
    classes = st.multiselect('Value class', ['Underpriced', 'Fair', 'Overpriced'], default=['Underpriced', 'Fair', 'Overpriced'])
    result = df[(df.price_tl <= budget) & (df.area_m2 >= area) & df.imar_durumu.isin(zones)].copy()
    comparisons = [service.fair_price(row.price_tl, row.area_m2, row.predicted_tl_m2)
                   for row in result.itertuples(index=False)]
    result['price_gap'] = [delta for delta, _ in comparisons]
    result['value_class'] = [label for _, label in comparisons]
    result = result[result.value_class.isin(classes)].sort_values('price_gap')
    st.dataframe(result.drop(columns=['url', 'ilan_no'], errors='ignore'), hide_index=True)
    map_view(result, 'search')
    download(result, 'search_dl')
