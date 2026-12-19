import streamlit as st

from frontend.components import attrs, location


def render(service, df, grid, mode):
    st.header('Fair price checker')
    row, lat, lon = location(df, 'fair', grid)
    attributes = attrs(row, 'fair')
    asking = st.number_input('Asking price (TL)', min_value=0.0,
                             value=float(row.price_tl) if row is not None else None,
                             key=f"asking_{row.parcel_id if row is not None else 'manual'}")
    st.caption('Fair: within ±15% of the predicted value; below −15%: Underpriced; above +15%: Overpriced.')
    if st.button('Compare prices', type='primary'):
        if asking is None or asking <= 0 or attributes['area_m2'] <= 0:
            st.error('Enter a positive area and asking price.')
            return
        p = service.predict(lat, lon, attributes)
        delta, label = service.fair_price(asking, attributes['area_m2'], p['predicted_tl_m2'])
        a, b, c = st.columns(3)
        a.metric(label, f'{delta:+.2%}')
        b.metric('Predicted TL/m²', f"{p['predicted_tl_m2']:,.2f}")
        c.metric('Estimated total TL', f"{p['total_estimated_tl']:,.2f}")
        st.caption(f"Fair total range: {p['total_estimated_tl']*.85:,.2f}–{p['total_estimated_tl']*1.15:,.2f} TL")
