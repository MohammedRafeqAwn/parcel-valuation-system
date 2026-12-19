import streamlit as st

from config import COURSE, ROOT, SUPERVISOR, TEAM, TITLE
from frontend.logic import price_index, public_rows
from frontend.service import FrontendService
from frontend.views import about, explore, fair, index, management, overview, scenarios, search
from src.backend import ADVISORY_DISCLAIMER

PAGES = {
    'Overview': overview.render,
    'Interactive map': explore.render,
    'Fair price': fair.render,
    'Land search': search.render,
    'Scenarios': scenarios.render,
    'Price index': index.render,
    'Data management': management.render,
    'About': about.render,
}


def main():
    st.set_page_config(page_title='LandScope | CME434', page_icon='◈', layout='wide')
    st.markdown('<style>' + (ROOT / 'assets' / 'theme.css').read_text(encoding='utf-8') + '</style>',
                unsafe_allow_html=True)
    with st.sidebar:
        st.markdown('<div class="brand">◈ LandScope</div><div class="brand-sub">CME434 GIS</div>',
                    unsafe_allow_html=True)
        st.divider()
        page = st.radio('Workspace', list(PAGES))
        st.caption('Karabük University')
    st.title(TITLE)
    st.caption(COURSE)
    st.caption(' · '.join(TEAM))
    st.caption(f'Supervisor: {SUPERVISOR}')
    st.warning(ADVISORY_DISCLAIMER)
    st.info('Testing workspace — the supplied model and grid use synthetic data. Not actual market valuations.')
    try:
        service = FrontendService(st.session_state.get('training_workspace'))
        df = public_rows(service.listings())
        grid = price_index(service.grid())
        PAGES[page](service, df, grid, 'Team backend')
    except Exception as exc:
        st.error(f'Workspace unavailable: {exc}')
    st.divider()
    st.caption('LandScope · CME434')


if __name__ == '__main__':
    main()
