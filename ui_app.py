"""TenangKampus: Student Stress Management Assistant (Streamlit UI script)."""

from dotenv import load_dotenv
import streamlit as st

from ui.browser import sync_browser_cookies
from ui.chrome import render_sidebar, render_topbar
from ui.state import init_state
from ui.styles import build_theme_css
from ui.views import render_chat_view, render_counseling_view, render_screening_view

load_dotenv()

st.set_page_config(
    page_title="TenangKampus: Asisten Manajemen Stres Mahasiswa",
    layout="centered",
    initial_sidebar_state="collapsed",
)
init_state()
with st.container(key="tk_theme_css"):
    st.markdown(build_theme_css(st.session_state.dark_mode), unsafe_allow_html=True)
sync_browser_cookies()

render_sidebar()
render_topbar()

if st.session_state.view == "chat":
    render_chat_view()
elif st.session_state.view == "screening":
    render_screening_view()
else:
    render_counseling_view()
