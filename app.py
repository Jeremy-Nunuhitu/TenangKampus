"""TenangKampus: Student Stress Management Assistant (Streamlit entrypoint)."""

from dotenv import load_dotenv
import streamlit as st

from ui.browser import (
    get_or_create_storage_secret,
    sign_user_id,
    sync_browser_cookies,
    verify_user_cookie,
)
from ui.chrome import render_sidebar, render_topbar
from ui.state import (
    AI_PROVIDERS,
    SLASH_COMMANDS,
    init_state,
    match_slash_commands,
    next_inline_srq_step,
    should_offer_screening,
    strip_question_number,
    wants_screening,
)
from ui.styles import build_theme_css
from ui.views import render_chat_view, render_counseling_view, render_screening_view

load_dotenv()


def main() -> None:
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


if __name__ == "__main__":
    main()
