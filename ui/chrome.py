"""Shared app shell components: sidebar navigation, topbar, and AI provider settings."""

import html

import streamlit as st

from ui.state import (
    AI_PROVIDERS,
    SLASH_COMMANDS,
    active_api_keys,
    delete_thread,
    execute_slash_command,
    get_history_store,
    get_secret,
    load_thread,
    provider_status,
    start_new_chat,
)


def render_ai_settings_controls(scope: str) -> None:
    """Render synced AI provider selector and custom API key inputs."""
    active_prov = st.session_state.ai_provider if st.session_state.ai_provider in AI_PROVIDERS else "groq"

    st.markdown('<div class="tk-section-label">Penyedia AI Utama</div>', unsafe_allow_html=True)
    with st.container(horizontal=True, gap="small"):
        for prov in ("groq", "gemini"):
            is_selected = active_prov == prov
            if st.button(
                AI_PROVIDERS[prov]["label"],
                icon=":material/check:" if is_selected else None,
                type="primary" if is_selected else "secondary",
                width="stretch",
                key=f"{scope}_pick_{prov}",
            ):
                if st.session_state.ai_provider != prov:
                    st.session_state.ai_provider = prov
                    st.rerun()

    kind, headline, detail = provider_status()
    st.markdown(
        f'<div class="tk-ai-status is-{kind}"><strong>{html.escape(headline)}</strong><br>{html.escape(detail)}</div>',
        unsafe_allow_html=True,
    )

    order = ["groq", "gemini"] if active_prov == "groq" else ["gemini", "groq"]
    for idx, prov in enumerate(order):
        info = AI_PROVIDERS[prov]
        role_tag = "Utama" if idx == 0 else "Cadangan"
        state_field = "custom_groq_key" if prov == "groq" else "custom_google_key"
        wkey = f"{scope}_{prov}_key_input"
        st.session_state[wkey] = st.session_state[state_field]

        def _on_key_change(target_field: str = state_field, widget_key: str = wkey) -> None:
            st.session_state[target_field] = (st.session_state.get(widget_key) or "").strip()

        st.text_input(
            f"API Key {info['label']} ({role_tag})",
            type="password",
            placeholder=info["placeholder"],
            key=wkey,
            on_change=_on_key_change,
        )
        if get_secret(info["secret_name"]) and not st.session_state[state_field].strip():
            st.markdown(
                '<div class="tk-muted-note" style="margin-top:-0.25rem;margin-bottom:0.35rem;">'
                "Key bawaan aktif. Isi jika ingin memakai key sendiri.</div>",
                unsafe_allow_html=True,
            )

    if st.session_state.custom_groq_key.strip() or st.session_state.custom_google_key.strip():
        if st.button("Reset key kustom", icon=":material/restart_alt:", type="tertiary", key=f"{scope}_reset_keys_btn"):
            st.session_state.custom_groq_key = ""
            st.session_state.custom_google_key = ""
            st.rerun()


def render_sidebar() -> None:
    with st.sidebar:
        st.markdown('<div class="tk-sidebar-brand">TenangKampus</div>', unsafe_allow_html=True)

        if st.button(
            "Percakapan Baru",
            icon=":material/add:",
            type="primary",
            width="stretch",
            key="tk_new_chat_btn",
        ):
            start_new_chat()
            st.rerun()

        for key, label, icon in [
            ("chat", "Percakapan", ":material/chat_bubble_outline:"),
            ("screening", "Skrining SRQ-20", ":material/fact_check:"),
            ("counseling", "Layanan Konseling", ":material/support_agent:"),
        ]:
            prefix = "tk_nav_active" if st.session_state.view == key else "tk_nav_idle"
            with st.container(key=f"{prefix}_{key}"):
                if st.button(label, icon=icon, type="tertiary", width="stretch", key=f"nav_btn_{key}"):
                    st.session_state.view = key
                    st.session_state.slash_matches = []
                    st.rerun()

        st.divider()
        st.markdown('<div class="tk-section-label">Riwayat Percakapan</div>', unsafe_allow_html=True)

        threads = get_history_store().list_threads(st.session_state.user_id)
        if not threads:
            st.markdown(
                '<div class="tk-muted-note">Belum ada riwayat percakapan.</div>',
                unsafe_allow_html=True,
            )
        else:
            for item in threads:
                is_active = (
                    item["id"] == st.session_state.active_thread_id
                    and st.session_state.view == "chat"
                )
                prefix = "tk_thread_active" if is_active else "tk_thread_idle"
                with st.container(
                    key=f"{prefix}_{item['id']}",
                    horizontal=True,
                    vertical_alignment="center",
                    gap="small",
                ):
                    if st.button(
                        item["title"],
                        type="tertiary",
                        width="stretch",
                        key=f"load_thread_{item['id']}",
                    ):
                        load_thread(item["id"])
                        st.rerun()
                    if st.button(
                        "",
                        icon=":material/delete_outline:",
                        type="tertiary",
                        help=f"Hapus percakapan {item['title']}",
                        key=f"del_thread_{item['id']}",
                    ):
                        delete_thread(item["id"])
                        st.rerun()

        st.divider()
        has_any_key = any(active_api_keys())
        with st.expander("Pengaturan AI & API Key", icon=":material/tune:", expanded=not has_any_key):
            render_ai_settings_controls("sb")

        st.divider()
        if st.button(
            "Hapus Semua Riwayat",
            icon=":material/delete_sweep:",
            type="tertiary",
            width="stretch",
            key="tk_clear_all_btn",
        ):
            get_history_store().clear_user_history(st.session_state.user_id)
            start_new_chat()
            st.rerun()
        st.markdown(
            '<div class="tk-muted-note">Riwayat tersimpan otomatis per browser (cookie) dan terpisah antar pengguna.</div>',
            unsafe_allow_html=True,
        )


def render_topbar() -> None:
    is_dark = st.session_state.dark_mode
    active_prov = st.session_state.ai_provider if st.session_state.ai_provider in AI_PROVIDERS else "groq"
    provider_label = AI_PROVIDERS[active_prov]["label"]
    with st.container(
        key="tk_topbar",
        horizontal=True,
        horizontal_alignment="distribute",
        vertical_alignment="center",
    ):
        st.markdown('<div class="tk-brand">TenangKampus</div>', unsafe_allow_html=True, width="content")
        with st.container(
            key="tk_topbar_actions",
            horizontal=True,
            width="content",
            vertical_alignment="center",
            gap="small",
        ):
            with st.popover(
                provider_label,
                icon=":material/tune:",
                help="Pilih penyedia AI dan atur API key",
                type="tertiary",
                key="tk_ai_popover",
            ):
                render_ai_settings_controls("top")
            with st.popover(
                "/",
                help="Daftar fitur dan perintah cepat",
                type="tertiary",
                key="tk_slash_menu_popover",
            ):
                st.markdown('<div class="tk-section-label">Daftar Fitur</div>', unsafe_allow_html=True)
                for item in SLASH_COMMANDS:
                    if st.button(
                        f"{item['cmd']} - {item['label']}",
                        icon=item["icon"],
                        type="tertiary",
                        width="stretch",
                        help=item["desc"],
                        key=f"pop_cmd_{item['cmd']}",
                    ):
                        execute_slash_command(item)
                        st.rerun()
            if st.button(
                "Terang" if is_dark else "Gelap",
                icon=":material/light_mode:" if is_dark else ":material/dark_mode:",
                help="Ganti ke mode terang" if is_dark else "Ganti ke mode gelap",
                type="tertiary",
                key="tk_theme_toggle",
            ):
                st.session_state.dark_mode = not is_dark
                st.rerun()
