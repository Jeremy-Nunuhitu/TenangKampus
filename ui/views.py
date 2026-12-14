"""Main page views: chat (with inline SRQ-20 & advice deck), full SRQ-20 screening, and counseling directory."""

from functools import lru_cache
import html

import pandas as pd
import plotly.express as px
import streamlit as st

from src.guardrail import DISCLAIMER_SHORT
from src.tools import (
    COUNSELING_CSV_PATH,
    SRQ20_CUTOFF,
    SRQ20_QUESTIONS,
    SRQ20_REFERENCE,
    lookup_counseling_services,
    score_srq20,
)
from ui.browser import render_slash_popup
from ui.state import (
    SLASH_COMMANDS,
    execute_slash_command,
    match_slash_commands,
    next_inline_srq_step,
    open_inline_screening_in_chat,
    persist_srq_state,
    process_pending_prompt,
    queue_chat_prompt,
    strip_question_number,
)
from ui.styles import EMPTY_EMBLEM_HTML


def build_factor_chart(res: dict, dark: bool = False):
    """Build horizontal 5-factor symptom profile chart for WHO SRQ-20 results."""
    factor_df = pd.DataFrame(
        [
            {
                "Faktor": name,
                "Skor": info["score"],
                "Maks": info["max"],
                "Persentase (%)": round(info["ratio"] * 100, 1),
                "Label": f"{info['score']}/{info['max']}",
            }
            for name, info in res["factor_scores"].items()
        ]
    )
    bar_color = "#7DD3B4" if dark else "#1F5D4A"
    bg_color = "#1C2320" if dark else "#FFFFFF"
    ink_color = "#EDF2EE" if dark else "#1B2320"
    grid_color = "#2E3A35" if dark else "#EFECE5"
    zero_color = "#323F39" if dark else "#E2DDD3"

    fig = px.bar(
        factor_df,
        x="Persentase (%)",
        y="Faktor",
        orientation="h",
        text="Label",
        range_x=[0, 112],
        title="Klaster gejala paling menonjol (30 hari terakhir)",
        color_discrete_sequence=[bar_color],
    )
    fig.update_traces(textposition="outside", marker_line_width=0, textfont_color=ink_color)
    fig.update_layout(
        margin=dict(l=16, r=36, t=48, b=24),
        height=320,
        paper_bgcolor=bg_color,
        plot_bgcolor=bg_color,
        font=dict(family="Plus Jakarta Sans, sans-serif", color=ink_color, size=13),
        title_font=dict(family="Newsreader, Georgia, serif", size=17, color=ink_color),
        xaxis=dict(gridcolor=grid_color, zerolinecolor=zero_color),
        yaxis=dict(title=""),
    )
    return fig


@lru_cache(maxsize=1)
def _load_counseling_rows_cached() -> tuple[dict, ...]:
    if not COUNSELING_CSV_PATH.exists():
        return ()
    df = pd.read_csv(COUNSELING_CSV_PATH).fillna("")
    return tuple(df.to_dict(orient="records"))


def load_counseling_rows() -> list[dict]:
    return [dict(row) for row in _load_counseling_rows_cached()]


def render_inline_srq_card() -> None:
    total_q = len(SRQ20_QUESTIONS)
    answers = st.session_state.srq_answers
    answered_count = sum(1 for a in answers if a is not None)
    res_bundle = st.session_state.srq_result
    tid_key = st.session_state.active_thread_id or "draft"

    if st.session_state.inline_srq_collapsed:
        summary_text = (
            f"Skor {res_bundle['result']['total_score']}/{total_q}"
            if res_bundle
            else f"Terjawab {answered_count} dari {total_q}"
        )
        action_label = "Lihat Hasil" if res_bundle else ("Lanjutkan" if answered_count > 0 else "Mulai")
        with st.container(key=f"tk_soft_collapsed_{tid_key}", horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
            st.markdown(f"**Kuesioner WHO SRQ-20**  \n<span class='tk-muted-note'>{summary_text}</span>", unsafe_allow_html=True)
            if st.button(action_label, icon=":material/fact_check:", type="primary", key=f"srq_expand_{tid_key}"):
                st.session_state.inline_srq_collapsed = False
                st.rerun()
        return

    if res_bundle is not None:
        res = res_bundle["result"]
        finished_answers = res_bundle["answers"]
        if res["crisis_flag"]:
            box_cls = "tk-callout-error"
            status_label = "Perlu Perhatian Segera (Item 17)"
        elif res["total_score"] >= res["cutoff"]:
            box_cls = "tk-callout-warn"
            status_label = f"Di Atas Ambang Skrining (>= {res['cutoff']})"
        else:
            box_cls = "tk-callout-ok"
            status_label = f"Di Bawah Ambang Skrining (< {res['cutoff']})"

        with st.container(key=f"tk_card_srq_res_{tid_key}"):
            with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
                st.markdown(
                    f"<div class='tk-serif' style='font-size:1.15rem;font-weight:600;'>Hasil Skrining WHO SRQ-20</div>"
                    f"<div class='tk-muted-note'>Skor {res['total_score']} dari {res['max_score']}</div>",
                    unsafe_allow_html=True,
                )
                if st.button("Sembunyikan", type="tertiary", key=f"srq_hide_res_{tid_key}"):
                    st.session_state.inline_srq_collapsed = True
                    st.rerun()

            st.markdown(f"<div class='tk-callout {box_cls}'><strong>{status_label}</strong></div>", unsafe_allow_html=True)
            st.markdown(res["recommendation"])
            if res["crisis_flag"]:
                st.markdown("**Bantuan Darurat Segera:**\n" + lookup_counseling_services(kategori="darurat"))

            active_clusters = [(name, res["factor_scores"][name]) for name in res["dominant_factors"][:3]]
            if active_clusters:
                st.markdown('<div class="tk-section-label">Klaster gejala paling menonjol</div>', unsafe_allow_html=True)
                bars_html = []
                for name, info in active_clusters:
                    pct = int(round(info["ratio"] * 100))
                    bars_html.append(
                        f"<div style='display:flex;justify-content:space-between;font-size:0.8rem;'>"
                        f"<span>{html.escape(name)}</span><span class='tk-muted-note'>{info['score']}/{info['max']}</span></div>"
                        f"<div class='tk-progress-track'><div class='tk-progress-fill' style='width:{pct}%;'></div></div>"
                    )
                st.markdown("".join(bars_html), unsafe_allow_html=True)

            st.markdown(f'<div class="tk-muted-note">{html.escape(DISCLAIMER_SHORT)}</div>', unsafe_allow_html=True)

            with st.container(horizontal=True, horizontal_alignment="distribute", gap="small"):
                with st.container(horizontal=True, gap="small"):
                    if st.button("Detail Grafik", icon=":material/bar_chart:", type="tertiary", key=f"srq_detail_{tid_key}"):
                        st.session_state.view = "screening"
                        st.rerun()
                    if st.button("Ulangi", icon=":material/refresh:", type="tertiary", key=f"srq_reset_res_{tid_key}"):
                        st.session_state.srq_answers = [None] * total_q
                        st.session_state.srq_result = None
                        st.session_state.srq_rev += 1
                        st.session_state.inline_srq_step = 0
                        persist_srq_state(create_if_missing=False)
                        st.rerun()
                if not res["crisis_flag"]:
                    if st.button("Bahas Hasil di Chat", icon=":material/forum:", type="primary", key=f"srq_discuss_{tid_key}"):
                        prompt = (
                            f"Saya baru mengisi kuesioner WHO SRQ-20 dengan 20 jawaban biner {finished_answers}. "
                            "Tolong hitung skornya menggunakan tool skrining, jelaskan profil 5 faktor "
                            "gejalanya, berikan saran teknik relaksasi yang relevan, dan tampilkan "
                            "layanan konseling jika skor saya >= 6."
                        )
                        human_label = (
                            f"Saya sudah menyelesaikan kuesioner WHO SRQ-20 (Skor: {res['total_score']}/{res['max_score']}). "
                            "Tolong jelaskan hasilnya dan saran langkah selanjutnya."
                        )
                        st.session_state.inline_srq_collapsed = True
                        queue_chat_prompt(prompt, display_text=human_label)
                        st.rerun()
        return

    step = min(max(st.session_state.inline_srq_step, 0), total_q - 1)
    current_answer = answers[step]
    progress_pct = int(round((answered_count / total_q) * 100))

    with st.container(key=f"tk_card_srq_active_{tid_key}"):
        with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
            st.markdown(
                f"<div class='tk-serif' style='font-size:1.15rem;font-weight:600;'>Skrining WHO SRQ-20</div>"
                f"<div class='tk-muted-note'>Pertanyaan {step + 1} dari {total_q} ({answered_count} terjawab)</div>",
                unsafe_allow_html=True,
            )
            if st.button("Sembunyikan", type="tertiary", key=f"srq_hide_{tid_key}"):
                st.session_state.inline_srq_collapsed = True
                st.rerun()

        st.markdown(
            f"<div class='tk-progress-track'><div class='tk-progress-fill' style='width:{progress_pct}%;'></div></div>",
            unsafe_allow_html=True,
        )

        with st.container(key=f"tk_soft_q_{tid_key}"):
            st.markdown(
                f"<div class='tk-muted-note'>Dalam 30 hari terakhir</div>"
                f"<div style='font-size:0.96rem;font-weight:500;line-height:1.5;margin-top:0.2rem;'>"
                f"{html.escape(strip_question_number(SRQ20_QUESTIONS[step]))}</div>",
                unsafe_allow_html=True,
            )

        with st.container(horizontal=True, gap="small"):
            if st.button(
                "Tidak",
                icon=":material/check:" if current_answer == 0 else None,
                type="primary" if current_answer == 0 else "secondary",
                width="stretch",
                key=f"srq_no_{tid_key}_{step}",
            ):
                st.session_state.srq_answers[step] = 0
                st.session_state.srq_rev += 1
                st.session_state.inline_srq_step = next_inline_srq_step(st.session_state.srq_answers, step)
                persist_srq_state(create_if_missing=True)
                st.rerun()
            if st.button(
                "Ya",
                icon=":material/check:" if current_answer == 1 else None,
                type="primary" if current_answer == 1 else "secondary",
                width="stretch",
                key=f"srq_yes_{tid_key}_{step}",
            ):
                st.session_state.srq_answers[step] = 1
                st.session_state.srq_rev += 1
                st.session_state.inline_srq_step = next_inline_srq_step(st.session_state.srq_answers, step)
                persist_srq_state(create_if_missing=True)
                st.rerun()

        with st.container(horizontal=True, horizontal_alignment="distribute", gap="small"):
            with st.container(horizontal=True, gap="small"):
                if st.button(
                    "Sebelumnya",
                    icon=":material/chevron_left:",
                    type="tertiary",
                    disabled=(step == 0),
                    key=f"srq_prev_{tid_key}_{step}",
                ):
                    st.session_state.inline_srq_step = max(step - 1, 0)
                    st.rerun()
                if step < total_q - 1:
                    if st.button("Lewati", type="tertiary", key=f"srq_skip_{tid_key}_{step}"):
                        st.session_state.inline_srq_step = min(step + 1, total_q - 1)
                        st.rerun()

            if answered_count == total_q:
                if st.button(
                    "Lihat Hasil Skrining",
                    icon=":material/analytics:",
                    type="primary",
                    key=f"srq_finish_inline_{tid_key}",
                ):
                    clean_ans = [int(v) for v in st.session_state.srq_answers]
                    st.session_state.srq_result = {"answers": clean_ans, "result": score_srq20(clean_ans)}
                    persist_srq_state(create_if_missing=True)
                    st.rerun()
            else:
                if st.button("Tampilan 20 soal", type="tertiary", key=f"srq_full_link_{tid_key}"):
                    st.session_state.view = "screening"
                    st.rerun()


def render_advice_card_deck(card_key: str, cards: list[dict]) -> None:
    total = len(cards)
    step = min(max(st.session_state.advice_card_steps.get(card_key, 0), 0), total - 1)
    card = cards[step]
    pct = int(round(((step + 1) / total) * 100))

    with st.container(key=f"tk_card_advice_{card_key}"):
        st.markdown(
            f"<div style='display:flex;justify-content:space-between;align-items:center;'>"
            f"<span class='tk-muted-note'>Saran {step + 1} dari {total}</span>"
            f"<span style='font-size:0.75rem;font-weight:600;color:var(--tk-primary-text);'>{step + 1}/{total}</span>"
            f"</div>"
            f"<div class='tk-progress-track'><div class='tk-progress-fill' style='width:{pct}%;'></div></div>",
            unsafe_allow_html=True,
        )
        with st.container(key=f"tk_soft_advice_{card_key}"):
            st.markdown(
                f"<div class='tk-serif' style='font-size:1.1rem;font-weight:600;line-height:1.3;'>"
                f"{html.escape(card.get('title', ''))}</div>"
                f"<div style='font-size:0.93rem;line-height:1.55;margin-top:0.25rem;'>"
                f"{html.escape(card.get('body', ''))}</div>",
                unsafe_allow_html=True,
            )

        with st.container(horizontal=True, horizontal_alignment="distribute", gap="small"):
            with st.container(horizontal=True, gap="small"):
                if st.button(
                    "Sebelumnya",
                    icon=":material/chevron_left:",
                    type="tertiary",
                    disabled=(step == 0),
                    key=f"adv_prev_{card_key}",
                ):
                    st.session_state.advice_card_steps[card_key] = max(step - 1, 0)
                    st.rerun()
                if st.button(
                    "Berikutnya",
                    icon=":material/chevron_right:",
                    icon_position="right",
                    type="tertiary",
                    disabled=(step >= total - 1),
                    key=f"adv_next_{card_key}",
                ):
                    st.session_state.advice_card_steps[card_key] = min(step + 1, total - 1)
                    st.rerun()

            if st.button("Pandu langkah ini", type="secondary", key=f"adv_guide_{card_key}"):
                display = f"Tolong pandu langkah ini: {card['title']}"
                prompt = (
                    f"Tolong pandu saya secara singkat dan praktis untuk menerapkan saran "
                    f"'{card['title']}' ({card['body']}). Berikan panduan 2-3 langkah mikro yang "
                    "ringkas dan langsung bisa diikuti, tanpa teks panjang."
                )
                queue_chat_prompt(prompt, display_text=display)
                st.rerun()


def render_chat_view() -> None:
    process_pending_prompt()
    messages = st.session_state.chat_display

    if not messages:
        st.markdown(EMPTY_EMBLEM_HTML, unsafe_allow_html=True, anchors=False)
        with st.container(
            key="tk_starter_chips",
            horizontal=True,
            horizontal_alignment="center",
            gap="small",
        ):
            if st.button("Cek tingkat stres (SRQ-20)", icon=":material/fact_check:", type="secondary", key="chip_srq"):
                open_inline_screening_in_chat()
                st.rerun()
            if st.button("Latihan relaksasi napas", icon=":material/air:", type="secondary", key="chip_relax"):
                queue_chat_prompt("Ajarkan saya teknik pernapasan atau grounding singkat untuk meredakan cemas.")
                st.rerun()
            if st.button("Tips tidur & atur tugas", icon=":material/bedtime:", type="secondary", key="chip_sleep"):
                queue_chat_prompt(
                    "Saya sering begadang dan menunda tugas kuliah. Apa saran sleep hygiene dan manajemen waktunya?"
                )
                st.rerun()
    else:
        latest_screening_idx = next(
            (i for i in range(len(messages) - 1, -1, -1) if messages[i].get("offer_screening")),
            -1,
        )
        for idx, msg in enumerate(messages):
            if msg["role"] == "user":
                safe_msg = html.escape(msg["content"])
                st.markdown(
                    f'<div class="tk-user-row"><div class="tk-user-bubble">{safe_msg}</div></div>',
                    unsafe_allow_html=True,
                )
                continue

            st.markdown('<div class="tk-assistant-label">TenangKampus</div>', unsafe_allow_html=True)
            if msg.get("is_error"):
                st.markdown(
                    f'<div class="tk-callout tk-callout-error">{html.escape(msg["content"])}</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(msg["content"])

            if msg.get("crisis_triggered"):
                st.markdown(
                    '<div class="tk-callout tk-callout-error">Guardrail krisis aktif: prioritaskan kontak darurat di atas.</div>',
                    unsafe_allow_html=True,
                )

            if msg.get("offer_screening"):
                if idx == latest_screening_idx:
                    render_inline_srq_card()
                else:
                    with st.container(
                        key=f"tk_soft_old_srq_{idx}",
                        horizontal=True,
                        horizontal_alignment="distribute",
                        vertical_alignment="center",
                    ):
                        st.markdown('<span class="tk-muted-note">Kuesioner WHO SRQ-20</span>', unsafe_allow_html=True)
                        if st.button(
                            "Buka Tampilan Penuh",
                            icon=":material/fact_check:",
                            type="tertiary",
                            key=f"old_srq_open_{idx}",
                        ):
                            st.session_state.view = "screening"
                            st.rerun()

            advice_cards = msg.get("advice_cards") or []
            if advice_cards and not msg.get("crisis_triggered") and not msg.get("offer_screening"):
                card_key = str(msg.get("id") or f"msg_{idx}")
                render_advice_card_deck(card_key, advice_cards)

            is_latest = idx == len(messages) - 1
            followups = msg.get("suggestions") or []
            if (
                is_latest
                and followups
                and not advice_cards
                and not msg.get("crisis_triggered")
                and not msg.get("offer_screening")
            ):
                st.markdown('<div class="tk-section-label">Langkah lanjutan</div>', unsafe_allow_html=True)
                with st.container(key=f"tk_followups_{idx}", horizontal=True, gap="small"):
                    for f_idx, option_text in enumerate(followups):
                        if st.button(option_text, type="secondary", key=f"followup_{idx}_{f_idx}"):
                            queue_chat_prompt(option_text)
                            st.rerun()

    if st.session_state.slash_matches:
        with st.container(key="tk_card_slash"):
            with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
                st.markdown('<div class="tk-section-label">Pintasan Perintah</div>', unsafe_allow_html=True)
                if st.button("Tutup", type="tertiary", key="slash_close"):
                    st.session_state.slash_matches = []
                    st.rerun()
            for item in st.session_state.slash_matches:
                if st.button(
                    f"{item['cmd']} - {item['label']} ({item['desc']})",
                    icon=item["icon"],
                    type="tertiary",
                    width="stretch",
                    key=f"slash_pick_{item['cmd']}",
                ):
                    execute_slash_command(item)
                    st.rerun()

    user_input = st.chat_input("Ceritakan, atau ketik /")
    picked = render_slash_popup(SLASH_COMMANDS, dark=st.session_state.dark_mode)
    if picked:
        picked_cmd = str(picked.get("cmd") or "").strip().lower()
        picked_ts = int(picked.get("ts") or 0)
        if picked_cmd and picked_ts != st.session_state._last_slash_pick_ts:
            st.session_state._last_slash_pick_ts = picked_ts
            matched_cmd = next((c for c in SLASH_COMMANDS if c["cmd"] == picked_cmd), None)
            if matched_cmd:
                execute_slash_command(matched_cmd)
                st.rerun()

    if user_input:
        val = user_input.strip()
        if val.startswith("/"):
            matches = match_slash_commands(val)
            exact = next((m for m in matches if m["cmd"] == val.split()[0].lower()), None)
            if exact:
                execute_slash_command(exact)
                st.rerun()
            if len(matches) == 1:
                execute_slash_command(matches[0])
                st.rerun()
            if matches:
                st.session_state.slash_matches = matches
                st.rerun()
        queue_chat_prompt(val)
        st.rerun()

    st.markdown(
        '<div class="tk-footer-note">Bukan diagnosis medis. Darurat: Healing119 (119 ext. 8).</div>',
        unsafe_allow_html=True,
    )


def render_screening_view() -> None:
    answers = st.session_state.srq_answers
    answered_count = sum(1 for a in answers if a is not None)

    with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
        if st.button("Kembali ke Percakapan", icon=":material/arrow_back:", type="tertiary", key="scr_back_btn"):
            st.session_state.view = "chat"
            st.rerun()
        st.markdown(
            f'<span class="tk-badge">Terjawab {answered_count} / {len(SRQ20_QUESTIONS)}</span>',
            unsafe_allow_html=True,
        )

    with st.container(key="tk_card_screening_form"):
        st.markdown('<div class="tk-serif" style="font-size:1.45rem;font-weight:600;">Skrining Awal WHO SRQ-20</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="tk-muted-note" style="margin-bottom:0.75rem;">'
            f'Jawab berdasarkan gejala 30 hari terakhir (Ya = 1, Tidak = 0, ambang Kemenkes >= {SRQ20_CUTOFF}).</div>',
            unsafe_allow_html=True,
        )

        rev = st.session_state.srq_rev
        tid_key = st.session_state.active_thread_id or "draft"
        for idx, question in enumerate(SRQ20_QUESTIONS):
            wkey = f"srq_full_{tid_key}_{rev}_{idx}"

            def _on_pick(q_idx: int = idx, widget_key: str = wkey) -> None:
                st.session_state.srq_answers[q_idx] = st.session_state.get(widget_key)
                persist_srq_state(create_if_missing=True)

            with st.container(key=f"tk_soft_scr_q_{idx}"):
                st.markdown(f"<div style='font-size:0.9rem;margin-bottom:0.35rem;'>{html.escape(question)}</div>", unsafe_allow_html=True)
                st.segmented_control(
                    question,
                    options=[0, 1],
                    default=answers[idx],
                    format_func=lambda v: "Tidak" if v == 0 else "Ya",
                    label_visibility="collapsed",
                    key=wkey,
                    on_change=_on_pick,
                )

        with st.container(horizontal=True, horizontal_alignment="distribute", gap="small"):
            if st.button("Ulangi", icon=":material/refresh:", type="tertiary", key="scr_reset_btn"):
                st.session_state.srq_answers = [None] * len(SRQ20_QUESTIONS)
                st.session_state.srq_result = None
                st.session_state.srq_rev += 1
                st.session_state.inline_srq_step = 0
                persist_srq_state(create_if_missing=False)
                st.rerun()

            if st.button("Lihat Hasil Skrining", icon=":material/analytics:", type="primary", key="scr_submit_btn"):
                unanswered = [i + 1 for i, v in enumerate(st.session_state.srq_answers) if v is None]
                if unanswered:
                    first_missing = ", ".join(str(n) for n in unanswered[:5])
                    suffix = "..." if len(unanswered) > 5 else ""
                    st.warning(f"Belum dijawab: {len(unanswered)} nomor ({first_missing}{suffix}).")
                else:
                    clean_ans = [int(v) for v in st.session_state.srq_answers]
                    st.session_state.srq_result = {"answers": clean_ans, "result": score_srq20(clean_ans)}
                    persist_srq_state(create_if_missing=True)
                    st.rerun()

    if st.session_state.srq_result:
        res = st.session_state.srq_result["result"]
        finished_answers = st.session_state.srq_result["answers"]
        status_text = (
            "Indikasi Krisis (Item 17)"
            if res["crisis_flag"]
            else ("Di Atas Ambang" if res["total_score"] >= res["cutoff"] else "Di Bawah Ambang")
        )
        status_color = (
            "var(--tk-err-ink)"
            if res["crisis_flag"]
            else ("var(--tk-warn-ink)" if res["total_score"] >= res["cutoff"] else "var(--tk-primary-text)")
        )

        with st.container(key="tk_card_screening_result"):
            st.markdown('<div class="tk-serif" style="font-size:1.25rem;font-weight:600;">Hasil Skrining WHO SRQ-20</div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="tk-metric-grid">'
                f'<div class="tk-metric-box"><div class="tk-metric-label">Skor Total</div><div class="tk-metric-val">{res["total_score"]} / {res["max_score"]}</div></div>'
                f'<div class="tk-metric-box"><div class="tk-metric-label">Ambang Batas</div><div class="tk-metric-val">&gt;= {res["cutoff"]}</div></div>'
                f'<div class="tk-metric-box"><div class="tk-metric-label">Status</div><div class="tk-metric-val" style="color:{status_color};">{html.escape(status_text)}</div></div>'
                "</div>",
                unsafe_allow_html=True,
            )

            box_cls = "tk-callout-error" if res["crisis_flag"] else ("tk-callout-warn" if res["total_score"] >= res["cutoff"] else "tk-callout-ok")
            st.markdown(f'<div class="tk-callout {box_cls}"><strong>{html.escape(status_text)}</strong></div>', unsafe_allow_html=True)
            st.markdown(res["recommendation"])
            if res["crisis_flag"]:
                st.markdown("**Bantuan Darurat Segera:**\n" + lookup_counseling_services(kategori="darurat"))

            st.plotly_chart(
                build_factor_chart(res, dark=st.session_state.dark_mode),
                width="stretch",
                theme=None,
            )
            st.markdown(f'<div class="tk-muted-note">{html.escape(SRQ20_REFERENCE)} {html.escape(DISCLAIMER_SHORT)}</div>', unsafe_allow_html=True)

            if not res["crisis_flag"]:
                if st.button(
                    "Diskusikan Hasil di Percakapan",
                    icon=":material/forum:",
                    type="primary",
                    width="stretch",
                    key="scr_discuss_btn",
                ):
                    prompt = (
                        f"Saya baru mengisi kuesioner WHO SRQ-20 dengan 20 jawaban biner {finished_answers}. "
                        "Tolong hitung skornya menggunakan tool skrining, jelaskan profil 5 faktor "
                        "gejalanya, berikan saran teknik relaksasi yang relevan, dan tampilkan "
                        "layanan konseling jika skor saya >= 6."
                    )
                    human_label = (
                        f"Saya sudah menyelesaikan kuesioner WHO SRQ-20 (Skor: {res['total_score']}/{res['max_score']}). "
                        "Tolong jelaskan hasilnya dan saran langkah selanjutnya."
                    )
                    queue_chat_prompt(prompt, display_text=human_label)
                    st.rerun()


def render_counseling_view() -> None:
    rows = load_counseling_rows()
    categories = ["Semua"] + sorted({r.get("kategori", "") for r in rows if r.get("kategori")})
    if st.session_state.counseling_category not in categories:
        st.session_state.counseling_category = "Semua"

    cat = st.session_state.counseling_category
    query = st.session_state.counseling_query
    q = query.strip().lower()
    filtered = [
        r
        for r in rows
        if (cat == "Semua" or r.get("kategori") == cat)
        and (
            not q
            or q in r.get("nama_layanan", "").lower()
            or q in r.get("wilayah", "").lower()
            or q in r.get("keterangan", "").lower()
            or q in r.get("biaya", "").lower()
        )
    ]

    with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
        if st.button("Kembali ke Percakapan", icon=":material/arrow_back:", type="tertiary", key="csl_back_btn"):
            st.session_state.view = "chat"
            st.rerun()
        st.markdown(f'<span class="tk-muted-note">{len(filtered)} layanan</span>', unsafe_allow_html=True)

    with st.container(key="tk_card_counseling"):
        st.markdown('<div class="tk-serif" style="font-size:1.45rem;font-weight:600;margin-bottom:0.4rem;">Layanan Konseling</div>', unsafe_allow_html=True)
        c1, c2 = st.columns([1, 2])
        new_cat = c1.selectbox(
            "Kategori",
            categories,
            index=categories.index(cat),
            key="counseling_cat_select",
        )
        new_query = c2.text_input(
            "Cari layanan",
            value=query,
            placeholder="Cari layanan, wilayah, atau biaya...",
            key="counseling_query_input",
        )
        if new_cat != cat or new_query != query:
            st.session_state.counseling_category = new_cat
            st.session_state.counseling_query = new_query
            st.rerun()

        if not filtered:
            st.markdown(
                '<div class="tk-callout">Tidak ada layanan yang cocok.</div>',
                unsafe_allow_html=True,
            )
        else:
            cards_html = []
            for item in filtered:
                emergency_cls = " is-emergency" if item.get("kategori", "").lower() == "darurat" else ""
                meta = f"{item.get('kategori', '')} | {item.get('wilayah', '')} | {item.get('biaya', '')}"
                extra = html.escape(item["keterangan"]) if item.get("keterangan") else ""
                extra_block = f'<div class="tk-service-extra">{extra}</div>' if extra else ""
                cards_html.append(
                    f'<div class="tk-service-card{emergency_cls}">'
                    f'<div class="tk-service-head">'
                    f'<span class="tk-service-title">{html.escape(item.get("nama_layanan", ""))}</span>'
                    f'<span class="tk-service-meta">{html.escape(meta)}</span>'
                    f"</div>"
                    f'<div class="tk-service-contact">Kontak: {html.escape(item.get("kontak", ""))}</div>'
                    f'<div class="tk-service-extra">Jam: {html.escape(item.get("jam_layanan", ""))}</div>'
                    f"{extra_block}"
                    f"</div>"
                )
            st.markdown("".join(cards_html), unsafe_allow_html=True)
