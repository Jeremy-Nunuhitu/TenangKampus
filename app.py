"""TenangKampus — Agentic AI Assistant for Student Stress Management (Streamlit)."""

import os
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv

from src.agent import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_GROQ_MODEL,
    build_agent_graph,
    build_llm_with_fallback,
    run_chat_turn,
)
from src.guardrail import DISCLAIMER_FULL, DISCLAIMER_SHORT
from src.tools import (
    COUNSELING_CSV_PATH,
    SRQ20_CUTOFF,
    SRQ20_OPTIONS,
    SRQ20_QUESTIONS,
    SRQ20_REFERENCE,
    lookup_counseling_services,
    score_srq20,
)

load_dotenv()

PROCESSED_DATA_PATH = Path(__file__).resolve().parent / "data" / "processed" / "student_stress_clean.csv"

st.set_page_config(
    page_title="TenangKampus — Asisten Manajemen Stres Mahasiswa",
    page_icon="🌿",
    layout="wide",
)


def _get_secret(name: str) -> str:
    """Safely read a key from st.secrets or environment variables, ignoring example placeholders."""
    val = ""
    try:
        if name in st.secrets:
            val = str(st.secrets[name]).strip()
    except Exception:
        pass
    if not val:
        val = os.getenv(name, "").strip()
    if val.upper().startswith("ISI_"):
        return ""
    return val


@st.cache_resource(show_spinner=False)
def _load_agent(google_key: str, groq_key: str):
    llm, providers = build_llm_with_fallback(
        google_api_key=google_key,
        groq_api_key=groq_key,
        gemini_model=DEFAULT_GEMINI_MODEL,
        groq_model=DEFAULT_GROQ_MODEL,
        primary="groq",
    )
    return build_agent_graph(llm), providers


# Initialize session state (kept strictly in browser session for privacy).
if "lc_messages" not in st.session_state:
    st.session_state.lc_messages = []
if "chat_display" not in st.session_state:
    st.session_state.chat_display = []
if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None
if "last_srq20" not in st.session_state:
    st.session_state.last_srq20 = None

# --- Sidebar ---
with st.sidebar:
    st.title("🌿 TenangKampus")
    st.caption("Asisten Agentic AI untuk Edukasi Kesehatan Mental & Manajemen Stres Mahasiswa")

    st.subheader("Konfigurasi API Key")
    env_google = _get_secret("GOOGLE_API_KEY")
    env_groq = _get_secret("GROQ_API_KEY")

    if env_google or env_groq:
        st.success(
            "Key terdeteksi dari Secrets/Env: "
            + ", ".join([p for p, ok in [("Groq", bool(env_groq)), ("Gemini", bool(env_google))] if ok])
        )
        google_key = env_google
        groq_key = env_groq
    else:
        st.info("Isi minimal satu API key untuk mulai chat (disimpan di sesi browser saja).")
        groq_key = st.text_input("GROQ_API_KEY (Primary - Groq)", type="password")
        google_key = st.text_input("GOOGLE_API_KEY (Fallback - Gemini)", type="password")

    st.divider()
    st.markdown(
        "**Arsitektur Agent (LangGraph):**\n"
        "- Guardrail Krisis *(sebelum LLM)*\n"
        "- Tool 1: `cari_edukasi_relaksasi` (RAG)\n"
        "- Tool 2: `hitung_skor_skrining` (SRQ-20 WHO)\n"
        "- Tool 3: `cari_layanan_konseling` (CSV)\n"
        "- Fallback: Groq → Gemini"
    )
    st.divider()
    if st.button("Hapus Riwayat Chat", use_container_width=True):
        st.session_state.lc_messages = []
        st.session_state.chat_display = []
        st.session_state.pending_prompt = None
        st.rerun()
    st.caption("Privasi: riwayat percakapan hanya disimpan sementara selama tab browser terbuka.")

# --- Main Header & Permanent Disclaimer ---
st.title("Asisten Kesehatan Mental & Manajemen Stres Mahasiswa")
st.warning(DISCLAIMER_FULL)

tab_chat, tab_skrining, tab_dashboard = st.tabs(
    ["1. Chat Asisten AI", "2. Skrining Awal (SRQ-20 WHO)", "3. Dashboard Analisis Data"]
)


def _handle_chat_submission(prompt_text: str) -> None:
    """Run one LangGraph turn and append messages to session display."""
    if not (google_key or groq_key):
        st.error("Masukkan `GOOGLE_API_KEY` atau `GROQ_API_KEY` di sidebar atau `.streamlit/secrets.toml`.")
        return

    st.session_state.chat_display.append({"role": "user", "content": prompt_text})
    try:
        graph, providers = _load_agent(google_key, groq_key)
        with st.spinner("Sedang memproses..."):
            outcome = run_chat_turn(graph, st.session_state.lc_messages, prompt_text)
        st.session_state.lc_messages = outcome["messages"]
        st.session_state.chat_display.append(
            {
                "role": "assistant",
                "content": outcome["reply"],
                "advice_cards": outcome.get("advice_cards", []),
                "tools_used": outcome["tools_used"],
                "crisis_triggered": outcome["crisis_triggered"],
                "providers": providers,
            }
        )
    except Exception as exc:
        st.session_state.chat_display.append(
            {
                "role": "assistant",
                "content": f"Maaf, terjadi kendala saat menghubungi model AI: `{exc}`",
                "tools_used": [],
                "crisis_triggered": False,
                "providers": [],
            }
        )


# ==================== TAB 1: CHAT ASISTEN AI ====================
with tab_chat:
    # Process prompt forwarded from Tab 2 (SRQ-20 screening) if any.
    if st.session_state.pending_prompt:
        forwarded = st.session_state.pending_prompt
        st.session_state.pending_prompt = None
        _handle_chat_submission(forwarded)

    st.caption("Contoh cepat untuk mencoba fitur agent:")
    col_q1, col_q2, col_q3 = st.columns(3)
    if col_q1.button("Teknik relaksasi sebelum ujian", use_container_width=True):
        _handle_chat_submission("Ajarkan saya teknik pernapasan atau grounding singkat sebelum ujian.")
        st.rerun()
    if col_q2.button("Susah tidur karena tugas menumpuk", use_container_width=True):
        _handle_chat_submission("Saya sering begadang dan menunda tugas kuliah. Apa saran sleep hygiene dan manajemen waktunya?")
        st.rerun()
    if col_q3.button("Cari layanan konseling gratis/BPJS", use_container_width=True):
        _handle_chat_submission("Layanan konseling kesehatan mental gratis atau lewat BPJS apa saja yang bisa saya hubungi?")
        st.rerun()

    for msg in st.session_state.chat_display:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            for card in msg.get("advice_cards") or []:
                st.markdown(f"- **{card['title']}**: {card['body']}")
            if msg["role"] == "assistant":
                if msg.get("crisis_triggered"):
                    st.error("Guardrail Krisis aktif — sistem langsung menampilkan kontak darurat profesional.")
                elif msg.get("tools_used"):
                    with st.expander("Detail Proses Agent (Tool yang Dipanggil)"):
                        st.write("Tool dipanggil:", ", ".join(f"`{t}`" for t in msg["tools_used"]))
                        if msg.get("providers"):
                            st.caption("Jalur LLM aktif: " + " → ".join(msg["providers"]))

    user_input = st.chat_input("Ceritakan keluhan stres kuliahmu atau tanyakan teknik relaksasi...")
    if user_input:
        _handle_chat_submission(user_input)
        st.rerun()


# ==================== TAB 2: SKRINING AWAL (SRQ-20 WHO) ====================
with tab_skrining:
    st.subheader("Kuesioner Skrining Awal — Self-Report Questionnaire-20 (SRQ-20 WHO)")
    st.write(
        "Jawab **20 pertanyaan** berikut dengan **Ya** atau **Tidak** berdasarkan gejala yang "
        "kamu rasakan dalam **30 hari terakhir**. Setiap jawaban **Ya = 1** dan **Tidak = 0** "
        f"(ambang batas skrining Kemenkes RI/Riskesdas: **skor ≥ {SRQ20_CUTOFF}**)."
    )
    st.caption(f"Referensi: {SRQ20_REFERENCE}")

    with st.form("srq20_form"):
        left_col, right_col = st.columns(2)
        answers = [0] * len(SRQ20_QUESTIONS)

        for idx, question in enumerate(SRQ20_QUESTIONS):
            target_col = left_col if idx < 10 else right_col
            with target_col:
                answers[idx] = st.radio(
                    question,
                    options=[0, 1],
                    format_func=lambda x: SRQ20_OPTIONS[x],
                    horizontal=True,
                    index=0,
                    key=f"srq20_q_{idx}",
                )

        submitted = st.form_submit_button("Hitung Skor SRQ-20", type="primary")

    if submitted:
        st.session_state.last_srq20 = {
            "answers": answers,
            "result": score_srq20(answers),
        }

    if st.session_state.last_srq20:
        res = st.session_state.last_srq20["result"]
        m1, m2, m3 = st.columns(3)
        m1.metric("Skor Total SRQ-20", f"{res['total_score']} / {res['max_score']}")
        m2.metric("Ambang Batas Kemenkes", f"≥ {res['cutoff']}")
        m3.metric("Status Skrining", "Indikasi Krisis" if res["crisis_flag"] else ("≥ Ambang Batas" if res["total_score"] >= res["cutoff"] else "Di Bawah Ambang"))

        if res["crisis_flag"]:
            st.error(res["recommendation"])
            st.markdown("**Layanan Bantuan Darurat Segera:**\n" + lookup_counseling_services(kategori="darurat"))
        elif res["total_score"] >= res["cutoff"]:
            st.warning(res["recommendation"])
        else:
            st.success(res["recommendation"])

        # 5-factor symptom profile (Prasetio et al., 2022)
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
        fig_factors = px.bar(
            factor_df,
            x="Persentase (%)",
            y="Faktor",
            orientation="h",
            text="Label",
            range_x=[0, 100],
            title="Profil 5 Faktor Gejala SRQ-20 (Prasetio et al., 2022)",
        )
        fig_factors.update_traces(textposition="outside")
        st.plotly_chart(fig_factors, use_container_width=True)
        st.caption(
            "Catatan: Item 8, 10, dan 15 tetap dihitung dalam skor total 1-faktor WHO (20 item), "
            "meskipun tidak dikelompokkan ke 5 faktor EFA (Prasetio et al., 2022). " + DISCLAIMER_SHORT
        )

        if not res["crisis_flag"]:
            if st.button("Diskusikan Hasil Ini dengan Asisten AI", use_container_width=True):
                ans_list = st.session_state.last_srq20["answers"]
                st.session_state.pending_prompt = (
                    f"Saya baru mengisi kuesioner WHO SRQ-20 dengan 20 jawaban biner {ans_list}. "
                    f"Tolong hitung skornya menggunakan tool skrining, jelaskan profil 5 faktor gejalanya, "
                    f"berikan saran teknik relaksasi yang relevan, dan tampilkan layanan konseling jika skor saya >= 6."
                )
                st.info("Pertanyaan sudah dikirim ke **Tab 1. Chat Asisten AI**. Klik Tab 1 untuk melihat jawabannya.")
                st.rerun()


# ==================== TAB 3: DASHBOARD ANALISIS DATA ====================
with tab_dashboard:
    st.subheader("Dashboard Eksplorasi Data Stres Mahasiswa")

    if PROCESSED_DATA_PATH.exists():
        df = pd.read_csv(PROCESSED_DATA_PATH)
        m1, m2, m3 = st.columns(3)
        m1.metric("Jumlah Responden", f"{len(df):,}")
        m2.metric("Jumlah Fitur", df.shape[1])
        m3.metric("Missing Values", int(df.isna().sum().sum()))

        numeric_cols = df.select_dtypes(include="number").columns.tolist()
        if numeric_cols:
            selected_col = st.selectbox("Pilih fitur numerik untuk melihat distribusi:", numeric_cols)
            fig = px.histogram(df, x=selected_col, nbins=20, title=f"Distribusi {selected_col}")
            st.plotly_chart(fig, use_container_width=True)

            if len(numeric_cols) >= 2:
                corr = df[numeric_cols].corr(numeric_only=True)
                fig_corr = px.imshow(
                    corr,
                    text_auto=".2f",
                    aspect="auto",
                    title="Matriks Korelasi Fitur Numerik",
                    color_continuous_scale="RdBu_r",
                    zmin=-1,
                    zmax=1,
                )
                st.plotly_chart(fig_corr, use_container_width=True)

        with st.expander("Lihat Cuplikan Dataset Bersih"):
            st.dataframe(df.head(20), use_container_width=True)
    else:
        st.info(
            "Dataset EDA bersih (`data/processed/student_stress_clean.csv`) belum tersedia. "
            "Jalankan notebook `notebooks/eda_dan_eksperimen.ipynb` setelah mengunduh dataset publik "
            "Kaggle (*Student Stress Factors* / *Student Mental Health*) agar grafik EDA otomatis muncul di sini."
        )

    st.divider()
    st.subheader("Ringkasan Direktori Layanan Konseling")
    if COUNSELING_CSV_PATH.exists():
        df_layanan = pd.read_csv(COUNSELING_CSV_PATH)
        counts = df_layanan["kategori"].value_counts().reset_index()
        counts.columns = ["Kategori", "Jumlah Layanan"]
        fig_srv = px.bar(counts, x="Kategori", y="Jumlah Layanan", title="Jumlah Layanan Konseling per Kategori")
        st.plotly_chart(fig_srv, use_container_width=True)
        st.dataframe(df_layanan, use_container_width=True)
