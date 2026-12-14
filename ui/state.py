"""Session state, thread history, slash/screening helpers, and AI agent orchestration."""

import os
import re
import uuid

import streamlit as st

from src.agent import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_GROQ_MODEL,
    build_agent_graph,
    build_llm_with_fallback,
    run_chat_turn,
)
from src.history import ChatHistoryStore, DEFAULT_THREAD_TITLE, messages_to_langchain
from src.tools import SRQ20_QUESTIONS
from ui.browser import (
    COOKIE_PROVIDER,
    COOKIE_THEME,
    COOKIE_THREAD,
    COOKIE_UID,
    get_or_create_storage_secret,
    read_request_cookies,
    verify_user_cookie,
)

AI_PROVIDERS = {
    "groq": {
        "label": "Groq",
        "model": DEFAULT_GROQ_MODEL,
        "placeholder": "gsk_...",
        "secret_name": "GROQ_API_KEY",
    },
    "gemini": {
        "label": "Gemini",
        "model": DEFAULT_GEMINI_MODEL,
        "placeholder": "AIza...",
        "secret_name": "GOOGLE_API_KEY",
    },
}

SLASH_COMMANDS = [
    {
        "cmd": "/skrining",
        "label": "Skrining WHO SRQ-20",
        "desc": "Tampilkan kuesioner 20 pertanyaan langsung di chat",
        "icon": ":material/fact_check:",
        "action": "inline:screening",
    },
    {
        "cmd": "/relaksasi",
        "label": "Teknik Relaksasi",
        "desc": "Latihan pernapasan dan grounding singkat",
        "icon": ":material/air:",
        "action": "prompt:Ajarkan saya teknik pernapasan atau grounding singkat untuk meredakan cemas.",
    },
    {
        "cmd": "/tidur",
        "label": "Tidur & Manajemen Waktu",
        "desc": "Saran sleep hygiene dan mengatur beban tugas kuliah",
        "icon": ":material/bedtime:",
        "action": "prompt:Saya sering begadang dan menunda tugas kuliah. Apa saran sleep hygiene dan manajemen waktunya?",
    },
    {
        "cmd": "/konseling",
        "label": "Layanan Konseling",
        "desc": "Buka direktori konseling kampus, BPJS, dan darurat",
        "icon": ":material/support_agent:",
        "action": "view:counseling",
    },
    {
        "cmd": "/hapus",
        "label": "Hapus Percakapan Aktif",
        "desc": "Mulai percakapan baru dari awal",
        "icon": ":material/delete_outline:",
        "action": "clear",
    },
]

_SCREENING_INTENT_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r"\b(kuesioner|kuisioner|angket)\b",
        r"\b(skrining|screening)\b",
        r"\bsrq[\s-]?20\b",
        r"\b(tes|cek|ukur|uji)\s+(tingkat\s+)?(stres|stress|kesehatan\s+mental|kondisi\s+mental)\b",
        r"\b(mau|ingin|pengen|mulai|isi)\s+(tes|skrining|kuesioner|kuisioner)\b",
    ]
]


def get_secret(name: str) -> str:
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
def get_history_store() -> ChatHistoryStore:
    return ChatHistoryStore()


@st.cache_resource(show_spinner=False)
def load_agent(google_key: str, groq_key: str, primary: str = "groq"):
    llm, _ = build_llm_with_fallback(
        google_api_key=google_key,
        groq_api_key=groq_key,
        gemini_model=DEFAULT_GEMINI_MODEL,
        groq_model=DEFAULT_GROQ_MODEL,
        primary=primary,
    )
    return build_agent_graph(llm)


def wants_screening(text: str) -> bool:
    """Return True when the user explicitly asks to take a stress screening or questionnaire."""
    return bool(text) and any(pattern.search(text) for pattern in _SCREENING_INTENT_PATTERNS)


def should_offer_screening(
    user_text: str,
    tools_used: list[str],
    crisis_triggered: bool,
    scope_blocked: bool = False,
) -> bool:
    """Decide whether to show the inline SRQ-20 card beneath an assistant reply."""
    if crisis_triggered or scope_blocked or "hitung_skor_skrining" in tools_used:
        return False
    return "tampilkan_kuesioner_srq20" in tools_used or wants_screening(user_text)


def strip_question_number(question: str) -> str:
    """Remove leading '1. ' prefix so the inline stepper can display its own progress header."""
    return re.sub(r"^\d+\.\s*", "", question).strip()


def next_inline_srq_step(answers: list[int | None], current_step: int) -> int:
    """Return the next unanswered question index, or stay on current_step when all 20 are answered."""
    total = len(answers)
    for idx in range(current_step + 1, total):
        if answers[idx] is None:
            return idx
    for idx in range(0, current_step):
        if answers[idx] is None:
            return idx
    return min(max(current_step, 0), total - 1)


def match_slash_commands(text: str) -> list[dict]:
    """Return slash commands matching a leading '/' query, or empty list if not a slash query."""
    stripped = (text or "").lstrip()
    if not stripped.startswith("/"):
        return []
    query = stripped.split()[0].lower()
    if query == "/":
        return list(SLASH_COMMANDS)
    return [c for c in SLASH_COMMANDS if c["cmd"].startswith(query) or query[1:] in c["label"].lower()]


def init_state() -> None:
    defaults = {
        "view": "chat",
        "dark_mode": False,
        "user_id": "",
        "active_thread_id": None,
        "chat_display": [],
        "srq_answers": [None] * len(SRQ20_QUESTIONS),
        "srq_result": None,
        "srq_rev": 0,
        "pending_prompt": None,
        "advice_card_steps": {},
        "inline_srq_step": 0,
        "inline_srq_collapsed": False,
        "slash_matches": [],
        "_last_slash_pick_ts": 0,
        "counseling_category": "Semua",
        "counseling_query": "",
        "custom_google_key": "",
        "custom_groq_key": "",
        "ai_provider": "groq",
        "_cookies_loaded": False,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val

    if not st.session_state._cookies_loaded:
        st.session_state._cookies_loaded = True
        cookies = read_request_cookies()
        secret = get_or_create_storage_secret()
        uid = verify_user_cookie(cookies.get(COOKIE_UID), secret)
        if uid is None:
            uid = uuid.uuid4().hex
        st.session_state.user_id = uid
        theme_cookie = cookies.get(COOKIE_THEME)
        if theme_cookie in ("light", "dark"):
            st.session_state.dark_mode = theme_cookie == "dark"
        prov_cookie = (cookies.get(COOKIE_PROVIDER) or "").strip().lower()
        if prov_cookie in AI_PROVIDERS:
            st.session_state.ai_provider = prov_cookie
        tid = (cookies.get(COOKIE_THREAD) or "").strip()
        if tid:
            load_thread(tid, switch_view=False)


def ensure_saved_thread(initial_title: str = DEFAULT_THREAD_TITLE) -> str:
    store = get_history_store()
    tid = st.session_state.active_thread_id
    if tid is None:
        created = store.create_thread(
            st.session_state.user_id,
            title=initial_title or DEFAULT_THREAD_TITLE,
        )
        tid = created["id"]
        st.session_state.active_thread_id = tid
        if any(v is not None for v in st.session_state.srq_answers) or st.session_state.srq_result is not None:
            store.save_srq_state(
                st.session_state.user_id,
                tid,
                st.session_state.srq_answers,
                st.session_state.srq_result,
            )
    return tid


def persist_srq_state(create_if_missing: bool = True) -> None:
    if st.session_state.active_thread_id is None and not create_if_missing:
        return
    tid = ensure_saved_thread("Skrining WHO SRQ-20")
    get_history_store().save_srq_state(
        st.session_state.user_id,
        tid,
        st.session_state.srq_answers,
        st.session_state.srq_result,
    )


def start_new_chat() -> None:
    st.session_state.active_thread_id = None
    st.session_state.chat_display = []
    st.session_state.srq_answers = [None] * len(SRQ20_QUESTIONS)
    st.session_state.srq_result = None
    st.session_state.srq_rev += 1
    st.session_state.inline_srq_step = 0
    st.session_state.inline_srq_collapsed = False
    st.session_state.slash_matches = []
    st.session_state.pending_prompt = None
    st.session_state.view = "chat"


def load_thread(thread_id: str, switch_view: bool = True) -> bool:
    thread = get_history_store().get_thread(st.session_state.user_id, thread_id)
    if thread is None:
        return False
    saved_answers = thread.get("srq_answers")
    if isinstance(saved_answers, list) and len(saved_answers) == len(SRQ20_QUESTIONS):
        st.session_state.srq_answers = list(saved_answers)
    else:
        st.session_state.srq_answers = [None] * len(SRQ20_QUESTIONS)
    st.session_state.active_thread_id = thread["id"]
    st.session_state.chat_display = list(thread.get("messages") or [])
    st.session_state.srq_result = thread.get("srq_result")
    st.session_state.srq_rev += 1
    st.session_state.inline_srq_step = next(
        (i for i, v in enumerate(st.session_state.srq_answers) if v is None),
        0,
    )
    st.session_state.inline_srq_collapsed = False
    st.session_state.slash_matches = []
    if switch_view:
        st.session_state.view = "chat"
    return True


def delete_thread(thread_id: str) -> None:
    store = get_history_store()
    store.delete_thread(st.session_state.user_id, thread_id)
    if st.session_state.active_thread_id == thread_id:
        remaining = store.list_threads(st.session_state.user_id, limit=1)
        if remaining:
            load_thread(remaining[0]["id"])
        else:
            start_new_chat()


def open_inline_screening_in_chat() -> None:
    tid = ensure_saved_thread("Skrining WHO SRQ-20")
    st.session_state.inline_srq_collapsed = False
    if st.session_state.srq_result is None:
        st.session_state.inline_srq_step = next(
            (i for i, v in enumerate(st.session_state.srq_answers) if v is None),
            0,
        )
    saved_msg = get_history_store().append_message(
        st.session_state.user_id,
        tid,
        "assistant",
        (
            "Silakan isi kuesioner skrining awal WHO SRQ-20 di bawah ini sesuai kondisimu "
            "selama 30 hari terakhir. Kamu bisa menjawab pelan-pelan atau menyembunyikannya "
            "kapan saja."
        ),
        tools_used=["tampilkan_kuesioner_srq20"],
        offer_screening=True,
    )
    st.session_state.chat_display.append(saved_msg)
    st.session_state.slash_matches = []
    st.session_state.view = "chat"


def queue_chat_prompt(prompt_text: str, display_text: str | None = None) -> None:
    text = (prompt_text or "").strip()
    if not text:
        return
    st.session_state.pending_prompt = {
        "prompt": text,
        "display": (display_text or text).strip(),
    }
    st.session_state.slash_matches = []
    st.session_state.view = "chat"


def execute_slash_command(cmd_item: dict) -> None:
    action = cmd_item["action"]
    st.session_state.slash_matches = []
    if action == "inline:screening":
        open_inline_screening_in_chat()
    elif action == "view:screening":
        st.session_state.view = "screening"
    elif action == "view:counseling":
        st.session_state.view = "counseling"
    elif action == "clear":
        if st.session_state.active_thread_id:
            delete_thread(st.session_state.active_thread_id)
        else:
            start_new_chat()
    elif action.startswith("prompt:"):
        queue_chat_prompt(action[len("prompt:"):])


def active_api_keys() -> tuple[str, str]:
    google_key = st.session_state.custom_google_key.strip() or get_secret("GOOGLE_API_KEY")
    groq_key = st.session_state.custom_groq_key.strip() or get_secret("GROQ_API_KEY")
    return google_key, groq_key


def provider_status() -> tuple[str, str, str]:
    """Return (status_kind, headline, detail) for the active AI provider and keys."""
    primary = st.session_state.ai_provider if st.session_state.ai_provider in AI_PROVIDERS else "groq"
    fallback = "gemini" if primary == "groq" else "groq"
    google_key, groq_key = active_api_keys()
    keys = {"groq": groq_key, "gemini": google_key}

    p_info = AI_PROVIDERS[primary]
    f_info = AI_PROVIDERS[fallback]
    if keys[primary]:
        fb_note = f"Cadangan {f_info['label']} siap." if keys[fallback] else "Cadangan belum diisi."
        return "ok", f"Aktif: {p_info['label']} ({p_info['model']})", fb_note
    if keys[fallback]:
        return (
            "warn",
            f"Key {p_info['label']} kosong",
            f"Sementara dialihkan ke {f_info['label']} ({f_info['model']}).",
        )
    return "err", "API key belum tersedia", "Isi key Groq atau Gemini untuk mulai chat."


def process_pending_prompt() -> None:
    pending = st.session_state.pending_prompt
    if not pending:
        return
    st.session_state.pending_prompt = None

    store = get_history_store()
    google_key, groq_key = active_api_keys()
    prompt_text = pending["prompt"]
    display_text = pending["display"]
    tid = ensure_saved_thread(DEFAULT_THREAD_TITLE)
    lc_history = messages_to_langchain(st.session_state.chat_display)

    user_msg = store.append_message(
        st.session_state.user_id,
        tid,
        "user",
        display_text,
        llm_content=prompt_text if prompt_text != display_text else None,
    )
    st.session_state.chat_display.append(user_msg)

    if not (google_key or groq_key):
        err_msg = store.append_message(
            st.session_state.user_id,
            tid,
            "assistant",
            (
                "Konfigurasi API key belum tersedia. Buka menu penyedia AI di bilah atas "
                "atau 'Pengaturan AI & API Key' di sidebar untuk memasukkan API key Groq atau Gemini."
            ),
            is_error=True,
        )
        st.session_state.chat_display.append(err_msg)
        return

    with st.spinner("Menyiapkan jawaban..."):
        try:
            graph = load_agent(google_key, groq_key, primary=st.session_state.ai_provider)
            outcome = run_chat_turn(graph, lc_history, prompt_text)
            offer_screening = should_offer_screening(
                prompt_text,
                outcome["tools_used"],
                outcome["crisis_triggered"],
                outcome.get("scope_blocked", False),
            )
            if offer_screening:
                st.session_state.inline_srq_collapsed = False
            bot_msg = store.append_message(
                st.session_state.user_id,
                tid,
                "assistant",
                outcome["reply"],
                tools_used=outcome["tools_used"],
                advice_cards=[] if offer_screening else outcome.get("advice_cards", []),
                suggestions=[] if offer_screening else outcome.get("suggestions", []),
                crisis_triggered=outcome["crisis_triggered"],
                offer_screening=offer_screening,
            )
        except Exception:
            bot_msg = store.append_message(
                st.session_state.user_id,
                tid,
                "assistant",
                "Maaf, permintaan belum bisa diproses saat ini. Silakan coba beberapa saat lagi.",
                is_error=True,
            )
    st.session_state.chat_display.append(bot_msg)
