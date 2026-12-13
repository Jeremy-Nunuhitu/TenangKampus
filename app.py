"""TenangKampus: Student Stress Management Assistant (Streamlit)."""

from functools import lru_cache
import hashlib
import hmac
import html
import os
from pathlib import Path
import re
import secrets
import uuid

import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv

try:
    from streamlit.components.v2 import component as _st_component_v2
except ImportError:
    _st_component_v2 = None

from src.agent import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_GROQ_MODEL,
    build_agent_graph,
    build_llm_with_fallback,
    run_chat_turn,
)
from src.guardrail import DISCLAIMER_SHORT
from src.history import ChatHistoryStore, DEFAULT_THREAD_TITLE, messages_to_langchain
from src.tools import (
    COUNSELING_CSV_PATH,
    SRQ20_CUTOFF,
    SRQ20_QUESTIONS,
    SRQ20_REFERENCE,
    lookup_counseling_services,
    score_srq20,
)

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
STORAGE_SECRET_PATH = BASE_DIR / "data" / ".storage_secret"
COOKIE_UID = "tk_uid"
COOKIE_THEME = "tk_theme"
COOKIE_THREAD = "tk_tid"
COOKIE_PROVIDER = "tk_provider"
COOKIE_MAX_AGE = 60 * 60 * 24 * 30
_HEX_32_RE = re.compile(r"^[0-9a-f]{32}$")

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

_EMPTY_EMBLEM_HTML = (
    '<div class="tk-empty-hero">'
    '<div class="tk-emblem" aria-hidden="true">'
    '<svg width="24" height="24" viewBox="0 0 24 24" fill="none">'
    '<path pathLength="100" '
    'd="M4 18.5C7.5 16.8 16.5 16.8 20 18.5M12 17.2V8.5M12 12.5C9.2 12.5 7.2 10.3 7.5 7.5C10.3 7.2 12 9.4 12 12.5ZM12 10.8C14.6 10.8 16.6 8.8 16.4 6.2C13.8 6 12 8 12 10.8Z" '
    'stroke="currentColor" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round"/>'
    "</svg>"
    "</div>"
    '<h1 class="tk-hero-title">Ada yang sedang membebani pikiranmu?</h1>'
    '<p class="tk-hero-sub">Ceritakan saja di bawah, atau ketik <code>/</code> untuk melihat daftar fitur.</p>'
    '<div class="tk-horizon" aria-hidden="true"></div>'
    "</div>"
)


def _build_theme_css(dark: bool) -> str:
    """Return scoped Warm Editorial Wellness (light) or Warm Nocturnal Wellness (dark) CSS."""
    if dark:
        tokens = """
        --tk-canvas: #141917;
        --tk-surface: #1C2320;
        --tk-surface-soft: #232C28;
        --tk-surface-code: #26312C;
        --tk-border: #323F39;
        --tk-ink: #EDF2EE;
        --tk-muted: #A6B5AE;
        --tk-primary: #236953;
        --tk-primary-text: #7DD3B4;
        --tk-primary-soft: #1C342B;
        --tk-primary-soft-border: #2E5647;
        --tk-primary-soft-ink: #AEE5CE;
        --tk-hover: #28332E;
        --tk-err-bg: #311B1C;
        --tk-err-border: #7A3538;
        --tk-err-ink: #F6B8B6;
        --tk-warn-bg: #2E2318;
        --tk-warn-border: #6B4A28;
        --tk-warn-ink: #F3CFA8;
        --tk-ok-bg: #1C342B;
        --tk-ok-border: #2E5647;
        --tk-ok-ink: #AEE5CE;
        """
        color_scheme = "dark"
    else:
        tokens = """
        --tk-canvas: #F6F3EC;
        --tk-surface: #FFFFFF;
        --tk-surface-soft: #FBF9F5;
        --tk-surface-code: #EFECE5;
        --tk-border: #E2DDD3;
        --tk-ink: #1B2320;
        --tk-muted: #55605B;
        --tk-primary: #1F5D4A;
        --tk-primary-text: #1F5D4A;
        --tk-primary-soft: #E9F2EE;
        --tk-primary-soft-border: #BFD9CE;
        --tk-primary-soft-ink: #174839;
        --tk-hover: #EFECE5;
        --tk-err-bg: #FDF2F2;
        --tk-err-border: #E8B4B4;
        --tk-err-ink: #8C1D18;
        --tk-warn-bg: #FDF6EC;
        --tk-warn-border: #E5C79E;
        --tk-warn-ink: #7C3A16;
        --tk-ok-bg: #E9F2EE;
        --tk-ok-border: #BFD9CE;
        --tk-ok-ink: #174839;
        """
        color_scheme = "light"

    return f"""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Newsreader:opsz,wght@6..72,500;6..72,600&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

  :root {{
    color-scheme: {color_scheme};
    {tokens}
  }}

  html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {{
    background-color: var(--tk-canvas) !important;
    color: var(--tk-ink) !important;
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
    overflow-x: hidden;
  }}

  [data-testid="stHeader"] {{
    background-color: var(--tk-canvas) !important;
    color: var(--tk-ink) !important;
    min-height: 0 !important;
    height: 2.75rem !important;
  }}

  [data-testid="stAppDeployButton"] {{
    display: none !important;
  }}

  [data-testid="stHeader"] button,
  [data-testid="stHeader"] span,
  [data-testid="stHeader"] svg,
  [data-testid="stHeader"] [data-testid="stIconMaterial"],
  [data-testid="stExpandSidebarButton"] *,
  [data-testid="stSidebarCollapseButton"] * {{
    color: var(--tk-ink) !important;
    fill: currentColor !important;
  }}

  .stMainBlockContainer,
  [data-testid="stMainBlockContainer"],
  [data-testid="stAppViewBlockContainer"],
  .main .block-container {{
    max-width: 720px !important;
    padding-top: 3.25rem !important;
    padding-bottom: 2rem !important;
    padding-left: 1.25rem !important;
    padding-right: 1.25rem !important;
  }}

  @media (min-width: 641px) and (max-width: 900px) {{
    .stMainBlockContainer,
    [data-testid="stMainBlockContainer"],
    [data-testid="stAppViewBlockContainer"],
    .main .block-container {{
      padding-left: 1.5rem !important;
      padding-right: 1.5rem !important;
    }}
  }}

  [data-testid="stSidebar"] {{
    background-color: var(--tk-surface-soft) !important;
    border-right: 1px solid var(--tk-border) !important;
    color: var(--tk-ink) !important;
  }}

  [data-testid="stSidebar"] [data-testid="stVerticalBlock"] {{
    gap: 0.42rem;
  }}

  [data-testid="stSidebar"] hr {{
    margin: 0.55rem 0 !important;
  }}

  [data-testid="stSidebar"] *,
  [data-testid="stMain"] p,
  [data-testid="stMain"] li,
  [data-testid="stMain"] label {{
    color: var(--tk-ink);
  }}

  [class*="st-key-load_thread_"] button p {{
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
    text-align: left;
  }}

  .tk-serif {{
    font-family: 'Newsreader', Georgia, serif !important;
    letter-spacing: -0.01em;
    color: var(--tk-ink) !important;
  }}

  .tk-brand {{
    font-family: 'Newsreader', Georgia, serif;
    font-size: 1.35rem;
    font-weight: 600;
    color: var(--tk-ink);
    line-height: 1.2;
  }}

  .tk-sidebar-brand {{
    font-family: 'Newsreader', Georgia, serif;
    font-size: 1.5rem;
    font-weight: 600;
    color: var(--tk-ink);
    margin-bottom: 0.55rem;
  }}

  .tk-section-label {{
    font-size: 0.75rem;
    font-weight: 600;
    color: var(--tk-muted) !important;
    margin: 0.35rem 0 0.45rem 0;
  }}

  .tk-muted-note {{
    font-size: 0.75rem;
    color: var(--tk-muted) !important;
    line-height: 1.45;
  }}

  a[href], button, summary, select, input, [role="button"] {{
    cursor: pointer;
  }}

  button:disabled {{
    cursor: not-allowed !important;
    opacity: 0.52 !important;
  }}

  button:focus-visible, a:focus-visible, input:focus-visible, textarea:focus-visible, select:focus-visible {{
    outline: 2px solid var(--tk-primary-text) !important;
    outline-offset: 2px !important;
  }}

  .stButton button,
  [data-testid^="stBaseButton-"],
  [data-testid="stPopover"] button {{
    min-height: 44px !important;
    border-radius: 10px !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-weight: 500 !important;
    transition: background-color 140ms ease, border-color 140ms ease, color 140ms ease, transform 90ms ease;
  }}

  .stButton button:active:not(:disabled),
  [data-testid^="stBaseButton-"]:active:not(:disabled),
  [data-testid="stPopover"] button:active:not(:disabled) {{
    transform: translateY(0.5px);
  }}

  .stButton button[kind="primary"],
  [data-testid="stBaseButton-primary"] {{
    background-color: var(--tk-primary) !important;
    border: 1px solid var(--tk-primary) !important;
    color: #FFFFFF !important;
    font-weight: 600 !important;
  }}

  .stButton button[kind="primary"]:active:not(:disabled),
  [data-testid="stBaseButton-primary"]:active:not(:disabled) {{
    opacity: 0.92;
  }}

  .stButton button[kind="primary"] *,
  [data-testid="stBaseButton-primary"] * {{
    color: #FFFFFF !important;
  }}

  .stButton button[kind="secondary"],
  [data-testid="stBaseButton-secondary"],
  [data-testid="stPopover"] button {{
    background-color: var(--tk-surface) !important;
    border: 1px solid var(--tk-border) !important;
    color: var(--tk-ink) !important;
  }}

  .stButton button[kind="secondary"] *,
  [data-testid="stBaseButton-secondary"] *,
  [data-testid="stPopover"] button * {{
    color: var(--tk-ink) !important;
  }}

  .stButton button[kind="secondary"]:hover,
  [data-testid="stBaseButton-secondary"]:hover,
  [data-testid="stPopover"] button:hover {{
    background-color: var(--tk-primary-soft) !important;
    border-color: var(--tk-primary-soft-border) !important;
    color: var(--tk-primary-soft-ink) !important;
  }}

  .stButton button[kind="secondary"]:hover *,
  [data-testid="stBaseButton-secondary"]:hover * {{
    color: var(--tk-primary-soft-ink) !important;
  }}

  .stButton button[kind="tertiary"],
  [data-testid="stBaseButton-tertiary"] {{
    background-color: transparent !important;
    border: 1px solid transparent !important;
    color: var(--tk-muted) !important;
    justify-content: flex-start !important;
  }}

  .stButton button[kind="tertiary"] *,
  [data-testid="stBaseButton-tertiary"] * {{
    color: var(--tk-muted) !important;
  }}

  .stButton button[kind="tertiary"]:hover,
  [data-testid="stBaseButton-tertiary"]:hover {{
    background-color: var(--tk-hover) !important;
    color: var(--tk-ink) !important;
  }}

  .stButton button[kind="tertiary"]:hover *,
  [data-testid="stBaseButton-tertiary"]:hover * {{
    color: var(--tk-ink) !important;
  }}

  [data-testid="stSidebar"] .stButton button[kind="tertiary"],
  [data-testid="stSidebar"] .stButton button[kind="tertiary"] > div,
  [data-testid="stSidebar"] [data-testid="stBaseButton-tertiary"],
  [data-testid="stSidebar"] [data-testid="stBaseButton-tertiary"] > div,
  [data-testid="stPopoverBody"] .stButton button[kind="tertiary"],
  [data-testid="stPopoverBody"] .stButton button[kind="tertiary"] > div,
  [data-testid="stPopoverBody"] [data-testid="stBaseButton-tertiary"],
  [data-testid="stPopoverBody"] [data-testid="stBaseButton-tertiary"] > div {{
    justify-content: flex-start !important;
    text-align: left !important;
  }}

  [data-testid="stSidebar"] .stButton button[kind="tertiary"],
  [data-testid="stSidebar"] [data-testid="stBaseButton-tertiary"] {{
    padding: 0.42rem 0.75rem !important;
  }}

  [data-testid="stSidebar"] [class*="st-key-del_thread_"] button,
  [data-testid="stSidebar"] [class*="st-key-del_thread_"] button > div {{
    justify-content: center !important;
    padding: 0.35rem !important;
    min-width: 44px !important;
  }}

  [class*="st-key-tk_nav_active_"] .stButton button,
  [class*="st-key-tk_nav_active_"] button,
  [class*="st-key-tk_thread_active_"] [class*="st-key-load_thread_"] .stButton button,
  [class*="st-key-tk_thread_active_"] [class*="st-key-load_thread_"] button {{
    background-color: var(--tk-primary-soft) !important;
    border: 1px solid var(--tk-primary-soft-border) !important;
    color: var(--tk-primary-soft-ink) !important;
    font-weight: 600 !important;
  }}

  [class*="st-key-tk_nav_active_"] .stButton button *,
  [class*="st-key-tk_nav_active_"] button *,
  [class*="st-key-tk_thread_active_"] [class*="st-key-load_thread_"] .stButton button *,
  [class*="st-key-tk_thread_active_"] [class*="st-key-load_thread_"] button * {{
    color: var(--tk-primary-soft-ink) !important;
  }}

  .st-key-tk_topbar {{
    border-bottom: 1px solid var(--tk-border);
    padding-bottom: 0.55rem;
    margin-bottom: 0.85rem;
  }}

  .st-key-tk_topbar > div {{
    width: 100% !important;
    justify-content: space-between !important;
    flex-wrap: nowrap !important;
  }}

  .st-key-tk_topbar button,
  .st-key-tk_topbar button:focus,
  .st-key-tk_topbar button:focus-visible,
  .st-key-tk_topbar button:active,
  .st-key-tk_topbar [data-testid="stBaseButton-tertiary"],
  .st-key-tk_topbar [data-testid="stPopover"] button {{
    background-color: transparent !important;
    border: 1px solid transparent !important;
    color: var(--tk-muted) !important;
    padding: 0.2rem 0.65rem !important;
    min-height: 44px !important;
    justify-content: center !important;
  }}

  .st-key-tk_topbar button *,
  .st-key-tk_topbar button:focus *,
  .st-key-tk_topbar button:active *,
  .st-key-tk_topbar [data-testid="stPopover"] button * {{
    color: var(--tk-muted) !important;
    fill: currentColor !important;
  }}

  .st-key-tk_topbar button:hover,
  .st-key-tk_topbar button[aria-expanded="true"],
  .st-key-tk_topbar [data-testid="stPopover"] button:hover,
  .st-key-tk_topbar [data-testid="stPopover"] button[aria-expanded="true"] {{
    background-color: var(--tk-hover) !important;
    border-color: transparent !important;
    color: var(--tk-ink) !important;
  }}

  .st-key-tk_topbar button:hover *,
  .st-key-tk_topbar button[aria-expanded="true"] *,
  .st-key-tk_topbar [data-testid="stPopover"] button:hover *,
  .st-key-tk_topbar [data-testid="stPopover"] button[aria-expanded="true"] * {{
    color: var(--tk-ink) !important;
    fill: currentColor !important;
  }}

  .st-key-tk_card,
  [class*="st-key-tk_card_"] {{
    background-color: var(--tk-surface) !important;
    border: 1px solid var(--tk-border) !important;
    border-radius: 16px !important;
    padding: 1rem 1.15rem !important;
  }}

  [class*="st-key-tk_soft_"] {{
    background-color: var(--tk-surface-soft) !important;
    border: 1px solid var(--tk-border) !important;
    border-radius: 12px !important;
    padding: 0.85rem 1rem !important;
  }}

  .tk-empty-hero {{
    text-align: center;
    padding: 1.65rem 0.5rem 0.85rem 0.5rem;
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 0.55rem;
  }}

  .st-key-tk_starter_chips {{
    margin-bottom: 0.5rem;
  }}

  .st-key-tk_starter_chips button,
  .st-key-tk_starter_chips [data-testid="stBaseButton-secondary"] {{
    min-height: 44px !important;
    font-size: 0.85rem !important;
    padding: 0.4rem 0.95rem !important;
    border-radius: 999px !important;
  }}

  .tk-ai-status {{
    border-radius: 10px;
    padding: 0.55rem 0.75rem;
    border: 1px solid var(--tk-border);
    font-size: 0.78rem;
    line-height: 1.4;
    margin: 0.2rem 0 0.45rem 0;
  }}

  .tk-ai-status.is-ok {{
    background-color: var(--tk-ok-bg);
    border-color: var(--tk-ok-border);
    color: var(--tk-ok-ink) !important;
  }}

  .tk-ai-status.is-warn {{
    background-color: var(--tk-warn-bg);
    border-color: var(--tk-warn-border);
    color: var(--tk-warn-ink) !important;
  }}

  .tk-ai-status.is-err {{
    background-color: var(--tk-err-bg);
    border-color: var(--tk-err-border);
    color: var(--tk-err-ink) !important;
  }}

  .tk-emblem {{
    width: 44px;
    height: 44px;
    border-radius: 14px;
    background-color: var(--tk-primary-soft);
    border: 1px solid var(--tk-primary-soft-border);
    color: var(--tk-primary-text);
    display: flex;
    align-items: center;
    justify-content: center;
    margin-bottom: 0.25rem;
  }}

  .tk-hero-title {{
    font-family: 'Newsreader', Georgia, serif !important;
    font-size: clamp(1.5rem, 3.6vw, 1.95rem) !important;
    font-weight: 600 !important;
    color: var(--tk-ink) !important;
    margin: 0 !important;
    line-height: 1.25 !important;
  }}

  .tk-hero-sub {{
    font-size: 0.9rem;
    color: var(--tk-muted) !important;
    margin: 0 !important;
  }}

  .tk-hero-sub code {{
    background-color: var(--tk-surface-code);
    color: var(--tk-ink);
    padding: 1px 6px;
    border-radius: 6px;
    font-size: 0.85em;
  }}

  .tk-horizon {{
    width: 64px;
    height: 2px;
    border-radius: 999px;
    background-color: var(--tk-primary-text);
    opacity: 0.35;
    margin-top: 0.55rem;
  }}

  .tk-user-row {{
    display: flex;
    justify-content: flex-end;
    width: 100%;
    margin: 0.35rem 0;
  }}

  .tk-user-bubble {{
    background-color: var(--tk-primary);
    color: #FFFFFF !important;
    border-radius: 16px 16px 4px 16px;
    padding: 0.65rem 1rem;
    max-width: 82%;
    font-size: 0.92rem;
    line-height: 1.55;
    white-space: pre-wrap;
    overflow-wrap: anywhere;
  }}

  .tk-assistant-label {{
    font-size: 0.75rem;
    font-weight: 600;
    color: var(--tk-primary-text) !important;
    margin-top: 0.45rem;
    margin-bottom: 0.15rem;
  }}

  .tk-callout {{
    border-radius: 12px;
    padding: 0.8rem 1rem;
    border: 1px solid var(--tk-border);
    font-size: 0.88rem;
    line-height: 1.55;
    margin: 0.35rem 0;
  }}

  .tk-callout-error {{
    background-color: var(--tk-err-bg);
    border-color: var(--tk-err-border);
    color: var(--tk-err-ink) !important;
  }}

  .tk-callout-warn {{
    background-color: var(--tk-warn-bg);
    border-color: var(--tk-warn-border);
    color: var(--tk-warn-ink) !important;
  }}

  .tk-callout-ok {{
    background-color: var(--tk-ok-bg);
    border-color: var(--tk-ok-border);
    color: var(--tk-ok-ink) !important;
  }}

  .tk-progress-track {{
    width: 100%;
    height: 6px;
    background-color: var(--tk-primary-soft);
    border-radius: 999px;
    overflow: hidden;
    margin: 0.25rem 0 0.5rem 0;
  }}

  .tk-progress-fill {{
    height: 100%;
    background-color: var(--tk-primary-text);
    border-radius: 999px;
    transition: width 180ms cubic-bezier(0.22, 1, 0.36, 1);
  }}

  .tk-badge {{
    display: inline-block;
    font-size: 0.75rem;
    font-weight: 600;
    color: var(--tk-primary-soft-ink);
    background-color: var(--tk-primary-soft);
    border: 1px solid var(--tk-primary-soft-border);
    padding: 0.3rem 0.75rem;
    border-radius: 8px;
  }}

  .tk-metric-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    gap: 0.75rem;
    margin: 0.5rem 0;
  }}

  .tk-metric-box {{
    background-color: var(--tk-surface-soft);
    border: 1px solid var(--tk-border);
    border-radius: 12px;
    padding: 0.85rem 1rem;
  }}

  .tk-metric-label {{
    font-size: 0.75rem;
    color: var(--tk-muted);
    font-weight: 500;
  }}

  .tk-metric-val {{
    font-size: 1.2rem;
    font-weight: 700;
    color: var(--tk-ink);
    margin-top: 0.2rem;
  }}

  .tk-service-card {{
    border-radius: 12px;
    border: 1px solid var(--tk-border);
    background-color: var(--tk-surface-soft);
    padding: 0.9rem 1rem;
    margin-bottom: 0.6rem;
  }}

  .tk-service-card.is-emergency {{
    background-color: var(--tk-err-bg);
    border-color: var(--tk-err-border);
  }}

  .tk-service-head {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    flex-wrap: wrap;
    gap: 0.4rem;
  }}

  .tk-service-title {{
    font-size: 0.98rem;
    font-weight: 600;
    color: var(--tk-ink);
  }}

  .tk-service-meta {{
    font-size: 0.75rem;
    color: var(--tk-muted);
  }}

  .tk-service-contact {{
    font-size: 0.88rem;
    font-weight: 600;
    color: var(--tk-primary-text);
    margin-top: 0.25rem;
  }}

  .tk-service-extra {{
    font-size: 0.8rem;
    color: var(--tk-muted);
    margin-top: 0.2rem;
  }}

  .tk-footer-note {{
    text-align: center;
    font-size: 0.72rem;
    color: var(--tk-muted);
    margin-top: 0.35rem;
  }}

  /* Style Streamlit native inputs, selects, segmented controls, popovers, and chat dock across both themes */
  [data-testid="stBottom"],
  [data-testid="stBottom"] > div {{
    background-color: var(--tk-canvas) !important;
    border-top: 1px solid var(--tk-border);
  }}

  [data-testid="stChatInput"] > div {{
    background-color: var(--tk-surface) !important;
    border: 1px solid var(--tk-border) !important;
    border-radius: 16px !important;
    box-shadow: 0 2px 10px rgba(27, 35, 32, 0.04);
    transition: border-color 140ms ease, box-shadow 140ms ease;
  }}

  [data-testid="stChatInput"] > div:focus-within {{
    border-color: var(--tk-primary-text) !important;
    box-shadow: 0 4px 16px rgba(31, 93, 74, 0.10);
  }}

  [data-testid="stChatInput"] textarea {{
    color: var(--tk-ink) !important;
    background-color: transparent !important;
  }}

  [data-testid="stChatInput"] textarea::placeholder {{
    color: var(--tk-muted) !important;
  }}

  [data-testid="stChatInputSubmitButton"] {{
    background-color: var(--tk-primary) !important;
    color: #FFFFFF !important;
    border-radius: 12px !important;
    min-width: 44px !important;
    min-height: 44px !important;
  }}

  html body [data-testid="stTextInput"] div:has(> input),
  html body [data-testid="stTextInput"] [data-baseweb="input"],
  html body [data-testid="stTextInput"] [data-baseweb="base-input"],
  html body [data-testid="stTextInput"] input,
  html body [data-testid="stSelectbox"] div:has(> input) {{
    background-color: var(--tk-surface) !important;
    color: var(--tk-ink) !important;
    border-color: var(--tk-border) !important;
    border-radius: 10px !important;
  }}

  html body [data-testid="stTextInput"] input,
  html body [data-testid="stSelectbox"] input {{
    color: var(--tk-ink) !important;
    -webkit-text-fill-color: var(--tk-ink) !important;
  }}

  html body [data-testid="stSelectbox"] input {{
    background-color: transparent !important;
  }}

  html body [data-testid="stTextInput"] input::placeholder,
  html body [data-testid="stSelectbox"] input::placeholder {{
    color: var(--tk-muted) !important;
    -webkit-text-fill-color: var(--tk-muted) !important;
    opacity: 1 !important;
  }}

  html body [data-testid="stSelectbox"] button,
  html body [data-testid="stSelectbox"] svg {{
    fill: var(--tk-muted) !important;
    color: var(--tk-muted) !important;
  }}

  html body [data-testid="stTextInput"] button {{
    background-color: transparent !important;
    color: var(--tk-muted) !important;
  }}

  html body [data-testid="stTextInput"] button:hover {{
    color: var(--tk-ink) !important;
  }}

  [data-testid="stExpander"] details,
  [data-testid="stExpander"] details > summary,
  [data-testid="stExpander"] details > summary:hover,
  [data-testid="stExpander"] details[open] > summary {{
    background-color: var(--tk-surface) !important;
    color: var(--tk-ink) !important;
  }}

  [data-testid="stExpander"] details {{
    border: 1px solid var(--tk-border) !important;
    border-radius: 12px !important;
    overflow: hidden;
  }}

  [data-testid="stExpander"] summary,
  [data-testid="stExpander"] summary * {{
    color: var(--tk-ink) !important;
    fill: currentColor !important;
  }}

  [data-testid="stSelectboxVirtualDropdown"],
  [data-testid="stSelectboxVirtualDropdown"] ul,
  [data-baseweb="popover"],
  [data-baseweb="menu"],
  [data-testid="stPopoverBody"] {{
    background-color: var(--tk-surface) !important;
    color: var(--tk-ink) !important;
    border-color: var(--tk-border) !important;
  }}

  [data-testid="stPopoverBody"] {{
    border: 1px solid var(--tk-border) !important;
    border-radius: 14px !important;
    box-shadow: 0 12px 28px rgba(0, 0, 0, 0.14) !important;
    min-width: min(280px, 88vw) !important;
    max-width: min(336px, 92vw) !important;
  }}

  [data-testid="stPopoverBody"] p,
  [data-testid="stPopoverBody"] li,
  [data-testid="stPopoverBody"] label,
  [data-testid="stPopoverBody"] [data-testid="stWidgetLabel"],
  [data-testid="stPopoverBody"] [data-testid="stWidgetLabel"] * {{
    color: var(--tk-ink) !important;
  }}

  [data-testid="stTooltipContent"],
  [data-testid="stTooltipContent"] * {{
    background-color: var(--tk-surface) !important;
    color: var(--tk-ink) !important;
    border-color: var(--tk-border) !important;
  }}

  [data-testid="stSelectboxVirtualDropdown"] [role="option"],
  [data-baseweb="menu"] li {{
    background-color: transparent !important;
    color: var(--tk-ink) !important;
  }}

  [data-testid="stSelectboxVirtualDropdown"] [role="option"][data-hovered],
  [data-testid="stSelectboxVirtualDropdown"] [role="option"][data-focused],
  [data-testid="stSelectboxVirtualDropdown"] [role="option"][aria-selected="true"],
  [data-baseweb="menu"] li:hover,
  [data-baseweb="menu"] li[aria-selected="true"] {{
    background-color: var(--tk-primary-soft) !important;
    color: var(--tk-primary-soft-ink) !important;
  }}

  [data-testid="stButtonGroup"] button,
  [data-testid="stBaseButton-segmented_control"],
  button[kind="segmented_control"],
  [data-baseweb="button-group"] button {{
    min-height: 44px !important;
    border: 1px solid var(--tk-border) !important;
    background-color: var(--tk-surface) !important;
    color: var(--tk-ink) !important;
  }}

  [data-testid="stButtonGroup"] button *,
  [data-testid="stBaseButton-segmented_control"] *,
  button[kind="segmented_control"] *,
  [data-baseweb="button-group"] button * {{
    color: var(--tk-ink) !important;
  }}

  [data-testid="stButtonGroup"] button:hover,
  [data-testid="stBaseButton-segmented_control"]:hover,
  button[kind="segmented_control"]:hover {{
    background-color: var(--tk-primary-soft) !important;
    border-color: var(--tk-primary-soft-border) !important;
    color: var(--tk-primary-soft-ink) !important;
  }}

  [data-testid="stBaseButton-segmented_controlActive"],
  button[kind="segmented_controlActive"],
  [data-testid="stButtonGroup"] button[aria-checked="true"],
  [data-testid="stButtonGroup"] button[aria-pressed="true"],
  [data-baseweb="button-group"] button[aria-checked="true"],
  [data-baseweb="button-group"] button[aria-pressed="true"],
  [data-baseweb="button-group"] button[data-selected="true"] {{
    background-color: var(--tk-primary) !important;
    border-color: var(--tk-primary) !important;
    color: #FFFFFF !important;
  }}

  [data-testid="stBaseButton-segmented_controlActive"] *,
  button[kind="segmented_controlActive"] *,
  [data-testid="stButtonGroup"] button[aria-checked="true"] *,
  [data-testid="stButtonGroup"] button[aria-pressed="true"] *,
  [data-baseweb="button-group"] button[aria-checked="true"] *,
  [data-baseweb="button-group"] button[aria-pressed="true"] *,
  [data-baseweb="button-group"] button[data-selected="true"] * {{
    color: #FFFFFF !important;
  }}

  [data-testid="stMarkdownContainer"] table {{
    display: block;
    width: 100%;
    overflow-x: auto;
  }}

  [data-testid="stMarkdownContainer"] pre {{
    background-color: var(--tk-surface-code) !important;
    border-radius: 8px;
  }}

  hr {{
    border-color: var(--tk-border) !important;
  }}

  .st-key-tk_theme_css,
  [data-testid="stElementContainer"]:has(.st-key-tk_theme_css),
  .st-key-tk_cookie_sync,
  .st-key-tk_slash_popup {{
    position: absolute !important;
    width: 0 !important;
    height: 0 !important;
    overflow: hidden !important;
    margin: 0 !important;
    padding: 0 !important;
    pointer-events: none !important;
  }}

  @media (max-width: 640px) {{
    [data-testid="stHeader"] {{
      min-height: 0 !important;
      height: 2.6rem !important;
    }}

    .stMainBlockContainer,
    [data-testid="stMainBlockContainer"],
    [data-testid="stAppViewBlockContainer"],
    .main .block-container {{
      padding-top: 3.35rem !important;
      padding-bottom: 1.5rem !important;
      padding-left: 0.9rem !important;
      padding-right: 0.9rem !important;
    }}

    .st-key-tk_topbar {{
      padding-bottom: 0.42rem !important;
      margin-bottom: 0.65rem !important;
    }}

    .st-key-tk_topbar,
    .st-key-tk_topbar > div {{
      gap: 0.2rem !important;
      flex-wrap: nowrap !important;
    }}

    .tk-brand {{
      font-size: 1.15rem !important;
      font-weight: 600 !important;
      letter-spacing: -0.015em;
      white-space: nowrap !important;
    }}

    .st-key-tk_topbar_actions,
    .st-key-tk_topbar_actions > div {{
      gap: 0.2rem !important;
      flex-wrap: nowrap !important;
    }}

    .st-key-tk_topbar button,
    .st-key-tk_topbar [data-testid="stBaseButton-tertiary"],
    .st-key-tk_topbar [data-testid="stPopover"] button {{
      padding: 0.2rem 0.46rem !important;
      min-height: 44px !important;
      font-size: 0.78rem !important;
      border-radius: 10px !important;
    }}

    .st-key-tk_topbar button p,
    .st-key-tk_topbar [data-testid="stBaseButton-tertiary"] p,
    .st-key-tk_topbar [data-testid="stPopover"] button p {{
      font-size: 0.78rem !important;
      white-space: nowrap !important;
    }}

    .tk-empty-hero {{
      padding: 0.8rem 0.25rem 0.6rem 0.25rem !important;
      gap: 0.45rem !important;
    }}

    .tk-emblem {{
      width: 40px !important;
      height: 40px !important;
      border-radius: 12px !important;
      margin-bottom: 0.15rem !important;
    }}

    .tk-hero-title {{
      font-size: clamp(1.36rem, 5.4vw, 1.62rem) !important;
      line-height: 1.24 !important;
      max-width: 18ch;
      margin-left: auto !important;
      margin-right: auto !important;
    }}

    .tk-hero-sub {{
      font-size: 0.84rem !important;
      line-height: 1.45 !important;
      max-width: 34ch;
    }}

    .tk-horizon {{
      width: 48px !important;
      margin-top: 0.35rem !important;
    }}

    .st-key-tk_starter_chips,
    .st-key-tk_starter_chips > div {{
      flex-direction: column !important;
      align-items: stretch !important;
      width: 100% !important;
      max-width: 320px !important;
      margin-left: auto !important;
      margin-right: auto !important;
      gap: 0.48rem !important;
    }}

    .st-key-tk_starter_chips .stElementContainer,
    .st-key-tk_starter_chips .stButton,
    .st-key-tk_starter_chips button {{
      width: 100% !important;
    }}

    .st-key-tk_starter_chips button,
    .st-key-tk_starter_chips [data-testid="stBaseButton-secondary"] {{
      min-height: 46px !important;
      border-radius: 14px !important;
      padding: 0.55rem 0.95rem !important;
      font-size: 0.86rem !important;
      box-shadow: 0 1px 3px rgba(27, 35, 32, 0.04);
      justify-content: flex-start !important;
      text-align: left !important;
    }}

    .st-key-tk_starter_chips button > div,
    .st-key-tk_starter_chips [data-testid="stBaseButton-secondary"] > div {{
      justify-content: flex-start !important;
      text-align: left !important;
    }}

    .st-key-tk_starter_chips button [data-testid="stIconMaterial"],
    .st-key-tk_starter_chips button svg {{
      color: var(--tk-primary-text) !important;
    }}

    [data-testid="stSidebar"][aria-expanded="true"] {{
      width: min(280px, 80vw) !important;
      min-width: min(280px, 80vw) !important;
      max-width: 80vw !important;
      box-shadow: 12px 0 32px rgba(0, 0, 0, 0.16) !important;
    }}

    [data-testid="stSidebar"] [data-testid="stVerticalBlock"] {{
      gap: 0.36rem !important;
    }}

    [data-testid="stSidebar"] hr {{
      margin: 0.42rem 0 !important;
      opacity: 0.65;
    }}

    .tk-sidebar-brand {{
      font-size: 1.35rem !important;
      margin-bottom: 0.5rem !important;
    }}

    [data-testid="stChatInput"] textarea,
    html body [data-testid="stTextInput"] input,
    html body [data-testid="stSelectbox"] input {{
      font-size: 16px !important;
    }}

    .st-key-tk_card,
    [class*="st-key-tk_card_"] {{
      padding: 0.88rem 0.95rem !important;
      border-radius: 14px !important;
    }}

    [class*="st-key-tk_soft_"] {{
      padding: 0.75rem 0.85rem !important;
    }}

    .tk-user-bubble {{
      max-width: 88% !important;
      padding: 0.6rem 0.9rem !important;
    }}

    [class*="st-key-tk_followups_"],
    [class*="st-key-tk_followups_"] > div {{
      flex-direction: column !important;
      align-items: stretch !important;
    }}

    [class*="st-key-tk_followups_"] button,
    [class*="st-key-tk_followups_"] button > div {{
      width: 100% !important;
      justify-content: flex-start !important;
      text-align: left !important;
      white-space: normal !important;
      height: auto !important;
    }}

    [class*="st-key-tk_followups_"] button p {{
      white-space: normal !important;
      text-align: left !important;
    }}

    .tk-service-head {{
      flex-direction: column !important;
      align-items: flex-start !important;
      gap: 0.18rem !important;
    }}

    .tk-footer-note {{
      font-size: 0.71rem !important;
      line-height: 1.4 !important;
      max-width: 36ch;
      margin: 0.3rem auto 0 auto !important;
    }}
  }}

  @media (max-width: 559px) {{
    .tk-metric-grid {{
      grid-template-columns: repeat(2, minmax(0, 1fr)) !important;
      gap: 0.55rem !important;
    }}

    .tk-metric-box:nth-child(3) {{
      grid-column: 1 / -1;
    }}
  }}

  @media (prefers-reduced-motion: reduce) {{
    *, *::before, *::after {{
      transition-duration: 0.01ms !important;
      animation-duration: 0.01ms !important;
    }}
  }}
</style>
""".strip()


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
def _get_history_store() -> ChatHistoryStore:
    return ChatHistoryStore()


def get_or_create_storage_secret(secret_path: Path = STORAGE_SECRET_PATH) -> str:
    """Return a persistent HMAC secret from env or disk, creating one if absent."""
    env_secret = os.getenv("TENANGKAMPUS_STORAGE_SECRET", "").strip()
    if env_secret:
        return env_secret
    if secret_path.exists():
        stored = secret_path.read_text(encoding="utf-8").strip()
        if stored:
            return stored
    secret_path.parent.mkdir(parents=True, exist_ok=True)
    generated = secrets.token_hex(32)
    secret_path.write_text(generated, encoding="utf-8")
    try:
        secret_path.chmod(0o600)
    except OSError:
        pass
    return generated


def sign_user_id(user_id: str, secret: str) -> str:
    sig = hmac.new(secret.encode("utf-8"), user_id.encode("utf-8"), hashlib.sha256).hexdigest()[:32]
    return f"{user_id}.{sig}"


def verify_user_cookie(cookie_val: str | None, secret: str) -> str | None:
    if not cookie_val or "." not in cookie_val:
        return None
    uid, sig = cookie_val.split(".", 1)
    if not (_HEX_32_RE.fullmatch(uid) and _HEX_32_RE.fullmatch(sig)):
        return None
    expected = hmac.new(secret.encode("utf-8"), uid.encode("utf-8"), hashlib.sha256).hexdigest()[:32]
    return uid if hmac.compare_digest(sig, expected) else None


def _read_request_cookies() -> dict[str, str]:
    try:
        return {str(k): str(v) for k, v in st.context.cookies.items()}
    except Exception:
        return {}


_COOKIE_SYNC = (
    _st_component_v2(
        "tk_cookie_sync",
        js=(
            "export default function(component) {\n"
            "  const data = component.data || {};\n"
            "  const maxAge = Number(data.max_age || 2592000);\n"
            '  const secureFlag = window.location.protocol === "https:" ? "; Secure" : "";\n'
            "  const pairs = [\n"
            '    ["tk_uid", data.uid || ""],\n'
            '    ["tk_theme", data.theme || "light"],\n'
            '    ["tk_tid", data.tid || ""],\n'
            '    ["tk_provider", data.provider || "groq"],\n'
            "  ];\n"
            "  for (const [name, val] of pairs) {\n"
            "    if (val) {\n"
            "      document.cookie = `${name}=${encodeURIComponent(val)}; Path=/; Max-Age=${maxAge}; SameSite=Lax${secureFlag}`;\n"
            "    } else {\n"
            "      document.cookie = `${name}=; Path=/; Max-Age=0; SameSite=Lax${secureFlag}`;\n"
            "    }\n"
            "  }\n"
            "}\n"
        ),
    )
    if _st_component_v2 is not None
    else None
)


def _sync_browser_cookies() -> None:
    if _COOKIE_SYNC is None:
        return
    secret = get_or_create_storage_secret()
    _COOKIE_SYNC(
        key="tk_cookie_sync",
        data={
            "uid": sign_user_id(st.session_state.user_id, secret),
            "theme": "dark" if st.session_state.dark_mode else "light",
            "tid": st.session_state.active_thread_id or "",
            "provider": st.session_state.ai_provider,
            "max_age": COOKIE_MAX_AGE,
        },
    )


_SLASH_POPUP_JS = """export default function(component) {
  if (typeof window.__tkSlashCleanup === "function") {
    try { window.__tkSlashCleanup(); } catch (_) {}
  }

  const { data, setTriggerValue } = component;
  const commands = Array.isArray(data?.commands) ? data.commands : [];
  const dark = Boolean(data?.dark);

  const colors = dark
    ? {
        bg: "#1C2320",
        border: "#2E3A35",
        shadow: "0 14px 32px rgba(0, 0, 0, 0.45)",
        activeBg: "#22362E",
        badgeColor: "#7DD3B4",
        badgeBg: "#22362E",
        title: "#EDF2EE",
        desc: "#A0B0A8",
        footerBg: "#171D1A",
      }
    : {
        bg: "#FFFFFF",
        border: "#E6E1D8",
        shadow: "0 12px 28px rgba(27, 35, 32, 0.10)",
        activeBg: "#EDF4F0",
        badgeColor: "#1F5D4A",
        badgeBg: "#EDF4F0",
        title: "#1B2320",
        desc: "#5A6660",
        footerBg: "#F8F6F1",
      };

  const menu = document.createElement("div");
  menu.id = "tk-slash-menu";
  menu.setAttribute("role", "listbox");
  Object.assign(menu.style, {
    position: "fixed",
    zIndex: "99999",
    display: "none",
    backgroundColor: colors.bg,
    border: `1px solid ${colors.border}`,
    borderRadius: "14px",
    boxShadow: colors.shadow,
    overflow: "hidden",
    boxSizing: "border-box",
    fontFamily: '"Plus Jakarta Sans", system-ui, -apple-system, sans-serif',
  });
  document.body.appendChild(menu);

  let matches = [];
  let activeIdx = 0;
  let isOpen = false;
  let boundTextarea = null;

  const getTextarea = () => document.querySelector('textarea[data-testid="stChatInputTextArea"]');

  const positionMenu = () => {
    const box = document.querySelector('[data-testid="stChatInput"]') || getTextarea();
    if (!box) return;
    const rect = box.getBoundingClientRect();
    if (rect.width <= 0) return;
    menu.style.left = `${Math.max(8, Math.round(rect.left))}px`;
    menu.style.width = `${Math.min(Math.round(rect.width), window.innerWidth - 16)}px`;
    menu.style.bottom = `${Math.max(8, Math.round(window.innerHeight - rect.top + 8))}px`;
  };

  const hideMenu = () => {
    isOpen = false;
    matches = [];
    menu.style.display = "none";
  };

  const clearTextarea = (ta) => {
    if (!ta) return;
    const desc = Object.getOwnPropertyDescriptor(window.HTMLTextAreaElement.prototype, "value");
    if (desc && typeof desc.set === "function") {
      desc.set.call(ta, "");
    } else {
      ta.value = "";
    }
    ta.dispatchEvent(new Event("input", { bubbles: true }));
  };

  const pickCommand = (cmd) => {
    if (Date.now() < (window.__tkSlashClearUntil || 0)) return;
    window.__tkSlashClearUntil = Date.now() + 400;
    const ta = getTextarea();
    clearTextarea(ta);
    hideMenu();
    setTriggerValue("picked", { cmd, ts: Date.now() });
    requestAnimationFrame(() => clearTextarea(getTextarea()));
    setTimeout(() => clearTextarea(getTextarea()), 50);
  };

  const renderRows = () => {
    menu.textContent = "";
    const listWrap = document.createElement("div");
    Object.assign(listWrap.style, { padding: "6px", maxHeight: "min(250px, 42vh)", overflowY: "auto" });

    matches.forEach((item, idx) => {
      const row = document.createElement("div");
      row.setAttribute("role", "option");
      row.setAttribute("data-cmd", item.cmd);
      row.setAttribute("aria-selected", idx === activeIdx ? "true" : "false");
      Object.assign(row.style, {
        display: "flex",
        alignItems: "center",
        gap: "10px",
        minHeight: "44px",
        boxSizing: "border-box",
        padding: "8px 10px",
        borderRadius: "10px",
        cursor: "pointer",
        backgroundColor: idx === activeIdx ? colors.activeBg : "transparent",
      });

      const badge = document.createElement("span");
      badge.textContent = item.cmd;
      Object.assign(badge.style, {
        fontFamily: 'ui-monospace, SFMono-Regular, Menlo, Consolas, monospace',
        fontSize: "0.82rem",
        fontWeight: "600",
        color: colors.badgeColor,
        backgroundColor: colors.badgeBg,
        padding: "2px 8px",
        borderRadius: "7px",
        flexShrink: "0",
      });

      const textWrap = document.createElement("div");
      Object.assign(textWrap.style, { minWidth: "0", flex: "1" });

      const title = document.createElement("div");
      title.textContent = item.label;
      Object.assign(title.style, {
        fontSize: "0.88rem",
        fontWeight: "600",
        color: colors.title,
        lineHeight: "1.25",
      });

      const desc = document.createElement("div");
      desc.textContent = item.desc;
      Object.assign(desc.style, {
        fontSize: "0.76rem",
        color: colors.desc,
        lineHeight: "1.25",
        whiteSpace: "nowrap",
        overflow: "hidden",
        textOverflow: "ellipsis",
      });

      textWrap.appendChild(title);
      textWrap.appendChild(desc);
      row.appendChild(badge);
      row.appendChild(textWrap);

      row.addEventListener("mouseenter", () => {
        if (activeIdx !== idx) {
          activeIdx = idx;
          Array.from(listWrap.children).forEach((child, cIdx) => {
            child.style.backgroundColor = cIdx === activeIdx ? colors.activeBg : "transparent";
            child.setAttribute("aria-selected", cIdx === activeIdx ? "true" : "false");
          });
        }
      });
      row.addEventListener("mousedown", (e) => {
        e.preventDefault();
        e.stopPropagation();
        pickCommand(item.cmd);
      });
      row.addEventListener("click", (e) => {
        e.preventDefault();
        e.stopPropagation();
        pickCommand(item.cmd);
      });

      listWrap.appendChild(row);
    });

    const footer = document.createElement("div");
    footer.textContent = "Panah pilih | Enter jalankan | Esc tutup";
    Object.assign(footer.style, {
      padding: "5px 12px",
      fontSize: "0.72rem",
      color: colors.desc,
      backgroundColor: colors.footerBg,
      borderTop: `1px solid ${colors.border}`,
    });

    menu.appendChild(listWrap);
    menu.appendChild(footer);
  };

  const syncFromTextarea = () => {
    const ta = getTextarea();
    if (!ta) {
      hideMenu();
      return;
    }
    if (Date.now() < (window.__tkSlashClearUntil || 0) && /^[\\s/]*$/.test(ta.value || "")) {
      if (ta.value) clearTextarea(ta);
      hideMenu();
      return;
    }
    const val = ta.value || "";
    if (!val.startsWith("/") || val.includes("\\n")) {
      hideMenu();
      return;
    }
    const token = val.split(/\\s+/)[0].toLowerCase();
    const needle = token.slice(1);
    const nextMatches = commands.filter((c) => {
      if (token === "/") return true;
      return (
        c.cmd.toLowerCase().includes(token) ||
        c.label.toLowerCase().includes(needle) ||
        c.desc.toLowerCase().includes(needle)
      );
    });
    if (!nextMatches.length) {
      hideMenu();
      return;
    }
    matches = nextMatches;
    if (activeIdx >= matches.length) activeIdx = 0;
    isOpen = true;
    positionMenu();
    renderRows();
    menu.style.display = "block";
  };

  const onInputOrFocus = () => syncFromTextarea();

  const attachTextarea = () => {
    const ta = getTextarea();
    if (ta === boundTextarea) return;
    if (boundTextarea) {
      boundTextarea.removeEventListener("input", onInputOrFocus);
      boundTextarea.removeEventListener("focus", onInputOrFocus);
    }
    boundTextarea = ta;
    if (boundTextarea) {
      boundTextarea.addEventListener("input", onInputOrFocus);
      boundTextarea.addEventListener("focus", onInputOrFocus);
      syncFromTextarea();
    }
  };

  const onKeyDown = (e) => {
    const ta = getTextarea();
    if (!isOpen || !matches.length || !ta || document.activeElement !== ta) return;
    if (e.key === "ArrowDown") {
      e.preventDefault();
      activeIdx = (activeIdx + 1) % matches.length;
      renderRows();
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      activeIdx = (activeIdx - 1 + matches.length) % matches.length;
      renderRows();
    } else if (e.key === "Escape") {
      e.preventDefault();
      hideMenu();
    } else if ((e.key === "Enter" && !e.shiftKey) || e.key === "Tab") {
      e.preventDefault();
      e.stopPropagation();
      e.stopImmediatePropagation();
      pickCommand(matches[activeIdx].cmd);
    }
  };

  const onDocMouseDown = (e) => {
    if (!isOpen) return;
    const target = e.target;
    const chatBox = document.querySelector('[data-testid="stChatInput"]');
    if (menu.contains(target) || (chatBox && chatBox.contains(target))) return;
    hideMenu();
  };

  const onResizeOrScroll = () => {
    if (isOpen) positionMenu();
  };

  document.addEventListener("keydown", onKeyDown, true);
  document.addEventListener("mousedown", onDocMouseDown, true);
  document.addEventListener("touchstart", onDocMouseDown, true);
  window.addEventListener("resize", onResizeOrScroll);
  window.addEventListener("scroll", onResizeOrScroll, true);

  const observer = new MutationObserver(() => attachTextarea());
  observer.observe(document.body, { childList: true, subtree: true });
  attachTextarea();

  const cleanup = () => {
    observer.disconnect();
    document.removeEventListener("keydown", onKeyDown, true);
    document.removeEventListener("mousedown", onDocMouseDown, true);
    document.removeEventListener("touchstart", onDocMouseDown, true);
    window.removeEventListener("resize", onResizeOrScroll);
    window.removeEventListener("scroll", onResizeOrScroll, true);
    if (boundTextarea) {
      boundTextarea.removeEventListener("input", onInputOrFocus);
      boundTextarea.removeEventListener("focus", onInputOrFocus);
      boundTextarea = null;
    }
    if (menu.parentNode) menu.parentNode.removeChild(menu);
    if (window.__tkSlashCleanup === cleanup) {
      window.__tkSlashCleanup = null;
    }
  };

  window.__tkSlashCleanup = cleanup;
  return cleanup;
}
"""

_SLASH_POPUP = (
    _st_component_v2("tk_slash_popup", js=_SLASH_POPUP_JS)
    if _st_component_v2 is not None
    else None
)


@st.cache_resource(show_spinner=False)
def _load_agent(google_key: str, groq_key: str, primary: str = "groq"):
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


def _build_factor_chart(res: dict, dark: bool = False):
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


def _load_counseling_rows() -> list[dict]:
    return [dict(row) for row in _load_counseling_rows_cached()]


def _init_state() -> None:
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
        cookies = _read_request_cookies()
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
            _load_thread(tid, switch_view=False)


def _ensure_saved_thread(initial_title: str = DEFAULT_THREAD_TITLE) -> str:
    store = _get_history_store()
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


def _persist_srq_state(create_if_missing: bool = True) -> None:
    if st.session_state.active_thread_id is None and not create_if_missing:
        return
    tid = _ensure_saved_thread("Skrining WHO SRQ-20")
    _get_history_store().save_srq_state(
        st.session_state.user_id,
        tid,
        st.session_state.srq_answers,
        st.session_state.srq_result,
    )


def _start_new_chat() -> None:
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


def _load_thread(thread_id: str, switch_view: bool = True) -> bool:
    thread = _get_history_store().get_thread(st.session_state.user_id, thread_id)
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


def _delete_thread(thread_id: str) -> None:
    store = _get_history_store()
    store.delete_thread(st.session_state.user_id, thread_id)
    if st.session_state.active_thread_id == thread_id:
        remaining = store.list_threads(st.session_state.user_id, limit=1)
        if remaining:
            _load_thread(remaining[0]["id"])
        else:
            _start_new_chat()


def _open_inline_screening_in_chat() -> None:
    tid = _ensure_saved_thread("Skrining WHO SRQ-20")
    st.session_state.inline_srq_collapsed = False
    if st.session_state.srq_result is None:
        st.session_state.inline_srq_step = next(
            (i for i, v in enumerate(st.session_state.srq_answers) if v is None),
            0,
        )
    saved_msg = _get_history_store().append_message(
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


def _queue_chat_prompt(prompt_text: str, display_text: str | None = None) -> None:
    text = (prompt_text or "").strip()
    if not text:
        return
    st.session_state.pending_prompt = {
        "prompt": text,
        "display": (display_text or text).strip(),
    }
    st.session_state.slash_matches = []
    st.session_state.view = "chat"


def _execute_slash_command(cmd_item: dict) -> None:
    action = cmd_item["action"]
    st.session_state.slash_matches = []
    if action == "inline:screening":
        _open_inline_screening_in_chat()
    elif action == "view:screening":
        st.session_state.view = "screening"
    elif action == "view:counseling":
        st.session_state.view = "counseling"
    elif action == "clear":
        if st.session_state.active_thread_id:
            _delete_thread(st.session_state.active_thread_id)
        else:
            _start_new_chat()
    elif action.startswith("prompt:"):
        _queue_chat_prompt(action[len("prompt:"):])


def _active_api_keys() -> tuple[str, str]:
    google_key = st.session_state.custom_google_key.strip() or _get_secret("GOOGLE_API_KEY")
    groq_key = st.session_state.custom_groq_key.strip() or _get_secret("GROQ_API_KEY")
    return google_key, groq_key


def _provider_status() -> tuple[str, str, str]:
    """Return (status_kind, headline, detail) for the active AI provider and keys."""
    primary = st.session_state.ai_provider if st.session_state.ai_provider in AI_PROVIDERS else "groq"
    fallback = "gemini" if primary == "groq" else "groq"
    google_key, groq_key = _active_api_keys()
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


def _process_pending_prompt() -> None:
    pending = st.session_state.pending_prompt
    if not pending:
        return
    st.session_state.pending_prompt = None

    store = _get_history_store()
    google_key, groq_key = _active_api_keys()
    prompt_text = pending["prompt"]
    display_text = pending["display"]
    tid = _ensure_saved_thread(DEFAULT_THREAD_TITLE)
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
            graph = _load_agent(google_key, groq_key, primary=st.session_state.ai_provider)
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


def _render_ai_settings_controls(scope: str) -> None:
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

    kind, headline, detail = _provider_status()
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
        if _get_secret(info["secret_name"]) and not st.session_state[state_field].strip():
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


def _render_sidebar() -> None:
    with st.sidebar:
        st.markdown('<div class="tk-sidebar-brand">TenangKampus</div>', unsafe_allow_html=True)

        if st.button(
            "Percakapan Baru",
            icon=":material/add:",
            type="primary",
            width="stretch",
            key="tk_new_chat_btn",
        ):
            _start_new_chat()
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

        threads = _get_history_store().list_threads(st.session_state.user_id)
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
                        _load_thread(item["id"])
                        st.rerun()
                    if st.button(
                        "",
                        icon=":material/delete_outline:",
                        type="tertiary",
                        help=f"Hapus percakapan {item['title']}",
                        key=f"del_thread_{item['id']}",
                    ):
                        _delete_thread(item["id"])
                        st.rerun()

        st.divider()
        has_any_key = any(_active_api_keys())
        with st.expander("Pengaturan AI & API Key", icon=":material/tune:", expanded=not has_any_key):
            _render_ai_settings_controls("sb")

        st.divider()
        if st.button(
            "Hapus Semua Riwayat",
            icon=":material/delete_sweep:",
            type="tertiary",
            width="stretch",
            key="tk_clear_all_btn",
        ):
            _get_history_store().clear_user_history(st.session_state.user_id)
            _start_new_chat()
            st.rerun()
        st.markdown(
            '<div class="tk-muted-note">Riwayat tersimpan otomatis per browser (cookie) dan terpisah antar pengguna.</div>',
            unsafe_allow_html=True,
        )


def _render_topbar() -> None:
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
                _render_ai_settings_controls("top")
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
                        _execute_slash_command(item)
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


def _render_inline_srq_card() -> None:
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
                        _persist_srq_state(create_if_missing=False)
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
                        _queue_chat_prompt(prompt, display_text=human_label)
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
                _persist_srq_state(create_if_missing=True)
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
                _persist_srq_state(create_if_missing=True)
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
                    _persist_srq_state(create_if_missing=True)
                    st.rerun()
            else:
                if st.button("Tampilan 20 soal", type="tertiary", key=f"srq_full_link_{tid_key}"):
                    st.session_state.view = "screening"
                    st.rerun()


def _render_advice_card_deck(card_key: str, cards: list[dict]) -> None:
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
                _queue_chat_prompt(prompt, display_text=display)
                st.rerun()


def _render_chat_view() -> None:
    _process_pending_prompt()
    messages = st.session_state.chat_display

    if not messages:
        st.markdown(_EMPTY_EMBLEM_HTML, unsafe_allow_html=True, anchors=False)
        with st.container(
            key="tk_starter_chips",
            horizontal=True,
            horizontal_alignment="center",
            gap="small",
        ):
            if st.button("Cek tingkat stres (SRQ-20)", icon=":material/fact_check:", type="secondary", key="chip_srq"):
                _open_inline_screening_in_chat()
                st.rerun()
            if st.button("Latihan relaksasi napas", icon=":material/air:", type="secondary", key="chip_relax"):
                _queue_chat_prompt("Ajarkan saya teknik pernapasan atau grounding singkat untuk meredakan cemas.")
                st.rerun()
            if st.button("Tips tidur & atur tugas", icon=":material/bedtime:", type="secondary", key="chip_sleep"):
                _queue_chat_prompt(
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
                    _render_inline_srq_card()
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
                _render_advice_card_deck(card_key, advice_cards)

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
                            _queue_chat_prompt(option_text)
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
                    _execute_slash_command(item)
                    st.rerun()

    user_input = st.chat_input("Ceritakan, atau ketik /")
    slash_res = (
        _SLASH_POPUP(
            key="tk_slash_popup",
            data={
                "commands": [
                    {"cmd": item["cmd"], "label": item["label"], "desc": item["desc"]}
                    for item in SLASH_COMMANDS
                ],
                "dark": bool(st.session_state.dark_mode),
            },
            on_picked_change=lambda: None,
        )
        if _SLASH_POPUP is not None
        else None
    )
    picked = getattr(slash_res, "picked", None)
    if isinstance(picked, dict):
        picked_cmd = str(picked.get("cmd") or "").strip().lower()
        picked_ts = int(picked.get("ts") or 0)
        if picked_cmd and picked_ts != st.session_state._last_slash_pick_ts:
            st.session_state._last_slash_pick_ts = picked_ts
            matched_cmd = next((c for c in SLASH_COMMANDS if c["cmd"] == picked_cmd), None)
            if matched_cmd:
                _execute_slash_command(matched_cmd)
                st.rerun()

    if user_input:
        val = user_input.strip()
        if val.startswith("/"):
            matches = match_slash_commands(val)
            exact = next((m for m in matches if m["cmd"] == val.split()[0].lower()), None)
            if exact:
                _execute_slash_command(exact)
                st.rerun()
            if len(matches) == 1:
                _execute_slash_command(matches[0])
                st.rerun()
            if matches:
                st.session_state.slash_matches = matches
                st.rerun()
        _queue_chat_prompt(val)
        st.rerun()

    st.markdown(
        '<div class="tk-footer-note">Bukan diagnosis medis. Darurat: Healing119 (119 ext. 8).</div>',
        unsafe_allow_html=True,
    )


def _render_screening_view() -> None:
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
                _persist_srq_state(create_if_missing=True)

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
                _persist_srq_state(create_if_missing=False)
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
                    _persist_srq_state(create_if_missing=True)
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
                _build_factor_chart(res, dark=st.session_state.dark_mode),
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
                    _queue_chat_prompt(prompt, display_text=human_label)
                    st.rerun()


def _render_counseling_view() -> None:
    rows = _load_counseling_rows()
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


def main() -> None:
    st.set_page_config(
        page_title="TenangKampus: Asisten Manajemen Stres Mahasiswa",
        layout="centered",
        initial_sidebar_state="collapsed",
    )
    _init_state()
    with st.container(key="tk_theme_css"):
        st.markdown(_build_theme_css(st.session_state.dark_mode), unsafe_allow_html=True)
    _sync_browser_cookies()

    _render_sidebar()
    _render_topbar()

    if st.session_state.view == "chat":
        _render_chat_view()
    elif st.session_state.view == "screening":
        _render_screening_view()
    else:
        _render_counseling_view()


if __name__ == "__main__":
    main()
