"""TenangKampus: Student Stress Management Assistant (NiceGUI, Anti-Slop Redesign)."""

from functools import lru_cache
import html
import os
from pathlib import Path
import re
import secrets
import threading
import tomllib
import uuid

from dotenv import load_dotenv
from fastapi import Request
from fastapi.responses import FileResponse, Response
from nicegui import Client, app, run, ui
import pandas as pd
import plotly.express as px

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
ASSETS_DIR = BASE_DIR / "assets"
OG_IMAGE_FILENAME = "og-preview-v2.jpg"
OG_IMAGE_PATH = ASSETS_DIR / OG_IMAGE_FILENAME
SECRETS_TOML_PATH = BASE_DIR / ".streamlit" / "secrets.toml"
STORAGE_SECRET_PATH = BASE_DIR / "data" / ".storage_secret"
_HISTORY_STORE = ChatHistoryStore()
_AGENT_LOCK = threading.Lock()
_AGENT_CACHE: dict[tuple[str, str], object] = {}


@app.api_route(f"/assets/{OG_IMAGE_FILENAME}", methods=["GET", "HEAD"])
def serve_og_preview():
    """Serve Open Graph preview banner for both GET and HEAD (required by WhatsApp crawler)."""
    if not OG_IMAGE_PATH.exists():
        return Response(status_code=404)
    return FileResponse(
        OG_IMAGE_PATH,
        media_type="image/jpeg",
        headers={"Cache-Control": "public, max-age=3600"},
    )


if ASSETS_DIR.exists():
    app.add_static_files("/assets", ASSETS_DIR)

SLASH_COMMANDS = [
    {
        "cmd": "/skrining",
        "label": "Skrining WHO SRQ-20",
        "desc": "Tampilkan kuesioner 20 pertanyaan langsung di chat",
        "icon": "fact_check",
        "action": "inline:screening",
    },
    {
        "cmd": "/relaksasi",
        "label": "Teknik Relaksasi",
        "desc": "Latihan pernapasan dan grounding singkat",
        "icon": "air",
        "action": "prompt:Ajarkan saya teknik pernapasan atau grounding singkat untuk meredakan cemas.",
    },
    {
        "cmd": "/tidur",
        "label": "Tidur & Manajemen Waktu",
        "desc": "Saran sleep hygiene dan mengatur beban tugas kuliah",
        "icon": "bedtime",
        "action": "prompt:Saya sering begadang dan menunda tugas kuliah. Apa saran sleep hygiene dan manajemen waktunya?",
    },
    {
        "cmd": "/konseling",
        "label": "Layanan Konseling",
        "desc": "Buka direktori konseling kampus, BPJS, dan darurat",
        "icon": "support_agent",
        "action": "view:counseling",
    },
    {
        "cmd": "/hapus",
        "label": "Hapus Riwayat Chat",
        "desc": "Mulai percakapan baru dari awal",
        "icon": "delete_outline",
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

# Design tokens: Warm Editorial Wellness (light) & Warm Nocturnal Wellness (dark), ENERGY 1 / RHYTHM 2 / MOTION 1.
CUSTOM_HEAD_HTML = r"""
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Newsreader:opsz,wght@6..72,500;6..72,600&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>
  :root {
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
    --tk-progress-fill: #1F5D4A;
    --tk-hover: #EFECE5;
    --tk-shadow-menu: rgba(27, 35, 32, 0.10);
  }

  body.body--dark {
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
    --tk-progress-fill: #7DD3B4;
    --tk-hover: #28332E;
    --tk-shadow-menu: rgba(0, 0, 0, 0.42);
    --q-primary: #7DD3B4;
    --q-secondary: #A6B5AE;
    --q-negative: #F6A5A3;
  }

  .tk-surface {
    background: var(--tk-surface) !important;
  }

  html body .q-btn.tk-primary-btn,
  html body.body--dark .q-btn.tk-primary-btn {
    background: var(--tk-primary) !important;
    background-color: var(--tk-primary) !important;
    color: #FFFFFF !important;
  }

  html body .q-btn.tk-primary-btn .q-btn__content,
  html body .q-btn.tk-primary-btn .q-icon {
    color: #FFFFFF !important;
  }

  html, body {
    overflow-x: hidden;
  }

  body {
    background-color: var(--tk-canvas) !important;
    color: var(--tk-ink) !important;
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
    -webkit-font-smoothing: antialiased;
    transition: background-color 180ms ease, color 180ms ease;
  }

  /* Remove NiceGUI's default 16px page wrapper padding so mobile does not get double-squeezed */
  .nicegui-content {
    padding: 0 !important;
    gap: 0 !important;
    width: 100% !important;
  }

  .tk-serif {
    font-family: 'Newsreader', Georgia, serif !important;
    letter-spacing: -0.01em;
  }

  a[href], button, summary, select, input[type="radio"], input[type="checkbox"], [role="button"] {
    cursor: pointer;
  }

  button:disabled, [aria-disabled="true"] {
    cursor: not-allowed !important;
  }

  button:focus-visible, a:focus-visible, input:focus-visible, textarea:focus-visible, select:focus-visible {
    outline: 2px solid var(--tk-primary-text) !important;
    outline-offset: 2px !important;
  }

  .tk-nav-item {
    min-height: 44px;
    border-radius: 10px;
    transition: background-color 140ms ease, color 140ms ease;
  }

  .tk-nav-active {
    background-color: var(--tk-primary-soft) !important;
    color: var(--tk-primary-text) !important;
    font-weight: 600 !important;
    box-shadow: inset 3px 0 0 var(--tk-primary-text);
  }

  .tk-nav-idle {
    color: var(--tk-muted) !important;
  }

  .tk-nav-idle:hover {
    background-color: var(--tk-hover) !important;
    color: var(--tk-ink) !important;
  }

  .tk-chat-shell {
    width: 100%;
    min-height: calc(100dvh - 76px);
    display: flex !important;
    flex-direction: column !important;
    flex-wrap: nowrap !important;
  }

  .tk-messages-slot > div {
    width: 100%;
    display: flex !important;
    flex-direction: column !important;
    flex-wrap: nowrap !important;
  }

  .tk-slash-anchor > div {
    width: 100%;
    display: block !important;
  }

  .tk-composer-dock {
    position: fixed;
    left: 0;
    right: 0;
    bottom: 0;
    z-index: 40;
    padding: 8px 12px calc(8px + env(safe-area-inset-bottom, 0px));
    background-color: var(--tk-canvas);
    border-top: 1px solid var(--tk-border);
  }

  .tk-slash-anchor {
    position: absolute;
    left: 0;
    right: 0;
    bottom: calc(100% + 8px);
    top: auto;
    z-index: 60;
    pointer-events: none;
  }

  /* Mobile (< 768px): flat full-width layout, zero nested cards, bottom-docked composer */
  @media (max-width: 767px) {
    .tk-chat-shell {
      justify-content: flex-start;
      min-height: calc(100dvh - 58px);
      padding-bottom: 104px;
    }
    .tk-chat-shell.is-empty .tk-messages-slot {
      flex: 1 1 auto;
      display: flex;
      align-items: center;
      justify-content: center;
      min-height: max(148px, calc(100dvh - 168px));
      padding: 12px 4px;
    }
    .tk-slash-menu {
      max-height: min(192px, calc(100dvh - 140px)) !important;
    }
  }

  /* Desktop (>= 768px): empty state centered in middle of screen with downward slash list;
     once messages arrive, full native page scroll with comfortable bottom-docked composer */
  @media (min-width: 768px) {
    .tk-chat-shell.is-empty {
      justify-content: center;
      gap: 20px;
      padding-bottom: 14vh;
    }
    .tk-chat-shell.is-empty .tk-composer-dock {
      position: relative;
      padding: 0;
      border-top: none;
      background: transparent;
    }
    .tk-chat-shell.is-empty .tk-slash-anchor {
      top: calc(100% + 8px);
      bottom: auto;
    }
    .tk-chat-shell.has-messages {
      justify-content: flex-start;
      padding-top: 12px;
      padding-bottom: 116px;
    }
  }

  .tk-slash-menu {
    pointer-events: auto;
    display: block !important;
    width: 100% !important;
    max-height: 204px;
    overflow-y: auto;
    overscroll-behavior: contain;
    background: var(--tk-surface);
    border: 1px solid var(--tk-border);
    border-radius: 14px;
    padding: 6px;
    box-shadow: 0 12px 28px var(--tk-shadow-menu);
  }

  .tk-slash-option {
    display: flex !important;
    flex-direction: row !important;
    flex-wrap: nowrap !important;
    align-items: center;
    gap: 12px;
    width: 100% !important;
    min-height: 48px;
    padding: 8px 12px;
    margin-bottom: 2px;
    border-radius: 10px;
    box-sizing: border-box;
    cursor: pointer;
    transition: background-color 120ms ease;
  }

  .tk-slash-option:last-child {
    margin-bottom: 0;
  }

  .tk-slash-option:hover {
    background-color: var(--tk-hover) !important;
  }

  .tk-slash-option.is-selected {
    background-color: var(--tk-primary-soft) !important;
  }

  .tk-slash-text {
    display: block !important;
    min-width: 0;
    flex: 1 1 auto;
  }

  .tk-markdown {
    overflow-wrap: anywhere;
    word-break: break-word;
    min-width: 0;
  }

  /* Override Quasar's huge 3rem-6rem h1/h2/h3 defaults inside chat markdown */
  .tk-markdown h1,
  .tk-markdown h2,
  .tk-markdown h3,
  .tk-markdown h4 {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
    font-weight: 700 !important;
    line-height: 1.35 !important;
    letter-spacing: -0.01em !important;
    color: var(--tk-ink) !important;
    margin: 0.75rem 0 0.35rem 0 !important;
  }

  .tk-markdown h1 { font-size: 1.05rem !important; }
  .tk-markdown h2 { font-size: 0.98rem !important; }
  .tk-markdown h3, .tk-markdown h4 { font-size: 0.92rem !important; }

  .tk-markdown h1:first-child,
  .tk-markdown h2:first-child,
  .tk-markdown h3:first-child,
  .tk-markdown h4:first-child {
    margin-top: 0 !important;
  }

  .tk-markdown p {
    margin: 0 0 0.55rem 0;
    line-height: 1.6;
  }

  .tk-markdown p:last-child {
    margin-bottom: 0;
  }

  .tk-markdown ul, .tk-markdown ol {
    margin: 0.35rem 0 0.55rem 1.2rem;
    padding-left: 0;
  }

  .tk-markdown li {
    margin-bottom: 0.28rem;
    line-height: 1.55;
  }

  .tk-markdown strong {
    font-weight: 600;
  }

  .tk-markdown table {
    display: block !important;
    width: 100% !important;
    max-width: 100% !important;
    overflow-x: auto !important;
    -webkit-overflow-scrolling: touch;
    border-collapse: collapse;
    margin: 0.5rem 0 0.65rem 0;
    font-size: 0.8125rem;
    line-height: 1.45;
  }

  .tk-markdown th,
  .tk-markdown td {
    border: 1px solid var(--tk-border);
    padding: 6px 9px;
    text-align: left;
    vertical-align: top;
    min-width: 72px;
  }

  .tk-markdown th {
    background-color: var(--tk-surface-code);
    font-weight: 600;
  }

  .tk-markdown pre {
    max-width: 100%;
    overflow-x: auto;
    padding: 8px 10px;
    border-radius: 8px;
    background-color: var(--tk-surface-code);
    font-size: 0.8rem;
  }

  .tk-markdown hr {
    border: 0;
    border-top: 1px solid var(--tk-border);
    margin: 0.65rem 0;
  }

  .tk-choice-btn {
    min-height: 44px !important;
    min-width: 96px !important;
    border-radius: 8px !important;
    font-weight: 500 !important;
    text-transform: none !important;
  }

  .tk-inline-srq-bar {
    background-color: var(--tk-progress-fill) !important;
    transition: width 180ms cubic-bezier(0.22, 1, 0.36, 1);
  }

  .tk-history-btn .q-btn__content {
    justify-content: flex-start !important;
    flex-wrap: nowrap !important;
    min-width: 0 !important;
    overflow: hidden !important;
  }

  .tk-history-btn .block {
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }

  .tk-followup-btn {
    min-height: 44px !important;
    border-radius: 10px !important;
    background-color: var(--tk-surface-soft) !important;
    border: 1px solid var(--tk-border) !important;
    color: var(--tk-primary-text) !important;
    font-size: 0.8125rem !important;
    font-weight: 500 !important;
    text-transform: none !important;
    padding: 6px 14px !important;
    line-height: 1.35 !important;
    transition: background-color 140ms ease, border-color 140ms ease, color 140ms ease;
  }

  .tk-followup-btn:hover {
    background-color: var(--tk-primary-soft) !important;
    border-color: var(--tk-primary-soft-border) !important;
    color: var(--tk-primary-soft-ink) !important;
  }

  /* --- Warm Nocturnal Dark Mode Palette Overrides (verified WCAG AA >= 6.5:1) --- */
  html body.body--dark .q-page-container,
  html body.body--dark .q-layout {
    background-color: var(--tk-canvas) !important;
  }

  html body.body--dark .bg-\[\#F6F3EC\] { background-color: var(--tk-canvas) !important; }
  html body.body--dark .bg-\[\#FBF9F5\] { background-color: var(--tk-surface-soft) !important; }
  html body.body--dark .bg-\[\#E2DDD3\] { background-color: var(--tk-border) !important; }
  html body.body--dark .bg-\[\#E9F2EE\] { background-color: var(--tk-primary-soft) !important; }
  html body.body--dark .bg-\[\#1F5D4A\] { background-color: var(--tk-primary) !important; }
  html body.body--dark .bg-\[\#FDF6EC\] { background-color: #2E2318 !important; }
  html body.body--dark .bg-\[\#FDF2F2\] { background-color: #311B1C !important; }

  html body.body--dark .border-\[\#E2DDD3\] { border-color: var(--tk-border) !important; }
  html body.body--dark .border-\[\#BFD9CE\],
  html body.body--dark .border-\[\#CFE2DA\] { border-color: var(--tk-primary-soft-border) !important; }
  html body.body--dark .border-\[\#E5C79E\] { border-color: #6B4A28 !important; }
  html body.body--dark .border-\[\#E8B4B4\] { border-color: #7A3538 !important; }

  html body.body--dark .text-\[\#1B2320\] { color: var(--tk-ink) !important; }
  html body.body--dark .text-\[\#55605B\] { color: var(--tk-muted) !important; }
  html body.body--dark .text-\[\#1F5D4A\] { color: var(--tk-primary-text) !important; }
  html body.body--dark .text-\[\#174839\] { color: var(--tk-primary-soft-ink) !important; }
  html body.body--dark .text-\[\#7C3A16\],
  html body.body--dark .text-\[\#A84A28\] { color: #F3CFA8 !important; }
  html body.body--dark .text-\[\#8C1D18\] { color: #F6B8B6 !important; }

  /* Quasar buttons, inputs, tooltips, drawers & dropdowns in dark mode */
  html body.body--dark .q-btn.bg-primary,
  html body.body--dark .bg-primary {
    background: var(--tk-primary) !important;
    background-color: var(--tk-primary) !important;
    color: #FFFFFF !important;
  }
  html body.body--dark .q-btn.text-primary,
  html body.body--dark .text-primary { color: var(--tk-primary-text) !important; }
  html body.body--dark .q-btn.text-secondary,
  html body.body--dark .text-secondary { color: var(--tk-muted) !important; }
  html body.body--dark .q-btn.text-negative,
  html body.body--dark .text-negative { color: #F6A5A3 !important; }
  html body.body--dark .tk-followup-btn,
  html body.body--dark .tk-followup-btn .q-btn__content { color: var(--tk-primary-text) !important; }
  html body.body--dark .tk-followup-btn:hover,
  html body.body--dark .tk-followup-btn:hover .q-btn__content { color: var(--tk-primary-soft-ink) !important; }
  html body.body--dark .q-tooltip {
    background: var(--tk-surface-soft) !important;
    color: var(--tk-ink) !important;
    border: 1px solid var(--tk-border) !important;
  }
  html body.body--dark .q-drawer { background-color: var(--tk-surface-soft) !important; color: var(--tk-ink) !important; }
  html body.body--dark .q-header { background-color: var(--tk-canvas) !important; color: var(--tk-ink) !important; }
  html body.body--dark .q-field__native,
  html body.body--dark .q-field__input,
  html body.body--dark .q-field__prefix,
  html body.body--dark .q-field__suffix { color: var(--tk-ink) !important; }
  html body.body--dark .q-field__native::placeholder,
  html body.body--dark .q-field__label,
  html body.body--dark .q-field__marginal { color: var(--tk-muted) !important; }
  html body.body--dark .q-field--outlined .q-field__control:before { border-color: var(--tk-border) !important; }
  html body.body--dark .q-field--outlined:hover .q-field__control:before { border-color: #485A52 !important; }
  html body.body--dark .q-menu {
    background-color: var(--tk-surface) !important;
    color: var(--tk-ink) !important;
    border: 1px solid var(--tk-border) !important;
  }
  html body.body--dark .q-item--active {
    background-color: var(--tk-primary-soft) !important;
    color: var(--tk-primary-text) !important;
  }
  html body.body--dark .q-expansion-item__container .q-item__label,
  html body.body--dark .q-expansion-item__toggle-icon { color: var(--tk-muted) !important; }

  /* --- Lightweight First-Visit Entrance Choreography ---
     Purpose (R-19 / R-31): Calm 4-beat arrival (emblem stroke -> title -> subtitle -> composer)
     using strictly compositor-only opacity + transform (ending at transform: none to free GPU memory)
     plus a 1-stroke SVG path draw, so entry-level mobile/laptop GPUs stay at 60fps with 0 JS overhead. */
  @keyframes tkHeaderIn {
    0% { opacity: 0; transform: translate3d(0, -10px, 0); }
    100% { opacity: 1; transform: none; }
  }

  @keyframes tkRiseIn {
    0% { opacity: 0; transform: translate3d(0, 16px, 0); }
    100% { opacity: 1; transform: none; }
  }

  @keyframes tkComposerIn {
    0% { opacity: 0; transform: translate3d(0, 18px, 0) scale(0.985); }
    100% { opacity: 1; transform: none; }
  }

  @keyframes tkEmblemBadgeIn {
    0% { opacity: 0; transform: scale(0.86); }
    100% { opacity: 1; transform: none; }
  }

  @keyframes tkStrokeDraw {
    0% { stroke-dashoffset: 100; opacity: 0.25; }
    100% { stroke-dashoffset: 0; opacity: 1; }
  }

  @keyframes tkHorizonDraw {
    0% { opacity: 0; transform: scaleX(0.15); }
    55% { opacity: 0.85; }
    100% { opacity: 0.35; transform: none; }
  }

  @keyframes tkViewSwap {
    0% { opacity: 0; transform: translate3d(0, 8px, 0); }
    100% { opacity: 1; transform: none; }
  }

  .tk-enter-header {
    animation: tkHeaderIn 520ms cubic-bezier(0.22, 1, 0.36, 1) both;
  }

  .tk-enter-emblem {
    animation: tkEmblemBadgeIn 560ms cubic-bezier(0.22, 1, 0.36, 1) 60ms both;
  }

  .tk-enter-stroke {
    stroke-dasharray: 100;
    stroke-dashoffset: 100;
    animation: tkStrokeDraw 780ms cubic-bezier(0.22, 1, 0.36, 1) 110ms forwards;
  }

  .tk-enter-title {
    animation: tkRiseIn 600ms cubic-bezier(0.22, 1, 0.36, 1) 170ms both;
  }

  .tk-enter-subtitle {
    animation: tkRiseIn 600ms cubic-bezier(0.22, 1, 0.36, 1) 260ms both;
  }

  .tk-enter-composer {
    animation: tkComposerIn 640ms cubic-bezier(0.22, 1, 0.36, 1) 330ms both;
  }

  .tk-enter-horizon {
    transform-origin: center;
    animation: tkHorizonDraw 760ms cubic-bezier(0.22, 1, 0.36, 1) 360ms both;
  }

  .tk-enter-caption {
    animation: tkRiseIn 540ms cubic-bezier(0.22, 1, 0.36, 1) 430ms both;
  }

  .tk-view-swap {
    animation: tkViewSwap 220ms cubic-bezier(0.22, 1, 0.36, 1) both;
  }

  @media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
      transition-duration: 0.01ms !important;
      animation-duration: 0.01ms !important;
      animation-delay: 0ms !important;
    }
    .tk-enter-stroke {
      stroke-dashoffset: 0 !important;
      opacity: 1 !important;
    }
  }
</style>
"""


def _load_secrets_toml(path: Path = SECRETS_TOML_PATH) -> dict:
    """Read optional .streamlit/secrets.toml so API keys do not need duplication."""
    if not path.exists():
        return {}
    try:
        with path.open("rb") as f:
            return tomllib.load(f)
    except Exception:
        return {}


def get_secret(name: str, secrets_path: Path = SECRETS_TOML_PATH) -> str:
    """Read a secret from environment variables or secrets.toml, ignoring placeholders."""
    val = os.getenv(name, "").strip()
    if not val:
        val = str(_load_secrets_toml(secrets_path).get(name, "")).strip()
    if val.upper().startswith("ISI_"):
        return ""
    return val


def wants_screening(text: str) -> bool:
    """Return True when the user explicitly asks to take a stress screening or questionnaire."""
    if not text:
        return False
    return any(pattern.search(text) for pattern in _SCREENING_INTENT_PATTERNS)


def should_offer_screening(
    user_text: str,
    tools_used: list[str],
    crisis_triggered: bool,
    scope_blocked: bool = False,
) -> bool:
    """Decide whether to show the inline SRQ-20 card beneath an assistant reply."""
    if crisis_triggered or scope_blocked:
        return False
    if "hitung_skor_skrining" in tools_used:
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


def get_or_create_storage_secret(secret_path: Path = STORAGE_SECRET_PATH) -> str:
    """Return a stable secret for signing per-user session cookies across server restarts."""
    configured = get_secret("STORAGE_SECRET")
    if configured:
        return configured
    path = Path(secret_path)
    if path.exists():
        existing = path.read_text(encoding="utf-8").strip()
        if existing:
            return existing
    path.parent.mkdir(parents=True, exist_ok=True)
    token = secrets.token_urlsafe(32)
    path.write_text(token, encoding="utf-8")
    return token


def _get_server_agent():
    """Thread-safe server-wide compiled LangGraph agent using server-side credentials only."""
    google_key = get_secret("GOOGLE_API_KEY")
    groq_key = get_secret("GROQ_API_KEY")
    if not (google_key or groq_key):
        raise ValueError("Konfigurasi layanan AI belum tersedia di server.")
    cache_key = (google_key, groq_key)
    cached = _AGENT_CACHE.get(cache_key)
    if cached is not None:
        return cached
    with _AGENT_LOCK:
        cached = _AGENT_CACHE.get(cache_key)
        if cached is None:
            llm, _ = build_llm_with_fallback(
                google_api_key=google_key,
                groq_api_key=groq_key,
                gemini_model=DEFAULT_GEMINI_MODEL,
                groq_model=DEFAULT_GROQ_MODEL,
                primary="groq",
            )
            cached = build_agent_graph(llm)
            _AGENT_CACHE[cache_key] = cached
        return cached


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


def extract_public_base_url(request: Request) -> str:
    """Resolve the public scheme+host (respecting Cloudflare/reverse-proxy forwarded headers)."""
    fwd_proto = request.headers.get("x-forwarded-proto", "").split(",")[0].strip().lower()
    scheme = fwd_proto if fwd_proto in ("http", "https") else request.url.scheme
    fwd_host = request.headers.get("x-forwarded-host", "").split(",")[0].strip()
    host = fwd_host or request.headers.get("host", "").strip() or request.url.netloc
    return f"{scheme}://{host}".rstrip("/")


def build_og_head_html(base_url: str) -> str:
    """Build Open Graph & Twitter Card meta tags for large full-width WhatsApp/social link previews."""
    clean_base = (base_url or "").strip().rstrip("/")
    safe_url = html.escape(f"{clean_base}/" if clean_base else "/", quote=True)
    image_path = f"/assets/{OG_IMAGE_FILENAME}"
    image_url = f"{clean_base}{image_path}" if clean_base else image_path
    safe_img = html.escape(image_url, quote=True)
    title = "TenangKampus - Asisten Manajemen Stres Mahasiswa"
    desc = "Teman cerita, saran praktis, dan skrining WHO SRQ-20"
    secure_tag = (
        f'\n<meta property="og:image:secure_url" itemprop="image" content="{safe_img}">'
        if clean_base.startswith("https://")
        else ""
    )
    return (
        f'<meta name="twitter:card" content="summary_large_image">\n'
        f'<meta name="description" content="{desc}">\n'
        f'<meta property="og:type" content="website">\n'
        f'<meta property="og:site_name" content="TenangKampus">\n'
        f'<meta property="og:url" content="{safe_url}">\n'
        f'<meta property="og:title" content="{title}">\n'
        f'<meta property="og:description" content="{desc}">\n'
        f'<meta property="og:image" itemprop="image" content="{safe_img}">{secure_tag}\n'
        f'<meta property="og:image:type" content="image/jpeg">\n'
        f'<meta property="og:image:width" content="1200">\n'
        f'<meta property="og:image:height" content="630">\n'
        f'<meta property="og:image:alt" content="TenangKampus">\n'
        f'<meta name="twitter:title" content="{title}">\n'
        f'<meta name="twitter:description" content="{desc}">\n'
        f'<meta name="twitter:image" content="{safe_img}">'
    )


@ui.page("/")
def main_page(client: Client, request: Request) -> None:
    ui.add_head_html(build_og_head_html(extract_public_base_url(request)))
    ui.add_head_html(CUSTOM_HEAD_HTML)

    def apply_theme_colors(is_dark: bool) -> None:
        if is_dark:
            ui.colors(
                primary="#7DD3B4",
                secondary="#A6B5AE",
                accent="#7DD3B4",
                positive="#7DD3B4",
                warning="#F3CFA8",
                negative="#F6A5A3",
            )
        else:
            ui.colors(
                primary="#1F5D4A",
                secondary="#55605B",
                accent="#1F5D4A",
                positive="#1F5D4A",
                warning="#A84A28",
                negative="#9B1C1C",
            )

    # Signed per-browser identity cookie isolates each user's persisted history & theme cleanly.
    user_id = app.storage.user.get("user_id")
    if not isinstance(user_id, str) or not user_id.strip():
        user_id = uuid.uuid4().hex
        app.storage.user["user_id"] = user_id

    initial_dark = app.storage.user.get("theme") == "dark"
    apply_theme_colors(initial_dark)
    dark_ctrl = ui.dark_mode(value=initial_dark)

    active_thread_id = app.storage.user.get("active_thread_id")
    restored = (
        _HISTORY_STORE.get_thread(user_id, active_thread_id)
        if isinstance(active_thread_id, str) and active_thread_id
        else None
    )
    if active_thread_id and restored is None:
        app.storage.user["active_thread_id"] = None

    restored_answers = (
        list(restored["srq_answers"])
        if restored
        and isinstance(restored.get("srq_answers"), list)
        and len(restored["srq_answers"]) == len(SRQ20_QUESTIONS)
        else [None] * len(SRQ20_QUESTIONS)
    )
    restored_result = restored.get("srq_result") if restored else None
    restored_messages = list(restored["messages"]) if restored else []

    # Per-tab UI state; persisted conversation data lives in SQLite scoped by user_id.
    state = {
        "view": "chat",  # "chat" | "screening" | "counseling"
        "dark_mode": initial_dark,
        "thread_id": restored["id"] if restored else None,
        "lc_messages": messages_to_langchain(restored_messages),
        "chat_display": restored_messages,
        "busy": False,
        "draft_text": "",
        "slash_index": 0,
        "slash_dismissed": False,
        "chat_shell": None,
        "first_load": True,
        "srq_answers": restored_answers,
        "srq_result": restored_result,
        "inline_srq_step": next((i for i, v in enumerate(restored_answers) if v is None), 0),
        "inline_srq_collapsed": False,
        "advice_card_steps": {},
        "counseling_category": "Semua",
        "counseling_query": "",
    }

    def persist_srq_state() -> None:
        if state["thread_id"]:
            _HISTORY_STORE.save_srq_state(
                user_id,
                state["thread_id"],
                state["srq_answers"],
                state["srq_result"],
            )

    def ensure_thread(initial_title: str = DEFAULT_THREAD_TITLE) -> str:
        if state["thread_id"]:
            return state["thread_id"]
        created = _HISTORY_STORE.create_thread(user_id, title=initial_title)
        state["thread_id"] = created["id"]
        app.storage.user["active_thread_id"] = created["id"]
        return created["id"]

    # --- Top Navigation Header ---
    with ui.header().classes(
        "tk-enter-header bg-[#F6F3EC] text-[#1B2320] border-b border-[#E2DDD3] px-4 py-2 items-center justify-between shadow-none"
    ):
        with ui.row().classes("items-center gap-2"):
            ui.button(icon="menu", on_click=lambda: drawer.toggle()).props(
                'flat round dense color=primary aria-label="Buka atau tutup menu navigasi"'
            ).classes("min-w-[44px] min-h-[44px]")
            ui.label("TenangKampus").classes("tk-serif text-xl font-semibold text-[#1B2320]")

        @ui.refreshable
        def render_theme_toggle() -> None:
            is_dark = state["dark_mode"]
            icon_name = "light_mode" if is_dark else "dark_mode"
            label_text = "Aktifkan mode terang" if is_dark else "Aktifkan mode gelap"
            tooltip_text = "Mode terang" if is_dark else "Mode gelap"

            def toggle_theme() -> None:
                next_dark = not state["dark_mode"]
                state["dark_mode"] = next_dark
                app.storage.user["theme"] = "dark" if next_dark else "light"
                apply_theme_colors(next_dark)
                dark_ctrl.value = next_dark
                render_theme_toggle.refresh()
                if state["view"] == "screening" and state["srq_result"] is not None:
                    render_screening_view.refresh()

            btn = ui.button(icon=icon_name, on_click=toggle_theme).props(
                f'flat round dense color=primary aria-label="{label_text}" aria-pressed="{"true" if is_dark else "false"}"'
            ).classes("min-w-[44px] min-h-[44px]")
            btn.tooltip(tooltip_text)

        render_theme_toggle()

    # --- Left Navigation Drawer (navigation + per-user conversation history) ---
    with ui.left_drawer(value=False, bordered=True).classes(
        "bg-[#FBF9F5] border-r border-[#E2DDD3] p-4 flex flex-col justify-between gap-3 no-wrap"
    ) as drawer:
        with ui.column().classes("w-full gap-3 flex-1 min-h-0 no-wrap"):
            ui.label("TenangKampus").classes("tk-serif text-2xl font-semibold text-[#1B2320]")

            ui.button(
                "Percakapan Baru",
                icon="add",
                color=None,
                on_click=lambda: (start_new_chat(), drawer.hide()),
            ).props("unelevated no-caps").classes(
                "tk-primary-btn w-full min-h-[44px] rounded-xl text-sm font-semibold"
            )

            nav_container = ui.column().classes("w-full gap-1")

            @ui.refreshable
            def render_nav() -> None:
                nav_container.clear()
                with nav_container:
                    for key, label, icon_name in [
                        ("chat", "Percakapan", "chat_bubble_outline"),
                        ("screening", "Skrining SRQ-20", "fact_check"),
                        ("counseling", "Layanan Konseling", "support_agent"),
                    ]:
                        active_cls = "tk-nav-active" if state["view"] == key else "tk-nav-idle"
                        ui.button(
                            label,
                            icon=icon_name,
                            on_click=lambda _, k=key: (navigate(k), drawer.hide()),
                        ).props("flat align=left no-caps").classes(f"w-full tk-nav-item px-3 text-sm {active_cls}")

            render_nav()
            ui.separator().classes("bg-[#E2DDD3]")

            ui.label("Riwayat Percakapan").classes("text-xs font-semibold text-[#55605B] px-1")
            history_container = ui.column().classes("w-full gap-1 flex-1 min-h-0 overflow-y-auto pr-0.5")

            @ui.refreshable
            def render_history_list() -> None:
                history_container.clear()
                threads = _HISTORY_STORE.list_threads(user_id)
                with history_container:
                    if not threads:
                        ui.label("Belum ada riwayat percakapan.").classes("text-xs text-[#55605B] px-1 py-2")
                        return
                    for item in threads:
                        is_active = item["id"] == state["thread_id"] and state["view"] == "chat"
                        row_cls = "tk-nav-active" if is_active else "tk-nav-idle"
                        safe_aria_title = item["title"].replace('"', "'")
                        with ui.row().classes(f"w-full items-center gap-1 rounded-lg no-wrap {row_cls}"):
                            ui.button(
                                item["title"],
                                on_click=lambda _, tid=item["id"]: (load_thread(tid), drawer.hide()),
                            ).props("flat align=left no-caps").classes(
                                "tk-history-btn flex-1 min-w-0 min-h-[44px] px-2.5 text-xs text-left"
                            )
                            ui.button(
                                icon="delete_outline",
                                on_click=lambda _, tid=item["id"]: delete_saved_thread(tid),
                            ).props(
                                f'flat round dense color=secondary aria-label="Hapus percakapan {safe_aria_title}"'
                            ).classes("min-w-[44px] min-h-[44px] shrink-0")

            render_history_list()

        with ui.column().classes("w-full gap-2 shrink-0 pt-2 border-t border-[#E2DDD3]"):
            ui.button(
                "Hapus Semua Riwayat",
                icon="delete_sweep",
                on_click=lambda: (clear_all_history(), drawer.hide()),
            ).props("flat no-caps color=negative align=left").classes(
                "w-full min-h-[44px] rounded-lg px-3 text-sm"
            )
            ui.label("Riwayat tersimpan otomatis per browser dan terpisah antar pengguna.").classes(
                "text-[11px] text-[#55605B] px-1 leading-snug"
            )

    def sync_shell_mode() -> None:
        shell = state.get("chat_shell")
        if shell is None:
            return
        if state["chat_display"]:
            shell.classes(add="has-messages", remove="is-empty")
        else:
            shell.classes(add="is-empty", remove="has-messages")

    def start_new_chat() -> None:
        state["thread_id"] = None
        state["lc_messages"] = []
        state["chat_display"] = []
        state["srq_answers"] = [None] * len(SRQ20_QUESTIONS)
        state["srq_result"] = None
        state["inline_srq_step"] = 0
        state["inline_srq_collapsed"] = False
        state["advice_card_steps"] = {}
        app.storage.user["active_thread_id"] = None
        if state["view"] != "chat":
            state["view"] = "chat"
            render_nav.refresh()
            render_stage.refresh()
        else:
            sync_shell_mode()
            render_messages_area.refresh()
        render_history_list.refresh()

    def load_thread(thread_id: str) -> None:
        loaded = _HISTORY_STORE.get_thread(user_id, thread_id)
        if loaded is None:
            ui.notify("Percakapan tidak ditemukan.", type="warning")
            render_history_list.refresh()
            return
        loaded_messages = list(loaded["messages"])
        loaded_answers = (
            list(loaded["srq_answers"])
            if isinstance(loaded.get("srq_answers"), list) and len(loaded["srq_answers"]) == len(SRQ20_QUESTIONS)
            else [None] * len(SRQ20_QUESTIONS)
        )
        state["thread_id"] = loaded["id"]
        state["chat_display"] = loaded_messages
        state["lc_messages"] = messages_to_langchain(loaded_messages)
        state["srq_answers"] = loaded_answers
        state["srq_result"] = loaded.get("srq_result")
        state["inline_srq_step"] = next((i for i, v in enumerate(loaded_answers) if v is None), 0)
        state["inline_srq_collapsed"] = False
        state["advice_card_steps"] = {}
        app.storage.user["active_thread_id"] = loaded["id"]
        if state["view"] != "chat":
            state["view"] = "chat"
            render_nav.refresh()
            render_stage.refresh()
        else:
            sync_shell_mode()
            render_messages_area.refresh()
        render_history_list.refresh()

    def delete_saved_thread(target_id: str) -> None:
        _HISTORY_STORE.delete_thread(user_id, target_id)
        if state["thread_id"] == target_id:
            remaining = _HISTORY_STORE.list_threads(user_id, limit=1)
            if remaining:
                load_thread(remaining[0]["id"])
            else:
                start_new_chat()
        else:
            render_history_list.refresh()
        ui.notify("Percakapan dihapus.", type="info")

    def clear_chat() -> None:
        if state["thread_id"]:
            _HISTORY_STORE.delete_thread(user_id, state["thread_id"])
        start_new_chat()
        ui.notify("Percakapan aktif dihapus.", type="info")

    def clear_all_history() -> None:
        _HISTORY_STORE.clear_user_history(user_id)
        start_new_chat()
        ui.notify("Semua riwayat percakapan dihapus.", type="info")

    def navigate(target_view: str) -> None:
        state["view"] = target_view
        state["draft_text"] = ""
        render_nav.refresh()
        render_history_list.refresh()
        render_stage.refresh()

    async def send_message(prompt_text: str, display_text: str | None = None) -> None:
        text = (prompt_text or "").strip()
        shown_text = (display_text or text).strip()
        if not text or state["busy"]:
            return

        target_thread_id = ensure_thread(initial_title=shown_text)
        history_snapshot = list(state["lc_messages"])
        user_record = _HISTORY_STORE.append_message(
            user_id,
            target_thread_id,
            "user",
            shown_text,
            llm_content=text if text != shown_text else None,
        )

        state["busy"] = True
        state["chat_display"].append(user_record)
        sync_shell_mode()
        render_messages_area.refresh()
        render_history_list.refresh()

        try:
            graph = await run.io_bound(_get_server_agent)
            outcome = await run.io_bound(run_chat_turn, graph, history_snapshot, text)
            offer_screening = should_offer_screening(
                text,
                outcome["tools_used"],
                outcome["crisis_triggered"],
                outcome.get("scope_blocked", False),
            )
            assistant_record = _HISTORY_STORE.append_message(
                user_id,
                target_thread_id,
                "assistant",
                outcome["reply"],
                tools_used=outcome["tools_used"],
                advice_cards=[] if offer_screening else outcome.get("advice_cards", []),
                suggestions=[] if offer_screening else outcome.get("suggestions", []),
                crisis_triggered=outcome["crisis_triggered"],
                offer_screening=offer_screening,
            )
            if not client.is_deleted and state["thread_id"] == target_thread_id:
                state["lc_messages"] = outcome["messages"]
                if offer_screening:
                    state["inline_srq_collapsed"] = False
                state["chat_display"].append(assistant_record)
        except Exception:
            error_record = {
                "role": "assistant",
                "content": "Maaf, permintaan belum bisa diproses saat ini. Silakan coba beberapa saat lagi.",
                "tools_used": [],
                "crisis_triggered": False,
                "offer_screening": False,
                "is_error": True,
            }
            if not client.is_deleted and state["thread_id"] == target_thread_id:
                state["chat_display"].append(error_record)
        finally:
            if not client.is_deleted:
                state["busy"] = False
                render_messages_area.refresh()
                render_history_list.refresh()

    def open_inline_screening_in_chat() -> None:
        """Insert a calm assistant card with the inline SRQ-20 questionnaire directly into chat."""
        target_thread_id = ensure_thread(initial_title="Skrining WHO SRQ-20")
        state["inline_srq_collapsed"] = False
        if state["srq_result"] is None:
            first_unanswered = next(
                (i for i, v in enumerate(state["srq_answers"]) if v is None),
                0,
            )
            state["inline_srq_step"] = first_unanswered
        msg_record = _HISTORY_STORE.append_message(
            user_id,
            target_thread_id,
            "assistant",
            (
                "Silakan isi kuesioner skrining awal WHO SRQ-20 di bawah ini sesuai kondisimu "
                "selama 30 hari terakhir. Kamu bisa menjawab pelan-pelan atau menyembunyikannya "
                "kapan saja."
            ),
            offer_screening=True,
        )
        state["chat_display"].append(msg_record)
        sync_shell_mode()
        render_messages_area.refresh()
        render_history_list.refresh()

    # ==================== MAIN STAGE CONTAINER ====================
    stage_body = ui.element("main").classes("w-full max-w-2xl mx-auto px-3.5 sm:px-5 py-2 sm:py-3")

    # -------------------- INLINE SRQ-20 CARD (IN-CHAT) --------------------
    @ui.refreshable
    def render_inline_srq_card() -> None:
        total_q = len(SRQ20_QUESTIONS)
        answered_count = sum(1 for a in state["srq_answers"] if a is not None)
        res_bundle = state["srq_result"]

        if state["inline_srq_collapsed"]:
            summary_text = (
                f"Skor {res_bundle['result']['total_score']}/{total_q}"
                if res_bundle
                else f"Terjawab {answered_count} dari {total_q}"
            )
            action_label = "Lihat Hasil" if res_bundle else ("Lanjutkan" if answered_count > 0 else "Mulai")
            with ui.row().classes(
                "w-full items-center justify-between gap-3 bg-[#FBF9F5] border border-[#E2DDD3] "
                "rounded-xl px-4 py-2.5 mt-1.5 flex-wrap"
            ):
                with ui.column().classes("gap-0.5 min-w-0"):
                    ui.label("Kuesioner WHO SRQ-20").classes("text-sm font-semibold text-[#1B2320]")
                    ui.label(summary_text).classes("text-xs text-[#55605B]")
                ui.button(
                    action_label,
                    icon="fact_check",
                    color=None,
                    on_click=lambda: (
                        state.__setitem__("inline_srq_collapsed", False),
                        render_inline_srq_card.refresh(),
                    ),
                ).props("unelevated no-caps").classes(
                    "tk-primary-btn min-h-[44px] px-3.5 rounded-lg text-xs font-semibold shrink-0"
                )
            return

        # Completed inline summary state
        if res_bundle is not None:
            res = res_bundle["result"]
            answers = res_bundle["answers"]
            if res["crisis_flag"]:
                box_cls = "bg-[#FDF2F2] border-[#E8B4B4] text-[#8C1D18]"
                status_label = "Perlu Perhatian Segera (Item 17)"
            elif res["total_score"] >= res["cutoff"]:
                box_cls = "bg-[#FDF6EC] border-[#E5C79E] text-[#7C3A16]"
                status_label = f"Di Atas Ambang Skrining (>= {res['cutoff']})"
            else:
                box_cls = "bg-[#E9F2EE] border-[#BFD9CE] text-[#174839]"
                status_label = f"Di Bawah Ambang Skrining (< {res['cutoff']})"

            def reset_inline_srq() -> None:
                state["srq_answers"] = [None] * total_q
                state["srq_result"] = None
                state["inline_srq_step"] = 0
                persist_srq_state()
                render_inline_srq_card.refresh()

            async def discuss_inline_result() -> None:
                prompt = (
                    f"Saya baru mengisi kuesioner WHO SRQ-20 dengan 20 jawaban biner {answers}. "
                    "Tolong hitung skornya menggunakan tool skrining, jelaskan profil 5 faktor "
                    "gejalanya, berikan saran teknik relaksasi yang relevan, dan tampilkan "
                    "layanan konseling jika skor saya >= 6."
                )
                human_label = (
                    f"Saya sudah menyelesaikan kuesioner WHO SRQ-20 (Skor: {res['total_score']}/{res['max_score']}). "
                    "Tolong jelaskan hasilnya dan saran langkah selanjutnya."
                )
                state["inline_srq_collapsed"] = True
                await send_message(prompt, display_text=human_label)

            with ui.element("section").props('aria-label="Hasil skrining WHO SRQ-20"').classes(
                "w-full tk-surface border border-[#E2DDD3] rounded-2xl p-4 sm:p-5 mt-1.5 flex flex-col gap-3.5 tk-view-swap"
            ):
                with ui.row().classes("w-full items-center justify-between gap-2 flex-wrap"):
                    with ui.column().classes("gap-0.5 min-w-0"):
                        ui.label("Hasil Skrining WHO SRQ-20").classes(
                            "tk-serif text-lg font-semibold text-[#1B2320] leading-tight"
                        )
                        ui.label(f"Skor {res['total_score']} dari {res['max_score']}").classes(
                            "text-xs font-medium text-[#55605B]"
                        )
                    ui.button(
                        "Sembunyikan",
                        on_click=lambda: (
                            state.__setitem__("inline_srq_collapsed", True),
                            render_inline_srq_card.refresh(),
                        ),
                    ).props('flat no-caps color=secondary aria-label="Sembunyikan hasil kuesioner"').classes(
                        "min-h-[44px] px-2.5 rounded-lg text-xs font-medium"
                    )

                with ui.element("div").classes(f"w-full border rounded-xl p-3.5 flex flex-col gap-2 {box_cls}"):
                    ui.label(status_label).classes("text-xs font-semibold")
                    ui.markdown(res["recommendation"]).classes("tk-markdown text-sm")
                    if res["crisis_flag"]:
                        ui.markdown(
                            "**Bantuan Darurat Segera:**\n"
                            + lookup_counseling_services(kategori="darurat")
                        ).classes("tk-markdown text-sm")

                active_clusters = [
                    (name, res["factor_scores"][name])
                    for name in res["dominant_factors"][:3]
                ]
                if active_clusters:
                    with ui.column().classes("w-full gap-2"):
                        ui.label("Klaster gejala paling menonjol").classes("text-xs font-semibold text-[#55605B]")
                        for name, info in active_clusters:
                            pct = int(round(info["ratio"] * 100))
                            with ui.column().classes("w-full gap-1"):
                                with ui.row().classes("w-full items-center justify-between text-xs"):
                                    ui.label(name).classes("font-medium text-[#1B2320]")
                                    ui.label(f"{info['score']}/{info['max']}").classes("text-[#55605B]")
                                with ui.element("div").classes(
                                    "w-full h-1.5 bg-[#E9F2EE] rounded-full overflow-hidden"
                                ):
                                    ui.element("div").classes(
                                        "h-full bg-[#1F5D4A] rounded-full tk-inline-srq-bar"
                                    ).style(f"width: {pct}%;")

                ui.label(DISCLAIMER_SHORT).classes("text-[11px] text-[#55605B] leading-relaxed")

                with ui.row().classes("w-full items-center justify-between gap-2 pt-1 flex-wrap"):
                    with ui.row().classes("items-center gap-1.5 flex-wrap"):
                        ui.button("Detail Grafik", icon="bar_chart", on_click=lambda: navigate("screening")).props(
                            "flat no-caps color=secondary"
                        ).classes("min-h-[44px] px-3 rounded-lg text-xs font-medium")
                        ui.button("Ulangi", icon="refresh", on_click=reset_inline_srq).props(
                            "flat no-caps color=secondary"
                        ).classes("min-h-[44px] px-3 rounded-lg text-xs font-medium")

                    if not res["crisis_flag"]:
                        ui.button(
                            "Bahas Hasil di Chat",
                            icon="forum",
                            color=None,
                            on_click=discuss_inline_result,
                        ).props("unelevated no-caps").classes(
                            "tk-primary-btn min-h-[44px] px-4 rounded-xl text-xs font-semibold w-full sm:w-auto"
                        )
            return

        # Active step-by-step single-question state
        step = min(max(state["inline_srq_step"], 0), total_q - 1)
        current_answer = state["srq_answers"][step]
        progress_pct = int(round((answered_count / total_q) * 100))

        def pick_answer(val: int) -> None:
            state["srq_answers"][step] = val
            state["inline_srq_step"] = next_inline_srq_step(state["srq_answers"], step)
            persist_srq_state()
            render_inline_srq_card.refresh()

        def move_step(delta: int) -> None:
            state["inline_srq_step"] = min(max(step + delta, 0), total_q - 1)
            render_inline_srq_card.refresh()

        def finish_inline_srq() -> None:
            unanswered = [i + 1 for i, v in enumerate(state["srq_answers"]) if v is None]
            if unanswered:
                state["inline_srq_step"] = unanswered[0] - 1
                ui.notify(
                    f"Masih ada {len(unanswered)} pertanyaan yang belum dijawab (mulai nomor {unanswered[0]}).",
                    type="warning",
                )
                render_inline_srq_card.refresh()
                return
            answers = [int(v) for v in state["srq_answers"]]
            state["srq_result"] = {"answers": answers, "result": score_srq20(answers)}
            persist_srq_state()
            render_inline_srq_card.refresh()

        with ui.element("section").props('aria-label="Kuesioner skrining WHO SRQ-20"').classes(
            "w-full tk-surface border border-[#E2DDD3] rounded-2xl p-4 sm:p-5 mt-1.5 flex flex-col gap-3.5 tk-view-swap"
        ):
            with ui.row().classes("w-full items-center justify-between gap-2 flex-wrap"):
                with ui.column().classes("gap-0.5 min-w-0"):
                    ui.label("Skrining WHO SRQ-20").classes(
                        "tk-serif text-lg font-semibold text-[#1B2320] leading-tight"
                    )
                    ui.label(f"Pertanyaan {step + 1} dari {total_q} ({answered_count} terjawab)").classes(
                        "text-xs text-[#55605B]"
                    )
                ui.button(
                    "Sembunyikan",
                    on_click=lambda: (
                        state.__setitem__("inline_srq_collapsed", True),
                        render_inline_srq_card.refresh(),
                    ),
                ).props('flat no-caps color=secondary aria-label="Sembunyikan kuesioner sementara"').classes(
                    "min-h-[44px] px-2.5 rounded-lg text-xs font-medium"
                )

            with ui.element("div").props(
                f'role="progressbar" aria-label="Progres kuesioner WHO SRQ-20" '
                f'aria-valuemin="0" aria-valuemax="{total_q}" aria-valuenow="{answered_count}"'
            ).classes("w-full h-1.5 bg-[#E9F2EE] rounded-full overflow-hidden"):
                ui.element("div").classes("h-full bg-[#1F5D4A] rounded-full tk-inline-srq-bar").style(
                    f"width: {progress_pct}%;"
                )

            with ui.element("div").classes(
                "w-full bg-[#FBF9F5] border border-[#E2DDD3] rounded-xl p-4 flex flex-col gap-1.5"
            ):
                ui.label("Dalam 30 hari terakhir").classes("text-xs text-[#55605B]")
                ui.label(strip_question_number(SRQ20_QUESTIONS[step])).classes(
                    "text-[15px] font-medium text-[#1B2320] leading-relaxed"
                )

            with ui.row().classes("w-full gap-2.5 no-wrap"):
                tidak_selected = current_answer == 0
                ya_selected = current_answer == 1
                ui.button(
                    "Tidak",
                    icon="check" if tidak_selected else None,
                    color=None if tidak_selected else "secondary",
                    on_click=lambda: pick_answer(0),
                ).props(
                    ("unelevated" if tidak_selected else "outline")
                    + f' no-caps aria-pressed="{"true" if tidak_selected else "false"}"'
                ).classes("tk-choice-btn flex-1 " + ("tk-primary-btn" if tidak_selected else "tk-surface"))

                ui.button(
                    "Ya",
                    icon="check" if ya_selected else None,
                    color=None if ya_selected else "secondary",
                    on_click=lambda: pick_answer(1),
                ).props(
                    ("unelevated" if ya_selected else "outline")
                    + f' no-caps aria-pressed="{"true" if ya_selected else "false"}"'
                ).classes("tk-choice-btn flex-1 " + ("tk-primary-btn" if ya_selected else "tk-surface"))

            with ui.row().classes("w-full items-center justify-between gap-2 pt-0.5 flex-wrap"):
                with ui.row().classes("items-center gap-1"):
                    prev_btn = ui.button(
                        "Sebelumnya",
                        icon="chevron_left",
                        on_click=lambda: move_step(-1),
                    ).props("flat no-caps color=secondary").classes("min-h-[44px] px-2.5 rounded-lg text-xs font-medium")
                    if step == 0:
                        prev_btn.disable()

                    if step < total_q - 1:
                        ui.button(
                            "Lewati",
                            on_click=lambda: move_step(1),
                        ).props("flat no-caps color=secondary").classes("min-h-[44px] px-2.5 rounded-lg text-xs font-medium")

                if answered_count == total_q:
                    ui.button(
                        "Lihat Hasil Skrining",
                        icon="analytics",
                        color=None,
                        on_click=finish_inline_srq,
                    ).props("unelevated no-caps").classes(
                        "tk-primary-btn min-h-[44px] px-4 rounded-xl text-xs font-semibold w-full sm:w-auto"
                    )
                else:
                    ui.button(
                        "Tampilan 20 soal",
                        on_click=lambda: navigate("screening"),
                    ).props("flat no-caps color=primary").classes(
                        "min-h-[44px] px-2.5 rounded-lg text-xs font-medium"
                    )

    def mount_advice_card_deck(card_key: str, cards: list[dict]) -> None:
        """Render an isolated, instant client-side 1-tip-per-card advice deck inside chat."""

        @ui.refreshable
        def _deck() -> None:
            total = len(cards)
            step = min(max(state["advice_card_steps"].get(card_key, 0), 0), total - 1)
            card = cards[step]
            pct = int(round(((step + 1) / total) * 100))

            def step_by(delta: int) -> None:
                state["advice_card_steps"][card_key] = min(max(step + delta, 0), total - 1)
                _deck.refresh()

            async def guide_this_step() -> None:
                if state["busy"]:
                    return
                display = f"Tolong pandu langkah ini: {card['title']}"
                prompt = (
                    f"Tolong pandu saya secara singkat dan praktis untuk menerapkan saran "
                    f"'{card['title']}' ({card['body']}). Berikan panduan 2-3 langkah mikro yang "
                    "ringkas dan langsung bisa diikuti, tanpa teks panjang."
                )
                await send_message(prompt, display_text=display)

            with ui.element("section").props(
                f'aria-label="Kartu saran {step + 1} dari {total}"'
            ).classes(
                "w-full tk-surface border border-[#E2DDD3] rounded-2xl p-4 sm:p-5 mt-1.5 flex flex-col gap-3 tk-view-swap"
            ):
                with ui.row().classes("w-full items-center justify-between gap-2"):
                    ui.label(f"Saran {step + 1} dari {total}").classes(
                        "text-xs font-medium text-[#55605B]"
                    )
                    ui.label(f"{step + 1}/{total}").classes(
                        "text-xs font-semibold text-[#1F5D4A]"
                    )

                with ui.element("div").props(
                    f'role="progressbar" aria-label="Posisi kartu saran" '
                    f'aria-valuemin="1" aria-valuemax="{total}" aria-valuenow="{step + 1}"'
                ).classes("w-full h-1 bg-[#E9F2EE] rounded-full overflow-hidden"):
                    ui.element("div").classes(
                        "h-full bg-[#1F5D4A] rounded-full tk-inline-srq-bar"
                    ).style(f"width: {pct}%;")

                with ui.element("div").classes(
                    "w-full bg-[#FBF9F5] border border-[#E2DDD3] rounded-xl p-4 flex flex-col gap-1.5"
                ):
                    ui.label(card.get("title", "")).classes(
                        "tk-serif text-lg font-semibold text-[#1B2320] leading-snug"
                    )
                    ui.label(card.get("body", "")).classes(
                        "text-[15px] text-[#1B2320] leading-relaxed"
                    )

                with ui.row().classes("w-full items-center justify-between gap-2 pt-0.5 flex-wrap"):
                    with ui.row().classes("items-center gap-1"):
                        prev_btn = ui.button(
                            "Sebelumnya",
                            icon="chevron_left",
                            on_click=lambda: step_by(-1),
                        ).props("flat no-caps color=secondary").classes(
                            "min-h-[44px] px-2.5 rounded-lg text-xs font-medium"
                        )
                        if step == 0:
                            prev_btn.disable()

                        next_btn = ui.button(
                            "Berikutnya",
                            on_click=lambda: step_by(1),
                        ).props("flat no-caps color=primary icon-right=chevron_right").classes(
                            "min-h-[44px] px-2.5 rounded-lg text-xs font-semibold"
                        )
                        if step >= total - 1:
                            next_btn.disable()

                    guide_btn = ui.button(
                        "Pandu langkah ini",
                        on_click=guide_this_step,
                    ).props("flat no-caps").classes("tk-followup-btn w-full sm:w-auto")
                    if state["busy"]:
                        guide_btn.disable()

        _deck()

    # -------------------- VIEW 1: CONVERSATION (CHAT-FIRST) --------------------
    @ui.refreshable
    def render_messages_area() -> None:
        if not state["chat_display"]:
            first = state["first_load"]
            emblem_cls = "tk-enter-emblem" if first else ""
            stroke_cls = "tk-enter-stroke" if first else ""
            title_cls = "tk-enter-title" if first else ""
            sub_cls = "tk-enter-subtitle" if first else ""

            with ui.element("div").classes(
                "w-full flex flex-col items-center justify-center text-center px-4 gap-2.5"
            ):
                # Minimalist 1-stroke botanical sprout + calm horizon emblem (<450B inline SVG, 0 layout shift)
                ui.html(
                    f"""
                    <div class="w-11 h-11 rounded-2xl bg-[#E9F2EE] border border-[#CFE2DA] text-[#1F5D4A] flex items-center justify-center mb-1 {emblem_cls}" aria-hidden="true">
                      <svg width="24" height="24" viewBox="0 0 24 24" fill="none">
                        <path class="{stroke_cls}" pathLength="100"
                              d="M4 18.5C7.5 16.8 16.5 16.8 20 18.5M12 17.2V8.5M12 12.5C9.2 12.5 7.2 10.3 7.5 7.5C10.3 7.2 12 9.4 12 12.5ZM12 10.8C14.6 10.8 16.6 8.8 16.4 6.2C13.8 6 12 8 12 10.8Z"
                              stroke="currentColor" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round"/>
                      </svg>
                    </div>
                    """,
                    sanitize=False,
                )
                ui.label("Ada yang sedang membebani pikiranmu?").classes(
                    f"tk-serif text-2xl sm:text-3xl font-semibold text-[#1B2320] {title_cls}"
                )
                ui.label("Ceritakan saja di bawah, atau ketik / untuk melihat daftar fitur.").classes(
                    f"text-sm text-[#55605B] {sub_cls}"
                )
            return

        # Flat, native-scrolling conversation stream (zero nested scrollboxes or cramped assistant cards)
        latest_screening_idx = next(
            (i for i in range(len(state["chat_display"]) - 1, -1, -1) if state["chat_display"][i].get("offer_screening")),
            -1,
        )
        with ui.element("div").classes("w-full flex flex-col gap-5 py-2"):
            for idx, msg in enumerate(state["chat_display"]):
                if msg["role"] == "user":
                    with ui.element("div").classes("w-full flex justify-end"):
                        with ui.element("div").classes(
                            "bg-[#1F5D4A] text-white rounded-2xl rounded-br-sm px-4 py-2.5 max-w-[85%] sm:max-w-[78%]"
                        ):
                            ui.label(msg["content"]).classes("whitespace-pre-wrap text-sm leading-relaxed")
                else:
                    with ui.element("article").classes("w-full flex flex-col gap-1.5 min-w-0"):
                        ui.label("TenangKampus").classes("text-xs font-semibold text-[#1F5D4A]")
                        if msg.get("is_error"):
                            with ui.element("div").classes(
                                "w-full bg-[#FDF2F2] text-[#8C1D18] border border-[#E8B4B4] rounded-xl px-4 py-3"
                            ):
                                ui.markdown(
                                    msg["content"],
                                    extras=["fenced-code-blocks", "tables"],
                                ).classes("tk-markdown text-sm")
                        else:
                            ui.markdown(
                                msg["content"],
                                extras=["fenced-code-blocks", "tables"],
                            ).classes("tk-markdown text-[15px] text-[#1B2320] w-full")

                        if msg.get("crisis_triggered"):
                            ui.label("Guardrail krisis aktif: prioritaskan kontak darurat di atas.").classes(
                                "text-xs bg-[#FDF2F2] text-[#8C1D18] border border-[#E8B4B4] rounded-lg px-3 py-2 mt-1 w-full"
                            )
                        if msg.get("offer_screening"):
                            if idx == latest_screening_idx:
                                render_inline_srq_card()
                            else:
                                with ui.row().classes(
                                    "items-center justify-between gap-3 bg-[#FBF9F5] border border-[#E2DDD3] rounded-xl px-4 py-2 mt-1 w-full flex-wrap"
                                ):
                                    ui.label("Kuesioner WHO SRQ-20").classes("text-xs font-medium text-[#55605B]")
                                    ui.button(
                                        "Buka Tampilan Penuh",
                                        icon="fact_check",
                                        on_click=lambda: navigate("screening"),
                                    ).props("flat no-caps color=primary").classes(
                                        "min-h-[44px] px-3 rounded-lg text-xs font-semibold"
                                    )
                        advice_cards = msg.get("advice_cards") or []
                        if advice_cards and not msg.get("crisis_triggered") and not msg.get("offer_screening"):
                            card_key = str(msg.get("id") or f"msg_{idx}")
                            mount_advice_card_deck(card_key, advice_cards)
                        is_latest_msg = idx == len(state["chat_display"]) - 1
                        followups = msg.get("suggestions") or []
                        if (
                            is_latest_msg
                            and followups
                            and not advice_cards
                            and not state["busy"]
                            and not msg.get("crisis_triggered")
                            and not msg.get("offer_screening")
                        ):
                            with ui.element("div").props(
                                'role="group" aria-label="Pilihan langkah lanjutan"'
                            ).classes("w-full flex flex-col gap-1.5 mt-1.5 tk-view-swap"):
                                ui.label("Langkah lanjutan").classes("text-xs text-[#55605B]")
                                with ui.row().classes("w-full gap-2 flex-wrap"):
                                    for option_text in followups:
                                        ui.button(
                                            option_text,
                                            on_click=lambda _, s=option_text: send_message(s),
                                        ).props("flat no-caps").classes("tk-followup-btn")

            if state["busy"]:
                with ui.row().classes("items-center gap-2 text-[#1F5D4A] py-1"):
                    ui.spinner("dots", size="sm")
                    ui.label("Menyiapkan jawaban...").classes("text-xs")

        ui.run_javascript("window.scrollTo({top: document.body.scrollHeight, behavior: 'smooth'});")

    def render_chat_view() -> None:
        first = state["first_load"]
        composer_anim = "tk-enter-composer" if first else ""
        horizon_anim = "tk-enter-horizon" if first else "opacity-35"
        caption_anim = "tk-enter-caption" if first else ""
        initial_mode = "has-messages" if state["chat_display"] else "is-empty"

        with ui.element("div").classes(f"tk-chat-shell {initial_mode}") as chat_shell:
            state["chat_shell"] = chat_shell

            with ui.element("div").classes("w-full tk-messages-slot"):
                render_messages_area()

            # Desktop empty: centered in viewport with downward slash list; otherwise fixed bottom
            with ui.element("div").classes("tk-composer-dock"):
                with ui.element("div").classes("w-full max-w-2xl mx-auto flex flex-col gap-1.5"):
                    with ui.element("div").classes(f"relative w-full {composer_anim}"):
                        ui.element("div").classes(
                            f"h-[2px] w-16 mx-auto mb-1.5 rounded-full bg-[#1F5D4A] pointer-events-none hidden sm:block {horizon_anim}"
                        )

                        @ui.refreshable
                        def render_slash_menu() -> None:
                            if state["slash_dismissed"]:
                                return
                            matches = match_slash_commands(state["draft_text"])
                            if not matches:
                                return
                            active_idx = min(state["slash_index"], len(matches) - 1)
                            with ui.element("div").props(
                                'role="listbox" aria-label="Pintasan perintah"'
                            ).classes("tk-slash-menu"):
                                for idx, item in enumerate(matches):
                                    sel_cls = "is-selected" if idx == active_idx else ""
                                    with ui.element("div").on(
                                        "click",
                                        lambda _, c=item: execute_slash_command(c),
                                    ).props('role="option" tabindex="0"').classes(f"tk-slash-option {sel_cls}"):
                                        ui.icon(item["icon"], size="18px", color="primary").classes("shrink-0")
                                        with ui.element("div").classes("tk-slash-text"):
                                            ui.label(item["cmd"]).classes(
                                                "text-sm font-semibold text-[#1B2320] leading-tight"
                                            )
                                            ui.label(item["desc"]).classes(
                                                "text-xs text-[#55605B] leading-snug"
                                            )

                        with ui.element("div").classes("tk-slash-anchor"):
                            render_slash_menu()

                        with ui.row().classes(
                            "w-full items-center gap-1.5 sm:gap-2 tk-surface border border-[#E2DDD3] rounded-2xl p-1.5 sm:p-2 shadow-sm no-wrap"
                        ):
                            chat_input = (
                                ui.input(placeholder="Ceritakan sesuatu... (ketik /)")
                                .props('borderless dense aria-label="Tulis pesan untuk TenangKampus"')
                                .classes("flex-1 min-w-0 px-2 text-sm")
                            )

                            async def execute_slash_command(cmd_item: dict) -> None:
                                chat_input.value = ""
                                state["draft_text"] = ""
                                state["slash_index"] = 0
                                state["slash_dismissed"] = False
                                render_slash_menu.refresh()

                                action = cmd_item["action"]
                                if action == "inline:screening":
                                    open_inline_screening_in_chat()
                                elif action == "view:screening":
                                    navigate("screening")
                                elif action == "view:counseling":
                                    navigate("counseling")
                                elif action == "clear":
                                    clear_chat()
                                elif action.startswith("prompt:"):
                                    await send_message(action[len("prompt:"):])

                            def on_input_change(e) -> None:
                                state["draft_text"] = e.value or ""
                                state["slash_index"] = 0
                                state["slash_dismissed"] = False
                                render_slash_menu.refresh()

                            def move_slash_selection(delta: int) -> None:
                                matches = match_slash_commands(state["draft_text"])
                                if not matches or state["slash_dismissed"]:
                                    return
                                state["slash_index"] = (state["slash_index"] + delta) % len(matches)
                                render_slash_menu.refresh()

                            def dismiss_slash() -> None:
                                if match_slash_commands(state["draft_text"]) and not state["slash_dismissed"]:
                                    state["slash_dismissed"] = True
                                    render_slash_menu.refresh()

                            chat_input.on_value_change(on_input_change)
                            chat_input.on("keydown.down.prevent", lambda _: move_slash_selection(1))
                            chat_input.on("keydown.up.prevent", lambda _: move_slash_selection(-1))
                            chat_input.on("keydown.esc", lambda _: dismiss_slash())

                            async def submit_input() -> None:
                                val = (chat_input.value or "").strip()
                                if not val or state["busy"]:
                                    return

                                if val.startswith("/"):
                                    matches = match_slash_commands(val)
                                    if matches and not state["slash_dismissed"]:
                                        idx = min(state["slash_index"], len(matches) - 1)
                                        await execute_slash_command(matches[idx])
                                        return

                                chat_input.value = ""
                                state["draft_text"] = ""
                                state["slash_index"] = 0
                                state["slash_dismissed"] = False
                                render_slash_menu.refresh()
                                await send_message(val)

                            chat_input.on("keydown.enter", submit_input)
                            ui.button("Kirim", icon="send", color=None, on_click=submit_input).props(
                                'unelevated no-caps aria-label="Kirim pesan"'
                            ).classes("tk-primary-btn min-h-[44px] px-4 rounded-xl text-sm font-medium shrink-0")

                    ui.label(
                        "Bukan diagnosis medis. Darurat: Healing119 (119 ext. 8)."
                    ).classes(f"text-[11px] text-[#55605B] text-center w-full leading-tight {caption_anim}")

    # -------------------- VIEW 2: ON-DEMAND SRQ-20 SCREENING --------------------
    @ui.refreshable
    def render_screening_view() -> None:
        if state["view"] != "screening":
            return

        answered_count = sum(1 for a in state["srq_answers"] if a is not None)

        with ui.column().classes("w-full gap-4"):
            with ui.row().classes("w-full items-center justify-between gap-2 flex-wrap"):
                ui.button(
                    "Kembali ke Percakapan",
                    icon="arrow_back",
                    on_click=lambda: navigate("chat"),
                ).props("flat no-caps color=primary").classes("min-h-[44px] px-3 rounded-lg text-sm font-medium")

                ui.label(f"Terjawab {answered_count} / {len(SRQ20_QUESTIONS)}").classes(
                    "text-xs font-semibold text-[#1F5D4A] bg-[#E9F2EE] px-3 py-1.5 rounded-lg"
                )

            with ui.element("div").classes(
                "w-full tk-surface border border-[#E2DDD3] rounded-2xl p-5 sm:p-6 flex flex-col gap-4"
            ):
                with ui.column().classes("gap-1"):
                    ui.label("Skrining Awal WHO SRQ-20").classes(
                        "tk-serif text-2xl font-semibold text-[#1B2320]"
                    )
                    ui.label(
                        f"Jawab berdasarkan gejala 30 hari terakhir (Ya = 1, Tidak = 0, ambang Kemenkes >= {SRQ20_CUTOFF})."
                    ).classes("text-sm text-[#55605B]")

                with ui.column().classes("w-full gap-2.5"):
                    for idx, question in enumerate(SRQ20_QUESTIONS):
                        current = state["srq_answers"][idx]
                        with ui.row().classes(
                            "w-full items-center justify-between gap-2.5 p-3 sm:p-3.5 rounded-xl bg-[#FBF9F5] border border-[#E2DDD3] flex-wrap sm:flex-nowrap"
                        ):
                            ui.label(question).classes("text-sm text-[#1B2320] leading-snug w-full sm:flex-1")

                            with ui.row().classes("gap-2 w-full sm:w-auto shrink-0 no-wrap"):
                                def make_setter(q_index: int, value: int):
                                    def _set() -> None:
                                        state["srq_answers"][q_index] = value
                                        persist_srq_state()
                                        render_screening_view.refresh()
                                    return _set

                                tidak_props = "unelevated" if current == 0 else "outline"
                                ya_props = "unelevated" if current == 1 else "outline"
                                ui.button(
                                    "Tidak",
                                    color=None if current == 0 else "secondary",
                                    on_click=make_setter(idx, 0),
                                ).props(tidak_props).classes(
                                    "tk-choice-btn flex-1 sm:flex-none tk-surface"
                                    if current != 0
                                    else "tk-choice-btn flex-1 sm:flex-none tk-primary-btn"
                                )
                                ui.button(
                                    "Ya",
                                    color=None if current == 1 else "secondary",
                                    on_click=make_setter(idx, 1),
                                ).props(ya_props).classes(
                                    "tk-choice-btn flex-1 sm:flex-none tk-surface"
                                    if current != 1
                                    else "tk-choice-btn flex-1 sm:flex-none tk-primary-btn"
                                )

                with ui.row().classes("w-full items-center justify-between gap-3 pt-2 flex-wrap"):
                    def reset_srq() -> None:
                        state["srq_answers"] = [None] * len(SRQ20_QUESTIONS)
                        state["srq_result"] = None
                        state["inline_srq_step"] = 0
                        persist_srq_state()
                        render_screening_view.refresh()

                    def compute_srq() -> None:
                        unanswered = [i + 1 for i, v in enumerate(state["srq_answers"]) if v is None]
                        if unanswered:
                            first_missing = ", ".join(str(n) for n in unanswered[:5])
                            suffix = "..." if len(unanswered) > 5 else ""
                            ui.notify(
                                f"Belum dijawab: {len(unanswered)} nomor ({first_missing}{suffix}).",
                                type="warning",
                            )
                            return
                        answers = [int(v) for v in state["srq_answers"]]
                        state["srq_result"] = {"answers": answers, "result": score_srq20(answers)}
                        persist_srq_state()
                        render_screening_view.refresh()

                    ui.button("Ulangi", icon="refresh", on_click=reset_srq).props(
                        "flat no-caps color=secondary"
                    ).classes("min-h-[44px] px-4 rounded-xl text-sm")
                    ui.button("Lihat Hasil Skrining", icon="analytics", color=None, on_click=compute_srq).props(
                        "unelevated no-caps"
                    ).classes("tk-primary-btn min-h-[44px] px-5 rounded-xl text-sm font-semibold")

            if state["srq_result"]:
                res = state["srq_result"]["result"]
                answers = state["srq_result"]["answers"]
                status_text = (
                    "Indikasi Krisis (Item 17)"
                    if res["crisis_flag"]
                    else ("Di Atas Ambang" if res["total_score"] >= res["cutoff"] else "Di Bawah Ambang")
                )
                status_color = (
                    "text-[#8C1D18]"
                    if res["crisis_flag"]
                    else ("text-[#A84A28]" if res["total_score"] >= res["cutoff"] else "text-[#1F5D4A]")
                )

                with ui.element("div").classes(
                    "w-full tk-surface border border-[#E2DDD3] rounded-2xl p-5 sm:p-6 flex flex-col gap-4"
                ):
                    ui.label("Hasil Skrining WHO SRQ-20").classes(
                        "tk-serif text-xl font-semibold text-[#1B2320]"
                    )

                    with ui.row().classes("w-full gap-3 flex-wrap"):
                        for m_title, m_val, m_cls in [
                            ("Skor Total", f"{res['total_score']} / {res['max_score']}", "text-[#1B2320]"),
                            ("Ambang Batas", f">= {res['cutoff']}", "text-[#55605B]"),
                            ("Status", status_text, status_color),
                        ]:
                            with ui.element("div").classes(
                                "flex-1 min-w-[160px] bg-[#FBF9F5] border border-[#E2DDD3] rounded-xl p-4"
                            ):
                                ui.label(m_title).classes("text-xs text-[#55605B] font-medium")
                                ui.label(m_val).classes(f"text-xl font-bold mt-1 {m_cls}")

                    if res["crisis_flag"]:
                        with ui.element("div").classes(
                            "w-full bg-[#FDF2F2] border border-[#E8B4B4] rounded-xl p-4 flex flex-col gap-2"
                        ):
                            ui.markdown(res["recommendation"]).classes("tk-markdown text-sm text-[#8C1D18]")
                            ui.markdown(
                                "**Bantuan Darurat Segera:**\n"
                                + lookup_counseling_services(kategori="darurat")
                            ).classes("tk-markdown text-sm text-[#8C1D18]")
                    elif res["total_score"] >= res["cutoff"]:
                        with ui.element("div").classes(
                            "w-full bg-[#FDF6EC] border border-[#E5C79E] rounded-xl p-4"
                        ):
                            ui.markdown(res["recommendation"]).classes("tk-markdown text-sm text-[#7C3A16]")
                    else:
                        with ui.element("div").classes(
                            "w-full bg-[#E9F2EE] border border-[#BFD9CE] rounded-xl p-4"
                        ):
                            ui.markdown(res["recommendation"]).classes("tk-markdown text-sm text-[#174839]")

                    ui.plotly(_build_factor_chart(res, dark=state["dark_mode"])).classes("w-full")
                    ui.label(f"{SRQ20_REFERENCE} {DISCLAIMER_SHORT}").classes(
                        "text-xs text-[#55605B] leading-relaxed"
                    )

                    if not res["crisis_flag"]:
                        async def discuss_in_chat() -> None:
                            prompt = (
                                f"Saya baru mengisi kuesioner WHO SRQ-20 dengan 20 jawaban biner {answers}. "
                                "Tolong hitung skornya menggunakan tool skrining, jelaskan profil 5 faktor "
                                "gejalanya, berikan saran teknik relaksasi yang relevan, dan tampilkan "
                                "layanan konseling jika skor saya >= 6."
                            )
                            human_label = (
                                f"Saya sudah menyelesaikan kuesioner WHO SRQ-20 (Skor: {res['total_score']}/{res['max_score']}). "
                                "Tolong jelaskan hasilnya dan saran langkah selanjutnya."
                            )
                            navigate("chat")
                            await send_message(prompt, display_text=human_label)

                        ui.button(
                            "Diskusikan Hasil di Percakapan",
                            icon="forum",
                            color=None,
                            on_click=discuss_in_chat,
                        ).props("unelevated no-caps").classes(
                            "tk-primary-btn w-full min-h-[44px] rounded-xl text-sm font-semibold"
                        )

    # -------------------- VIEW 3: COUNSELING DIRECTORY --------------------
    @ui.refreshable
    def render_counseling_view() -> None:
        if state["view"] != "counseling":
            return

        rows = _load_counseling_rows()
        categories = ["Semua"] + sorted({r.get("kategori", "") for r in rows if r.get("kategori")})
        q = state["counseling_query"].strip().lower()
        cat = state["counseling_category"]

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

        with ui.column().classes("w-full gap-4"):
            with ui.row().classes("w-full items-center justify-between gap-2 flex-wrap"):
                ui.button(
                    "Kembali ke Percakapan",
                    icon="arrow_back",
                    on_click=lambda: navigate("chat"),
                ).props("flat no-caps color=primary").classes("min-h-[44px] px-3 rounded-lg text-sm font-medium")
                ui.label(f"{len(filtered)} layanan").classes("text-xs text-[#55605B]")

            with ui.element("div").classes(
                "w-full tk-surface border border-[#E2DDD3] rounded-2xl p-5 sm:p-6 flex flex-col gap-4"
            ):
                ui.label("Layanan Konseling").classes("tk-serif text-2xl font-semibold text-[#1B2320]")

                with ui.row().classes("w-full gap-3 flex-wrap"):
                    ui.select(
                        categories,
                        value=cat,
                        label="Kategori",
                        on_change=lambda e: (
                            state.__setitem__("counseling_category", e.value),
                            render_counseling_view.refresh(),
                        ),
                    ).props("outlined dense").classes("w-full sm:w-48")
                    ui.input(
                        value=state["counseling_query"],
                        placeholder="Cari layanan, wilayah, atau biaya...",
                        on_change=lambda e: (
                            state.__setitem__("counseling_query", e.value or ""),
                            render_counseling_view.refresh(),
                        ),
                    ).props("outlined dense clearable").classes("flex-1 min-w-[200px]")

                if not filtered:
                    with ui.element("div").classes(
                        "w-full bg-[#FBF9F5] border border-[#E2DDD3] rounded-xl p-6 text-center"
                    ):
                        ui.label("Tidak ada layanan yang cocok.").classes("text-sm font-medium text-[#1B2320]")
                else:
                    with ui.column().classes("w-full gap-3"):
                        for item in filtered:
                            is_emergency = item.get("kategori", "").lower() == "darurat"
                            card_cls = (
                                "bg-[#FDF2F2] border-[#E8B4B4]"
                                if is_emergency
                                else "bg-[#FBF9F5] border-[#E2DDD3]"
                            )
                            with ui.element("div").classes(
                                f"w-full rounded-xl border p-4 flex flex-col gap-1 {card_cls}"
                            ):
                                with ui.row().classes("w-full items-baseline justify-between gap-2 flex-wrap"):
                                    ui.label(item.get("nama_layanan", "")).classes(
                                        "text-base font-semibold text-[#1B2320]"
                                    )
                                    ui.label(
                                        f"{item.get('kategori', '')} | {item.get('wilayah', '')} | {item.get('biaya', '')}"
                                    ).classes("text-xs text-[#55605B]")
                                ui.label(f"Kontak: {item.get('kontak', '')}").classes(
                                    "text-sm font-medium text-[#1F5D4A]"
                                )
                                ui.label(f"Jam: {item.get('jam_layanan', '')}").classes("text-xs text-[#55605B]")
                                if item.get("keterangan"):
                                    ui.label(item["keterangan"]).classes("text-xs text-[#1B2320]")

    @ui.refreshable
    def render_stage() -> None:
        stage_body.clear()
        swap_cls = "" if state["first_load"] else "tk-view-swap"
        with stage_body:
            with ui.element("div").classes(f"w-full {swap_cls}"):
                if state["view"] == "chat":
                    render_chat_view()
                elif state["view"] == "screening":
                    render_screening_view()
                else:
                    render_counseling_view()
        state["first_load"] = False

    render_stage()


if __name__ in {"__main__", "__mp_main__"}:
    ui.run(
        title="TenangKampus: Asisten Manajemen Stres Mahasiswa",
        language="id",
        port=int(os.getenv("PORT", "8080")),
        show=os.getenv("NICEGUI_NO_BROWSER") != "1",
        reload=False,
        storage_secret=get_or_create_storage_secret(),
        session_middleware_kwargs={"max_age": 60 * 60 * 24 * 30, "same_site": "lax"},
    )
