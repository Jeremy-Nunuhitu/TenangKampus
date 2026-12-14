"""Theme tokens, CSS loader, and static HTML snippets for TenangKampus."""

from pathlib import Path

STYLES_CSS_PATH = Path(__file__).resolve().parent / "styles.css"

_FONT_IMPORT = (
    "@import url('https://fonts.googleapis.com/css2?"
    "family=Newsreader:opsz,wght@6..72,500;6..72,600&"
    "family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');"
)

EMPTY_EMBLEM_HTML = (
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

_DARK_TOKENS = """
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

_LIGHT_TOKENS = """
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


def build_theme_css(dark: bool) -> str:
    """Return scoped Warm Editorial Wellness (light) or Warm Nocturnal Wellness (dark) CSS."""
    tokens = _DARK_TOKENS if dark else _LIGHT_TOKENS
    color_scheme = "dark" if dark else "light"
    # Read on each rerun so live edits to ui/styles.css apply immediately on refresh.
    base_css = STYLES_CSS_PATH.read_text(encoding="utf-8")
    return (
        "<style>\n"
        f"{_FONT_IMPORT}\n"
        ":root {\n"
        f"  color-scheme: {color_scheme};\n"
        f"{tokens}"
        "}\n"
        f"{base_css}\n"
        "</style>"
    )
