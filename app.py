"""TenangKampus: Streamlit ASGI entrypoint with Open Graph link preview support."""

from functools import lru_cache
import html
from pathlib import Path

from starlette.requests import Request
from starlette.responses import FileResponse, HTMLResponse, Response
from starlette.routing import Route
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
OG_IMAGE_FILENAME = "og-preview-v2.jpg"
OG_IMAGE_PATH = BASE_DIR / "assets" / OG_IMAGE_FILENAME
OG_TITLE = "TenangKampus - Asisten Manajemen Stres Mahasiswa"
OG_DESCRIPTION = "Teman cerita, saran praktis, dan skrining WHO SRQ-20"


def extract_public_base_url(request: Request) -> str:
    """Resolve public scheme://host (respecting reverse-proxy forwarded headers)."""
    fwd_proto = request.headers.get("x-forwarded-proto", "").split(",")[0].strip().lower()
    scheme = fwd_proto if fwd_proto in ("http", "https") else request.url.scheme
    fwd_host = request.headers.get("x-forwarded-host", "").split(",")[0].strip()
    host = fwd_host or request.headers.get("host", "").strip() or request.url.netloc
    root_path = (request.scope.get("root_path") or "").rstrip("/")
    return f"{scheme}://{host}{root_path}".rstrip("/")


def build_og_head_html(base_url: str) -> str:
    """Build Open Graph & Twitter Card tags for WhatsApp and messaging link previews."""
    clean_base = (base_url or "").strip().rstrip("/")
    safe_url = html.escape(f"{clean_base}/" if clean_base else "/", quote=True)
    image_path = f"/assets/{OG_IMAGE_FILENAME}"
    image_url = f"{clean_base}{image_path}" if clean_base else image_path
    safe_img = html.escape(image_url, quote=True)
    safe_title = html.escape(OG_TITLE, quote=True)
    safe_desc = html.escape(OG_DESCRIPTION, quote=True)
    secure_tag = (
        f'\n    <meta property="og:image:secure_url" itemprop="image" content="{safe_img}" />'
        if clean_base.startswith("https://")
        else ""
    )
    return (
        f"    <title>{safe_title}</title>\n"
        f'    <meta name="twitter:card" content="summary_large_image" />\n'
        f'    <meta name="description" content="{safe_desc}" />\n'
        f'    <meta property="og:type" content="website" />\n'
        f'    <meta property="og:site_name" content="TenangKampus" />\n'
        f'    <meta property="og:url" content="{safe_url}" />\n'
        f'    <meta property="og:title" content="{safe_title}" />\n'
        f'    <meta property="og:description" content="{safe_desc}" />\n'
        f'    <meta property="og:image" itemprop="image" content="{safe_img}" />{secure_tag}\n'
        f'    <meta property="og:image:type" content="image/jpeg" />\n'
        f'    <meta property="og:image:width" content="1200" />\n'
        f'    <meta property="og:image:height" content="630" />\n'
        f'    <meta property="og:image:alt" content="TenangKampus" />\n'
        f'    <meta name="twitter:title" content="{safe_title}" />\n'
        f'    <meta name="twitter:description" content="{safe_desc}" />\n'
        f'    <meta name="twitter:image" content="{safe_img}" />'
    )


def inject_og_meta(index_html: str, base_url: str) -> str:
    """Inject Open Graph meta tags into Streamlit's initial index.html <head>."""
    head_tags = build_og_head_html(base_url)
    if "<title>Streamlit</title>" in index_html:
        return index_html.replace("<title>Streamlit</title>", head_tags.lstrip(), 1)
    if "</head>" in index_html:
        return index_html.replace("</head>", f"{head_tags}\n  </head>", 1)
    return index_html


@lru_cache(maxsize=1)
def _load_streamlit_index_html() -> str:
    index_path = Path(st.__file__).resolve().parent / "static" / "index.html"
    return index_path.read_text(encoding="utf-8")


async def serve_index_with_og(request: Request) -> Response:
    """Serve Streamlit index.html with Open Graph tags in the initial HTTP <head>."""
    rendered = inject_og_meta(_load_streamlit_index_html(), extract_public_base_url(request))
    return HTMLResponse(rendered, headers={"Cache-Control": "no-cache"})


async def serve_og_preview(request: Request) -> Response:
    """Serve OG preview JPEG for both GET and HEAD (required by WhatsApp crawler)."""
    if not OG_IMAGE_PATH.exists():
        return Response(status_code=404)
    return FileResponse(
        OG_IMAGE_PATH,
        media_type="image/jpeg",
        headers={"Cache-Control": "public, max-age=3600"},
    )


app = st.App(
    BASE_DIR / "ui_app.py",
    routes=[
        Route("/", serve_index_with_og, methods=["GET", "HEAD"]),
        Route(f"/assets/{OG_IMAGE_FILENAME}", serve_og_preview, methods=["GET", "HEAD"]),
    ],
)

if __name__ == "__main__":
    app.run()
