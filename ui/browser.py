"""Browser bridge: signed cookie persistence and live '/' slash-command popup."""

import hashlib
import hmac
import os
from pathlib import Path
import re
import secrets

import streamlit as st

try:
    from streamlit.components.v2 import component as _st_component_v2
except ImportError:
    _st_component_v2 = None

BASE_DIR = Path(__file__).resolve().parent.parent
STORAGE_SECRET_PATH = BASE_DIR / "data" / ".storage_secret"
COOKIE_UID = "tk_uid"
COOKIE_THEME = "tk_theme"
COOKIE_THREAD = "tk_tid"
COOKIE_PROVIDER = "tk_provider"
COOKIE_MAX_AGE = 60 * 60 * 24 * 30
_HEX_32_RE = re.compile(r"^[0-9a-f]{32}$")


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


def read_request_cookies() -> dict[str, str]:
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


def sync_browser_cookies() -> None:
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


def render_slash_popup(commands: list[dict], dark: bool) -> dict | None:
    """Mount the live '/' command popup above st.chat_input and return picked command payload."""
    if _SLASH_POPUP is None:
        return None
    slash_res = _SLASH_POPUP(
        key="tk_slash_popup",
        data={
            "commands": [
                {"cmd": item["cmd"], "label": item["label"], "desc": item["desc"]}
                for item in commands
            ],
            "dark": bool(dark),
        },
        on_picked_change=lambda: None,
    )
    picked = getattr(slash_res, "picked", None)
    return picked if isinstance(picked, dict) else None
