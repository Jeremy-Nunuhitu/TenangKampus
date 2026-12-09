"""Thread-safe, per-user SQLite chat history persistence for TenangKampus."""

from contextlib import contextmanager
import json
from pathlib import Path
import re
import sqlite3
import threading
import time
import uuid

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

DEFAULT_HISTORY_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "chat_history.db"
DEFAULT_THREAD_TITLE = "Percakapan baru"


def derive_thread_title(text: str, max_len: int = 44) -> str:
    """Create a concise single-line thread title from the first user message."""
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    if not cleaned:
        return DEFAULT_THREAD_TITLE
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max_len - 3].rstrip() + "..."


def messages_to_langchain(messages: list[dict], max_messages: int = 24) -> list[BaseMessage]:
    """Reconstruct bounded LangChain message history from persisted records."""
    valid = [m for m in messages if not m.get("is_error") and m.get("role") in ("user", "assistant")]
    window = valid[-max_messages:] if max_messages > 0 else valid
    lc_msgs: list[BaseMessage] = []
    for msg in window:
        if msg["role"] == "user":
            text = (msg.get("llm_content") or msg.get("content") or "").strip()
            if text:
                lc_msgs.append(HumanMessage(content=text))
        else:
            text = (msg.get("content") or "").strip()
            cards = msg.get("advice_cards") or []
            if cards:
                card_summary = "; ".join(
                    f"{c.get('title', '')}: {c.get('body', '')}" for c in cards if c.get("title")
                )
                if card_summary:
                    text = f"{text}\n(Kartu saran: {card_summary})".strip()
            if text:
                lc_msgs.append(AIMessage(content=text))
    return lc_msgs


class ChatHistoryStore:
    """SQLite-backed conversation store strictly scoped by opaque per-user ID."""

    def __init__(self, db_path: Path = DEFAULT_HISTORY_DB_PATH):
        self.db_path = Path(db_path)
        self._init_lock = threading.Lock()
        self._initialized = False
        self._ensure_schema()

    @contextmanager
    def _connect(self):
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute("PRAGMA busy_timeout = 5000")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _ensure_schema(self) -> None:
        if self._initialized:
            return
        with self._init_lock:
            if self._initialized:
                return
            with self._connect() as conn:
                conn.execute("PRAGMA journal_mode = WAL")
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS threads (
                        id TEXT PRIMARY KEY,
                        user_id TEXT NOT NULL,
                        title TEXT NOT NULL,
                        srq_answers TEXT,
                        srq_result TEXT,
                        created_at REAL NOT NULL,
                        updated_at REAL NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS idx_threads_user_updated
                        ON threads (user_id, updated_at DESC);

                    CREATE TABLE IF NOT EXISTS messages (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        thread_id TEXT NOT NULL,
                        user_id TEXT NOT NULL,
                        role TEXT NOT NULL,
                        content TEXT NOT NULL,
                        llm_content TEXT,
                        tools_used TEXT NOT NULL DEFAULT '[]',
                        advice_cards TEXT NOT NULL DEFAULT '[]',
                        suggestions TEXT NOT NULL DEFAULT '[]',
                        crisis_triggered INTEGER NOT NULL DEFAULT 0,
                        offer_screening INTEGER NOT NULL DEFAULT 0,
                        is_error INTEGER NOT NULL DEFAULT 0,
                        created_at REAL NOT NULL,
                        FOREIGN KEY (thread_id) REFERENCES threads(id) ON DELETE CASCADE
                    );
                    CREATE INDEX IF NOT EXISTS idx_messages_thread
                        ON messages (thread_id, id ASC);
                    """
                )
                # Lightweight forward-compatible migration for existing databases.
                existing_cols = {
                    r["name"] for r in conn.execute("PRAGMA table_info(messages)").fetchall()
                }
                if "advice_cards" not in existing_cols:
                    conn.execute("ALTER TABLE messages ADD COLUMN advice_cards TEXT NOT NULL DEFAULT '[]'")
                if "suggestions" not in existing_cols:
                    conn.execute("ALTER TABLE messages ADD COLUMN suggestions TEXT NOT NULL DEFAULT '[]'")
            self._initialized = True

    @staticmethod
    def _validate_user_id(user_id: str) -> str:
        uid = (user_id or "").strip()
        if not uid:
            raise ValueError("user_id harus diisi.")
        return uid

    def create_thread(self, user_id: str, title: str = DEFAULT_THREAD_TITLE) -> dict:
        uid = self._validate_user_id(user_id)
        now = time.time()
        thread_id = uuid.uuid4().hex
        clean_title = derive_thread_title(title) if title != DEFAULT_THREAD_TITLE else DEFAULT_THREAD_TITLE
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO threads (id, user_id, title, srq_answers, srq_result, created_at, updated_at)
                VALUES (?, ?, ?, NULL, NULL, ?, ?)
                """,
                (thread_id, uid, clean_title, now, now),
            )
        return {
            "id": thread_id,
            "user_id": uid,
            "title": clean_title,
            "srq_answers": None,
            "srq_result": None,
            "created_at": now,
            "updated_at": now,
            "messages": [],
        }

    def list_threads(self, user_id: str, limit: int = 50) -> list[dict]:
        uid = self._validate_user_id(user_id)
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT t.id, t.title, t.created_at, t.updated_at,
                       COUNT(m.id) AS message_count
                FROM threads t
                LEFT JOIN messages m ON m.thread_id = t.id
                WHERE t.user_id = ?
                GROUP BY t.id
                ORDER BY t.updated_at DESC
                LIMIT ?
                """,
                (uid, limit),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_thread(self, user_id: str, thread_id: str) -> dict | None:
        uid = self._validate_user_id(user_id)
        if not thread_id:
            return None
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT id, user_id, title, srq_answers, srq_result, created_at, updated_at
                FROM threads
                WHERE id = ? AND user_id = ?
                """,
                (thread_id, uid),
            ).fetchone()
            if row is None:
                return None

            msg_rows = conn.execute(
                """
                SELECT id, role, content, llm_content, tools_used, advice_cards, suggestions,
                       crisis_triggered, offer_screening, is_error, created_at
                FROM messages
                WHERE thread_id = ? AND user_id = ?
                ORDER BY id ASC
                """,
                (thread_id, uid),
            ).fetchall()

        messages = []
        for m in msg_rows:
            try:
                tools = json.loads(m["tools_used"] or "[]")
            except json.JSONDecodeError:
                tools = []
            try:
                advice_cards = json.loads(m["advice_cards"] or "[]")
            except json.JSONDecodeError:
                advice_cards = []
            try:
                suggestions = json.loads(m["suggestions"] or "[]")
            except json.JSONDecodeError:
                suggestions = []
            messages.append(
                {
                    "id": m["id"],
                    "role": m["role"],
                    "content": m["content"],
                    "llm_content": m["llm_content"],
                    "tools_used": tools,
                    "advice_cards": advice_cards,
                    "suggestions": suggestions,
                    "crisis_triggered": bool(m["crisis_triggered"]),
                    "offer_screening": bool(m["offer_screening"]),
                    "is_error": bool(m["is_error"]),
                    "created_at": m["created_at"],
                }
            )

        return {
            "id": row["id"],
            "user_id": row["user_id"],
            "title": row["title"],
            "srq_answers": json.loads(row["srq_answers"]) if row["srq_answers"] else None,
            "srq_result": json.loads(row["srq_result"]) if row["srq_result"] else None,
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "messages": messages,
        }

    def append_message(
        self,
        user_id: str,
        thread_id: str,
        role: str,
        content: str,
        *,
        llm_content: str | None = None,
        tools_used: list[str] | None = None,
        advice_cards: list[dict[str, str]] | None = None,
        suggestions: list[str] | None = None,
        crisis_triggered: bool = False,
        offer_screening: bool = False,
        is_error: bool = False,
    ) -> dict:
        uid = self._validate_user_id(user_id)
        now = time.time()
        tools_list = list(tools_used or [])
        cards_list = list(advice_cards or [])
        suggestions_list = list(suggestions or [])
        with self._connect() as conn:
            owner = conn.execute(
                "SELECT title FROM threads WHERE id = ? AND user_id = ?",
                (thread_id, uid),
            ).fetchone()
            if owner is None:
                raise PermissionError("Thread tidak ditemukan atau bukan milik pengguna ini.")

            cur = conn.execute(
                """
                INSERT INTO messages (
                    thread_id, user_id, role, content, llm_content,
                    tools_used, advice_cards, suggestions, crisis_triggered, offer_screening, is_error, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    thread_id,
                    uid,
                    role,
                    content,
                    llm_content,
                    json.dumps(tools_list, ensure_ascii=False),
                    json.dumps(cards_list, ensure_ascii=False),
                    json.dumps(suggestions_list, ensure_ascii=False),
                    int(bool(crisis_triggered)),
                    int(bool(offer_screening)),
                    int(bool(is_error)),
                    now,
                ),
            )

            new_title = owner["title"]
            if role == "user" and owner["title"] == DEFAULT_THREAD_TITLE:
                new_title = derive_thread_title(content)

            conn.execute(
                "UPDATE threads SET title = ?, updated_at = ? WHERE id = ? AND user_id = ?",
                (new_title, now, thread_id, uid),
            )
            msg_id = cur.lastrowid

        return {
            "id": msg_id,
            "role": role,
            "content": content,
            "llm_content": llm_content,
            "tools_used": tools_list,
            "advice_cards": cards_list,
            "suggestions": suggestions_list,
            "crisis_triggered": bool(crisis_triggered),
            "offer_screening": bool(offer_screening),
            "is_error": bool(is_error),
            "created_at": now,
        }

    def save_srq_state(
        self,
        user_id: str,
        thread_id: str,
        answers: list[int | None],
        result: dict | None,
    ) -> None:
        uid = self._validate_user_id(user_id)
        if not thread_id:
            return
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE threads
                SET srq_answers = ?, srq_result = ?, updated_at = ?
                WHERE id = ? AND user_id = ?
                """,
                (
                    json.dumps(answers),
                    json.dumps(result, ensure_ascii=False) if result is not None else None,
                    time.time(),
                    thread_id,
                    uid,
                ),
            )

    def delete_thread(self, user_id: str, thread_id: str) -> bool:
        uid = self._validate_user_id(user_id)
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM threads WHERE id = ? AND user_id = ?",
                (thread_id, uid),
            )
            return cur.rowcount > 0

    def clear_user_history(self, user_id: str) -> int:
        uid = self._validate_user_id(user_id)
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM threads WHERE user_id = ?", (uid,))
            return cur.rowcount
