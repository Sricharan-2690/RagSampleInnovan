"""
CHAT STORE (SQLite)
-------------------
Persists chats so they survive app restarts and can be resumed from the sidebar.

Database: output/chats.db (override with CHAT_DB_PATH). Python's built-in
sqlite3 — no server, no extra dependency.

Tables
    chats(id, title, collection, created_at, updated_at)
    messages(id, chat_id, role, content, tool_trace, created_at)

tool_trace is a JSON list of {"tool", "input", "output"} dicts (the agent's
tool calls for that answer), so the trace expander can be shown again later.
"""

import json
import os
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = Path(os.getenv("CHAT_DB_PATH", str(PROJECT_ROOT / "output" / "chats.db")))

_SCHEMA = """
CREATE TABLE IF NOT EXISTS chats (
    id          TEXT PRIMARY KEY,
    title       TEXT NOT NULL,
    collection  TEXT,
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    chat_id     TEXT NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
    role        TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content     TEXT NOT NULL,
    tool_trace  TEXT,
    created_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_chat ON messages(chat_id, id);
CREATE INDEX IF NOT EXISTS idx_chats_updated ON chats(updated_at DESC);
"""

_initialized = False


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def _connect():
    """New connection per call (safe across Streamlit's script threads)."""
    global _initialized
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        if not _initialized:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.executescript(_SCHEMA)
            _initialized = True
        yield conn
        conn.commit()
    finally:
        conn.close()


# -----------------------------
# Chats
# -----------------------------
def create_chat(collection: Optional[str] = None, title: str = "New chat") -> str:
    chat_id = uuid.uuid4().hex
    now = _now()
    with _connect() as conn:
        conn.execute(
            "INSERT INTO chats (id, title, collection, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
            (chat_id, title, collection, now, now),
        )
    return chat_id


def list_chats(limit: int = 50) -> List[Dict[str, Any]]:
    """Most recently active chats first."""
    with _connect() as conn:
        rows = conn.execute(
            "SELECT id, title, collection, created_at, updated_at FROM chats "
            "ORDER BY updated_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]


def get_chat(chat_id: str) -> Optional[Dict[str, Any]]:
    with _connect() as conn:
        row = conn.execute(
            "SELECT id, title, collection, created_at, updated_at FROM chats WHERE id = ?",
            (chat_id,),
        ).fetchone()
    return dict(row) if row else None


def update_chat_collection(chat_id: str, collection: Optional[str]) -> None:
    with _connect() as conn:
        conn.execute("UPDATE chats SET collection = ? WHERE id = ?", (collection, chat_id))


def rename_chat(chat_id: str, title: str) -> None:
    with _connect() as conn:
        conn.execute("UPDATE chats SET title = ? WHERE id = ?", (title, chat_id))


def delete_chat(chat_id: str) -> None:
    with _connect() as conn:
        conn.execute("DELETE FROM messages WHERE chat_id = ?", (chat_id,))
        conn.execute("DELETE FROM chats WHERE id = ?", (chat_id,))


# -----------------------------
# Messages
# -----------------------------
def add_message(chat_id: str, role: str, content: str,
                tool_trace: Optional[List[Dict[str, Any]]] = None) -> None:
    now = _now()
    with _connect() as conn:
        conn.execute(
            "INSERT INTO messages (chat_id, role, content, tool_trace, created_at) VALUES (?, ?, ?, ?, ?)",
            (chat_id, role, content, json.dumps(tool_trace) if tool_trace else None, now),
        )
        conn.execute("UPDATE chats SET updated_at = ? WHERE id = ?", (now, chat_id))


def get_messages(chat_id: str) -> List[Dict[str, Any]]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT role, content, tool_trace, created_at FROM messages WHERE chat_id = ? ORDER BY id",
            (chat_id,),
        ).fetchall()
    messages = []
    for r in rows:
        msg = dict(r)
        msg["tool_trace"] = json.loads(msg["tool_trace"]) if msg["tool_trace"] else []
        messages.append(msg)
    return messages


def make_title(first_prompt: str, max_len: int = 60) -> str:
    title = " ".join(first_prompt.split())
    return title if len(title) <= max_len else title[: max_len - 1].rstrip() + "…"
