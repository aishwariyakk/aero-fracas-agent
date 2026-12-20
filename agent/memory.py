"""Persistent SQLite Session Store for stateful multi-turn FRACAS conversations.

Replaces ephemeral in-memory dictionaries so conversation history, active aircraft
work-order context (tail_number, ata_chapter, severity, telemetry), and tool call
audit logs survive container restarts on Cloud Run or local deployments.
"""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class SessionRecord:
    """Deserialized representation of a persisted MRO triage session."""

    session_id: str
    history: list[dict[str, Any]] = field(default_factory=list)
    context: dict[str, Any] = field(default_factory=dict)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    updated_at: str = field(default_factory=_utc_now)


class SQLiteSessionStore:
    """Thread-safe lightweight SQLite persistence layer for agent sessions."""

    def __init__(self, db_path: str | None = None) -> None:
        self.db_path = db_path or os.getenv("SQLITE_DB_PATH", "sessions.db")
        if self.db_path != ":memory:":
            parent = Path(self.db_path).parent
            if str(parent) not in ("", "."):
                parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=15.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        if self.db_path != ":memory:":
            conn.execute("PRAGMA journal_mode=WAL;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    history TEXT NOT NULL DEFAULT '[]',
                    context TEXT NOT NULL DEFAULT '{}',
                    tool_calls TEXT NOT NULL DEFAULT '[]',
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def get_session(self, session_id: str) -> SessionRecord:
        """Fetch an existing session or return a fresh empty SessionRecord."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT session_id, history, context, tool_calls, updated_at "
                "FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()

        if row is None:
            return SessionRecord(session_id=session_id)

        return SessionRecord(
            session_id=row["session_id"],
            history=json.loads(row["history"]),
            context=json.loads(row["context"]),
            tool_calls=json.loads(row["tool_calls"]),
            updated_at=row["updated_at"],
        )

    def save_session(self, record: SessionRecord) -> None:
        """Upsert a complete SessionRecord into SQLite."""
        record.updated_at = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO sessions (session_id, history, context, tool_calls, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    history = excluded.history,
                    context = excluded.context,
                    tool_calls = excluded.tool_calls,
                    updated_at = excluded.updated_at
                """,
                (
                    record.session_id,
                    json.dumps(record.history),
                    json.dumps(record.context),
                    json.dumps(record.tool_calls),
                    record.updated_at,
                ),
            )
            conn.commit()

    def append_turn(
        self,
        session_id: str,
        user_message: str,
        assistant_message: str,
        context_updates: dict[str, Any] | None = None,
        new_tool_calls: list[dict[str, Any]] | None = None,
    ) -> SessionRecord:
        """Atomically append a conversation turn, merge aircraft context, and log tools."""
        record = self.get_session(session_id)
        now = _utc_now()
        record.history.append({"role": "user", "content": user_message, "timestamp": now})
        record.history.append(
            {"role": "assistant", "content": assistant_message, "timestamp": now}
        )
        if context_updates:
            for key, value in context_updates.items():
                if value is not None:
                    record.context[key] = value
        if new_tool_calls:
            record.tool_calls.extend(new_tool_calls)
        self.save_session(record)
        return record

    def list_sessions(self) -> list[str]:
        """Return all persisted session IDs ordered by most recently updated."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT session_id FROM sessions ORDER BY updated_at DESC"
            ).fetchall()
        return [row["session_id"] for row in rows]

    def delete_session(self, session_id: str) -> None:
        """Delete a persisted session by ID."""
        with self._connect() as conn:
            conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
            conn.commit()
