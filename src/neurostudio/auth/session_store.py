"""Lưu trữ danh sách token đã thu hồi (revoked_tokens) cho auth service."""

from __future__ import annotations

import math
import sqlite3
import time
from collections.abc import Callable
from pathlib import Path
from typing import Protocol, runtime_checkable

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS revoked_tokens (
    jti TEXT PRIMARY KEY,
    expires_at REAL NOT NULL,
    revoked_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_revoked_tokens_expires_at
    ON revoked_tokens (expires_at);
"""


@runtime_checkable
class RevokedTokenStore(Protocol):
    """Giao diện chuẩn cho kho lưu token đã bị thu hồi."""

    def revoke(self, jti: str, expires_at: float) -> None:
        """Đánh dấu một token (theo jti) đã bị thu hồi với thời điểm hết hạn expires_at."""
        ...

    def is_revoked(self, jti: str) -> bool:
        """Kiểm tra jti có đang bị thu hồi và chưa hết hạn hay không."""
        ...

    def purge_expired(self) -> int:
        """Xóa các bản ghi đã hết hạn và trả về số bản ghi đã xóa."""
        ...


def _close_quietly(conn: sqlite3.Connection | None) -> None:
    if conn is not None:
        try:
            conn.close()
        except sqlite3.Error:
            pass


def _validate_jti(jti: str) -> str:
    if not isinstance(jti, str) or not jti.strip():
        msg = "jti phải là chuỗi không rỗng."
        raise ValueError(msg)
    return jti


def _validate_expires_at(expires_at: float) -> float:
    if isinstance(expires_at, bool) or not isinstance(expires_at, (int, float)):
        msg = "expires_at phải là số thực."
        raise ValueError(msg)
    try:
        value = float(expires_at)
    except OverflowError as exc:
        msg = "expires_at vượt ngưỡng số thực."
        raise ValueError(msg) from exc
    if not math.isfinite(value):
        msg = "expires_at phải là số hữu hạn."
        raise ValueError(msg)
    return value


class InMemoryRevokedTokenStore:
    """Store giả lập trong bộ nhớ phục vụ unit test nhanh và độc lập."""

    def __init__(self, *, clock: Callable[[], float] = time.time) -> None:
        self._clock = clock
        self._revoked: dict[str, float] = {}

    def revoke(self, jti: str, expires_at: float) -> None:
        valid_jti = _validate_jti(jti)
        valid_exp = _validate_expires_at(expires_at)
        self._revoked[valid_jti] = valid_exp

    def is_revoked(self, jti: str) -> bool:
        if not isinstance(jti, str) or not jti:
            return False
        expires_at = self._revoked.get(jti)
        if expires_at is None:
            return False
        now = float(self._clock())
        if not math.isfinite(now):
            return False
        if now >= expires_at:
            del self._revoked[jti]
            return False
        return True

    def purge_expired(self) -> int:
        now = float(self._clock())
        if not math.isfinite(now):
            return 0
        expired_jtis = [jti for jti, exp in self._revoked.items() if now >= exp]
        for jti in expired_jtis:
            del self._revoked[jti]
        return len(expired_jtis)


class SQLiteRevokedTokenStore:
    """Store SQLite độc lập chỉ sở hữu bảng revoked_tokens và migration của nó."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        clock: Callable[[], float] = time.time,
    ) -> None:
        raw_path = str(db_path)
        if raw_path == ":memory:" or raw_path.startswith("file::memory:"):
            msg = (
                "SQLiteRevokedTokenStore không hỗ trợ ':memory:' vì mỗi thao tác mở kết nối mới; "
                "hãy dùng InMemoryRevokedTokenStore cho in-memory."
            )
            raise ValueError(msg)

        self._db_path = Path(db_path)
        self._clock = clock
        self._ensure_schema()

    def _connect(self) -> sqlite3.Connection:
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self._db_path))
        conn.execute("PRAGMA busy_timeout = 5000;")
        return conn

    def _ensure_schema(self) -> None:
        conn = self._connect()
        try:
            with conn:
                conn.executescript(_SCHEMA_SQL)
        finally:
            _close_quietly(conn)

    def revoke(self, jti: str, expires_at: float) -> None:
        valid_jti = _validate_jti(jti)
        valid_exp = _validate_expires_at(expires_at)
        revoked_at = float(self._clock())
        conn = self._connect()
        try:
            with conn:
                conn.execute(
                    """
                    INSERT INTO revoked_tokens (jti, expires_at, revoked_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(jti) DO UPDATE SET
                        expires_at = excluded.expires_at,
                        revoked_at = excluded.revoked_at
                    """,
                    (valid_jti, valid_exp, revoked_at),
                )
        finally:
            _close_quietly(conn)

    def is_revoked(self, jti: str) -> bool:
        if not isinstance(jti, str) or not jti:
            return False
        conn = self._connect()
        try:
            with conn:
                row = conn.execute(
                    "SELECT expires_at FROM revoked_tokens WHERE jti = ?",
                    (jti,),
                ).fetchone()
                if row is None:
                    return False
                expires_at = float(row[0])
                now = float(self._clock())
                if not math.isfinite(now):
                    return False
                if now >= expires_at:
                    conn.execute("DELETE FROM revoked_tokens WHERE jti = ?", (jti,))
                    return False
                return True
        finally:
            _close_quietly(conn)

    def purge_expired(self) -> int:
        now = float(self._clock())
        if not math.isfinite(now):
            return 0
        conn = self._connect()
        try:
            with conn:
                cursor = conn.execute(
                    "DELETE FROM revoked_tokens WHERE expires_at <= ?",
                    (now,),
                )
                return int(cursor.rowcount or 0)
        finally:
            _close_quietly(conn)