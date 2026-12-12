"""SQLite migration cho bảng users và triển khai SQLiteUserRepository."""

from __future__ import annotations

import math
import sqlite3
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

from neurostudio.auth.contracts import DuplicateUserError, UserRecord, UserRepository

_BUSY_TIMEOUT_MS = 5000

_MIGRATION_STATEMENTS = (
    """
    CREATE TABLE IF NOT EXISTS users (
        id TEXT PRIMARY KEY,
        username TEXT NOT NULL UNIQUE COLLATE NOCASE,
        email TEXT NOT NULL UNIQUE COLLATE NOCASE,
        display_name TEXT NOT NULL,
        password_hash TEXT NOT NULL,
        created_at REAL NOT NULL
    );
    """,
    """
    CREATE UNIQUE INDEX IF NOT EXISTS idx_users_username_nocase
    ON users (LOWER(username));
    """,
    """
    CREATE UNIQUE INDEX IF NOT EXISTS idx_users_email_nocase
    ON users (LOWER(email));
    """,
)

_USER_COLUMNS = "id, username, email, display_name, password_hash, created_at"


def _close_quietly(conn: sqlite3.Connection | None) -> None:
    if conn is not None:
        try:
            conn.close()
        except sqlite3.Error:
            pass


def _validate_db_path(db_path: str | Path) -> Path:
    if not isinstance(db_path, (str, Path)):
        raise TypeError("db_path phải là str hoặc pathlib.Path.")

    raw_path = str(db_path).strip()
    if not raw_path:
        raise ValueError("db_path không được rỗng.")

    lowered = raw_path.lower()
    if (
        lowered == ":memory:"
        or lowered.startswith("file::memory:")
        or (lowered.startswith("file:") and "mode=memory" in lowered)
    ):
        raise ValueError(
            "SQLiteUserRepository không hỗ trợ ':memory:' vì mỗi thao tác mở và đóng "
            "kết nối riêng; hãy truyền đường dẫn file (ví dụ tmp_path / 'studio.db')."
        )

    return Path(db_path)


def _open_connection(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), isolation_level=None)
    try:
        conn.row_factory = sqlite3.Row
        conn.execute(f"PRAGMA busy_timeout = {_BUSY_TIMEOUT_MS};")
    except Exception:
        _close_quietly(conn)
        raise
    return conn


@contextmanager
def _managed_connection(db_path: Path, *, write: bool = False) -> Iterator[sqlite3.Connection]:
    conn = _open_connection(db_path)
    try:
        if write:
            conn.execute("BEGIN IMMEDIATE;")
            try:
                yield conn
                conn.execute("COMMIT;")
            except Exception:
                try:
                    conn.execute("ROLLBACK;")
                except sqlite3.Error:
                    pass
                raise
        else:
            yield conn
    finally:
        _close_quietly(conn)


def migrate_users_table(db_path: str | Path) -> None:
    """Chạy migration idempotent tạo bảng users mà không sửa schema hay dữ liệu bảng khác."""
    resolved_path = _validate_db_path(db_path)
    with _managed_connection(resolved_path, write=True) as conn:
        for statement in _MIGRATION_STATEMENTS:
            conn.execute(statement)


def _validate_non_empty_str(value: str, field_name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{field_name} phải là chuỗi.")
    normalized = value.strip()
    if not normalized:
        raise ValueError(f"{field_name} không được rỗng.")
    return normalized


def _row_to_user_record(row: sqlite3.Row) -> UserRecord:
    return UserRecord(
        id=str(row["id"]),
        username=str(row["username"]),
        email=str(row["email"]),
        display_name=str(row["display_name"]),
        password_hash=str(row["password_hash"]),
        created_at=float(row["created_at"]),
    )


class SQLiteUserRepository(UserRepository):
    """Kho lưu trữ tài khoản người dùng trên SQLite tuân thủ hợp đồng UserRepository."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._db_path: Path = _validate_db_path(db_path)
        self._clock: Callable[[], float] = clock
        migrate_users_table(self._db_path)

    def create_user(
        self,
        *,
        username: str,
        email: str,
        password_hash: str,
        display_name: str,
    ) -> UserRecord:
        """Tạo tài khoản mới với username/email chuẩn hóa và duy nhất không phân biệt hoa/thường."""
        raw_username = _validate_non_empty_str(username, "username")
        norm_username = raw_username.lower()
        norm_email = _validate_non_empty_str(email, "email").lower()
        valid_password_hash = _validate_non_empty_str(password_hash, "password_hash")

        if not isinstance(display_name, str):
            raise TypeError("display_name phải là chuỗi.")
        resolved_display_name = display_name.strip() or raw_username

        try:
            created_at = float(self._clock())
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Clock trả về thời điểm không hợp lệ.") from exc
        if not math.isfinite(created_at):
            raise ValueError("created_at phải là số hữu hạn.")

        user = UserRecord(
            id=f"usr_{uuid.uuid4().hex}",
            username=norm_username,
            email=norm_email,
            display_name=resolved_display_name,
            password_hash=valid_password_hash,
            created_at=created_at,
        )

        with _managed_connection(self._db_path, write=True) as conn:
            existing_username = conn.execute(
                "SELECT 1 FROM users WHERE LOWER(username) = ? LIMIT 1;",
                (user.username,),
            ).fetchone()
            if existing_username is not None:
                raise DuplicateUserError("Username đã tồn tại.")

            existing_email = conn.execute(
                "SELECT 1 FROM users WHERE LOWER(email) = ? LIMIT 1;",
                (user.email,),
            ).fetchone()
            if existing_email is not None:
                raise DuplicateUserError("Email đã tồn tại.")

            try:
                conn.execute(
                    f"""
                    INSERT INTO users ({_USER_COLUMNS})
                    VALUES (?, ?, ?, ?, ?, ?);
                    """,
                    (
                        user.id,
                        user.username,
                        user.email,
                        user.display_name,
                        user.password_hash,
                        user.created_at,
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise DuplicateUserError("Username hoặc email đã tồn tại.") from exc

        return user

    def get_by_id(self, user_id: str) -> UserRecord | None:
        """Tìm người dùng theo khóa chính id."""
        if not isinstance(user_id, str) or not user_id.strip():
            return None
        with _managed_connection(self._db_path) as conn:
            row = conn.execute(
                f"SELECT {_USER_COLUMNS} FROM users WHERE id = ? LIMIT 1;",
                (user_id.strip(),),
            ).fetchone()
            return _row_to_user_record(row) if row is not None else None

    def get_by_username(self, username: str) -> UserRecord | None:
        """Tìm người dùng theo username (trim + lowercase, không phân biệt hoa/thường)."""
        if not isinstance(username, str) or not username.strip():
            return None
        norm_username = username.strip().lower()
        with _managed_connection(self._db_path) as conn:
            row = conn.execute(
                f"SELECT {_USER_COLUMNS} FROM users WHERE LOWER(username) = ? LIMIT 1;",
                (norm_username,),
            ).fetchone()
            return _row_to_user_record(row) if row is not None else None

    def get_by_email(self, email: str) -> UserRecord | None:
        """Tìm người dùng theo email (trim + lowercase, không phân biệt hoa/thường)."""
        if not isinstance(email, str) or not email.strip():
            return None
        norm_email = email.strip().lower()
        with _managed_connection(self._db_path) as conn:
            row = conn.execute(
                f"SELECT {_USER_COLUMNS} FROM users WHERE LOWER(email) = ? LIMIT 1;",
                (norm_email,),
            ).fetchone()
            return _row_to_user_record(row) if row is not None else None

    def get_by_identifier(self, identifier: str) -> UserRecord | None:
        """Tìm người dùng theo username hoặc email từ một chuỗi định danh."""
        if not isinstance(identifier, str) or not identifier.strip():
            return None
        norm_identifier = identifier.strip().lower()
        with _managed_connection(self._db_path) as conn:
            row = conn.execute(
                f"""
                SELECT {_USER_COLUMNS}
                FROM users
                WHERE LOWER(username) = ? OR LOWER(email) = ?
                LIMIT 1;
                """,
                (norm_identifier, norm_identifier),
            ).fetchone()
            return _row_to_user_record(row) if row is not None else None
