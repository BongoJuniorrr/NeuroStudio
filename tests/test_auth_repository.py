"""Unit tests cho SQLiteUserRepository và migration bảng users."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from neurostudio.auth.contracts import DuplicateUserError
from neurostudio.auth.repository import SQLiteUserRepository, migrate_users_table


def test_create_and_lookup_user(tmp_path: Path) -> None:
    """Kiểm tra tạo user, lưu password_hash và tìm kiếm theo id, username, email, identifier."""
    db_file = tmp_path / "studio.db"
    repo = SQLiteUserRepository(db_file, clock=lambda: 1700000000.0)

    created = repo.create_user(
        username="  AnhMinh  ",
        email="  AnhMinh@Example.COM  ",
        password_hash="scrypt$salt$hashed_secret",
        display_name="  Anh Minh  ",
    )

    assert created.id.startswith("usr_")
    assert created.username == "anhminh"
    assert created.email == "anhminh@example.com"
    assert created.display_name == "Anh Minh"
    assert created.password_hash == "scrypt$salt$hashed_secret"
    assert created.created_at == 1700000000.0

    # Tìm theo ID
    by_id = repo.get_by_id(created.id)
    assert by_id == created

    # Tìm theo username không phân biệt hoa thường
    assert repo.get_by_username("ANHMINH") == created
    assert repo.get_by_username("  anhminh ") == created

    # Tìm theo email không phân biệt hoa thường
    assert repo.get_by_email("anhminh@example.com") == created
    assert repo.get_by_email("  ANHMINH@EXAMPLE.COM ") == created

    # Tìm theo identifier (cả username và email)
    assert repo.get_by_identifier("AnhMinh") == created
    assert repo.get_by_identifier("AnhMinh@Example.com") == created

    # Không tìm thấy trả về None
    assert repo.get_by_id("usr_not_exist") is None
    assert repo.get_by_username("unknown") is None
    assert repo.get_by_email("unknown@example.com") is None
    assert repo.get_by_identifier("unknown") is None


def test_duplicate_username_or_email_raises_and_rolls_back(tmp_path: Path) -> None:
    """Kiểm tra trùng username/email khác hoa thường ném DuplicateUserError và rollback."""
    db_file = tmp_path / "studio.db"
    repo = SQLiteUserRepository(db_file)

    repo.create_user(
        username="alice",
        email="alice@example.com",
        password_hash="hash_1",
        display_name="Alice",
    )

    # Trùng username khác hoa thường
    with pytest.raises(DuplicateUserError):
        repo.create_user(
            username="ALICE",
            email="alice_new@example.com",
            password_hash="hash_2",
            display_name="Alice 2",
        )

    # Trùng email khác hoa thường
    with pytest.raises(DuplicateUserError):
        repo.create_user(
            username="alice_new",
            email="ALICE@EXAMPLE.COM",
            password_hash="hash_3",
            display_name="Alice 3",
        )

    # Xác nhận DB đã rollback: chỉ có duy nhất 1 bản ghi trong bảng users
    with sqlite3.connect(db_file) as conn:
        count = conn.execute("SELECT COUNT(*) FROM users;").fetchone()[0]
        assert count == 1


def test_migration_is_idempotent(tmp_path: Path) -> None:
    """Kiểm tra chạy migration nhiều lần liên tiếp vẫn an toàn và giữ nguyên dữ liệu."""
    db_file = tmp_path / "studio.db"

    migrate_users_table(db_file)
    repo1 = SQLiteUserRepository(db_file)
    user = repo1.create_user(
        username="tester",
        email="tester@example.com",
        password_hash="hash_test",
        display_name="Tester",
    )

    # Chạy lại migration nhiều lần
    migrate_users_table(db_file)
    repo2 = SQLiteUserRepository(db_file)

    assert repo2.get_by_id(user.id) == user


def test_migration_preserves_legacy_tables_and_data(tmp_path: Path) -> None:
    """Kiểm tra nâng cấp DB cũ có sẵn projects/jobs/datasets không làm mất bản ghi."""
    db_file = tmp_path / "legacy_studio.db"

    # Tạo DB giả lập phiên bản cũ trước khi có tính năng auth
    with sqlite3.connect(db_file) as conn:
        conn.execute("CREATE TABLE projects (id TEXT PRIMARY KEY, name TEXT NOT NULL);")
        conn.execute("CREATE TABLE jobs (id TEXT PRIMARY KEY, status TEXT NOT NULL);")
        conn.execute("CREATE TABLE datasets (id TEXT PRIMARY KEY, rows INTEGER NOT NULL);")

        conn.execute("INSERT INTO projects VALUES ('prj_1', 'Brain MRI');")
        conn.execute("INSERT INTO jobs VALUES ('job_1', 'completed');")
        conn.execute("INSERT INTO datasets VALUES ('ds_1', 1200);")
        conn.commit()

    # Chạy migration bảng users lên DB cũ
    repo = SQLiteUserRepository(db_file)
    repo.create_user(
        username="owner",
        email="owner@example.com",
        password_hash="hash_owner",
        display_name="Owner",
    )

    # Kiểm tra toàn bộ dữ liệu cũ vẫn nguyên vẹn 100%
    with sqlite3.connect(db_file) as conn:
        assert conn.execute("SELECT id, name FROM projects;").fetchall() == [
            ("prj_1", "Brain MRI")
        ]
        assert conn.execute("SELECT id, status FROM jobs;").fetchall() == [
            ("job_1", "completed")
        ]
        assert conn.execute("SELECT id, rows FROM datasets;").fetchall() == [
            ("ds_1", 1200)
        ]


def test_invalid_inputs_raise_value_error(tmp_path: Path) -> None:
    """Kiểm tra validate đầu vào rỗng hoặc dùng :memory:."""
    with pytest.raises(ValueError):
        SQLiteUserRepository(":memory:")

    repo = SQLiteUserRepository(tmp_path / "studio.db")
    with pytest.raises(ValueError):
        repo.create_user(
            username="   ",
            email="valid@example.com",
            password_hash="hash",
            display_name="User",
        )
