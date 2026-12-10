"""Unit test cho InMemoryRevokedTokenStore và SQLiteRevokedTokenStore."""

from __future__ import annotations

import importlib
import sqlite3
from pathlib import Path

import pytest

from neurostudio.auth.session_store import (
    InMemoryRevokedTokenStore,
    RevokedTokenStore,
    SQLiteRevokedTokenStore,
)


class FakeClock:
    def __init__(self, initial: float = 1_700_000_000.0) -> None:
        self.now = float(initial)

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += float(seconds)


def test_stores_implement_protocol() -> None:
    clock = FakeClock()
    mem_store = InMemoryRevokedTokenStore(clock=clock)
    assert isinstance(mem_store, RevokedTokenStore)


def test_in_memory_revoke_check_and_expiry() -> None:
    clock = FakeClock(1_000.0)
    store = InMemoryRevokedTokenStore(clock=clock)

    assert store.is_revoked("jti-1") is False
    store.revoke("jti-1", expires_at=1_060.0)
    assert store.is_revoked("jti-1") is True

    clock.advance(59.0)
    assert store.is_revoked("jti-1") is True

    clock.advance(1.0)
    assert store.is_revoked("jti-1") is False


def test_in_memory_purge_expired() -> None:
    clock = FakeClock(1_000.0)
    store = InMemoryRevokedTokenStore(clock=clock)

    store.revoke("jti-short", expires_at=1_010.0)
    store.revoke("jti-long", expires_at=2_000.0)

    clock.advance(20.0)
    assert store.purge_expired() == 1
    assert store.is_revoked("jti-short") is False
    assert store.is_revoked("jti-long") is True


def test_sqlite_store_rejects_memory_path() -> None:
    with pytest.raises(ValueError, match=":memory:"):
        SQLiteRevokedTokenStore(":memory:")


def test_sqlite_closes_connections_after_operations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_file = tmp_path / "closed_check.sqlite3"
    opened: list[sqlite3.Connection] = []
    real_connect = sqlite3.connect

    def tracked_connect(*args: object, **kwargs: object) -> sqlite3.Connection:
        conn = real_connect(*args, **kwargs)  # type: ignore[arg-type]
        opened.append(conn)
        return conn

    monkeypatch.setattr(sqlite3, "connect", tracked_connect)

    clock = FakeClock(2_000.0)
    store = SQLiteRevokedTokenStore(db_file, clock=clock)
    store.revoke("jti-a", expires_at=2_010.0)
    assert store.is_revoked("jti-a") is True
    clock.advance(20.0)
    assert store.purge_expired() == 1

    assert len(opened) == 4
    for conn in opened:
        with pytest.raises(sqlite3.ProgrammingError):
            conn.execute("SELECT 1")


def test_sqlite_revocation_persists_across_reopen(tmp_path: Path) -> None:
    db_file = tmp_path / "sessions.sqlite3"
    clock = FakeClock(5_000.0)

    store1 = SQLiteRevokedTokenStore(db_file, clock=clock)
    store1.revoke("jti-persist", expires_at=5_300.0)
    assert store1.is_revoked("jti-persist") is True
    del store1

    store2 = SQLiteRevokedTokenStore(db_file, clock=clock)
    assert isinstance(store2, RevokedTokenStore)
    assert store2.is_revoked("jti-persist") is True

    clock.advance(300.0)
    assert store2.is_revoked("jti-persist") is False


def test_sqlite_purge_expired(tmp_path: Path) -> None:
    db_file = tmp_path / "purge.sqlite3"
    clock = FakeClock(10_000.0)

    store = SQLiteRevokedTokenStore(db_file, clock=clock)
    store.revoke("expired-1", expires_at=10_005.0)
    store.revoke("expired-2", expires_at=10_009.0)
    store.revoke("active-1", expires_at=10_500.0)

    clock.advance(10.0)
    assert store.purge_expired() == 2
    assert store.is_revoked("active-1") is True


def test_contracts_module_compatibility_if_present() -> None:
    try:
        contracts_mod = importlib.import_module("neurostudio.auth.contracts")
    except ModuleNotFoundError:
        pytest.skip("Chưa có module neurostudio.auth.contracts trong môi trường test.")

    proto_cls = getattr(contracts_mod, "RevokedTokenStore", None)
    if proto_cls is not None:
        store = InMemoryRevokedTokenStore()
        assert isinstance(store, proto_cls)