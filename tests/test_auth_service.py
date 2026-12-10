"""Unit test cho AuthService: mật khẩu scrypt, token HMAC-SHA256, TTL, revoke và contract."""

from __future__ import annotations


import hmac
import importlib
import json
import logging

import pytest

from neurostudio.auth.service import (
    DEFAULT_TTL_SECONDS,
    AuthError,
    AuthenticatedUser,
    AuthService,
    UserRecord,
    _b64url_decode_strict,
    _b64url_encode,
)
from neurostudio.auth.session_store import InMemoryRevokedTokenStore


class FakeClock:
    def __init__(self, initial: float = 1_700_000_000.0) -> None:
        self.now = float(initial)

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += float(seconds)


def _make_user(display_name: str = "Kien Pham") -> object:
    try:
        contracts_mod = importlib.import_module("neurostudio.auth.contracts")
        contract_user_cls = getattr(contracts_mod, "UserRecord", None)
    except ModuleNotFoundError:
        contract_user_cls = None

    if contract_user_cls is not None:
        return contract_user_cls(
            id="usr-123",
            username="kienpien",
            email="kien@example.com",
            display_name=display_name,
            password_hash="scrypt$16384$8$1$c2FsdA$ZGs",
            created_at=1_699_000_000.0,
        )

    return UserRecord(
        id="usr-123",
        username="kienpien",
        email="kien@example.com",
        display_name=display_name,
        password_hash="scrypt$16384$8$1$c2FsdA$ZGs",
        created_at=1_699_000_000.0,
    )


def test_default_ttl_is_86400_seconds() -> None:
    assert DEFAULT_TTL_SECONDS == 86400.0
    clock = FakeClock(1_000.0)
    service = AuthService("super-secret-key-123456", clock=clock)
    _, expires_at = service.issue_token(_make_user())
    assert expires_at == pytest.approx(1_000.0 + 86400.0)


def test_init_from_environment_variables(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NEUROSTUDIO_AUTH_SECRET", "env-secret-key-for-testing-12345")
    monkeypatch.setenv("NEUROSTUDIO_AUTH_TTL_SECONDS", "120")

    clock = FakeClock(500.0)
    service = AuthService(clock=clock)
    token, expires_at = service.issue_token(_make_user())
    assert expires_at == pytest.approx(620.0)

    user = service.verify_token(token)
    assert user.username == "kienpien"
    assert user.expires_at == pytest.approx(620.0)


@pytest.mark.parametrize(
    "bad_ttl", [True, False, 0, -1, -0.5, float("inf"), float("-inf"), float("nan")]
)
def test_invalid_ttl_rejected(bad_ttl: object) -> None:
    with pytest.raises(ValueError):
        AuthService("super-secret-key-123456", ttl_seconds=bad_ttl)  # type: ignore[arg-type]


def test_password_hash_and_verify_with_unique_salts() -> None:
    service = AuthService("super-secret-key-123456")
    raw_pw = "MySecret@Pass123"

    h1 = service.hash_password(plain_password=raw_pw)
    h2 = service.hash_password(plain_password=raw_pw)

    assert h1 != h2
    assert service.verify_password(plain_password=raw_pw, password_hash=h1) is True
    assert service.verify_password(plain_password=raw_pw, password_hash=h2) is True
    assert service.verify_password(plain_password="WrongPassword", password_hash=h1) is False


def test_whitespace_only_password_rejected() -> None:
    service = AuthService("super-secret-key-123456")
    with pytest.raises(ValueError):
        service.hash_password(plain_password="        ")
    assert service.verify_password(plain_password="        ", password_hash="scrypt$...") is False


@pytest.mark.parametrize("bad_b64", ["abc=", "abc====", "ab!cd", "ab cd", "", "A"])
def test_b64url_decode_strict_rejects_padding_and_garbage(bad_b64: str) -> None:
    with pytest.raises(ValueError):
        _b64url_decode_strict(bad_b64)


def test_verify_password_rejects_corrupted_hash_segments() -> None:
    service = AuthService("super-secret-key-123456")
    valid_hash = service.hash_password(plain_password="MySecret@Pass123")
    parts = valid_hash.split("$")

    tampered_salt_eq = "$".join([*parts[:4], f"{parts[4]}==", parts[5]])
    tampered_dk_garbage = "$".join([*parts[:4], parts[4], f"{parts[5]}!@#"])

    assert service.verify_password(plain_password="MySecret@Pass123", password_hash=tampered_salt_eq) is False
    assert (
        service.verify_password(plain_password="MySecret@Pass123", password_hash=tampered_dk_garbage)
        is False
    )


def test_issue_and_verify_token_preserves_empty_display_name_and_expires_at() -> None:
    clock = FakeClock(2_000.0)
    service = AuthService("super-secret-key-123456", ttl_seconds=3600, clock=clock)

    token, exp = service.issue_token(_make_user(display_name=""))
    auth_user = service.verify_token(token)

    assert auth_user.id == "usr-123"
    assert auth_user.username == "kienpien"
    assert auth_user.email == "kien@example.com"
    assert auth_user.display_name == ""
    assert auth_user.expires_at == pytest.approx(exp)


@pytest.mark.parametrize(
    ("bad_id", "bad_username", "bad_email"),
    [
        ("", "kienpien", "kien@example.com"),
        ("   ", "kienpien", "kien@example.com"),
        ("usr-123", "", "kien@example.com"),
        ("usr-123", "kienpien", ""),
        ("usr-123", "kienpien", "   "),
    ],
)
def test_issue_token_rejects_missing_or_blank_required_fields(
    bad_id: str, bad_username: str, bad_email: str
) -> None:
    service = AuthService("super-secret-key-123456")
    invalid_user = UserRecord(
        id=bad_id,
        username=bad_username,
        email=bad_email,
        display_name="Test",
        password_hash="x",
        created_at=1.0,
    )
    with pytest.raises(ValueError):
        service.issue_token(invalid_user)


def test_token_tamper_and_padding_rejected() -> None:
    service = AuthService("super-secret-key-123456")
    token, _ = service.issue_token(_make_user())

    for mutated in [
        "invalid-token-format",
        f"{token}==",
        f"{token}====",
        f"{token}!!!",
        f"{token[:-1]}{'a' if token[-1] != 'a' else 'b'}",
    ]:
        with pytest.raises(AuthError) as exc_info:
            service.verify_token(mutated)
        assert exc_info.value.code == "TOKEN_INVALID"


def test_overflow_exp_and_nan_clock_handled_safely() -> None:
    secret = b"super-secret-key-123456"
    clock = FakeClock(10_000.0)
    service = AuthService(secret, ttl_seconds=60, clock=clock)

    header_b64 = _b64url_encode(
        json.dumps({"alg": "HS256", "typ": "JWT"}, separators=(",", ":")).encode("utf-8")
    )
    # Ký payload có exp = 10**400 để kiểm tra không rò rỉ OverflowError
    huge_exp_json = (
        '{"sub":"usr-123","username":"kienpien","email":"kien@example.com",'
        '"display_name":"Kien","jti":"jti-huge","exp":' + ("1" + "0" * 400) + "}"
    ).encode("utf-8")
    payload_b64 = _b64url_encode(huge_exp_json)
    sig_b64 = _b64url_encode(
        hmac.new(secret, f"{header_b64}.{payload_b64}".encode("ascii"), "sha256").digest()
    )
    huge_token = f"{header_b64}.{payload_b64}.{sig_b64}"

    with pytest.raises(AuthError) as exc_huge:
        service.verify_token(huge_token)
    assert exc_huge.value.code == "TOKEN_INVALID"

    # Clock trả NaN thì token đã hết hạn không được coi là hợp lệ
    valid_token, _ = service.issue_token(_make_user())
    clock.advance(120.0)
    clock.now = float("nan")
    with pytest.raises(AuthError) as exc_nan:
        service.verify_token(valid_token)
    assert exc_nan.value.code == "TOKEN_INVALID"


def test_token_expiry_and_revocation_use_token_expired_code() -> None:
    clock = FakeClock(10_000.0)
    store = InMemoryRevokedTokenStore(clock=clock)
    service = AuthService("super-secret-key-123456", ttl_seconds=60, session_store=store, clock=clock)

    t_exp, _ = service.issue_token(_make_user())
    clock.advance(60.0)
    with pytest.raises(AuthError) as exc_exp:
        service.verify_token(t_exp)
    assert exc_exp.value.code == "TOKEN_EXPIRED"

    clock.now = 10_000.0
    t_rev, _ = service.issue_token(_make_user())
    service.revoke_token(t_rev)
    with pytest.raises(AuthError) as exc_rev:
        service.verify_token(t_rev)
    assert exc_rev.value.code == "TOKEN_EXPIRED"


def test_no_secret_or_password_leaked_in_logs(caplog: pytest.LogCaptureFixture) -> None:
    secret_val = "top-secret-signing-key-987654321"
    password_val = "plain-text-password-xyz-789"
    store = InMemoryRevokedTokenStore()
    service = AuthService(secret_val, session_store=store)

    with caplog.at_level(logging.DEBUG):
        pw_hash = service.hash_password(plain_password=password_val)
        service.verify_password(plain_password=password_val, password_hash=pw_hash)
        service.verify_password(plain_password="wrong", password_hash=pw_hash)
        token, _ = service.issue_token(_make_user())
        service.verify_token(token)
        service.revoke_token(token)

    combined_logs = "\n".join(rec.getMessage() for rec in caplog.records)
    assert secret_val not in combined_logs
    assert password_val not in combined_logs


def test_contracts_compatibility_and_consumer_flow() -> None:
    try:
        contracts_mod = importlib.import_module("neurostudio.auth.contracts")
    except ModuleNotFoundError:
        pytest.skip("Chưa có module neurostudio.auth.contracts trong môi trường test.")

    service = AuthService("super-secret-key-123456", ttl_seconds=300)
    proto_cls = getattr(contracts_mod, "AuthService", None)
    if proto_cls is not None:
        assert isinstance(service, proto_cls)

    contract_auth_err = getattr(contracts_mod, "AuthError", None)
    contract_auth_user = getattr(contracts_mod, "AuthenticatedUser", None)

    token, exp = service.issue_token(_make_user())
    auth_user = service.verify_token(token)
    if contract_auth_user is not None:
        assert isinstance(auth_user, contract_auth_user)
    else:
        assert isinstance(auth_user, AuthenticatedUser)
    assert auth_user.expires_at == pytest.approx(exp)

    if contract_auth_err is not None:
        with pytest.raises(contract_auth_err):
            service.verify_token(f"{token}tamper")


def test_auth_error_preserves_custom_status_code_and_detail() -> None:
    err = AuthError("FORBIDDEN_RESOURCE", "Không có quyền.", status_code=403)
    assert err.code == "FORBIDDEN_RESOURCE"
    assert err.detail == "Không có quyền."
    assert err.status_code == 403