"""Dịch vụ xác thực thuần Python: băm mật khẩu scrypt, cấp/xác minh token HMAC-SHA256.

Cách khởi tạo nhanh:
    - Truyền trực tiếp: AuthService(secret="...", ttl_seconds=86400, session_store=store) (secret tối thiểu 16 bytes)
    - Hoặc qua biến môi trường: NEUROSTUDIO_AUTH_SECRET và NEUROSTUDIO_AUTH_TTL_SECONDS,
      rồi gọi AuthService().

Lưu ý bảo mật: Tuyệt đối không ghi log mật khẩu thô, hash hay secret ra console/log.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import importlib
import json
import math
import os
import re
import secrets
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from neurostudio.auth.session_store import InMemoryRevokedTokenStore, RevokedTokenStore

try:
    _contracts: Any = importlib.import_module("neurostudio.auth.contracts")
except ImportError:
    _contracts = None

DEFAULT_TTL_SECONDS: float = 86400.0

_SCRYPT_N = 16384
_SCRYPT_R = 8
_SCRYPT_P = 1
_SCRYPT_DKLEN = 32
_SCRYPT_SALT_BYTES = 16
_SCRYPT_MAXMEM = 64 * 1024 * 1024

_B64URL_STRICT_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_TOKEN_HEADER = {"alg": "HS256", "typ": "JWT"}

_BaseAuthError = getattr(_contracts, "AuthError", Exception)


class AuthError(_BaseAuthError):  # type: ignore[misc,valid-type]
    """Lỗi nghiệp vụ xác thực hoặc xác minh token."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        status_code: int = 401,
        detail: str | None = None,
    ) -> None:
        resolved_detail = detail if detail is not None else message
        if _contracts is not None and hasattr(_contracts, "AuthError"):
            super().__init__(code, resolved_detail, status_code)
        else:
            super().__init__(resolved_detail)
        self.code = code
        self.message = message
        self.detail = resolved_detail
        self.status_code = status_code


@dataclass(frozen=True)
class UserRecord:
    """Bản ghi thông tin người dùng đầu vào cho issue_token."""

    id: str
    username: str
    email: str
    display_name: str
    password_hash: str = ""
    created_at: float = 0.0


@dataclass(frozen=True)
class AuthenticatedUser:
    """Thông tin người dùng đã được xác thực từ token hợp lệ."""

    id: str
    username: str
    email: str
    display_name: str
    expires_at: float


def _build_authenticated_user(
    *,
    user_id: str,
    username: str,
    email: str,
    display_name: str,
    expires_at: float,
) -> Any:
    contract_auth_user = getattr(_contracts, "AuthenticatedUser", None)
    if contract_auth_user is not None:
        return contract_auth_user(
            id=user_id,
            username=username,
            email=email,
            display_name=display_name,
            expires_at=expires_at,
        )
    return AuthenticatedUser(
        id=user_id,
        username=username,
        email=email,
        display_name=display_name,
        expires_at=expires_at,
    )


def _is_finite_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        num = float(value)
    except OverflowError:
        return False
    return math.isfinite(num)


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode_strict(segment: str) -> bytes:
    """Giải mã base64url không padding '=', từ chối mọi ký tự lạ hoặc padding dư."""
    if not isinstance(segment, str) or not segment:
        msg = "Segment base64url rỗng hoặc không phải chuỗi."
        raise ValueError(msg)
    if "=" in segment or not _B64URL_STRICT_RE.fullmatch(segment):
        msg = "Segment base64url chứa ký tự không hợp lệ hoặc dấu '='."
        raise ValueError(msg)

    padded = segment + ("=" * (-len(segment) % 4))
    raw = base64.b64decode(padded.encode("ascii"), altchars=b"-_", validate=True)
    if _b64url_encode(raw) != segment:
        msg = "Segment base64url có bit đệm dư không hợp lệ."
        raise ValueError(msg)
    return raw


def _resolve_ttl(ttl_seconds: int | float | None) -> float:
    candidate: Any = ttl_seconds
    if candidate is None:
        env_ttl = os.environ.get("NEUROSTUDIO_AUTH_TTL_SECONDS")
        if env_ttl is not None and env_ttl.strip() != "":
            try:
                candidate = float(env_ttl.strip())
            except ValueError as exc:
                msg = "NEUROSTUDIO_AUTH_TTL_SECONDS phải là số hợp lệ."
                raise ValueError(msg) from exc
        else:
            candidate = DEFAULT_TTL_SECONDS

    if not _is_finite_number(candidate):
        msg = "ttl_seconds phải là số hữu hạn (không nhận bool, NaN hoặc vô cực)."
        raise ValueError(msg)

    resolved = float(candidate)
    if resolved <= 0 or not math.isfinite(resolved):
        msg = "ttl_seconds phải là số hữu hạn lớn hơn 0."
        raise ValueError(msg)
    return resolved


def _resolve_secret(secret: str | bytes | None) -> bytes:
    raw: str | bytes | None = secret
    if raw is None:
        env_secret = os.environ.get("NEUROSTUDIO_AUTH_SECRET")
        if env_secret is not None and env_secret != "":
            raw = env_secret

    if isinstance(raw, bytes):
        data = raw
    elif isinstance(raw, str):
        data = raw.encode("utf-8")
    else:
        msg = "Thiếu secret hoặc biến môi trường NEUROSTUDIO_AUTH_SECRET."
        raise ValueError(msg)

    if len(data) < 16:
        msg = "secret phải có độ dài tối thiểu 16 bytes."
        raise ValueError(msg)
    return data


def _validate_user_record(user: Any) -> None:
    if user is None:
        msg = "user không được là None."
        raise ValueError(msg)

    for field_name in ("id", "username", "email"):
        val = getattr(user, field_name, None)
        if not isinstance(val, str) or not val.strip():
            msg = f"Trường bắt buộc '{field_name}' của UserRecord không được rỗng."
            raise ValueError(msg)

    display_name = getattr(user, "display_name", None)
    if not isinstance(display_name, str):
        msg = "Trường 'display_name' của UserRecord phải là str."
        raise ValueError(msg)


class AuthService:
    """Cung cấp hash/verify mật khẩu và cấp/xác minh/thu hồi token HMAC-SHA256."""

    def __init__(
        self,
        secret: str | bytes | None = None,
        *,
        ttl_seconds: int | float | None = None,
        session_store: RevokedTokenStore | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._secret: bytes = _resolve_secret(secret)
        self._ttl_seconds: float = _resolve_ttl(ttl_seconds)
        self._session_store: RevokedTokenStore = (
            session_store if session_store is not None else InMemoryRevokedTokenStore(clock=clock)
        )
        self._clock: Callable[[], float] = clock

    def hash_password(self, plain_password: str) -> str:
        """Băm mật khẩu bằng scrypt có salt ngẫu nhiên."""
        if not isinstance(plain_password, str) or not plain_password.strip():
            msg = "plain_password không được rỗng hoặc chỉ chứa khoảng trắng."
            raise ValueError(msg)

        salt = secrets.token_bytes(_SCRYPT_SALT_BYTES)
        dk = hashlib.scrypt(
            plain_password.encode("utf-8"),
            salt=salt,
            n=_SCRYPT_N,
            r=_SCRYPT_R,
            p=_SCRYPT_P,
            maxmem=_SCRYPT_MAXMEM,
            dklen=_SCRYPT_DKLEN,
        )
        return "$".join(
            [
                "scrypt",
                str(_SCRYPT_N),
                str(_SCRYPT_R),
                str(_SCRYPT_P),
                _b64url_encode(salt),
                _b64url_encode(dk),
            ]
        )

    def verify_password(self, plain_password: str, password_hash: str) -> bool:
        """Xác minh mật khẩu khớp với chuỗi hash scrypt đã lưu."""
        if not isinstance(plain_password, str) or not isinstance(password_hash, str):
            return False
        if not plain_password.strip() or not password_hash:
            return False

        parts = password_hash.split("$")
        if len(parts) != 6 or parts[0] != "scrypt":
            return False

        try:
            n = int(parts[1])
            r = int(parts[2])
            p = int(parts[3])
            if n <= 1 or r <= 0 or p <= 0:
                return False
            salt = _b64url_decode_strict(parts[4])
            expected_dk = _b64url_decode_strict(parts[5])
            if not salt or not expected_dk:
                return False

            candidate_dk = hashlib.scrypt(
                plain_password.encode("utf-8"),
                salt=salt,
                n=n,
                r=r,
                p=p,
                maxmem=_SCRYPT_MAXMEM,
                dklen=len(expected_dk),
            )
        except (ValueError, OverflowError):
            return False

        return hmac.compare_digest(candidate_dk, expected_dk)

    def _sign(self, signing_input: bytes) -> str:
        digest = hmac.new(self._secret, signing_input, hashlib.sha256).digest()
        return _b64url_encode(digest)

    def issue_token(self, user: Any) -> tuple[str, float]:
        """Sinh token ký HMAC-SHA256 kèm jti và exp hữu hạn từ UserRecord."""
        _validate_user_record(user)

        try:
            now = float(self._clock())
        except (ValueError, TypeError, OverflowError) as exc:
            msg = "Clock trả về thời điểm không hợp lệ."
            raise ValueError(msg) from exc

        if not _is_finite_number(now):
            msg = "Clock trả về thời điểm không hợp lệ."
            raise ValueError(msg)

        try:
            expires_at = now + self._ttl_seconds
        except OverflowError as exc:
            msg = "Thời điểm hết hạn (exp) vượt ngưỡng số thực."
            raise ValueError(msg) from exc

        if not _is_finite_number(expires_at):
            msg = "Thời điểm hết hạn (exp) không hữu hạn."
            raise ValueError(msg)

        jti = secrets.token_urlsafe(16)
        payload = {
            "sub": str(user.id),
            "username": str(user.username),
            "email": str(user.email),
            "display_name": str(user.display_name),
            "jti": jti,
            "iat": now,
            "exp": expires_at,
        }

        header_b64 = _b64url_encode(
            json.dumps(_TOKEN_HEADER, separators=(",", ":"), sort_keys=True).encode("utf-8")
        )
        payload_b64 = _b64url_encode(
            json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
        )
        signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
        sig_b64 = self._sign(signing_input)
        token = f"{header_b64}.{payload_b64}.{sig_b64}"
        return token, expires_at

    def _decode_verified_payload(self, token: str) -> dict[str, Any]:
        if not isinstance(token, str) or not token:
            msg = "Token không hợp lệ."
            raise AuthError("TOKEN_INVALID", msg)

        segments = token.split(".")
        if len(segments) != 3:
            msg = "Định dạng token không hợp lệ."
            raise AuthError("TOKEN_INVALID", msg)

        header_b64, payload_b64, sig_b64 = segments

        try:
            header_bytes = _b64url_decode_strict(header_b64)
            payload_bytes = _b64url_decode_strict(payload_b64)
            sig_bytes = _b64url_decode_strict(sig_b64)
        except ValueError as exc:
            msg = "Mã hóa base64url của token không hợp lệ."
            raise AuthError("TOKEN_INVALID", msg) from exc

        signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
        expected_sig = hmac.new(self._secret, signing_input, hashlib.sha256).digest()
        if not hmac.compare_digest(sig_bytes, expected_sig):
            msg = "Chữ ký token không hợp lệ."
            raise AuthError("TOKEN_INVALID", msg)

        try:
            header_obj = json.loads(header_bytes.decode("utf-8"))
            payload_obj = json.loads(payload_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            msg = "Nội dung JSON của token không hợp lệ."
            raise AuthError("TOKEN_INVALID", msg) from exc

        if not isinstance(header_obj, dict) or header_obj.get("alg") != "HS256":
            msg = "Thuật toán ký của token không được hỗ trợ."
            raise AuthError("TOKEN_INVALID", msg)

        if not isinstance(payload_obj, dict):
            msg = "Payload của token không hợp lệ."
            raise AuthError("TOKEN_INVALID", msg)

        for required_str in ("sub", "username", "email", "jti"):
            val = payload_obj.get(required_str)
            if not isinstance(val, str) or not val.strip():
                msg = f"Thiếu hoặc sai trường '{required_str}' trong payload."
                raise AuthError("TOKEN_INVALID", msg)

        display_name = payload_obj.get("display_name")
        if not isinstance(display_name, str):
            msg = "Trường display_name trong token không hợp lệ."
            raise AuthError("TOKEN_INVALID", msg)

        exp_raw = payload_obj.get("exp")
        if isinstance(exp_raw, bool) or not isinstance(exp_raw, (int, float)):
            msg = "Trường exp trong token không hợp lệ."
            raise AuthError("TOKEN_INVALID", msg)
        try:
            exp_val = float(exp_raw)
        except OverflowError as exc:
            msg = "Trường exp vượt ngưỡng số thực."
            raise AuthError("TOKEN_INVALID", msg) from exc
        if not math.isfinite(exp_val):
            msg = "Trường exp không hữu hạn."
            raise AuthError("TOKEN_INVALID", msg)

        normalized = dict(payload_obj)
        normalized["exp"] = exp_val
        return normalized

    def verify_token(self, token: str) -> Any:
        """Xác minh chữ ký, hạn dùng và trạng thái thu hồi của token."""
        payload = self._decode_verified_payload(token)

        try:
            now = float(self._clock())
        except (ValueError, TypeError, OverflowError) as exc:
            msg = "Clock trả về thời điểm không hợp lệ."
            raise AuthError("TOKEN_INVALID", msg) from exc

        if not math.isfinite(now):
            msg = "Clock trả về thời điểm không hợp lệ."
            raise AuthError("TOKEN_INVALID", msg)

        exp = float(payload["exp"])
        if now >= exp:
            msg = "Token đã hết hạn."
            raise AuthError("TOKEN_EXPIRED", msg)

        jti = str(payload["jti"])
        if self._session_store.is_revoked(jti):
            msg = "Token đã hết hiệu lực do đã bị thu hồi."
            raise AuthError("TOKEN_EXPIRED", msg)

        return _build_authenticated_user(
            user_id=str(payload["sub"]),
            username=str(payload["username"]),
            email=str(payload["email"]),
            display_name=str(payload["display_name"]),
            expires_at=exp,
        )

    def revoke_token(self, token: str) -> None:
        """Thu hồi token hợp lệ về chữ ký bằng cách lưu jti và exp vào session store."""
        payload = self._decode_verified_payload(token)
        jti = str(payload["jti"])
        exp = float(payload["exp"])
        self._session_store.revoke(jti, exp)