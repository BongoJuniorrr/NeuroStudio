from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass(frozen=True)
class UserRecord:
    id: str
    username: str
    email: str
    display_name: str
    password_hash: str
    created_at: float


@dataclass(frozen=True)
class AuthenticatedUser:
    id: str
    username: str
    email: str
    display_name: str
    expires_at: float


class DuplicateUserError(Exception):
    """Ném ra khi username hoặc email đã tồn tại."""


class AuthError(Exception):
    """Lỗi xác thực có kèm mã lỗi chuẩn (AUTH_REQUIRED, TOKEN_INVALID, TOKEN_EXPIRED, INVALID_CREDENTIALS)."""

    def __init__(self, code: str, detail: str, status_code: int = 401) -> None:
        super().__init__(detail)
        self.code = code
        self.detail = detail
        self.status_code = status_code


@runtime_checkable
class UserRepository(Protocol):
    def create_user(
        self,
        *,
        username: str,
        email: str,
        password_hash: str,
        display_name: str,
    ) -> UserRecord: ...

    def get_by_id(self, user_id: str) -> UserRecord | None: ...

    def get_by_username(self, username: str) -> UserRecord | None: ...

    def get_by_email(self, email: str) -> UserRecord | None: ...

    def get_by_identifier(self, identifier: str) -> UserRecord | None: ...


@runtime_checkable
class AuthService(Protocol):
    def hash_password(self, plain_password: str) -> str: ...

    def verify_password(self, plain_password: str, password_hash: str) -> bool: ...

    def issue_token(self, user: UserRecord) -> tuple[str, float]: ...

    def verify_token(self, token: str) -> AuthenticatedUser: ...

    def revoke_token(self, token: str) -> None: ...


@runtime_checkable
class OwnershipRepository(Protocol):
    def get_owner_id(self, resource_type: str, resource_id: str) -> str | None: ...

    def list_owned_ids(self, resource_type: str, owner_id: str) -> list[str]: ...

    def assign_owner(self, resource_type: str, resource_id: str, owner_id: str) -> None: ...
