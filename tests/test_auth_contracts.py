from __future__ import annotations

from dataclasses import FrozenInstanceError
import inspect
import pytest

from neurostudio.auth import (
    AuthenticatedUser,
    AuthError,
    AuthService,
    DuplicateUserError,
    OwnershipRepository,
    UserRecord,
    UserRepository,
)


class InMemoryUserRepository:
    def __init__(self) -> None:
        self._users: dict[str, UserRecord] = {}
        self._seq = 0

    def create_user(
        self,
        *,
        username: str,
        email: str,
        password_hash: str,
        display_name: str,
    ) -> UserRecord:
        norm_username = username.strip()
        norm_email = email.strip().lower()
        for existing in self._users.values():
            if existing.username.lower() == norm_username.lower():
                raise DuplicateUserError("Username already exists")
            if existing.email.lower() == norm_email:
                raise DuplicateUserError("Email already exists")

        self._seq += 1
        user = UserRecord(
            id=f"usr_{self._seq}",
            username=norm_username,
            email=norm_email,
            display_name=display_name,
            password_hash=password_hash,
            created_at=1764200000.0 + self._seq,
        )
        self._users[user.id] = user
        return user

    def get_by_id(self, user_id: str) -> UserRecord | None:
        return self._users.get(user_id)

    def get_by_username(self, username: str) -> UserRecord | None:
        target = username.strip().lower()
        for user in self._users.values():
            if user.username.lower() == target:
                return user
        return None

    def get_by_email(self, email: str) -> UserRecord | None:
        target = email.strip().lower()
        for user in self._users.values():
            if user.email.lower() == target:
                return user
        return None

    def get_by_identifier(self, identifier: str) -> UserRecord | None:
        return self.get_by_username(identifier) or self.get_by_email(identifier)


class FakeAuthService:
    def __init__(self) -> None:
        self._tokens: dict[str, AuthenticatedUser] = {}
        self._revoked: set[str] = set()
        self._counter = 0

    def hash_password(self, plain_password: str) -> str:
        return f"fakehash:{plain_password}"

    def verify_password(self, plain_password: str, password_hash: str) -> bool:
        return password_hash == f"fakehash:{plain_password}"

    def issue_token(self, user: UserRecord) -> tuple[str, float]:
        self._counter += 1
        token = f"tok_{user.id}_{self._counter}"
        expires_at = user.created_at + 86400.0
        self._tokens[token] = AuthenticatedUser(
            id=user.id,
            username=user.username,
            email=user.email,
            display_name=user.display_name,
            expires_at=expires_at,
        )
        return token, expires_at

    def verify_token(self, token: str) -> AuthenticatedUser:
        if token in self._revoked:
            raise AuthError("TOKEN_EXPIRED", "Phiên đăng nhập đã bị thu hồi.")
        auth_user = self._tokens.get(token)
        if auth_user is None:
            raise AuthError("TOKEN_INVALID", "Token không hợp lệ.")
        return auth_user

    def revoke_token(self, token: str) -> None:
        self._revoked.add(token)
        self._tokens.pop(token, None)


class InMemoryOwnershipRepository:
    def __init__(self) -> None:
        self._owners: dict[tuple[str, str], str] = {}

    def get_owner_id(self, resource_type: str, resource_id: str) -> str | None:
        return self._owners.get((resource_type, resource_id))

    def list_owned_ids(self, resource_type: str, owner_id: str) -> list[str]:
        return [
            res_id
            for (res_type, res_id), owner in self._owners.items()
            if res_type == resource_type and owner == owner_id
        ]

    def assign_owner(self, resource_type: str, resource_id: str, owner_id: str) -> None:
        self._owners[(resource_type, resource_id)] = owner_id


def test_dataclasses_are_frozen_and_have_expected_fields() -> None:
    user = UserRecord(
        id="usr_1",
        username="nguyen_van_a",
        email="a@example.com",
        display_name="Nguyễn Văn A",
        password_hash="hashed",
        created_at=1764200000.0,
    )
    auth_user = AuthenticatedUser(
        id="usr_1",
        username="nguyen_van_a",
        email="a@example.com",
        display_name="Nguyễn Văn A",
        expires_at=1764286400.0,
    )

    with pytest.raises(FrozenInstanceError):
        user.username = "other"  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        auth_user.expires_at = 0.0  # type: ignore[misc]


def test_exceptions_contract() -> None:
    dup = DuplicateUserError("duplicate")
    assert isinstance(dup, Exception)

    err_default = AuthError("AUTH_REQUIRED", "Vui lòng đăng nhập.")
    assert err_default.code == "AUTH_REQUIRED"
    assert err_default.detail == "Vui lòng đăng nhập."
    assert err_default.status_code == 401
    assert str(err_default) == "Vui lòng đăng nhập."

    err_custom = AuthError("FORBIDDEN_RESOURCE", "Không có quyền.", status_code=403)
    assert err_custom.status_code == 403


def test_user_repository_contract() -> None:
    repo = InMemoryUserRepository()
    assert isinstance(repo, UserRepository)

    sig = inspect.signature(UserRepository.create_user)
    assert list(sig.parameters.keys()) == [
        "self",
        "username",
        "email",
        "password_hash",
        "display_name",
    ]

    created = repo.create_user(
        username="nguyen_van_a",
        email="A@Example.com",
        password_hash="hash_1",
        display_name="Nguyễn Văn A",
    )
    assert repo.get_by_id(created.id) == created
    assert repo.get_by_username("NGUYEN_VAN_A") == created
    assert repo.get_by_email("a@example.com") == created
    assert repo.get_by_identifier("a@example.com") == created
    assert repo.get_by_identifier("unknown") is None

    with pytest.raises(DuplicateUserError):
        repo.create_user(
            username="nguyen_van_a",
            email="other@example.com",
            password_hash="hash_2",
            display_name="Other",
        )


def test_auth_service_contract() -> None:
    service = FakeAuthService()
    assert isinstance(service, AuthService)

    hashed = service.hash_password("StrongPassword123!")
    assert hashed != "StrongPassword123!"
    assert service.verify_password("StrongPassword123!", hashed) is True
    assert service.verify_password("wrong", hashed) is False

    user = UserRecord(
        id="usr_1",
        username="nguyen_van_a",
        email="a@example.com",
        display_name="Nguyễn Văn A",
        password_hash=hashed,
        created_at=1764200000.0,
    )
    token, expires_at = service.issue_token(user)
    auth_user = service.verify_token(token)
    assert auth_user.id == user.id
    assert auth_user.expires_at == expires_at

    service.revoke_token(token)
    with pytest.raises(AuthError) as exc_info:
        service.verify_token(token)
    assert exc_info.value.code == "TOKEN_EXPIRED"
    assert exc_info.value.status_code == 401


def test_ownership_repository_contract() -> None:
    repo = InMemoryOwnershipRepository()
    assert isinstance(repo, OwnershipRepository)

    repo.assign_owner("project", "prj_1", "usr_1")
    repo.assign_owner("project", "prj_2", "usr_1")
    assert repo.get_owner_id("project", "prj_1") == "usr_1"
    assert repo.get_owner_id("project", "prj_999") is None
    assert sorted(repo.list_owned_ids("project", "usr_1")) == ["prj_1", "prj_2"]
