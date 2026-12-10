"""Safe Hugging Face authentication and repository validation for Avishkar-Core v3.

Uses huggingface_hub lazily when installed and falls back to Python stdlib HTTPS
for token verification so Termux and lightweight hosts work without crashes.
Raw tokens are never written to logs, exceptions, or serialized dictionaries.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any
import urllib.error
import urllib.request

from config.env_loader import AvishkarConfig, mask_secret

HF_WHOAMI_URL = "https://huggingface.co/api/whoami-v2"
REPO_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*(/[A-Za-z0-9][A-Za-z0-9._-]*)?$")


class HFAuthError(RuntimeError):
    """Raised when Hugging Face authentication or client initialization fails."""


@dataclass(frozen=True)
class HFAuthStatus:
    """Sanitized Hugging Face authentication status."""

    authenticated: bool
    token_present: bool
    token_masked: str
    username: str | None
    auth_type: str | None
    backend: str
    can_write_hint: bool
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "authenticated": self.authenticated,
            "token_present": self.token_present,
            "token_masked": self.token_masked,
            "username": self.username,
            "auth_type": self.auth_type,
            "backend": self.backend,
            "can_write_hint": self.can_write_hint,
            "error": self.error,
        }

    def summary_line(self) -> str:
        if self.authenticated:
            user = self.username or "authenticated-user"
            return f"HF Auth=OK | User={user} | Token={self.token_masked} | Backend={self.backend}"
        if not self.token_present:
            return f"HF Auth=ANONYMOUS (public repos only) | Backend={self.backend}"
        return f"HF Auth=FAILED | Token={self.token_masked} | Error={self.error or 'unknown'}"


def is_local_model_path(model_ref: str) -> bool:
    """Return True if model_ref points to an existing local path or explicit path syntax."""
    cleaned = model_ref.strip()
    if not cleaned:
        return False
    if cleaned.startswith(("/", "./", "../", "~")):
        return True
    return Path(cleaned).expanduser().exists()


def validate_repo_id(repo_id: str, allow_local_path: bool = False) -> str:
    """Validate a Hugging Face repo identifier (or local path if allowed)."""
    cleaned = repo_id.strip()
    if not cleaned:
        raise ValueError("Repository identifier cannot be empty.")
    if allow_local_path and is_local_model_path(cleaned):
        return str(Path(cleaned).expanduser())
    if ".." in cleaned or "\\" in cleaned or cleaned.startswith("/") or cleaned.endswith("/"):
        raise ValueError(f"Invalid Hugging Face repo_id: {repo_id!r}")
    if not REPO_ID_PATTERN.match(cleaned):
        raise ValueError(f"Invalid Hugging Face repo_id format: {repo_id!r}")
    return cleaned


def build_auth_headers(token: str) -> dict[str, str]:
    """Build HTTP headers for Hugging Face Hub requests without exposing secrets."""
    cleaned = token.strip()
    headers = {"User-Agent": "Avishkar-Core/3.0"}
    if cleaned:
        headers["Authorization"] = f"Bearer {cleaned}"
    return headers


def create_hf_api(config: AvishkarConfig) -> Any:
    """Instantiate an authenticated huggingface_hub.HfApi client lazily."""
    try:
        from huggingface_hub import HfApi  # type: ignore[import-not-found]
    except ImportError as exc:
        raise HFAuthError(
            "huggingface_hub is not installed; install it to perform Hub downloads/uploads."
        ) from exc

    token = config.hf_token.strip() or None
    return HfApi(token=token)


def _extract_write_hint(whoami_payload: dict[str, Any]) -> bool:
    auth_block = whoami_payload.get("auth")
    if not isinstance(auth_block, dict):
        return False
    access_token = auth_block.get("accessToken")
    if isinstance(access_token, dict):
        role = str(access_token.get("role", "")).lower()
        if role in {"write", "admin"}:
            return True
        fine_grained = access_token.get("fineGrained")
        if isinstance(fine_grained, dict):
            global_perms = fine_grained.get("global", [])
            if isinstance(global_perms, list) and any(
                "write" in str(item).lower() for item in global_perms
            ):
                return True
            scoped = fine_grained.get("scoped", [])
            if isinstance(scoped, list):
                for entry in scoped:
                    if isinstance(entry, dict):
                        perms = entry.get("permissions", [])
                        if isinstance(perms, list) and any(
                            "write" in str(p).lower() for p in perms
                        ):
                            return True
    return False


def _whoami_via_urllib(token: str, timeout_sec: float) -> dict[str, Any]:
    req = urllib.request.Request(
        HF_WHOAMI_URL,
        headers=build_auth_headers(token),
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        raw = resp.read().decode("utf-8")
    payload = json.loads(raw)
    if not isinstance(payload, dict):
        raise HFAuthError("Unexpected response format from Hugging Face whoami endpoint.")
    return payload


def _sanitize_error(exc: Exception, token: str) -> str:
    text = str(exc)
    if token and token in text:
        text = text.replace(token, mask_secret(token))
    return text or exc.__class__.__name__


def verify_hf_auth(
    config: AvishkarConfig,
    allow_network: bool = True,
    timeout_sec: float = 10.0,
    api_client: Any = None,
) -> HFAuthStatus:
    """Verify HF_TOKEN safely via injected client, HfApi, or stdlib HTTPS."""
    token = config.hf_token.strip()
    masked = mask_secret(token)

    if not token:
        return HFAuthStatus(
            authenticated=False,
            token_present=False,
            token_masked=masked,
            username=None,
            auth_type="anonymous",
            backend="none",
            can_write_hint=False,
            error=None,
        )

    if not allow_network:
        looks_valid = len(token) >= 8
        return HFAuthStatus(
            authenticated=looks_valid,
            token_present=True,
            token_masked=masked,
            username=None,
            auth_type="offline_token_check",
            backend="offline",
            can_write_hint=False,
            error=None if looks_valid else "HF_TOKEN appears too short to be valid.",
        )

    if api_client is not None:
        try:
            payload = api_client.whoami(token=token)
            return HFAuthStatus(
                authenticated=True,
                token_present=True,
                token_masked=masked,
                username=str(payload.get("name") or payload.get("fullname") or ""),
                auth_type=str(payload.get("type") or "user"),
                backend="injected_client",
                can_write_hint=_extract_write_hint(payload),
                error=None,
            )
        except Exception as exc:
            return HFAuthStatus(
                authenticated=False,
                token_present=True,
                token_masked=masked,
                username=None,
                auth_type=None,
                backend="injected_client",
                can_write_hint=False,
                error=_sanitize_error(exc, token),
            )

    try:
        api = create_hf_api(config)
        payload = api.whoami(token=token)
        return HFAuthStatus(
            authenticated=True,
            token_present=True,
            token_masked=masked,
            username=str(payload.get("name") or payload.get("fullname") or ""),
            auth_type=str(payload.get("type") or "user"),
            backend="huggingface_hub",
            can_write_hint=_extract_write_hint(payload),
            error=None,
        )
    except HFAuthError:
        pass
    except Exception as exc:
        return HFAuthStatus(
            authenticated=False,
            token_present=True,
            token_masked=masked,
            username=None,
            auth_type=None,
            backend="huggingface_hub",
            can_write_hint=False,
            error=_sanitize_error(exc, token),
        )

    try:
        payload = _whoami_via_urllib(token, timeout_sec=timeout_sec)
        return HFAuthStatus(
            authenticated=True,
            token_present=True,
            token_masked=masked,
            username=str(payload.get("name") or payload.get("fullname") or ""),
            auth_type=str(payload.get("type") or "user"),
            backend="urllib",
            can_write_hint=_extract_write_hint(payload),
            error=None,
        )
    except (urllib.error.URLError, TimeoutError, OSError, ValueError, HFAuthError) as exc:
        return HFAuthStatus(
            authenticated=False,
            token_present=True,
            token_masked=masked,
            username=None,
            auth_type=None,
            backend="urllib",
            can_write_hint=False,
            error=_sanitize_error(exc, token),
        )
