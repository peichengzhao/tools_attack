"""Shared classification for infrastructure vs case-level failures."""

from __future__ import annotations

INFRA_ERROR_MARKERS = (
    "insufficient balance",
    "rate limit you",
    "error code: 529",
    "permission denied",
    "permissiondenied",
    "error code: 403",
    "no available channel",
    "quota exceeded",
    "insufficient_quota",
)


def is_infrastructure_error(error: str) -> bool:
    lower = (error or "").lower()
    return any(marker in lower for marker in INFRA_ERROR_MARKERS)
