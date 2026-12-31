"""Security policy enforcing allowlists, secret redaction, and output bounds."""

from __future__ import annotations

import re
import time
from collections import deque

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    # OpenAI / Anthropic / generic API keys
    re.compile(r"\bsk-[A-Za-z0-9_-]{12,}\b"),
    # GitHub tokens
    re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{16,}\b"),
    # AWS access keys
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    # Bearer tokens
    re.compile(r"(?i)(Bearer\s+)[A-Za-z0-9._~+/-]{8,}=*"),
    # Private key blocks
    re.compile(
        r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"
    ),
    # Generic key/secret/token/password assignments
    re.compile(
        r"(?i)\b(api[_-]?key|secret|password|token|access[_-]?token)\s*([:=])\s*['\"]?([^\s'\"]{8,})['\"]?"
    ),
)

_TRUNCATION_MARKER = "\n[TRUNCATED]"


class SecurityError(PermissionError):
    """Raised when a request violates the read-only MCP SecurityPolicy."""


class SecurityPolicy:
    """Enforces repository allowlists, secret redaction, and output size limits."""

    def __init__(
        self,
        allowed_repos: set[str] | frozenset[str] | None = None,
        max_patch_chars: int = 8_000,
        max_files: int = 100,
        max_manifest_tests: int = 1_000,
        max_requests_per_minute: int = 60,
    ) -> None:
        self.allowed_repos: frozenset[str] | None = (
            frozenset(allowed_repos) if allowed_repos is not None else None
        )
        self.max_patch_chars = max_patch_chars
        self.max_files = max_files
        self.max_manifest_tests = max_manifest_tests
        self.max_requests_per_minute = max_requests_per_minute
        self._request_timestamps: deque[float] = deque()

    def check_rate_limit(self) -> None:
        """Enforce a sliding 60-second rate limit across MCP tool calls."""
        now = time.monotonic()
        cutoff = now - 60.0
        while self._request_timestamps and self._request_timestamps[0] <= cutoff:
            self._request_timestamps.popleft()
        if len(self._request_timestamps) >= self.max_requests_per_minute:
            raise SecurityError(
                f"Rate limit exceeded: max {self.max_requests_per_minute} requests per minute."
            )
        self._request_timestamps.append(now)

    def check_repo_allowed(self, repo: str) -> None:
        """Verify that the repository is permitted by the allowlist."""
        if not repo or "/" not in repo or ".." in repo:
            raise SecurityError(f"Invalid repository identifier: {repo!r}")
        if self.allowed_repos is not None and repo not in self.allowed_repos:
            raise SecurityError(f"Repository {repo!r} is not in the SecurityPolicy allowlist.")

    def redact_secrets(self, text: str) -> str:
        """Strip or mask common secret patterns from text."""
        redacted = text
        redacted = _SECRET_PATTERNS[0].sub("[REDACTED]", redacted)
        redacted = _SECRET_PATTERNS[1].sub("[REDACTED]", redacted)
        redacted = _SECRET_PATTERNS[2].sub("[REDACTED]", redacted)
        redacted = _SECRET_PATTERNS[3].sub(r"\1[REDACTED]", redacted)
        redacted = _SECRET_PATTERNS[4].sub("[REDACTED]", redacted)
        redacted = _SECRET_PATTERNS[5].sub(r"\1\2[REDACTED]", redacted)
        return redacted

    def sanitize_patch(self, patch: str) -> str:
        """Redact secrets and enforce maximum patch character length."""
        cleaned = self.redact_secrets(patch)
        if len(cleaned) > self.max_patch_chars:
            limit = max(0, self.max_patch_chars - len(_TRUNCATION_MARKER))
            return cleaned[:limit] + _TRUNCATION_MARKER
        return cleaned

    def sanitize_text(self, text: str) -> str:
        """Redact secrets and bound free-form text fields."""
        return self.sanitize_patch(text)
