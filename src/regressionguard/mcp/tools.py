"""Strictly read-only MCP tool layer for PR metadata, diffs, and test manifests."""

from __future__ import annotations

from typing import Protocol

from regressionguard.mcp.models import ChangedFile, PullRequestInfo, TestManifest
from regressionguard.mcp.security import SecurityPolicy


class ContextProvider(Protocol):
    """Read-only data source backing the MCP tools."""

    def fetch_pull_request(self, repo: str, pr_number: int) -> PullRequestInfo: ...

    def fetch_changed_files(self, repo: str, pr_number: int) -> list[ChangedFile]: ...

    def fetch_test_manifest(self, repo: str) -> TestManifest: ...


class FixtureContextProvider:
    """In-memory read-only context provider for offline execution and tests."""

    def __init__(
        self,
        pull_requests: dict[tuple[str, int], PullRequestInfo] | None = None,
        changed_files: dict[tuple[str, int], list[ChangedFile]] | None = None,
        manifests: dict[str, TestManifest] | None = None,
    ) -> None:
        self._pull_requests = dict(pull_requests or {})
        self._changed_files = dict(changed_files or {})
        self._manifests = dict(manifests or {})

    def fetch_pull_request(self, repo: str, pr_number: int) -> PullRequestInfo:
        key = (repo, pr_number)
        if key not in self._pull_requests:
            raise KeyError(f"Pull request {repo}#{pr_number} not found.")
        return self._pull_requests[key]

    def fetch_changed_files(self, repo: str, pr_number: int) -> list[ChangedFile]:
        key = (repo, pr_number)
        if key not in self._changed_files:
            raise KeyError(f"Changed files for {repo}#{pr_number} not found.")
        return list(self._changed_files[key])

    def fetch_test_manifest(self, repo: str) -> TestManifest:
        if repo not in self._manifests:
            raise KeyError(f"Test manifest for {repo!r} not found.")
        return self._manifests[repo]


def get_pull_request(
    repo: str,
    pr_number: int,
    *,
    policy: SecurityPolicy,
    provider: ContextProvider,
) -> PullRequestInfo:
    """Read PR metadata through the SecurityPolicy boundary."""
    policy.check_repo_allowed(repo)
    policy.check_rate_limit()
    pr = provider.fetch_pull_request(repo, pr_number)
    return pr.model_copy(
        update={
            "title": policy.sanitize_text(pr.title),
            "description": policy.sanitize_text(pr.description),
        }
    )


def get_changed_files(
    repo: str,
    pr_number: int,
    *,
    policy: SecurityPolicy,
    provider: ContextProvider,
) -> list[ChangedFile]:
    """Read PR changed files and sanitized diffs through the SecurityPolicy boundary."""
    policy.check_repo_allowed(repo)
    policy.check_rate_limit()
    files = provider.fetch_changed_files(repo, pr_number)[: policy.max_files]
    return [
        f.model_copy(update={"patch": policy.sanitize_patch(f.patch)})
        for f in files
    ]


def get_test_manifest(
    repo: str,
    *,
    policy: SecurityPolicy,
    provider: ContextProvider,
) -> TestManifest:
    """Read the authoritative test manifest through the SecurityPolicy boundary."""
    policy.check_repo_allowed(repo)
    policy.check_rate_limit()
    manifest = provider.fetch_test_manifest(repo)
    return manifest.model_copy(
        update={"tests": manifest.tests[: policy.max_manifest_tests]}
    )


class ReadOnlyMCPTools:
    """Convenience wrapper binding a SecurityPolicy and ContextProvider."""

    def __init__(self, policy: SecurityPolicy, provider: ContextProvider) -> None:
        self.policy = policy
        self.provider = provider

    def get_pull_request(self, repo: str, pr_number: int) -> PullRequestInfo:
        return get_pull_request(repo, pr_number, policy=self.policy, provider=self.provider)

    def get_changed_files(self, repo: str, pr_number: int) -> list[ChangedFile]:
        return get_changed_files(repo, pr_number, policy=self.policy, provider=self.provider)

    def get_test_manifest(self, repo: str) -> TestManifest:
        return get_test_manifest(repo, policy=self.policy, provider=self.provider)
