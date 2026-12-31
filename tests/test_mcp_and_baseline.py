"""Offline unit tests for read-only MCP tools, SecurityPolicy, and BaselineSelector."""

from __future__ import annotations

import pytest

from regressionguard.graph import BaselineSelector
from regressionguard.mcp import (
    ChangedFile,
    FixtureContextProvider,
    PullRequestInfo,
    SecurityError,
    SecurityPolicy,
    TestCase,
    TestManifest,
    get_changed_files,
    get_pull_request,
    get_test_manifest,
)

REPO = "acme/billing"
PR_NUMBER = 7


def _make_provider() -> FixtureContextProvider:
    pr = PullRequestInfo(
        repo=REPO,
        pr_number=PR_NUMBER,
        title="Update invoice webhook auth",
        description="Uses Authorization: Bearer supersecret_bearer_token_999 for callbacks.",
        author="bob",
    )
    files = [
        ChangedFile(
            path="src/billing/invoice.py",
            status="modified",
            patch=(
                "- api_key = 'sk-abcdefghijklmnopqrstuvwxyz123456'\n"
                "+ header = 'Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9'\n"
            ),
        )
    ]
    manifest = TestManifest(
        repo=REPO,
        tests=[
            TestCase(
                test_id="tests/test_invoice.py::test_create_invoice",
                description="Covers invoice creation flow",
                tags=["billing", "invoice"],
                estimated_seconds=15,
            ),
            TestCase(
                test_id="tests/test_refunds.py::test_full_refund",
                description="Covers full refund flow",
                tags=["refunds"],
                estimated_seconds=20,
            ),
        ],
    )
    return FixtureContextProvider(
        pull_requests={(REPO, PR_NUMBER): pr},
        changed_files={(REPO, PR_NUMBER): files},
        manifests={REPO: manifest},
    )


from regressionguard.mcp.server import create_mcp_server


def test_secret_redaction_api_keys_and_bearer_tokens() -> None:
    policy = SecurityPolicy(allowed_repos={REPO})
    raw_diff = (
        "OPENAI_KEY=sk-1234567890abcdefghijklmnop\n"
        "Authorization: Bearer my.secret.jwt_token_value\n"
        "api_key='super_secret_value_123'\n"
    )
    redacted = policy.sanitize_patch(raw_diff)

    assert "sk-1234567890abcdefghijklmnop" not in redacted
    assert "my.secret.jwt_token_value" not in redacted
    assert "super_secret_value_123" not in redacted
    assert "[REDACTED]" in redacted


def test_diff_truncation_marker() -> None:
    policy = SecurityPolicy(allowed_repos={REPO}, max_patch_chars=60)
    long_patch = "+" + ("x" * 200)
    sanitized = policy.sanitize_patch(long_patch)

    assert len(sanitized) <= 60
    assert "[TRUNCATED]" in sanitized


def test_rate_limiting() -> None:
    policy = SecurityPolicy(allowed_repos={REPO}, max_requests_per_minute=2)
    provider = _make_provider()

    get_pull_request(REPO, PR_NUMBER, policy=policy, provider=provider)
    get_test_manifest(REPO, policy=policy, provider=provider)

    with pytest.raises(SecurityError, match="Rate limit exceeded"):
        get_changed_files(REPO, PR_NUMBER, policy=policy, provider=provider)


def test_all_three_read_only_mcp_tools() -> None:
    policy = SecurityPolicy(allowed_repos={REPO})
    provider = _make_provider()

    pr = get_pull_request(REPO, PR_NUMBER, policy=policy, provider=provider)
    assert pr.repo == REPO
    assert pr.pr_number == PR_NUMBER
    assert "supersecret_bearer_token_999" not in pr.description
    assert "[REDACTED]" in pr.description

    files = get_changed_files(REPO, PR_NUMBER, policy=policy, provider=provider)
    assert len(files) == 1
    assert "sk-abcdefghijklmnopqrstuvwxyz123456" not in files[0].patch
    assert "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9" not in files[0].patch
    assert "[REDACTED]" in files[0].patch

    manifest = get_test_manifest(REPO, policy=policy, provider=provider)
    assert manifest.repo == REPO
    assert "tests/test_invoice.py::test_create_invoice" in manifest.test_ids()


def test_baseline_selector_code_vs_docs_only() -> None:
    provider = _make_provider()
    pr = provider.fetch_pull_request(REPO, PR_NUMBER)
    manifest = provider.fetch_test_manifest(REPO)
    selector = BaselineSelector()

    code_recs = selector.select(
        pr,
        [ChangedFile(path="src/billing/invoice.py", status="modified", patch="+ pass")],
        manifest,
    )
    assert [rec.test_id for rec in code_recs] == [
        "tests/test_invoice.py::test_create_invoice"
    ]

    docs_recs = selector.select(
        pr,
        [
            ChangedFile(path="README.md", status="modified", patch="+ typo fix"),
            ChangedFile(path="docs/architecture.rst", status="modified", patch="+ note"),
        ],
        manifest,
    )
    assert docs_recs == []


@pytest.mark.asyncio
async def test_mcp_server_registers_only_three_read_only_tools_and_enforces_policy() -> None:
    server = create_mcp_server()
    tools = await server.list_tools()
    assert {tool.name for tool in tools} == {
        "get_pull_request",
        "get_changed_files",
        "get_test_manifest",
    }

    # Allowed repo succeeds and returns sanitized manifest data.
    ok_result = await server.call_tool("get_test_manifest", {"repo": "acme/shop"})
    assert getattr(ok_result, "is_error", False) is False

    # Disallowed repo is blocked by SecurityPolicy.
    with pytest.raises(Exception) as exc_info:
        await server.call_tool("get_test_manifest", {"repo": "evil/unauthorized-repo"})
    assert isinstance(exc_info.value, SecurityError) or isinstance(
        exc_info.value.__cause__, SecurityError
    )
    cause = exc_info.value.__cause__ or exc_info.value
    assert "allowlist" in str(cause)
