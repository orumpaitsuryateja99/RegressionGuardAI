"""Runnable strictly read-only stdio MCP server for RegressionGuard AI."""

from __future__ import annotations

from typing import Any

from mcp.server import MCPServer

from regressionguard.evals.dataset import build_eval_provider, load_default_eval_suite
from regressionguard.mcp.security import SecurityPolicy
from regressionguard.mcp.tools import ReadOnlyMCPTools


def build_default_mcp_tools() -> ReadOnlyMCPTools:
    """Create ReadOnlyMCPTools backed by SecurityPolicy and default repo fixtures."""
    cases, manifest = load_default_eval_suite()
    provider = build_eval_provider(cases, manifest)
    allowed_repos = {c.repo for c in cases} | {manifest.repo}
    policy = SecurityPolicy(allowed_repos=allowed_repos)
    return ReadOnlyMCPTools(policy=policy, provider=provider)


def create_mcp_server(mcp_tools: ReadOnlyMCPTools | None = None) -> MCPServer[Any]:
    """Create a read-only MCPServer exposing only PR and test manifest read tools."""
    tools = mcp_tools if mcp_tools is not None else build_default_mcp_tools()
    server: MCPServer[Any] = MCPServer(
        name="regressionguard-mcp",
        instructions=(
            "Strictly read-only MCP server exposing PR metadata, sanitized diffs, "
            "and authoritative test manifests enforced by SecurityPolicy."
        ),
    )

    @server.tool(
        name="get_pull_request",
        description="Read sanitized Pull Request metadata (read-only).",
    )
    def get_pull_request(repo: str, pr_number: int) -> dict[str, Any]:
        return tools.get_pull_request(repo, pr_number).model_dump()

    @server.tool(
        name="get_changed_files",
        description="Read PR changed files with secret-redacted, bounded diffs (read-only).",
    )
    def get_changed_files(repo: str, pr_number: int) -> list[dict[str, Any]]:
        return [f.model_dump() for f in tools.get_changed_files(repo, pr_number)]

    @server.tool(
        name="get_test_manifest",
        description="Read the authoritative repository test manifest (read-only).",
    )
    def get_test_manifest(repo: str) -> dict[str, Any]:
        return tools.get_test_manifest(repo).model_dump()

    return server


def main() -> None:
    """Launch the read-only RegressionGuard AI MCP server over stdio."""
    create_mcp_server().run(transport="stdio")


if __name__ == "__main__":
    main()
