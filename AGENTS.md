# AGENTS.md — RegressionGuard AI

## Project Overview
RegressionGuard AI is a stateful LangGraph agent backed by a secure, read-only Model Context Protocol (MCP) server that maps Pull Request diffs to a real test manifest, validates every recommended test ID to eliminate hallucinations, and pauses for human-in-the-loop (HITL) approval.

## Engineering Standards
- **Package manager & Python:** Always use `uv` (`uv add`, `uv run pytest`, `uv run ruff check .`).
- **Layout:** Package code under `src/regressionguard/`, tests under `tests/`.
- **Security First:** The MCP server must be strictly read-only, enforce repository allowlists, strip/redact secrets from diffs, and enforce output size bounds.
- **Offline Tests:** All `pytest` unit tests must run 100% offline with zero external API keys or live GitHub calls.
- **Scope Discipline:** Only build what is requested in the current milestone. Do not jump ahead to future milestones.
