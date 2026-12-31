"""Offline unit and integration tests for FastAPI HITL service and CLI runner."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
from httpx import ASGITransport

from regressionguard.api import create_app
from regressionguard.cli import main as cli_main
from regressionguard.evals.dataset import EVAL_REPO


@pytest.mark.asyncio
async def test_healthz(tmp_path: Path) -> None:
    app = create_app(db_path=tmp_path / "checkpoints.db")
    async with httpx.AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        resp = await client.get("/healthz")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


@pytest.mark.asyncio
async def test_runs_lifecycle_approve(tmp_path: Path) -> None:
    app = create_app(db_path=tmp_path / "checkpoints.db")
    async with httpx.AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        # 1. Start run -> pauses at human_review interrupt.
        create_resp = await client.post(
            "/runs",
            json={"repo": EVAL_REPO, "pr_number": 101, "thread_id": "api-approve-101"},
        )
        assert create_resp.status_code == 200
        created = create_resp.json()
        assert created["thread_id"] == "api-approve-101"
        assert created["status"] == "awaiting_approval"
        assert created["interrupt_payload"]["pr_number"] == 101
        assert len(created["interrupt_payload"]["valid_test_ids"]) == 3

        # 2. Inspect paused checkpoint state.
        get_resp = await client.get("/runs/api-approve-101")
        assert get_resp.status_code == 200
        assert get_resp.json()["status"] == "awaiting_approval"

        # 3. Resume with approve decision.
        dec_resp = await client.post(
            "/runs/api-approve-101/decision",
            json={"action": "approve", "reviewer_notes": "Ship it."},
        )
        assert dec_resp.status_code == 200
        report = dec_resp.json()
        assert report["status"] == "approved"
        assert report["reviewer_notes"] == "Ship it."
        assert len(report["selected_tests"]) == 3

        # 4. Inspect finalized checkpoint state.
        final_resp = await client.get("/runs/api-approve-101")
        assert final_resp.status_code == 200
        assert final_resp.json()["status"] == "approved"
        assert final_resp.json()["final_report"]["status"] == "approved"

        # 5. Re-deciding a finalized run returns 409 Conflict.
        dup_resp = await client.post(
            "/runs/api-approve-101/decision",
            json={"action": "deny", "reviewer_notes": "Too late"},
        )
        assert dup_resp.status_code == 409


@pytest.mark.asyncio
async def test_runs_lifecycle_deny(tmp_path: Path) -> None:
    app = create_app(db_path=tmp_path / "checkpoints.db")
    async with httpx.AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        create_resp = await client.post(
            "/runs",
            json={"repo": EVAL_REPO, "pr_number": 102, "thread_id": "api-deny-102"},
        )
        assert create_resp.status_code == 200

        dec_resp = await client.post(
            "/runs/api-deny-102/decision",
            json={"action": "deny", "reviewer_notes": "PR postponed."},
        )
        assert dec_resp.status_code == 200
        report = dec_resp.json()
        assert report["status"] == "denied"
        assert report["selected_tests"] == []
        assert report["estimated_total_seconds"] == 0


@pytest.mark.asyncio
async def test_runs_lifecycle_edit_valid_and_invalid(tmp_path: Path) -> None:
    app = create_app(db_path=tmp_path / "checkpoints.db")
    async with httpx.AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        # Valid edit.
        await client.post(
            "/runs",
            json={"repo": EVAL_REPO, "pr_number": 101, "thread_id": "api-edit-valid"},
        )
        ok_resp = await client.post(
            "/runs/api-edit-valid/decision",
            json={
                "action": "edit",
                "approved_test_ids": ["tests/test_mailer.py::test_exponential_backoff_retry"],
                "reviewer_notes": "Narrowed scope.",
            },
        )
        assert ok_resp.status_code == 200
        assert ok_resp.json()["selected_tests"] == [
            "tests/test_mailer.py::test_exponential_backoff_retry"
        ]
        assert ok_resp.json()["estimated_total_seconds"] == 9

        # Invalid edit returns 422.
        await client.post(
            "/runs",
            json={"repo": EVAL_REPO, "pr_number": 101, "thread_id": "api-edit-invalid"},
        )
        bad_resp = await client.post(
            "/runs/api-edit-invalid/decision",
            json={
                "action": "edit",
                "approved_test_ids": ["tests/test_nonexistent.py::test_nope"],
                "reviewer_notes": "Bad ID.",
            },
        )
        assert bad_resp.status_code == 422


@pytest.mark.asyncio
async def test_disallowed_repo_returns_403_and_unknown_thread_404(tmp_path: Path) -> None:
    app = create_app(db_path=tmp_path / "checkpoints.db")
    async with httpx.AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        blocked = await client.post(
            "/runs",
            json={"repo": "evil/unauthorized-repo", "pr_number": 1},
        )
        assert blocked.status_code == 403
        assert "allowlist" in blocked.json()["detail"]

        missing = await client.get("/runs/does-not-exist-thread")
        assert missing.status_code == 404


def test_cli_runner_auto_decision_approve(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    db_path = tmp_path / "cli_checkpoints.db"
    exit_code = cli_main(
        [
            "--repo",
            EVAL_REPO,
            "--pr",
            "101",
            "--thread-id",
            "cli-demo-101",
            "--db-path",
            str(db_path),
            "--auto-decision",
            "approve",
        ]
    )
    assert exit_code == 0
    out = capsys.readouterr().out
    assert "HITL Review (thread: cli-demo-101)" in out
    assert '"status": "approved"' in out
    assert db_path.exists()
