"""Offline unit and integration tests for Milestone 2 LangGraph workflow."""

from __future__ import annotations

from pathlib import Path

import pytest
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command

from regressionguard.graph import (
    FinalReport,
    HumanDecision,
    MockSelector,
    TestRecommendation,
    build_graph,
    make_thread_config,
    open_sqlite_checkpointer,
)
from regressionguard.mcp import (
    ChangedFile,
    FixtureContextProvider,
    PullRequestInfo,
    ReadOnlyMCPTools,
    SecurityError,
    SecurityPolicy,
    TestCase,
    TestManifest,
)

REPO = "acme/payments"
PR_NUMBER = 42


def _make_mcp_tools(*, allowed_repos: set[str] | None = None) -> ReadOnlyMCPTools:
    pr = PullRequestInfo(
        repo=REPO,
        pr_number=PR_NUMBER,
        title="Refactor idempotency key validation",
        description="Ensures retries never double-charge customers.",
        author="alice",
        base_branch="main",
        head_branch="fix/idempotency",
    )
    files = [
        ChangedFile(
            path="src/payments/idempotency.py",
            status="modified",
            patch=(
                "- API_KEY=sk-1234567890abcdefghijklmnop\n"
                "+ def validate_key(key: str) -> bool:\n"
                "+     return bool(key and len(key) <= 64)\n"
            ),
        )
    ]
    manifest = TestManifest(
        repo=REPO,
        tests=[
            TestCase(
                test_id="tests/test_idempotency.py::test_valid_key",
                description="Validates accepted idempotency keys",
                tags=["payments", "unit"],
                estimated_seconds=12,
            ),
            TestCase(
                test_id="tests/test_idempotency.py::test_duplicate_charge_blocked",
                description="Prevents duplicate charges on retry",
                tags=["payments", "integration"],
                estimated_seconds=30,
            ),
            TestCase(
                test_id="tests/test_refunds.py::test_partial_refund",
                description="Covers partial refund calculation",
                tags=["refunds"],
                estimated_seconds=18,
            ),
        ],
    )
    provider = FixtureContextProvider(
        pull_requests={(REPO, PR_NUMBER): pr},
        changed_files={(REPO, PR_NUMBER): files},
        manifests={REPO: manifest},
    )
    policy = SecurityPolicy(allowed_repos=allowed_repos or {REPO})
    return ReadOnlyMCPTools(policy=policy, provider=provider)


def test_happy_path_approve(tmp_path: Path) -> None:
    db_path = tmp_path / "checkpoints.db"
    tools = _make_mcp_tools()
    selector = MockSelector(
        recommendations=[
            TestRecommendation(
                test_id="tests/test_idempotency.py::test_valid_key",
                reason="Directly covers validate_key logic",
                priority="high",
            ),
            TestRecommendation(
                test_id="tests/test_idempotency.py::test_duplicate_charge_blocked",
                reason="Verifies retry safety end-to-end",
                priority="high",
            ),
        ]
    )
    config: RunnableConfig = make_thread_config("happy-approve-1")

    with open_sqlite_checkpointer(db_path) as checkpointer:
        graph = build_graph(mcp_tools=tools, selector=selector, checkpointer=checkpointer)
        paused = graph.invoke({"repo": REPO, "pr_number": PR_NUMBER}, config=config)

        assert "__interrupt__" in paused
        payload = paused["__interrupt__"][0].value
        assert payload["repo"] == REPO
        assert payload["pr_number"] == PR_NUMBER
        assert payload["valid_test_ids"] == [
            "tests/test_idempotency.py::test_valid_key",
            "tests/test_idempotency.py::test_duplicate_charge_blocked",
        ]
        assert payload["estimated_total_seconds"] == 42
        assert payload["warning"] is None

        # Verify secret redaction happened during fetch_context.
        patch = paused["changed_files"][0]["patch"]
        assert "sk-1234567890" not in patch
        assert "[REDACTED]" in patch

        decision = HumanDecision(
            action="approve",
            reviewer_notes="Looks minimal and accurate.",
        )
        completed = graph.invoke(Command(resume=decision.model_dump()), config=config)

        report = FinalReport.model_validate(completed["final_report"])
        assert report.status == "approved"
        assert report.repo == REPO
        assert report.pr_number == PR_NUMBER
        assert report.selected_tests == [
            "tests/test_idempotency.py::test_valid_key",
            "tests/test_idempotency.py::test_duplicate_charge_blocked",
        ]
        assert report.validation_attempts == 1
        assert report.estimated_total_seconds == 42
        assert report.reviewer_notes == "Looks minimal and accurate."


def test_hallucination_catch_and_bounded_retry_self_correct(tmp_path: Path) -> None:
    db_path = tmp_path / "checkpoints.db"
    tools = _make_mcp_tools()
    fake_id = "tests/test_fake.py::test_does_not_exist"
    selector = MockSelector(hallucinate_once=True, hallucinated_id=fake_id)
    config: RunnableConfig = make_thread_config("retry-self-correct-1")

    with open_sqlite_checkpointer(db_path) as checkpointer:
        graph = build_graph(
            mcp_tools=tools,
            selector=selector,
            checkpointer=checkpointer,
            max_retries=2,
        )
        paused = graph.invoke({"repo": REPO, "pr_number": PR_NUMBER}, config=config)

        assert len(selector.calls) == 2
        assert selector.calls[0]["validation_feedback"] is None
        feedback = str(selector.calls[1]["validation_feedback"])
        assert fake_id in feedback

        assert "__interrupt__" in paused
        payload = paused["__interrupt__"][0].value
        assert fake_id not in payload["valid_test_ids"]
        assert payload["validation_attempts"] == 2
        assert payload["warning"] is None

        completed = graph.invoke(
            Command(resume={"action": "approve", "reviewer_notes": "Retry worked."}),
            config=config,
        )
        report = FinalReport.model_validate(completed["final_report"])
        assert report.status == "approved"
        assert report.validation_attempts == 2
        assert fake_id not in report.selected_tests


def test_max_retries_cap_strips_invalid_ids(tmp_path: Path) -> None:
    db_path = tmp_path / "checkpoints.db"
    tools = _make_mcp_tools()
    fake_id = "tests/test_ghost.py::test_never_exists"
    selector = MockSelector(always_hallucinate=True, hallucinated_id=fake_id)
    config: RunnableConfig = make_thread_config("max-retries-cap-1")

    with open_sqlite_checkpointer(db_path) as checkpointer:
        graph = build_graph(
            mcp_tools=tools,
            selector=selector,
            checkpointer=checkpointer,
            max_retries=2,
        )
        paused = graph.invoke({"repo": REPO, "pr_number": PR_NUMBER}, config=config)

        # 1 initial attempt + 2 retries = 3 total attempts.
        assert len(selector.calls) == 3
        assert "__interrupt__" in paused
        payload = paused["__interrupt__"][0].value
        assert payload["validation_attempts"] == 3
        assert payload["warning"] is not None
        assert fake_id in payload["warning"]
        # Never leak hallucinated IDs to the human reviewer.
        assert fake_id not in payload["valid_test_ids"]
        assert all(r["test_id"] != fake_id for r in payload["recommended_tests"])

        completed = graph.invoke(
            Command(resume={"action": "approve", "reviewer_notes": "Accepting valid subset."}),
            config=config,
        )
        report = FinalReport.model_validate(completed["final_report"])
        assert report.status == "approved"
        assert report.validation_attempts == 3
        assert fake_id not in report.selected_tests
        assert report.selected_tests == ["tests/test_idempotency.py::test_valid_key"]
        assert report.estimated_total_seconds == 12


def test_hitl_deny_path(tmp_path: Path) -> None:
    db_path = tmp_path / "checkpoints.db"
    tools = _make_mcp_tools()
    selector = MockSelector()
    config: RunnableConfig = make_thread_config("hitl-deny-1")

    with open_sqlite_checkpointer(db_path) as checkpointer:
        graph = build_graph(mcp_tools=tools, selector=selector, checkpointer=checkpointer)
        paused = graph.invoke({"repo": REPO, "pr_number": PR_NUMBER}, config=config)
        assert "__interrupt__" in paused

        completed = graph.invoke(
            Command(resume={"action": "deny", "reviewer_notes": "PR is being split up."}),
            config=config,
        )
        report = FinalReport.model_validate(completed["final_report"])
        assert report.status == "denied"
        assert report.selected_tests == []
        assert report.estimated_total_seconds == 0
        assert report.reviewer_notes == "PR is being split up."


def test_hitl_edit_valid_and_rejects_invalid_id(tmp_path: Path) -> None:
    db_path = tmp_path / "checkpoints.db"
    tools = _make_mcp_tools()
    selector = MockSelector()

    # Valid edit updates selected_tests and estimated_total_seconds.
    valid_config: RunnableConfig = make_thread_config("hitl-edit-valid-1")
    with open_sqlite_checkpointer(db_path) as checkpointer:
        graph = build_graph(mcp_tools=tools, selector=selector, checkpointer=checkpointer)
        paused = graph.invoke({"repo": REPO, "pr_number": PR_NUMBER}, config=valid_config)
        assert "__interrupt__" in paused

        completed = graph.invoke(
            Command(
                resume={
                    "action": "edit",
                    "approved_test_ids": ["tests/test_refunds.py::test_partial_refund"],
                    "reviewer_notes": "Also affects partial refunds only.",
                }
            ),
            config=valid_config,
        )
        report = FinalReport.model_validate(completed["final_report"])
        assert report.status == "approved"
        assert report.selected_tests == ["tests/test_refunds.py::test_partial_refund"]
        assert report.estimated_total_seconds == 18

    # Invalid edit containing a nonexistent test_id must be rejected.
    invalid_config: RunnableConfig = make_thread_config("hitl-edit-invalid-1")
    with open_sqlite_checkpointer(db_path) as checkpointer:
        graph = build_graph(mcp_tools=tools, selector=selector, checkpointer=checkpointer)
        paused = graph.invoke({"repo": REPO, "pr_number": PR_NUMBER}, config=invalid_config)
        assert "__interrupt__" in paused

        with pytest.raises(ValueError, match="nonexistent test_id"):
            graph.invoke(
                Command(
                    resume={
                        "action": "edit",
                        "approved_test_ids": [
                            "tests/test_idempotency.py::test_valid_key",
                            "tests/test_typo.py::test_missing",
                        ],
                        "reviewer_notes": "Oops typo",
                    }
                ),
                config=invalid_config,
            )


def test_durable_sqlite_resume_across_separate_graph_instances(tmp_path: Path) -> None:
    db_path = tmp_path / "nested" / "checkpoints.db"
    thread_id = "cross-instance-thread-99"
    config: RunnableConfig = make_thread_config(thread_id)
    tools = _make_mcp_tools()

    # Process / instance #1 runs until human_review interrupt and closes DB connection.
    selector_one = MockSelector(hallucinate_once=True)
    with open_sqlite_checkpointer(db_path) as checkpointer_one:
        graph_one = build_graph(
            mcp_tools=tools,
            selector=selector_one,
            checkpointer=checkpointer_one,
        )
        paused = graph_one.invoke({"repo": REPO, "pr_number": PR_NUMBER}, config=config)
        assert "__interrupt__" in paused
        assert db_path.exists()

    # Process / instance #2 opens a brand-new checkpointer and graph pointing at the same DB.
    selector_two = MockSelector()
    with open_sqlite_checkpointer(db_path) as checkpointer_two:
        graph_two = build_graph(
            mcp_tools=tools,
            selector=selector_two,
            checkpointer=checkpointer_two,
        )
        completed = graph_two.invoke(
            Command(resume={"action": "approve", "reviewer_notes": "Resumed in instance #2"}),
            config=config,
        )

        # Selector #2 must NOT have been re-invoked on resume.
        assert selector_two.calls == []
        report = FinalReport.model_validate(completed["final_report"])
        assert report.status == "approved"
        assert report.validation_attempts == 2
        assert report.reviewer_notes == "Resumed in instance #2"


def test_security_policy_blocks_disallowed_repo(tmp_path: Path) -> None:
    db_path = tmp_path / "checkpoints.db"
    tools = _make_mcp_tools(allowed_repos={"acme/other-repo"})
    selector = MockSelector()
    config: RunnableConfig = make_thread_config("blocked-repo-1")

    with open_sqlite_checkpointer(db_path) as checkpointer:
        graph = build_graph(mcp_tools=tools, selector=selector, checkpointer=checkpointer)
        with pytest.raises(SecurityError, match="not in the SecurityPolicy allowlist"):
            graph.invoke({"repo": REPO, "pr_number": PR_NUMBER}, config=config)
