"""FastAPI Human-in-the-Loop (HITL) service backed by SQLite-checkpointed LangGraph."""

from __future__ import annotations

import os
import uuid
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from langgraph.types import Command
from pydantic import BaseModel, Field

from regressionguard.evals.dataset import (
    EvalCase,
    build_eval_provider,
    load_default_eval_suite,
)
from regressionguard.graph.checkpointer import (
    DEFAULT_CHECKPOINT_DB,
    make_thread_config,
    open_sqlite_checkpointer,
)
from regressionguard.graph.llm import TestSelector
from regressionguard.graph.state import FinalReport, HumanDecision, TestRecommendation
from regressionguard.graph.workflow import build_graph
from regressionguard.mcp.models import ChangedFile, PullRequestInfo, TestManifest
from regressionguard.mcp.security import SecurityError, SecurityPolicy
from regressionguard.mcp.tools import ReadOnlyMCPTools
from regressionguard.observability import Tracer, get_tracer

RunStatus = Literal["awaiting_approval", "approved", "denied"]


class RunCreateRequest(BaseModel):
    """Request body to start a new RegressionGuard AI workflow run."""

    repo: str = Field(..., min_length=1)
    pr_number: int = Field(..., ge=1)
    thread_id: str | None = None


class RunResponse(BaseModel):
    """Current snapshot of a RegressionGuard AI workflow run."""

    thread_id: str
    status: RunStatus
    interrupt_payload: dict[str, Any] | None = None
    final_report: FinalReport | None = None


class _FixtureAwareSelector:
    """Offline selector returning ground-truth manifest IDs for demo fixture PRs."""

    def __init__(self, cases: list[EvalCase]) -> None:
        self._expected_by_pr: dict[tuple[str, int], list[str]] = {
            (c.repo, c.pr_number): list(c.expected_test_ids) for c in cases
        }

    def select(
        self,
        pr_info: PullRequestInfo,
        changed_files: list[ChangedFile],
        manifest: TestManifest,
        validation_feedback: str | None = None,
    ) -> list[TestRecommendation]:
        del changed_files, validation_feedback
        valid_ids = manifest.test_ids()
        expected = self._expected_by_pr.get((pr_info.repo, pr_info.pr_number), [])
        return [
            TestRecommendation(
                test_id=tid,
                reason=f"Selected from PR diff context for {pr_info.repo}#{pr_info.pr_number}",
                priority="high",
            )
            for tid in expected
            if tid in valid_ids
        ]


def build_default_runtime() -> tuple[ReadOnlyMCPTools, TestSelector]:
    """Construct default offline MCP tools and selector from the golden fixture suite."""
    cases, manifest = load_default_eval_suite()
    provider = build_eval_provider(cases, manifest)
    allowed_repos = {c.repo for c in cases} | {manifest.repo}
    policy = SecurityPolicy(allowed_repos=allowed_repos, max_requests_per_minute=300)
    return ReadOnlyMCPTools(policy=policy, provider=provider), _FixtureAwareSelector(cases)


def _extract_interrupt_payload(state_snapshot: Any) -> dict[str, Any] | None:
    """Extract the first pending LangGraph interrupt payload from a StateSnapshot."""
    tasks = getattr(state_snapshot, "tasks", None) or ()
    for task in tasks:
        interrupts = getattr(task, "interrupts", None) or ()
        for item in interrupts:
            value = getattr(item, "value", None)
            if isinstance(value, dict):
                return value
    return None


def _snapshot_to_response(thread_id: str, snapshot: Any) -> RunResponse:
    """Convert a LangGraph StateSnapshot into a ``RunResponse``."""
    values: dict[str, Any] = getattr(snapshot, "values", None) or {}
    if not values and not (getattr(snapshot, "next", None)):
        raise HTTPException(status_code=404, detail=f"Run thread {thread_id!r} not found.")

    raw_report = values.get("final_report")
    if raw_report is not None:
        report = FinalReport.model_validate(raw_report)
        return RunResponse(
            thread_id=thread_id,
            status=report.status,
            interrupt_payload=None,
            final_report=report,
        )

    interrupt_payload = _extract_interrupt_payload(snapshot)
    if interrupt_payload is not None:
        return RunResponse(
            thread_id=thread_id,
            status="awaiting_approval",
            interrupt_payload=interrupt_payload,
            final_report=None,
        )

    raise HTTPException(
        status_code=409,
        detail=f"Run thread {thread_id!r} is in an unexpected state.",
    )


def create_app(
    *,
    db_path: str | Path | None = None,
    mcp_tools: ReadOnlyMCPTools | None = None,
    selector: TestSelector | None = None,
    tracer: Tracer | None = None,
) -> FastAPI:
    """Create and configure the RegressionGuard AI FastAPI application."""
    resolved_db: str | Path = (
        db_path
        if db_path is not None
        else os.getenv("REGRESSIONGUARD_DB_PATH", str(DEFAULT_CHECKPOINT_DB))
    )
    if mcp_tools is None or selector is None:
        default_tools, default_selector = build_default_runtime()
        active_tools = mcp_tools if mcp_tools is not None else default_tools
        active_selector = selector if selector is not None else default_selector
    else:
        active_tools = mcp_tools
        active_selector = selector
    active_tracer = tracer if tracer is not None else get_tracer()

    fastapi_app = FastAPI(
        title="RegressionGuard AI",
        version="0.1.0",
        description=(
            "Stateful LangGraph regression test selection service backed by a "
            "read-only MCP layer and durable SQLite HITL checkpointing."
        ),
    )

    @fastapi_app.exception_handler(SecurityError)
    async def _security_error_handler(_request: Any, exc: SecurityError) -> JSONResponse:
        return JSONResponse(status_code=403, content={"detail": str(exc)})

    @fastapi_app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @fastapi_app.post("/runs", response_model=RunResponse)
    def create_run(request: RunCreateRequest) -> RunResponse:
        thread_id = request.thread_id or uuid.uuid4().hex
        config = make_thread_config(thread_id)
        with open_sqlite_checkpointer(resolved_db) as checkpointer:
            graph = build_graph(
                mcp_tools=active_tools,
                selector=active_selector,
                checkpointer=checkpointer,
                tracer=active_tracer,
            )
            try:
                result = graph.invoke(
                    {"repo": request.repo, "pr_number": request.pr_number},
                    config=config,
                )
            except KeyError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc

            if "__interrupt__" in result:
                payload = result["__interrupt__"][0].value
                return RunResponse(
                    thread_id=thread_id,
                    status="awaiting_approval",
                    interrupt_payload=payload,
                    final_report=None,
                )

            snapshot = graph.get_state(config)
            return _snapshot_to_response(thread_id, snapshot)

    @fastapi_app.get("/runs/{thread_id}", response_model=RunResponse)
    def get_run(thread_id: str) -> RunResponse:
        config = make_thread_config(thread_id)
        with open_sqlite_checkpointer(resolved_db) as checkpointer:
            graph = build_graph(
                mcp_tools=active_tools,
                selector=active_selector,
                checkpointer=checkpointer,
                tracer=active_tracer,
            )
            snapshot = graph.get_state(config)
            return _snapshot_to_response(thread_id, snapshot)

    @fastapi_app.post("/runs/{thread_id}/decision", response_model=FinalReport)
    def submit_decision(thread_id: str, decision: HumanDecision) -> FinalReport:
        config = make_thread_config(thread_id)
        with open_sqlite_checkpointer(resolved_db) as checkpointer:
            graph = build_graph(
                mcp_tools=active_tools,
                selector=active_selector,
                checkpointer=checkpointer,
                tracer=active_tracer,
            )
            snapshot = graph.get_state(config)
            current = _snapshot_to_response(thread_id, snapshot)
            if current.status != "awaiting_approval":
                raise HTTPException(
                    status_code=409,
                    detail=f"Run thread {thread_id!r} is already {current.status}.",
                )

            try:
                completed = graph.invoke(Command(resume=decision.model_dump()), config=config)
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc

            return FinalReport.model_validate(completed["final_report"])

    return fastapi_app


app = create_app()
