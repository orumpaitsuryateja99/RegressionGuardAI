"""LangGraph state schema and Pydantic v2 models for RegressionGuard AI."""

from __future__ import annotations

from typing import Any, ClassVar, Literal, TypedDict

from pydantic import BaseModel, Field

Priority = Literal["high", "medium", "low"]
ReviewAction = Literal["approve", "deny", "edit"]
ReportStatus = Literal["approved", "denied"]


class TestRecommendation(BaseModel):
    """A single test recommended by the selector model."""

    __test__: ClassVar[bool] = False

    test_id: str = Field(..., min_length=1)
    reason: str = Field(..., min_length=1)
    priority: Priority


class ValidationResult(BaseModel):
    """Deterministic validation result against the real TestManifest."""

    valid_ids: list[str] = Field(default_factory=list)
    invalid_ids: list[str] = Field(default_factory=list)
    is_valid: bool
    feedback: str = ""


class HumanDecision(BaseModel):
    """Human-in-the-loop decision resuming a paused review interrupt."""

    action: ReviewAction
    approved_test_ids: list[str] | None = None
    reviewer_notes: str = ""


class FinalReport(BaseModel):
    """Final approved or denied regression test report."""

    repo: str
    pr_number: int
    status: ReportStatus
    selected_tests: list[str] = Field(default_factory=list)
    validation_attempts: int = Field(..., ge=0)
    reviewer_notes: str = ""
    estimated_total_seconds: int = Field(default=0, ge=0)


class AgentState(TypedDict, total=False):
    """Typed LangGraph state persisted as JSON/msgpack-friendly structures in SQLite."""

    repo: str
    pr_number: int
    pull_request: dict[str, Any]
    changed_files: list[dict[str, Any]]
    manifest: dict[str, Any]
    recommendations: list[dict[str, Any]]
    validation_result: dict[str, Any]
    validation_feedback: str | None
    retry_count: int
    max_retries: int
    validation_attempts: int
    validation_warning: str | None
    estimated_total_seconds: int
    human_decision: dict[str, Any]
    final_report: dict[str, Any]
