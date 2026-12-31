"""5-node stateful LangGraph workflow for RegressionGuard AI."""

from __future__ import annotations

from typing import Any, Literal

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import interrupt

from regressionguard.graph.llm import TestSelector
from regressionguard.graph.state import (
    AgentState,
    FinalReport,
    HumanDecision,
    TestRecommendation,
    ValidationResult,
)
from regressionguard.mcp.models import ChangedFile, PullRequestInfo, TestManifest
from regressionguard.mcp.tools import ReadOnlyMCPTools
from regressionguard.observability import Tracer, get_tracer

DEFAULT_MAX_RETRIES = 2


def _compute_estimated_seconds(test_ids: list[str], manifest: TestManifest) -> int:
    durations = manifest.duration_map()
    return sum(durations.get(test_id, 0) for test_id in test_ids)


def _dedupe_preserve_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result


def build_graph(
    *,
    mcp_tools: ReadOnlyMCPTools,
    selector: TestSelector,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
    max_retries: int = DEFAULT_MAX_RETRIES,
    tracer: Tracer | None = None,
) -> CompiledStateGraph[Any, Any, Any, Any]:
    """Build and compile the 5-node RegressionGuard AI LangGraph workflow."""
    active_tracer: Tracer = tracer if tracer is not None else get_tracer()

    def fetch_context(state: AgentState) -> dict[str, Any]:
        repo = state["repo"]
        pr_number = state["pr_number"]
        with active_tracer.span("fetch_context", metadata={"repo": repo, "pr_number": pr_number}):
            pr_info = mcp_tools.get_pull_request(repo, pr_number)
            changed_files = mcp_tools.get_changed_files(repo, pr_number)
            manifest = mcp_tools.get_test_manifest(repo)
            return {
                "pull_request": pr_info.model_dump(),
                "changed_files": [f.model_dump() for f in changed_files],
                "manifest": manifest.model_dump(),
                "retry_count": state.get("retry_count", 0),
                "max_retries": state.get("max_retries", max_retries),
                "validation_attempts": state.get("validation_attempts", 0),
                "validation_warning": None,
            }

    def select_tests(state: AgentState) -> dict[str, Any]:
        with active_tracer.span(
            "select_tests",
            metadata={
                "repo": state.get("repo"),
                "pr_number": state.get("pr_number"),
                "retry_count": state.get("retry_count", 0),
            },
        ):
            pr_info = PullRequestInfo.model_validate(state["pull_request"])
            changed_files = [ChangedFile.model_validate(f) for f in state["changed_files"]]
            manifest = TestManifest.model_validate(state["manifest"])
            feedback = state.get("validation_feedback")

            recs = selector.select(
                pr_info,
                changed_files,
                manifest,
                validation_feedback=feedback,
            )
            attempts = state.get("validation_attempts", 0) + 1
            return {
                "recommendations": [r.model_dump() for r in recs],
                "validation_attempts": attempts,
            }

    def validate_tests(state: AgentState) -> dict[str, Any]:
        with active_tracer.span(
            "validate_tests",
            metadata={
                "repo": state.get("repo"),
                "pr_number": state.get("pr_number"),
                "validation_attempts": state.get("validation_attempts", 0),
            },
        ):
            manifest = TestManifest.model_validate(state["manifest"])
            manifest_ids = manifest.test_ids()
            recommendations = [
                TestRecommendation.model_validate(r) for r in state.get("recommendations", [])
            ]

            valid_ids: list[str] = []
            invalid_ids: list[str] = []
            for rec in recommendations:
                if rec.test_id in manifest_ids:
                    valid_ids.append(rec.test_id)
                else:
                    invalid_ids.append(rec.test_id)

            valid_ids = _dedupe_preserve_order(valid_ids)
            invalid_ids = _dedupe_preserve_order(invalid_ids)
            is_valid = len(invalid_ids) == 0

            if is_valid:
                result = ValidationResult(
                    valid_ids=valid_ids,
                    invalid_ids=[],
                    is_valid=True,
                    feedback="",
                )
                return {
                    "validation_result": result.model_dump(),
                    "validation_feedback": None,
                    "validation_warning": None,
                    "estimated_total_seconds": _compute_estimated_seconds(valid_ids, manifest),
                }

            retry_count = state.get("retry_count", 0)
            limit = state.get("max_retries", max_retries)
            feedback = (
                "The following recommended test_id(s) do not exist in the manifest and were "
                f"rejected: {', '.join(invalid_ids)}. "
                f"Choose ONLY from valid manifest test IDs: {', '.join(sorted(manifest_ids))}."
            )
            result = ValidationResult(
                valid_ids=valid_ids,
                invalid_ids=invalid_ids,
                is_valid=False,
                feedback=feedback,
            )

            if retry_count < limit:
                return {
                    "validation_result": result.model_dump(),
                    "validation_feedback": feedback,
                    "retry_count": retry_count + 1,
                }

            # Max retries exhausted: strip all invalid IDs so no hallucination reaches human review.
            valid_rec_dicts = [
                rec.model_dump() for rec in recommendations if rec.test_id in manifest_ids
            ]
            warning = (
                f"Max validation retries ({limit}) reached. "
                f"Stripped invalid test_id(s): {', '.join(invalid_ids)}."
            )
            return {
                "recommendations": valid_rec_dicts,
                "validation_result": result.model_dump(),
                "validation_feedback": feedback,
                "validation_warning": warning,
                "estimated_total_seconds": _compute_estimated_seconds(valid_ids, manifest),
            }

    def route_after_validation(
        state: AgentState,
    ) -> Literal["select_tests", "human_review"]:
        result = ValidationResult.model_validate(state["validation_result"])
        if result.is_valid:
            return "human_review"
        warning = state.get("validation_warning")
        if warning is not None:
            return "human_review"
        return "select_tests"

    def human_review(state: AgentState) -> dict[str, Any]:
        with active_tracer.span(
            "human_review",
            metadata={"repo": state.get("repo"), "pr_number": state.get("pr_number")},
        ):
            pr_info = PullRequestInfo.model_validate(state["pull_request"])
            manifest = TestManifest.model_validate(state["manifest"])
            validation = ValidationResult.model_validate(state["validation_result"])
            recommendations = [
                TestRecommendation.model_validate(r)
                for r in state.get("recommendations", [])
                if r["test_id"] in manifest.test_ids()
            ]
            estimated = _compute_estimated_seconds(validation.valid_ids, manifest)

            payload: dict[str, Any] = {
                "repo": pr_info.repo,
                "pr_number": pr_info.pr_number,
                "pr_title": pr_info.title,
                "recommended_tests": [r.model_dump() for r in recommendations],
                "valid_test_ids": validation.valid_ids,
                "estimated_total_seconds": estimated,
                "validation_attempts": state.get("validation_attempts", 0),
                "warning": state.get("validation_warning"),
            }

            resume_value = interrupt(payload)
            decision = HumanDecision.model_validate(resume_value)
            return {
                "human_decision": decision.model_dump(),
                "estimated_total_seconds": estimated,
            }

    def finalize_report(state: AgentState) -> dict[str, Any]:
        with active_tracer.span(
            "finalize_report",
            metadata={"repo": state.get("repo"), "pr_number": state.get("pr_number")},
        ):
            manifest = TestManifest.model_validate(state["manifest"])
            manifest_ids = manifest.test_ids()
            validation = ValidationResult.model_validate(state["validation_result"])
            decision = HumanDecision.model_validate(state["human_decision"])
            attempts = state.get("validation_attempts", 0)

            if decision.action == "deny":
                report = FinalReport(
                    repo=state["repo"],
                    pr_number=state["pr_number"],
                    status="denied",
                    selected_tests=[],
                    validation_attempts=attempts,
                    reviewer_notes=decision.reviewer_notes,
                    estimated_total_seconds=0,
                )
                return {
                    "final_report": report.model_dump(),
                    "estimated_total_seconds": 0,
                }

            if decision.action == "approve":
                selected = _dedupe_preserve_order(validation.valid_ids)
            else:
                # decision.action == "edit": re-validate every human-provided test_id.
                edited = decision.approved_test_ids or []
                invalid_edits = [tid for tid in edited if tid not in manifest_ids]
                if invalid_edits:
                    raise ValueError(
                        f"Human edit contains nonexistent test_id(s): {', '.join(invalid_edits)}"
                    )
                selected = _dedupe_preserve_order(edited)

            estimated = _compute_estimated_seconds(selected, manifest)
            report = FinalReport(
                repo=state["repo"],
                pr_number=state["pr_number"],
                status="approved",
                selected_tests=selected,
                validation_attempts=attempts,
                reviewer_notes=decision.reviewer_notes,
                estimated_total_seconds=estimated,
            )
            return {
                "final_report": report.model_dump(),
                "estimated_total_seconds": estimated,
            }

    builder = StateGraph(AgentState)
    builder.add_node("fetch_context", fetch_context)
    builder.add_node("select_tests", select_tests)
    builder.add_node("validate_tests", validate_tests)
    builder.add_node("human_review", human_review)
    builder.add_node("finalize_report", finalize_report)

    builder.add_edge(START, "fetch_context")
    builder.add_edge("fetch_context", "select_tests")
    builder.add_edge("select_tests", "validate_tests")
    builder.add_conditional_edges(
        "validate_tests",
        route_after_validation,
        {
            "select_tests": "select_tests",
            "human_review": "human_review",
        },
    )
    builder.add_edge("human_review", "finalize_report")
    builder.add_edge("finalize_report", END)

    return builder.compile(checkpointer=checkpointer)
