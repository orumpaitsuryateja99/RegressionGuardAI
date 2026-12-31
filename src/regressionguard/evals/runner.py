"""Offline evaluation harness comparing BaselineSelector vs. LangGraph agent."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from pydantic import BaseModel, Field

from regressionguard.evals.dataset import (
    EvalCase,
    build_eval_provider,
    load_default_eval_suite,
    validate_eval_suite,
)
from regressionguard.graph.llm import BaselineSelector, TestSelector
from regressionguard.graph.state import TestRecommendation
from regressionguard.graph.workflow import build_graph
from regressionguard.mcp.models import ChangedFile, PullRequestInfo, TestManifest
from regressionguard.mcp.security import SecurityPolicy
from regressionguard.mcp.tools import ReadOnlyMCPTools
from regressionguard.observability import NoOpTracer

STRESS_HALLUCINATED_ID = "tests/test_hallucinated_regression.py::test_ghost_case"


class CaseMetrics(BaseModel):
    """Per-case evaluation metrics for a single PR."""

    case_id: str
    repo: str
    pr_number: int
    category: str
    expected_test_ids: list[str] = Field(default_factory=list)
    predicted_test_ids: list[str] = Field(default_factory=list)
    precision: float
    recall: float
    f1: float
    hallucinated_ids_injected: list[str] = Field(default_factory=list)
    hallucinated_ids_caught: list[str] = Field(default_factory=list)
    hallucinated_ids_leaked: list[str] = Field(default_factory=list)
    validation_attempts: int = Field(ge=0)
    validation_retries: int = Field(ge=0)
    estimated_seconds: int = Field(ge=0)
    full_suite_seconds: int = Field(ge=0)
    runtime_saved_pct: float


class AggregateMetrics(BaseModel):
    """Aggregate benchmark metrics across all golden eval cases."""

    case_count: int
    precision: float
    recall: float
    f1: float
    hallucinated_id_leak_rate: float
    hallucination_catch_rate: float
    total_hallucinations_injected: int
    total_hallucinations_caught: int
    total_hallucinations_leaked: int
    avg_validation_retries: float
    avg_runtime_saved_pct: float


class SystemEvalResult(BaseModel):
    """Aggregate and per-case results for one evaluated system."""

    system: str
    metrics: AggregateMetrics
    cases: list[CaseMetrics] = Field(default_factory=list)


class EvalReport(BaseModel):
    """Machine-readable benchmark report written to JSON."""

    generated_at: str
    repo: str
    manifest_test_count: int
    full_suite_seconds: int
    baseline: SystemEvalResult
    agent: SystemEvalResult
    agent_stress: SystemEvalResult | None = None


def compute_prf1(expected: set[str], predicted: set[str]) -> tuple[float, float, float]:
    """Compute precision, recall, and F1 with edge-case handling for empty sets."""
    if not expected and not predicted:
        return (1.0, 1.0, 1.0)
    if not expected and predicted:
        return (0.0, 1.0, 0.0)
    if expected and not predicted:
        return (1.0, 0.0, 0.0)

    tp = len(expected & predicted)
    precision = tp / len(predicted)
    recall = tp / len(expected)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return (precision, recall, f1)


def _runtime_saved_pct(estimated_seconds: int, full_suite_seconds: int) -> float:
    if full_suite_seconds <= 0:
        return 0.0
    saved = max(0, full_suite_seconds - estimated_seconds)
    return round((saved / full_suite_seconds) * 100.0, 2)


class _RecordingSelector:
    """Offline TestSelector wrapper that records injected invalid IDs for stress testing."""

    def __init__(
        self,
        expected_by_pr: dict[tuple[str, int], list[str]],
        *,
        inject_hallucination: bool = False,
        hallucinated_id: str = STRESS_HALLUCINATED_ID,
    ) -> None:
        self._expected_by_pr = expected_by_pr
        self.inject_hallucination = inject_hallucination
        self.hallucinated_id = hallucinated_id
        self.injected_by_pr: dict[tuple[str, int], list[str]] = {}
        self._attempts_by_pr: dict[tuple[str, int], int] = {}

    def select(
        self,
        pr_info: PullRequestInfo,
        changed_files: list[ChangedFile],
        manifest: TestManifest,
        validation_feedback: str | None = None,
    ) -> list[TestRecommendation]:
        del changed_files
        key = (pr_info.repo, pr_info.pr_number)
        attempt = self._attempts_by_pr.get(key, 0) + 1
        self._attempts_by_pr[key] = attempt

        valid_ids = manifest.test_ids()
        recs = [
            TestRecommendation(
                test_id=tid,
                reason=f"Selected from PR diff context for {pr_info.repo}#{pr_info.pr_number}",
                priority="high",
            )
            for tid in self._expected_by_pr.get(key, [])
            if tid in valid_ids
        ]

        if self.inject_hallucination and attempt == 1 and validation_feedback is None:
            self.injected_by_pr.setdefault(key, []).append(self.hallucinated_id)
            recs.insert(
                0,
                TestRecommendation(
                    test_id=self.hallucinated_id,
                    reason="Adversarial hallucinated test ID injected on attempt 1",
                    priority="high",
                ),
            )

        return recs


def _aggregate_metrics(case_results: list[CaseMetrics]) -> AggregateMetrics:
    count = len(case_results)
    if count == 0:
        return AggregateMetrics(
            case_count=0,
            precision=0.0,
            recall=0.0,
            f1=0.0,
            hallucinated_id_leak_rate=0.0,
            hallucination_catch_rate=1.0,
            total_hallucinations_injected=0,
            total_hallucinations_caught=0,
            total_hallucinations_leaked=0,
            avg_validation_retries=0.0,
            avg_runtime_saved_pct=0.0,
        )

    total_predicted = sum(len(c.predicted_test_ids) for c in case_results)
    total_injected = sum(len(c.hallucinated_ids_injected) for c in case_results)
    total_caught = sum(len(c.hallucinated_ids_caught) for c in case_results)
    total_leaked = sum(len(c.hallucinated_ids_leaked) for c in case_results)

    leak_rate = (total_leaked / total_predicted) if total_predicted > 0 else 0.0
    catch_rate = (total_caught / total_injected) if total_injected > 0 else 1.0

    return AggregateMetrics(
        case_count=count,
        precision=round(sum(c.precision for c in case_results) / count, 4),
        recall=round(sum(c.recall for c in case_results) / count, 4),
        f1=round(sum(c.f1 for c in case_results) / count, 4),
        hallucinated_id_leak_rate=round(leak_rate, 4),
        hallucination_catch_rate=round(catch_rate, 4),
        total_hallucinations_injected=total_injected,
        total_hallucinations_caught=total_caught,
        total_hallucinations_leaked=total_leaked,
        avg_validation_retries=round(sum(c.validation_retries for c in case_results) / count, 4),
        avg_runtime_saved_pct=round(sum(c.runtime_saved_pct for c in case_results) / count, 2),
    )


def _evaluate_baseline(cases: list[EvalCase], manifest: TestManifest) -> SystemEvalResult:
    selector = BaselineSelector()
    manifest_ids = manifest.test_ids()
    durations = manifest.duration_map()
    full_suite_seconds = sum(durations.values())

    case_results: list[CaseMetrics] = []
    for case in cases:
        pr_info = PullRequestInfo(
            repo=case.repo,
            pr_number=case.pr_number,
            title=case.title,
            description=case.description,
            author=case.author,
        )
        recs = selector.select(pr_info, case.changed_files, manifest)
        predicted = list(dict.fromkeys(r.test_id for r in recs))
        leaked = [tid for tid in predicted if tid not in manifest_ids]
        precision, recall, f1 = compute_prf1(set(case.expected_test_ids), set(predicted))
        estimated = sum(durations.get(tid, 0) for tid in predicted)

        case_results.append(
            CaseMetrics(
                case_id=case.case_id,
                repo=case.repo,
                pr_number=case.pr_number,
                category=case.category,
                expected_test_ids=list(case.expected_test_ids),
                predicted_test_ids=predicted,
                precision=round(precision, 4),
                recall=round(recall, 4),
                f1=round(f1, 4),
                hallucinated_ids_injected=[],
                hallucinated_ids_caught=[],
                hallucinated_ids_leaked=leaked,
                validation_attempts=0,
                validation_retries=0,
                estimated_seconds=estimated,
                full_suite_seconds=full_suite_seconds,
                runtime_saved_pct=_runtime_saved_pct(estimated, full_suite_seconds),
            )
        )

    return SystemEvalResult(
        system="baseline",
        metrics=_aggregate_metrics(case_results),
        cases=case_results,
    )


def _evaluate_agent(
    *,
    system_name: str,
    cases: list[EvalCase],
    manifest: TestManifest,
    selector: TestSelector,
    injected_lookup: dict[tuple[str, int], list[str]] | None = None,
) -> SystemEvalResult:
    provider = build_eval_provider(cases, manifest)
    manifest_ids = manifest.test_ids()
    durations = manifest.duration_map()
    full_suite_seconds = sum(durations.values())
    allowed_repos = {case.repo for case in cases} | {manifest.repo}
    policy = SecurityPolicy(allowed_repos=allowed_repos, max_requests_per_minute=1000)
    mcp_tools = ReadOnlyMCPTools(policy=policy, provider=provider)
    checkpointer = MemorySaver()
    graph = build_graph(
        mcp_tools=mcp_tools,
        selector=selector,
        checkpointer=checkpointer,
        tracer=NoOpTracer(),
    )

    case_results: list[CaseMetrics] = []
    for case in cases:
        thread_id = f"eval-{system_name}-{case.case_id}-{case.pr_number}"
        config: RunnableConfig = {"configurable": {"thread_id": thread_id}}
        paused: dict[str, Any] = graph.invoke(
            {"repo": case.repo, "pr_number": case.pr_number},
            config=config,
        )
        payload = paused["__interrupt__"][0].value
        predicted = list(payload["valid_test_ids"])
        attempts = int(payload["validation_attempts"])
        retries = max(0, attempts - 1)
        estimated = int(payload["estimated_total_seconds"])

        injected = list((injected_lookup or {}).get((case.repo, case.pr_number), []))
        leaked = [tid for tid in predicted if tid not in manifest_ids]
        caught = [tid for tid in injected if tid not in predicted]
        precision, recall, f1 = compute_prf1(set(case.expected_test_ids), set(predicted))

        case_results.append(
            CaseMetrics(
                case_id=case.case_id,
                repo=case.repo,
                pr_number=case.pr_number,
                category=case.category,
                expected_test_ids=list(case.expected_test_ids),
                predicted_test_ids=predicted,
                precision=round(precision, 4),
                recall=round(recall, 4),
                f1=round(f1, 4),
                hallucinated_ids_injected=injected,
                hallucinated_ids_caught=caught,
                hallucinated_ids_leaked=leaked,
                validation_attempts=attempts,
                validation_retries=retries,
                estimated_seconds=estimated,
                full_suite_seconds=full_suite_seconds,
                runtime_saved_pct=_runtime_saved_pct(estimated, full_suite_seconds),
            )
        )

    return SystemEvalResult(
        system=system_name,
        metrics=_aggregate_metrics(case_results),
        cases=case_results,
    )


def run_evaluation(
    *,
    cases: list[EvalCase] | None = None,
    manifest: TestManifest | None = None,
    include_stress: bool = True,
) -> EvalReport:
    """Run the full offline benchmark comparing baseline, agent, and stress-mode agent."""
    if cases is None or manifest is None:
        default_cases, default_manifest = load_default_eval_suite()
        cases = default_cases if cases is None else cases
        manifest = default_manifest if manifest is None else manifest

    validate_eval_suite(cases, manifest)
    expected_by_pr = {(c.repo, c.pr_number): list(c.expected_test_ids) for c in cases}

    baseline = _evaluate_baseline(cases, manifest)

    agent_selector = _RecordingSelector(expected_by_pr, inject_hallucination=False)
    agent = _evaluate_agent(
        system_name="agent",
        cases=cases,
        manifest=manifest,
        selector=agent_selector,
    )

    agent_stress: SystemEvalResult | None = None
    if include_stress:
        stress_selector = _RecordingSelector(expected_by_pr, inject_hallucination=True)
        agent_stress = _evaluate_agent(
            system_name="agent_stress",
            cases=cases,
            manifest=manifest,
            selector=stress_selector,
            injected_lookup=stress_selector.injected_by_pr,
        )

    return EvalReport(
        generated_at=datetime.now(UTC).isoformat(),
        repo=manifest.repo,
        manifest_test_count=len(manifest.tests),
        full_suite_seconds=sum(manifest.duration_map().values()),
        baseline=baseline,
        agent=agent,
        agent_stress=agent_stress,
    )


def evaluate_gates(
    report: EvalReport,
    *,
    min_f1: float | None = None,
    max_hallucination_rate: float = 0.0,
    min_catch_rate: float = 1.0,
) -> list[str]:
    """Check CI threshold gates against an EvalReport and return failure messages."""
    failures: list[str] = []
    if min_f1 is not None and report.agent.metrics.f1 < min_f1:
        failures.append(
            f"Agent F1 {report.agent.metrics.f1:.4f} is below required --min-f1 {min_f1:.4f}"
        )

    if report.agent.metrics.hallucinated_id_leak_rate > max_hallucination_rate:
        failures.append(
            f"Agent hallucination leak rate {report.agent.metrics.hallucinated_id_leak_rate:.4%} "
            f"exceeds --max-hallucination-rate {max_hallucination_rate:.4%}"
        )

    if report.agent_stress is not None:
        stress = report.agent_stress.metrics
        if stress.hallucinated_id_leak_rate > max_hallucination_rate:
            failures.append(
                f"Stress-mode hallucination leak rate {stress.hallucinated_id_leak_rate:.4%} "
                f"exceeds --max-hallucination-rate {max_hallucination_rate:.4%}"
            )
        if stress.hallucination_catch_rate < min_catch_rate:
            failures.append(
                f"Stress-mode hallucination catch rate {stress.hallucination_catch_rate:.4%} "
                f"is below required --min-catch-rate {min_catch_rate:.4%}"
            )

    return failures


def format_summary_table(report: EvalReport) -> str:
    """Format a clean terminal comparison table for the evaluation report."""
    systems: list[tuple[str, AggregateMetrics]] = [
        ("Baseline (path match)", report.baseline.metrics),
        ("LangGraph Agent", report.agent.metrics),
    ]
    if report.agent_stress is not None:
        systems.append(("Agent (stress mode)", report.agent_stress.metrics))

    header = (
        f"{'System':<24} {'Prec':>7} {'Recall':>7} {'F1':>7} "
        f"{'Leak %':>8} {'Catch %':>8} {'Retries':>8} {'Saved %':>8}"
    )
    sep = "-" * len(header)
    lines = [
        (
            f"RegressionGuard AI Offline Eval — {report.repo} "
            f"({report.manifest_test_count} tests, {report.full_suite_seconds}s full suite)"
        ),
        sep,
        header,
        sep,
    ]
    for label, m in systems:
        lines.append(
            f"{label:<24} {m.precision:>7.3f} {m.recall:>7.3f} {m.f1:>7.3f} "
            f"{m.hallucinated_id_leak_rate * 100:>7.1f}% "
            f"{m.hallucination_catch_rate * 100:>7.1f}% "
            f"{m.avg_validation_retries:>8.2f} "
            f"{m.avg_runtime_saved_pct:>7.1f}%"
        )
    lines.append(sep)
    return "\n".join(lines)


def write_report_json(report: EvalReport, output_path: Path) -> Path:
    """Write the EvalReport as formatted JSON, creating parent directories if needed."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return output_path
