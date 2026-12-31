"""Offline unit tests for Milestone 3 evaluation suite and observability adapter."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver

from regressionguard.evals import (
    EvalReport,
    compute_prf1,
    evaluate_gates,
    format_summary_table,
    load_default_eval_suite,
    run_evaluation,
    write_report_json,
)
from regressionguard.evals.cli import main as eval_cli_main
from regressionguard.graph import MockSelector, build_graph
from regressionguard.mcp import (
    ChangedFile,
    FixtureContextProvider,
    PullRequestInfo,
    ReadOnlyMCPTools,
    SecurityPolicy,
    TestCase,
    TestManifest,
)
from regressionguard.observability import LangfuseTracer, NoOpTracer, get_tracer


def test_compute_prf1_exact_partial_disjoint() -> None:
    assert compute_prf1({"a", "b"}, {"a", "b"}) == (1.0, 1.0, 1.0)

    precision, recall, f1 = compute_prf1({"a", "b"}, {"a", "c"})
    assert precision == pytest.approx(0.5)
    assert recall == pytest.approx(0.5)
    assert f1 == pytest.approx(0.5)

    assert compute_prf1({"a"}, {"b"}) == (0.0, 0.0, 0.0)


def test_compute_prf1_empty_edge_cases() -> None:
    # Docs-only PR with correct empty prediction.
    assert compute_prf1(set(), set()) == (1.0, 1.0, 1.0)
    # Docs-only PR with false-positive predictions.
    assert compute_prf1(set(), {"tests/test_a.py::test_x"}) == (0.0, 1.0, 0.0)
    # Code PR where selector missed every expected test.
    assert compute_prf1({"tests/test_a.py::test_x"}, set()) == (1.0, 0.0, 0.0)


def test_default_eval_dataset_integrity() -> None:
    cases, manifest = load_default_eval_suite()
    assert 6 <= len(cases) <= 8
    manifest_ids = manifest.test_ids()

    docs_cases = [c for c in cases if c.category == "docs"]
    assert len(docs_cases) == 1
    assert docs_cases[0].expected_test_ids == []

    for case in cases:
        assert all(tid in manifest_ids for tid in case.expected_test_ids)


def test_run_evaluation_end_to_end_offline(tmp_path: Path) -> None:
    report = run_evaluation(include_stress=True)

    assert report.agent.metrics.f1 > report.baseline.metrics.f1
    assert report.agent.metrics.hallucinated_id_leak_rate == 0.0
    assert report.agent.metrics.avg_runtime_saved_pct > 0.0

    assert report.agent_stress is not None
    stress = report.agent_stress.metrics
    assert stress.hallucinated_id_leak_rate == 0.0
    assert stress.hallucination_catch_rate == 1.0
    assert stress.total_hallucinations_injected == len(report.agent_stress.cases)
    assert stress.total_hallucinations_caught == stress.total_hallucinations_injected
    assert stress.avg_validation_retries >= 1.0

    table = format_summary_table(report)
    assert "Baseline (path match)" in table
    assert "LangGraph Agent" in table
    assert "Agent (stress mode)" in table

    out_path = write_report_json(report, tmp_path / "eval_report.json")
    assert out_path.exists()
    loaded = EvalReport.model_validate(json.loads(out_path.read_text(encoding="utf-8")))
    assert loaded.agent_stress is not None
    assert loaded.agent_stress.metrics.hallucination_catch_rate == 1.0


def test_cli_threshold_gates_pass_and_fail(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    report_path = tmp_path / "report.json"

    exit_pass = eval_cli_main(
        [
            "--output-json",
            str(report_path),
            "--min-f1",
            "0.8",
            "--max-hallucination-rate",
            "0.0",
        ]
    )
    assert exit_pass == 0
    assert report_path.exists()
    captured = capsys.readouterr()
    assert "JSON report written to:" in captured.out

    exit_fail = eval_cli_main(
        [
            "--output-json",
            str(tmp_path / "fail_report.json"),
            "--min-f1",
            "1.01",
            "--max-hallucination-rate",
            "0.0",
        ]
    )
    assert exit_fail == 1
    captured_fail = capsys.readouterr()
    assert "GATE FAILED:" in captured_fail.err


def test_evaluate_gates_detects_hallucination_leak() -> None:
    report = run_evaluation(include_stress=True)
    bad_agent = report.agent.model_copy(
        update={
            "metrics": report.agent.metrics.model_copy(
                update={"hallucinated_id_leak_rate": 0.25}
            )
        }
    )
    bad_report = report.model_copy(update={"agent": bad_agent})

    failures = evaluate_gates(bad_report, max_hallucination_rate=0.0)
    assert len(failures) == 1
    assert "leak rate" in failures[0]


def test_observability_noop_fallback_when_env_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)

    tracer = get_tracer()
    assert isinstance(tracer, NoOpTracer)
    assert tracer.enabled is False

    # Verify the full graph runs cleanly with the fallback tracer.
    repo = "acme/trace-test"
    provider = FixtureContextProvider(
        pull_requests={
            (repo, 1): PullRequestInfo(repo=repo, pr_number=1, title="Test trace fallback")
        },
        changed_files={
            (repo, 1): [ChangedFile(path="src/app.py", status="modified", patch="+ pass")]
        },
        manifests={
            repo: TestManifest(
                repo=repo,
                tests=[
                    TestCase(
                        test_id="tests/test_app.py::test_ok",
                        description="Smoke test",
                        estimated_seconds=5,
                    )
                ],
            )
        },
    )
    mcp_tools = ReadOnlyMCPTools(policy=SecurityPolicy(allowed_repos={repo}), provider=provider)
    graph = build_graph(
        mcp_tools=mcp_tools,
        selector=MockSelector(),
        checkpointer=MemorySaver(),
        tracer=tracer,
    )
    config: RunnableConfig = {"configurable": {"thread_id": "trace-fallback-1"}}
    with tracer.start_trace("eval.trace_fallback"):
        paused = graph.invoke({"repo": repo, "pr_number": 1}, config=config)
    assert "__interrupt__" in paused


def test_observability_langfuse_graceful_fallback_when_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test-offline")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-test-offline")

    def _boom(name: str, package: str | None = None) -> object:
        del name, package
        raise ModuleNotFoundError("No module named 'langfuse'")

    monkeypatch.setattr("regressionguard.observability.importlib.import_module", _boom)

    tracer = get_tracer()
    assert isinstance(tracer, NoOpTracer)


def test_langfuse_tracer_swallows_client_errors() -> None:
    class _BrokenClient:
        def trace(self, **kwargs: object) -> object:
            raise RuntimeError("network down")

        def span(self, **kwargs: object) -> object:
            raise RuntimeError("network down")

        def flush(self) -> None:
            raise RuntimeError("network down")

    tracer = LangfuseTracer(client=_BrokenClient())
    assert tracer.enabled is True
    with tracer.start_trace("test"), tracer.span("fetch_context"):
        pass
