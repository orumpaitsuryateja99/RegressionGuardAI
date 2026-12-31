"""Offline evaluation suite for RegressionGuard AI."""

from regressionguard.evals.dataset import (
    EVAL_REPO,
    EvalCase,
    build_default_eval_cases,
    build_default_manifest,
    build_eval_provider,
    load_default_eval_suite,
    validate_eval_suite,
)
from regressionguard.evals.runner import (
    AggregateMetrics,
    CaseMetrics,
    EvalReport,
    SystemEvalResult,
    compute_prf1,
    evaluate_gates,
    format_summary_table,
    run_evaluation,
    write_report_json,
)

__all__ = [
    "EVAL_REPO",
    "AggregateMetrics",
    "CaseMetrics",
    "EvalCase",
    "EvalReport",
    "SystemEvalResult",
    "build_default_eval_cases",
    "build_default_eval_suite",
    "build_default_manifest",
    "build_eval_provider",
    "compute_prf1",
    "evaluate_gates",
    "format_summary_table",
    "load_default_eval_suite",
    "run_evaluation",
    "validate_eval_suite",
    "write_report_json",
]
