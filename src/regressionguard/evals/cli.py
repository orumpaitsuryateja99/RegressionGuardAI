"""CLI entry point for ``regressionguard-eval``."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from regressionguard.evals.runner import (
    evaluate_gates,
    format_summary_table,
    run_evaluation,
    write_report_json,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="regressionguard-eval",
        description="Run the offline RegressionGuard AI evaluation benchmark.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("benchmarks/eval_report.json"),
        help="Path to write the machine-readable JSON evaluation report.",
    )
    parser.add_argument(
        "--min-f1",
        type=float,
        default=None,
        help="Minimum required macro F1 score for the LangGraph agent (CI gate).",
    )
    parser.add_argument(
        "--max-hallucination-rate",
        type=float,
        default=0.0,
        help="Maximum allowed hallucinated test ID leak rate after validation (default: 0.0).",
    )
    parser.add_argument(
        "--min-catch-rate",
        type=float,
        default=1.0,
        help="Minimum required hallucination catch rate in stress mode (default: 1.0).",
    )
    parser.add_argument(
        "--no-stress",
        action="store_true",
        help="Skip adversarial hallucination-stress evaluation mode.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Execute the offline eval benchmark, write JSON report, and enforce CI gates."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    report = run_evaluation(include_stress=not args.no_stress)
    print(format_summary_table(report))

    out_path = write_report_json(report, args.output_json)
    print(f"JSON report written to: {out_path}")

    failures = evaluate_gates(
        report,
        min_f1=args.min_f1,
        max_hallucination_rate=args.max_hallucination_rate,
        min_catch_rate=args.min_catch_rate,
    )
    if failures:
        for failure in failures:
            print(f"GATE FAILED: {failure}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
