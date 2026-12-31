"""Interactive CLI Human-in-the-Loop (HITL) runner for RegressionGuard AI."""

from __future__ import annotations

import argparse
import sys
import uuid
from collections.abc import Sequence
from pathlib import Path

from langgraph.types import Command

from regressionguard.api import build_default_runtime
from regressionguard.evals.dataset import EVAL_REPO
from regressionguard.graph.checkpointer import (
    DEFAULT_CHECKPOINT_DB,
    make_thread_config,
    open_sqlite_checkpointer,
)
from regressionguard.graph.state import FinalReport, HumanDecision
from regressionguard.graph.workflow import build_graph
from regressionguard.mcp.security import SecurityError
from regressionguard.observability import get_tracer


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="regressionguard-run",
        description="Run the RegressionGuard AI HITL workflow from the terminal.",
    )
    parser.add_argument(
        "--repo",
        default=EVAL_REPO,
        help=f"Repository identifier (default: {EVAL_REPO}).",
    )
    parser.add_argument(
        "--pr",
        type=int,
        default=101,
        help="Pull Request number to analyze (default: 101).",
    )
    parser.add_argument(
        "--thread-id",
        default=None,
        help="Optional SQLite checkpoint thread ID (auto-generated if omitted).",
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=DEFAULT_CHECKPOINT_DB,
        help=f"SQLite checkpoint database path (default: {DEFAULT_CHECKPOINT_DB}).",
    )
    parser.add_argument(
        "--auto-decision",
        choices=("approve", "deny"),
        default=None,
        help="Non-interactive HITL decision for scripted demos.",
    )
    parser.add_argument(
        "--notes",
        default="",
        help="Optional reviewer notes attached to the decision.",
    )
    return parser


def _prompt_for_decision(valid_test_ids: list[str]) -> HumanDecision:
    while True:
        choice = input("Decision [approve / deny / edit]: ").strip().lower()
        if choice == "approve":
            notes = input("Reviewer notes (optional): ").strip()
            return HumanDecision(action="approve", reviewer_notes=notes)
        if choice == "deny":
            notes = input("Reviewer notes (optional): ").strip()
            return HumanDecision(action="deny", reviewer_notes=notes)
        if choice == "edit":
            print("Enter comma-separated test IDs (must exist in manifest):")
            raw = input("Test IDs: ").strip()
            edited = [item.strip() for item in raw.split(",") if item.strip()]
            notes = input("Reviewer notes (optional): ").strip()
            return HumanDecision(
                action="edit",
                approved_test_ids=edited,
                reviewer_notes=notes,
            )
        print(f"Invalid choice {choice!r}. Valid options: approve, deny, edit.")
        if not valid_test_ids:
            print("Tip: this PR has 0 recommended tests; type 'approve' or 'deny'.")


def _print_interrupt_summary(thread_id: str, payload: dict[str, object]) -> None:
    print(f"\n=== RegressionGuard AI — HITL Review (thread: {thread_id}) ===")
    print(f"PR: {payload.get('repo')}#{payload.get('pr_number')} — {payload.get('pr_title')}")
    print(f"Validation attempts: {payload.get('validation_attempts')}")
    print(f"Estimated runtime:   {payload.get('estimated_total_seconds')}s")
    warning = payload.get("warning")
    if warning:
        print(f"Warning:             {warning}")
    recs = payload.get("recommended_tests")
    if isinstance(recs, list) and recs:
        print("Validated recommended tests:")
        for rec in recs:
            if isinstance(rec, dict):
                print(f"  - [{rec.get('priority')}] {rec.get('test_id')}: {rec.get('reason')}")
    else:
        print("Validated recommended tests: (none)")
    print()


def main(argv: Sequence[str] | None = None) -> int:
    """Run the interactive or auto-approved RegressionGuard AI CLI workflow."""
    args = _build_parser().parse_args(argv)
    thread_id = args.thread_id or uuid.uuid4().hex
    config = make_thread_config(thread_id)
    mcp_tools, selector = build_default_runtime()
    tracer = get_tracer()

    try:
        with open_sqlite_checkpointer(args.db_path) as checkpointer:
            graph = build_graph(
                mcp_tools=mcp_tools,
                selector=selector,
                checkpointer=checkpointer,
                tracer=tracer,
            )
            paused = graph.invoke(
                {"repo": args.repo, "pr_number": args.pr},
                config=config,
            )
            if "__interrupt__" not in paused:
                print("Workflow completed without an interrupt.")
                return 0

            payload = paused["__interrupt__"][0].value
            _print_interrupt_summary(thread_id, payload)

            if args.auto_decision is not None:
                decision = HumanDecision(
                    action=args.auto_decision,
                    reviewer_notes=args.notes or f"Auto-{args.auto_decision}d via CLI",
                )
            else:
                valid_ids = list(payload.get("valid_test_ids", []))
                decision = _prompt_for_decision(valid_ids)

            completed = graph.invoke(Command(resume=decision.model_dump()), config=config)
            report = FinalReport.model_validate(completed["final_report"])
    except SecurityError as exc:
        print(f"SECURITY POLICY DENIED: {exc}", file=sys.stderr)
        return 1
    except (KeyError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print("=== Final Report ===")
    print(report.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
