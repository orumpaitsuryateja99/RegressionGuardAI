"""Golden offline evaluation dataset for RegressionGuard AI."""

from __future__ import annotations

from pydantic import BaseModel, Field

from regressionguard.mcp.models import (
    ChangedFile,
    PullRequestInfo,
    TestCase,
    TestManifest,
)
from regressionguard.mcp.tools import FixtureContextProvider

EVAL_REPO = "acme/shop"


class EvalCase(BaseModel):
    """A single golden Pull Request evaluation case with ground-truth test IDs."""

    case_id: str
    repo: str = EVAL_REPO
    pr_number: int
    title: str
    description: str = ""
    author: str = "eval-bot"
    category: str
    changed_files: list[ChangedFile] = Field(default_factory=list)
    expected_test_ids: list[str] = Field(default_factory=list)
    rationale: str


def build_default_manifest() -> TestManifest:
    """Return the authoritative TestManifest for the sample ``acme/shop`` repository."""
    return TestManifest(
        repo=EVAL_REPO,
        tests=[
            TestCase(
                test_id="tests/test_auth_middleware.py::test_valid_jwt_allowed",
                description="Allows requests carrying a valid signed JWT",
                tags=["auth", "middleware", "unit"],
                estimated_seconds=8,
            ),
            TestCase(
                test_id="tests/test_auth_middleware.py::test_expired_jwt_rejected",
                description="Rejects expired bearer tokens with HTTP 401",
                tags=["auth", "middleware", "unit"],
                estimated_seconds=7,
            ),
            TestCase(
                test_id="tests/integration/test_session_flow.py::test_protected_route_refresh",
                description="Verifies protected routes honor middleware token refresh",
                tags=["integration", "session", "auth"],
                estimated_seconds=28,
            ),
            TestCase(
                test_id="tests/test_checkout_tax.py::test_state_tax_rounding",
                description="Checks decimal HALF_UP rounding across US state tax rules",
                tags=["checkout", "tax", "unit"],
                estimated_seconds=6,
            ),
            TestCase(
                test_id="tests/test_checkout_tax.py::test_tax_exempt_order",
                description="Skips tax calculation for verified tax-exempt accounts",
                tags=["checkout", "tax", "unit"],
                estimated_seconds=5,
            ),
            TestCase(
                test_id="tests/integration/test_checkout_totals.py::test_multi_currency_total",
                description="Ensures cart totals respect active currency precision rules",
                tags=["integration", "checkout", "totals"],
                estimated_seconds=34,
            ),
            TestCase(
                test_id="tests/integration/test_invoice_rendering.py::test_currency_symbol_format",
                description="Formats invoice line items with configured currency precision",
                tags=["integration", "invoice", "rendering"],
                estimated_seconds=22,
            ),
            TestCase(
                test_id="tests/test_db_migrations.py::test_order_status_index_upgrade",
                description="Applies migrations up to head and verifies index creation",
                tags=["migrations", "database", "schema"],
                estimated_seconds=45,
            ),
            TestCase(
                test_id="tests/integration/test_order_queries.py::test_filter_by_status_uses_index",
                description="Queries orders by status after schema migration",
                tags=["integration", "orders", "query"],
                estimated_seconds=30,
            ),
            TestCase(
                test_id="tests/test_payment_webhook.py::test_hmac_signature_verified",
                description="Accepts valid webhook HMAC signatures and rejects tampering",
                tags=["payment", "webhook", "security"],
                estimated_seconds=10,
            ),
            TestCase(
                test_id="tests/test_payment_webhook.py::test_duplicate_event_ignored",
                description="Deduplicates repeated webhook event IDs",
                tags=["payment", "webhook", "idempotency"],
                estimated_seconds=12,
            ),
            TestCase(
                test_id="tests/test_order_fulfillment.py::test_paid_event_triggers_dispatch",
                description="Transitions paid orders to fulfillment dispatch queue",
                tags=["orders", "fulfillment", "integration"],
                estimated_seconds=25,
            ),
            TestCase(
                test_id="tests/test_refund_idempotency.py::test_retry_does_not_double_refund",
                description="Blocks duplicate refund payouts when gateway retries",
                tags=["refund", "idempotency", "unit"],
                estimated_seconds=14,
            ),
            TestCase(
                test_id="tests/test_mailer.py::test_exponential_backoff_retry",
                description="Retries transient SMTP failures with bounded backoff",
                tags=["notifications", "mailer", "unit"],
                estimated_seconds=9,
            ),
            TestCase(
                test_id="tests/test_catalog_search.py::test_prefix_autocomplete",
                description="Returns ranked product suggestions for prefix queries",
                tags=["catalog", "search", "unit"],
                estimated_seconds=16,
            ),
        ],
    )


def build_default_eval_cases() -> list[EvalCase]:
    """Return 8 realistic golden Pull Request eval cases across ``acme/shop``."""
    return [
        EvalCase(
            case_id="auth-middleware-refactor",
            pr_number=101,
            title="Refactor JWT extraction in auth middleware",
            description="Consolidates bearer header parsing and handles clock-skew leeway.",
            category="auth",
            changed_files=[
                ChangedFile(
                    path="src/auth/middleware.py",
                    status="modified",
                    patch=(
                        "- token = header.split(' ')[1]\n"
                        "+ token = _extract_bearer_token(header)\n"
                        "+ claims = jwt.decode(token, leeway=30)\n"
                    ),
                )
            ],
            expected_test_ids=[
                "tests/test_auth_middleware.py::test_valid_jwt_allowed",
                "tests/test_auth_middleware.py::test_expired_jwt_rejected",
                "tests/integration/test_session_flow.py::test_protected_route_refresh",
            ],
            rationale=(
                "Auth middleware changes affect both unit JWT checks and the downstream "
                "protected-route session refresh flow."
            ),
        ),
        EvalCase(
            case_id="checkout-tax-rounding",
            pr_number=102,
            title="Fix state tax decimal rounding bug",
            description="Switches tax rounding from float round() to Decimal ROUND_HALF_UP.",
            category="checkout",
            changed_files=[
                ChangedFile(
                    path="src/checkout/tax.py",
                    status="modified",
                    patch=(
                        "- return round(subtotal * rate, 2)\n"
                        "+ return (subtotal * rate).quantize(Decimal('0.01'), ROUND_HALF_UP)\n"
                    ),
                )
            ],
            expected_test_ids=[
                "tests/test_checkout_tax.py::test_state_tax_rounding",
                "tests/test_checkout_tax.py::test_tax_exempt_order",
            ],
            rationale="Direct unit tests for tax rounding and tax-exempt short-circuit logic.",
        ),
        EvalCase(
            case_id="db-order-status-migration",
            pr_number=103,
            title="Add index on orders.status for faster queue scans",
            description="Introduces Alembic migration 0042 creating idx_orders_status.",
            category="migration",
            changed_files=[
                ChangedFile(
                    path="migrations/0042_add_order_status_idx.sql",
                    status="added",
                    patch="+ CREATE INDEX CONCURRENTLY idx_orders_status ON orders (status);\n",
                ),
                ChangedFile(
                    path="src/orders/models.py",
                    status="modified",
                    patch="+ status: Mapped[str] = mapped_column(String(32), index=True)\n",
                ),
            ],
            expected_test_ids=[
                "tests/test_db_migrations.py::test_order_status_index_upgrade",
                "tests/integration/test_order_queries.py::test_filter_by_status_uses_index",
            ],
            rationale="Schema migration requires both upgrade verification and status query checks.",
        ),
        EvalCase(
            case_id="docs-only-runbook",
            pr_number=104,
            title="Update deployment runbook and README links",
            description="Fixes broken troubleshooting links; zero executable code changes.",
            category="docs",
            changed_files=[
                ChangedFile(
                    path="README.md",
                    status="modified",
                    patch="- See docs/old_guide.md\n+ See docs/runbook.md\n",
                ),
                ChangedFile(
                    path="docs/runbook.md",
                    status="modified",
                    patch="+ ## Rollback Checklist\n+ 1. Verify checkpoint DB health.\n",
                ),
            ],
            expected_test_ids=[],
            rationale="Docs-only PR should recommend zero tests to avoid wasted CI time.",
        ),
        EvalCase(
            case_id="multi-module-payment-webhook",
            pr_number=105,
            title="Harden payment webhook verification and fulfillment dispatch",
            description=(
                "Adds constant-time HMAC compare and ensures duplicate webhook events "
                "cannot dispatch fulfillment twice."
            ),
            category="multi_module",
            changed_files=[
                ChangedFile(
                    path="src/payments/webhook.py",
                    status="modified",
                    patch=(
                        "- if sig == expected:\n"
                        "+ if hmac.compare_digest(sig, expected):\n"
                    ),
                ),
                ChangedFile(
                    path="src/orders/fulfillment.py",
                    status="modified",
                    patch=(
                        "+ if event_store.already_processed(event_id):\n"
                        "+     return None\n"
                    ),
                ),
            ],
            expected_test_ids=[
                "tests/test_payment_webhook.py::test_hmac_signature_verified",
                "tests/test_payment_webhook.py::test_duplicate_event_ignored",
                "tests/test_order_fulfillment.py::test_paid_event_triggers_dispatch",
            ],
            rationale="Spans both webhook signature/idempotency handling and order fulfillment.",
        ),
        EvalCase(
            case_id="cross-module-currency-config",
            pr_number=106,
            title="Support zero-decimal currencies in shared currency config",
            description=(
                "Changes precision lookup in config/currency.py; consumed by checkout totals "
                "and invoice PDF rendering."
            ),
            category="cross_module",
            changed_files=[
                ChangedFile(
                    path="src/config/currency.py",
                    status="modified",
                    patch=(
                        "- DEFAULT_EXPONENT = 2\n"
                        "+ ZERO_DECIMAL_CODES = frozenset({'JPY', 'KRW'})\n"
                        "+ def get_exponent(code: str) -> int:\n"
                        "+     return 0 if code in ZERO_DECIMAL_CODES else 2\n"
                    ),
                )
            ],
            expected_test_ids=[
                "tests/integration/test_checkout_totals.py::test_multi_currency_total",
                "tests/integration/test_invoice_rendering.py::test_currency_symbol_format",
            ],
            rationale=(
                "Subtle cross-module regression: file path src/config/currency.py does not "
                "contain checkout/invoice tokens, so path-based matching misses both tests."
            ),
        ),
        EvalCase(
            case_id="mailer-retry-backoff",
            pr_number=107,
            title="Cap SMTP exponential backoff at 60 seconds",
            description="Prevents notification worker stalls during brief SMTP outages.",
            category="notifications",
            changed_files=[
                ChangedFile(
                    path="src/notifications/mailer.py",
                    status="modified",
                    patch=(
                        "- delay = 2 ** attempt\n"
                        "+ delay = min(60, 2 ** attempt)\n"
                    ),
                )
            ],
            expected_test_ids=[
                "tests/test_mailer.py::test_exponential_backoff_retry",
            ],
            rationale="Localized change in mailer retry delay calculation.",
        ),
        EvalCase(
            case_id="refund-idempotency-with-secret",
            pr_number=108,
            title="Enforce idempotency key check on refund retries",
            description="Prevents double refunds on gateway timeouts.",
            category="refunds",
            changed_files=[
                ChangedFile(
                    path="src/payments/refund.py",
                    status="modified",
                    patch=(
                        "- STRIPE_KEY=sk-1234567890abcdefghijklmnop\n"
                        "+ if ledger.has_refund_key(idempotency_key):\n"
                        "+     return ledger.get_refund(idempotency_key)\n"
                    ),
                )
            ],
            expected_test_ids=[
                "tests/test_refund_idempotency.py::test_retry_does_not_double_refund",
            ],
            rationale=(
                "Covers refund retry safety while ensuring MCP secret redaction scrubs "
                "embedded API keys from the diff."
            ),
        ),
    ]


def validate_eval_suite(cases: list[EvalCase], manifest: TestManifest) -> None:
    """Assert that every ground-truth test ID exists in the authoritative manifest."""
    valid_ids = manifest.test_ids()
    for case in cases:
        missing = [tid for tid in case.expected_test_ids if tid not in valid_ids]
        if missing:
            raise ValueError(
                f"EvalCase {case.case_id!r} references nonexistent test_id(s): {', '.join(missing)}"
            )


def build_eval_provider(
    cases: list[EvalCase],
    manifest: TestManifest,
) -> FixtureContextProvider:
    """Create a read-only FixtureContextProvider populated with all eval cases."""
    pull_requests = {
        (case.repo, case.pr_number): PullRequestInfo(
            repo=case.repo,
            pr_number=case.pr_number,
            title=case.title,
            description=case.description,
            author=case.author,
        )
        for case in cases
    }
    changed_files = {
        (case.repo, case.pr_number): list(case.changed_files) for case in cases
    }
    return FixtureContextProvider(
        pull_requests=pull_requests,
        changed_files=changed_files,
        manifests={manifest.repo: manifest},
    )


def load_default_eval_suite() -> tuple[list[EvalCase], TestManifest]:
    """Load and validate the default golden eval cases and sample repo manifest."""
    manifest = build_default_manifest()
    cases = build_default_eval_cases()
    validate_eval_suite(cases, manifest)
    return cases, manifest
