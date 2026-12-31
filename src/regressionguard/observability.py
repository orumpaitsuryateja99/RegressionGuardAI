"""Optional Langfuse node-level tracing adapter with zero-crash no-op fallback."""

from __future__ import annotations

import importlib
import logging
import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, Protocol

logger = logging.getLogger("regressionguard.observability")

LANGFUSE_NODES: tuple[str, ...] = (
    "fetch_context",
    "select_tests",
    "validate_tests",
    "human_review",
    "finalize_report",
)


class Tracer(Protocol):
    """Minimal node-level tracing interface for the LangGraph workflow."""

    @property
    def enabled(self) -> bool: ...

    @contextmanager
    def start_trace(
        self,
        name: str,
        metadata: dict[str, Any] | None = None,
    ) -> Iterator[None]: ...

    @contextmanager
    def span(
        self,
        node_name: str,
        metadata: dict[str, Any] | None = None,
    ) -> Iterator[None]: ...


class NoOpTracer:
    """Zero-dependency offline tracer that emits optional structured debug logs."""

    enabled: bool = False

    @contextmanager
    def start_trace(
        self,
        name: str,
        metadata: dict[str, Any] | None = None,
    ) -> Iterator[None]:
        start = time.perf_counter()
        logger.debug("trace.start name=%s metadata=%s", name, metadata or {})
        try:
            yield
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - start) * 1000
            logger.debug(
                "trace.error name=%s elapsed_ms=%.2f error=%s",
                name,
                elapsed_ms,
                exc,
            )
            raise
        else:
            elapsed_ms = (time.perf_counter() - start) * 1000
            logger.debug("trace.end name=%s elapsed_ms=%.2f", name, elapsed_ms)

    @contextmanager
    def span(
        self,
        node_name: str,
        metadata: dict[str, Any] | None = None,
    ) -> Iterator[None]:
        start = time.perf_counter()
        logger.debug("span.start node=%s metadata=%s", node_name, metadata or {})
        try:
            yield
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - start) * 1000
            logger.debug(
                "span.error node=%s elapsed_ms=%.2f error=%s",
                node_name,
                elapsed_ms,
                exc,
            )
            raise
        else:
            elapsed_ms = (time.perf_counter() - start) * 1000
            logger.debug("span.end node=%s elapsed_ms=%.2f", node_name, elapsed_ms)


class LangfuseTracer:
    """Best-effort Langfuse tracer that swallows SDK errors so runs never crash."""

    enabled: bool = True

    def __init__(self, client: Any) -> None:
        self._client = client
        self._active_trace: Any | None = None

    @contextmanager
    def start_trace(
        self,
        name: str,
        metadata: dict[str, Any] | None = None,
    ) -> Iterator[None]:
        trace: Any | None = None
        try:
            trace_fn = getattr(self._client, "trace", None)
            if callable(trace_fn):
                trace = trace_fn(name=name, metadata=metadata or {})
        except Exception as exc:  # noqa: BLE001 — tracing failures must never crash runs
            logger.warning("Langfuse trace start failed; continuing without trace: %s", exc)
            trace = None

        previous = self._active_trace
        self._active_trace = trace
        try:
            yield
        finally:
            self._active_trace = previous
            try:
                flush_fn = getattr(self._client, "flush", None)
                if callable(flush_fn):
                    flush_fn()
            except Exception as exc:  # noqa: BLE001 — tracing failures must never crash runs
                logger.warning("Langfuse flush failed: %s", exc)

    @contextmanager
    def span(
        self,
        node_name: str,
        metadata: dict[str, Any] | None = None,
    ) -> Iterator[None]:
        lf_span: Any | None = None
        target = self._active_trace or self._client
        try:
            span_fn = getattr(target, "span", None)
            if callable(span_fn):
                lf_span = span_fn(name=node_name, metadata=metadata or {})
        except Exception as exc:  # noqa: BLE001 — tracing failures must never crash runs
            logger.warning("Langfuse span start failed for %s: %s", node_name, exc)
            lf_span = None

        error_text: str | None = None
        start = time.perf_counter()
        try:
            yield
        except Exception as exc:
            error_text = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            elapsed_ms = (time.perf_counter() - start) * 1000
            if lf_span is not None:
                try:
                    end_fn = getattr(lf_span, "end", None)
                    if callable(end_fn):
                        end_meta: dict[str, Any] = {"elapsed_ms": round(elapsed_ms, 2)}
                        if error_text is not None:
                            end_meta["error"] = error_text
                        end_fn(metadata=end_meta)
                except Exception as exc:  # noqa: BLE001 — tracing failures must never crash runs
                    logger.warning("Langfuse span end failed for %s: %s", node_name, exc)


def get_tracer(*, enabled: bool | None = None) -> Tracer:
    """Return a LangfuseTracer when explicitly/env-configured, else NoOpTracer."""
    if enabled is False:
        return NoOpTracer()

    public_key = os.getenv("LANGFUSE_PUBLIC_KEY")
    secret_key = os.getenv("LANGFUSE_SECRET_KEY")
    if not public_key or not secret_key:
        if enabled is True:
            logger.debug(
                "Langfuse requested but LANGFUSE_PUBLIC_KEY/LANGFUSE_SECRET_KEY not set; "
                "falling back to NoOpTracer."
            )
        return NoOpTracer()

    try:
        langfuse_mod = importlib.import_module("langfuse")
        client_cls = langfuse_mod.Langfuse
        client = client_cls(
            public_key=public_key,
            secret_key=secret_key,
            host=os.getenv("LANGFUSE_HOST"),
        )
        return LangfuseTracer(client=client)
    except Exception as exc:  # noqa: BLE001 — optional SDK fallback must never fail
        logger.debug(
            "Langfuse unavailable (%s); falling back to NoOpTracer.",
            exc,
        )
        return NoOpTracer()
