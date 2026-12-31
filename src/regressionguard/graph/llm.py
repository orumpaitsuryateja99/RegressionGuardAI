"""Pluggable LLM selector adapters for recommending regression tests."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable
from pathlib import PurePosixPath
from typing import Protocol

import litellm
from pydantic import BaseModel, Field

from regressionguard.graph.state import TestRecommendation
from regressionguard.mcp.models import ChangedFile, PullRequestInfo, TestManifest


class _RecommendationList(BaseModel):
    """Wrapper schema for structured JSON output from LiteLLM."""

    recommendations: list[TestRecommendation] = Field(default_factory=list)


class TestSelector(Protocol):
    """Interface returning structured test recommendations from PR context."""

    def select(
        self,
        pr_info: PullRequestInfo,
        changed_files: list[ChangedFile],
        manifest: TestManifest,
        validation_feedback: str | None = None,
    ) -> list[TestRecommendation]: ...


class LiteLLMSelector:
    """Selector backed by litellm.completion with structured JSON output."""

    def __init__(
        self,
        model: str = "openai/gpt-4o-mini",
        api_key: str | None = None,
        temperature: float = 0.0,
    ) -> None:
        self.model = model
        self.api_key = api_key
        self.temperature = temperature

    def _build_messages(
        self,
        pr_info: PullRequestInfo,
        changed_files: list[ChangedFile],
        manifest: TestManifest,
        validation_feedback: str | None,
    ) -> list[dict[str, str]]:
        files_summary = "\n\n".join(
            f"### {f.path} ({f.status})\n```diff\n{f.patch}\n```" for f in changed_files
        )
        manifest_summary = "\n".join(
            f"- {t.test_id} ({t.estimated_seconds}s): {t.description}" for t in manifest.tests
        )
        system_prompt = (
            "You are RegressionGuard AI. Select the minimal, highest-value regression tests "
            "from the authoritative test manifest for the given Pull Request. "
            "ONLY return test_id values that appear verbatim in the manifest. "
            "Respond strictly with JSON matching the schema."
        )
        user_parts = [
            f"Repository: {pr_info.repo} PR #{pr_info.pr_number}",
            f"Title: {pr_info.title}",
            f"Description: {pr_info.description}",
            f"Changed Files:\n{files_summary}",
            f"Authoritative Test Manifest:\n{manifest_summary}",
        ]
        if validation_feedback:
            user_parts.append(
                f"IMPORTANT — Prior validation feedback (fix all errors):\n{validation_feedback}"
            )
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": "\n\n".join(user_parts)},
        ]

    def select(
        self,
        pr_info: PullRequestInfo,
        changed_files: list[ChangedFile],
        manifest: TestManifest,
        validation_feedback: str | None = None,
    ) -> list[TestRecommendation]:
        if self.api_key is None and not any(
            os.getenv(var)
            for var in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "LITELLM_API_KEY")
        ):
            raise RuntimeError(
                "No LLM API key configured for LiteLLMSelector. "
                "Set an API key environment variable or inject MockSelector for offline use."
            )

        messages = self._build_messages(pr_info, changed_files, manifest, validation_feedback)
        kwargs: dict[str, object] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "response_format": _RecommendationList,
        }
        if self.api_key is not None:
            kwargs["api_key"] = self.api_key

        response = litellm.completion(**kwargs)
        content = response.choices[0].message.content
        if isinstance(content, str):
            parsed = _RecommendationList.model_validate(json.loads(content))
        else:
            parsed = _RecommendationList.model_validate(content)
        return parsed.recommendations


SelectorFn = Callable[
    [PullRequestInfo, list[ChangedFile], TestManifest, str | None, int],
    list[TestRecommendation],
]


class MockSelector:
    """Deterministic offline TestSelector for unit and integration tests.

    Modes:
    - Fixed recommendations: pass ``recommendations=[...]``
    - Custom callback: pass ``handler=fn``
    - ``hallucinate_once=True``: emits an invalid ``test_id`` on attempt 1, then
      reads ``validation_feedback`` and self-corrects on attempt 2.
    - ``always_hallucinate=True``: always emits an invalid ``test_id`` so the
      bounded retry loop hits ``max_retries`` and strips it.
    """

    def __init__(
        self,
        recommendations: list[TestRecommendation] | None = None,
        *,
        hallucinate_once: bool = False,
        always_hallucinate: bool = False,
        hallucinated_id: str = "tests/test_nonexistent_hallucinated.py::test_ghost",
        handler: SelectorFn | None = None,
    ) -> None:
        self._recommendations = list(recommendations) if recommendations is not None else None
        self.hallucinate_once = hallucinate_once
        self.always_hallucinate = always_hallucinate
        self.hallucinated_id = hallucinated_id
        self._handler = handler
        self.calls: list[dict[str, object]] = []

    def _default_valid_recommendations(self, manifest: TestManifest) -> list[TestRecommendation]:
        if self._recommendations is not None:
            return list(self._recommendations)
        return [
            TestRecommendation(
                test_id=test.test_id,
                reason=f"Covers {test.description or test.test_id}",
                priority="high" if idx == 0 else "medium",
            )
            for idx, test in enumerate(manifest.tests[:2])
        ]

    def select(
        self,
        pr_info: PullRequestInfo,
        changed_files: list[ChangedFile],
        manifest: TestManifest,
        validation_feedback: str | None = None,
    ) -> list[TestRecommendation]:
        attempt = len(self.calls) + 1
        self.calls.append(
            {
                "attempt": attempt,
                "repo": pr_info.repo,
                "pr_number": pr_info.pr_number,
                "changed_file_count": len(changed_files),
                "validation_feedback": validation_feedback,
            }
        )

        if self._handler is not None:
            return self._handler(pr_info, changed_files, manifest, validation_feedback, attempt)

        valid_recs = self._default_valid_recommendations(manifest)
        hallucinated_rec = TestRecommendation(
            test_id=self.hallucinated_id,
            reason="Hallucinated test recommendation",
            priority="high",
        )

        if self.always_hallucinate:
            return [hallucinated_rec, *valid_recs[:1]]

        if self.hallucinate_once and attempt == 1:
            return [hallucinated_rec, *valid_recs[:1]]

        if self.hallucinate_once and attempt > 1 and validation_feedback:
            # Self-correct by omitting the invalid ID referenced in feedback.
            return valid_recs

        return valid_recs


_DOC_EXTENSIONS: frozenset[str] = frozenset({".md", ".rst", ".txt", ".adoc"})


class BaselineSelector:
    """Deterministic keyword-matching selector for offline baseline comparisons.

    - Returns an empty list for docs-only PRs.
    - Matches changed code file path tokens against manifest ``test_id``,
      ``description``, and ``tags``.
    """

    @staticmethod
    def _is_doc_file(path: str) -> bool:
        posix = PurePosixPath(path)
        return posix.suffix.lower() in _DOC_EXTENSIONS or "docs" in {
            p.lower() for p in posix.parts[:-1]
        }

    @staticmethod
    def _tokenize(text: str) -> set[str]:
        return {
            token
            for token in re.split(r"[^a-zA-Z0-9]+", text.lower())
            if len(token) >= 3 and token not in {"src", "test", "tests", "py", "init"}
        }

    def select(
        self,
        pr_info: PullRequestInfo,
        changed_files: list[ChangedFile],
        manifest: TestManifest,
        validation_feedback: str | None = None,
    ) -> list[TestRecommendation]:
        del pr_info, validation_feedback
        code_files = [f for f in changed_files if not self._is_doc_file(f.path)]
        if not code_files:
            return []

        changed_tokens: set[str] = set()
        for f in code_files:
            changed_tokens.update(self._tokenize(f.path))

        recommendations: list[TestRecommendation] = []
        for test in manifest.tests:
            test_tokens = self._tokenize(
                " ".join([test.test_id, test.description, *test.tags])
            )
            overlap = sorted(changed_tokens & test_tokens)
            if overlap:
                recommendations.append(
                    TestRecommendation(
                        test_id=test.test_id,
                        reason=f"Baseline token match on: {', '.join(overlap)}",
                        priority="medium",
                    )
                )
        return recommendations

