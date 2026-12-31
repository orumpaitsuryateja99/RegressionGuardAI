"""Pydantic v2 models for read-only repository and PR context."""

from __future__ import annotations

from typing import ClassVar

from pydantic import BaseModel, Field


class PullRequestInfo(BaseModel):
    """Metadata describing a Pull Request."""

    repo: str
    pr_number: int
    title: str
    description: str = ""
    author: str = ""
    base_branch: str = "main"
    head_branch: str = ""


class ChangedFile(BaseModel):
    """A single file modified in a Pull Request with a bounded, redacted diff."""

    path: str
    status: str = "modified"
    patch: str = ""


class TestCase(BaseModel):
    """Entry in a repository's real test manifest."""

    __test__: ClassVar[bool] = False

    test_id: str
    description: str = ""
    tags: list[str] = Field(default_factory=list)
    estimated_seconds: int = Field(default=0, ge=0)


class TestManifest(BaseModel):
    """Authoritative manifest of tests that exist in a repository."""

    __test__: ClassVar[bool] = False

    repo: str
    tests: list[TestCase] = Field(default_factory=list)

    def test_ids(self) -> set[str]:
        """Return the set of all real test IDs in this manifest."""
        return {test.test_id for test in self.tests}

    def duration_map(self) -> dict[str, int]:
        """Return a mapping of test_id -> estimated_seconds."""
        return {test.test_id: test.estimated_seconds for test in self.tests}
