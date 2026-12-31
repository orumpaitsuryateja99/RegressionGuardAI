"""Persistent SQLite checkpointing helpers for LangGraph."""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

DEFAULT_CHECKPOINT_DB = Path("data/checkpoints.db")


def _prepare_db_path(db_path: str | Path) -> str:
    path_str = str(db_path)
    if path_str != ":memory:":
        Path(path_str).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)
    return path_str


def make_thread_config(thread_id: str) -> RunnableConfig:
    """Return a LangGraph runnable config scoped to ``thread_id``."""
    return {"configurable": {"thread_id": thread_id}}


@contextmanager
def open_sqlite_checkpointer(
    db_path: str | Path = DEFAULT_CHECKPOINT_DB,
) -> Iterator[SqliteSaver]:
    """Open a persistent synchronous ``SqliteSaver``, creating parent dirs if needed."""
    resolved = _prepare_db_path(db_path)
    with SqliteSaver.from_conn_string(resolved) as checkpointer:
        yield checkpointer


@asynccontextmanager
async def open_async_sqlite_checkpointer(
    db_path: str | Path = DEFAULT_CHECKPOINT_DB,
) -> AsyncIterator[AsyncSqliteSaver]:
    """Open a persistent asynchronous ``AsyncSqliteSaver``, creating parent dirs if needed."""
    resolved = _prepare_db_path(db_path)
    async with AsyncSqliteSaver.from_conn_string(resolved) as checkpointer:
        yield checkpointer
