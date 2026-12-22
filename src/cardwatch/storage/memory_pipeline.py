"""Non-blocking async long-term memory pipeline backed by SQLAlchemy (SQLite or Cloud SQL)."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from google.adk.memory import BaseMemoryService, InMemoryMemoryService, VertexAiMemoryBankService
from sqlalchemy import Column, Integer, MetaData, String, Table, Text, UniqueConstraint, and_, or_, select
from sqlalchemy.dialects import postgresql, sqlite

from cardwatch.config.settings import CardWatchSettings
from cardwatch.observability.pii_redactor import PiiRedactor
from cardwatch.storage.dedup_store import (
    acquire_sync_engine,
    ensure_schema_once,
    release_engine_schema_marker,
    to_sqlalchemy_url,
)

_metadata = MetaData()
_memory_notes = Table(
    "memory_notes",
    _metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("user_id", String, nullable=False, index=True),
    Column("session_id", String, nullable=False),
    Column("content", Text, nullable=False),
    Column("tags_json", Text, nullable=False),
    Column("dedup_key", String, nullable=True),
    Column("created_at", String, nullable=False),
    UniqueConstraint("user_id", "dedup_key", name="uq_memory_user_dedup"),
)


class AsyncMemoryPipeline:
    """Handles background memory consolidation and retrieval without blocking the alert hot-path.

    Accepts either a local SQLite file path or a SQLAlchemy database URL (e.g. PostgreSQL /
    Cloud SQL for stateless Cloud Run). All writes are scrubbed via `PiiRedactor` before
    persisting, optionally deduplicated by `dedup_key`, tracked inside `_pending_tasks`,
    and safely drained via `await flush()` on CLI or Cloud Run shutdown.
    """

    def __init__(
        self,
        db_path_or_url: str | Path | None = None,
        *,
        db_path: str | Path | None = None,
        redactor: PiiRedactor | None = None,
    ) -> None:
        target = db_path_or_url if db_path_or_url is not None else db_path
        if target is None:
            raise ValueError("db_path_or_url (or db_path) is required for AsyncMemoryPipeline.")
        self._url = to_sqlalchemy_url(target)
        self._engine, self._owns_engine = acquire_sync_engine(self._url)
        self._redactor = redactor or PiiRedactor()
        self._pending_tasks: set[asyncio.Task[Any]] = set()
        ensure_schema_once(self._engine, _metadata, "memory")

    def _write_sync(
        self,
        *,
        user_id: str,
        session_id: str,
        content: str,
        tags: list[str],
        dedup_key: str | None = None,
    ) -> None:
        scrubbed_content = self._redactor.scrub_text(content)
        scrubbed_tags = [self._redactor.scrub_text(t) for t in tags]
        now = datetime.now(timezone.utc).isoformat()
        values = {
            "user_id": user_id,
            "session_id": session_id,
            "content": scrubbed_content,
            "tags_json": json.dumps(scrubbed_tags, ensure_ascii=False),
            "dedup_key": dedup_key,
            "created_at": now,
        }
        dialect = self._engine.dialect.name
        with self._engine.begin() as conn:
            if dedup_key is not None and dialect == "sqlite":
                stmt_sq = sqlite.insert(_memory_notes).values(**values)
                conn.execute(stmt_sq.on_conflict_do_nothing(index_elements=["user_id", "dedup_key"]))
            elif dedup_key is not None and dialect == "postgresql":
                conn.execute(
                    postgresql.insert(_memory_notes)
                    .values(**values)
                    .on_conflict_do_nothing(index_elements=["user_id", "dedup_key"])
                )
            else:
                if dedup_key is not None:
                    exists = conn.execute(
                        select(_memory_notes.c.id).where(
                            and_(
                                _memory_notes.c.user_id == user_id,
                                _memory_notes.c.dedup_key == dedup_key,
                            )
                        )
                    ).first()
                    if exists is not None:
                        return
                conn.execute(_memory_notes.insert().values(**values))

    async def _persist_async(
        self,
        *,
        user_id: str,
        session_id: str,
        summary_text: str,
        tags: list[str],
        dedup_key: str | None = None,
    ) -> None:
        await asyncio.to_thread(
            self._write_sync,
            user_id=user_id,
            session_id=session_id,
            content=summary_text,
            tags=tags,
            dedup_key=dedup_key,
        )

    def schedule_background_consolidation(
        self,
        *,
        user_id: str,
        session_id: str,
        summary_text: str,
        tags: list[str] | None = None,
        dedup_key: str | None = None,
    ) -> asyncio.Task[None]:
        """Schedule a non-blocking async background memory write and track it for clean shutdown."""
        task = asyncio.create_task(
            self._persist_async(
                user_id=user_id,
                session_id=session_id,
                summary_text=summary_text,
                tags=tags or [],
                dedup_key=dedup_key,
            )
        )
        self._pending_tasks.add(task)
        task.add_done_callback(self._pending_tasks.discard)
        return task

    async def flush(self) -> None:
        """Await all in-flight background memory tasks before CLI/request termination."""
        if not self._pending_tasks:
            return
        pending = list(self._pending_tasks)
        await asyncio.gather(*pending, return_exceptions=False)

    async def search_memories(
        self,
        *,
        user_id: str,
        query: str,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        """Retrieve relevant historical memory notes (e.g., seller risk or notified digests)."""

        def _query_sync() -> list[dict[str, Any]]:
            escaped = query.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            like_pattern = f"%{escaped}%"
            stmt = (
                select(_memory_notes)
                .where(
                    and_(
                        _memory_notes.c.user_id == user_id,
                        or_(
                            _memory_notes.c.content.ilike(like_pattern, escape="\\"),
                            _memory_notes.c.tags_json.ilike(like_pattern, escape="\\"),
                        ),
                    )
                )
                .order_by(_memory_notes.c.id.desc())
                .limit(limit)
            )
            with self._engine.connect() as conn:
                rows = conn.execute(stmt).fetchall()
            return [
                {
                    "id": row._mapping["id"],
                    "session_id": row._mapping["session_id"],
                    "content": row._mapping["content"],
                    "tags": json.loads(row._mapping["tags_json"]),
                    "created_at": row._mapping["created_at"],
                }
                for row in rows
            ]

        return await asyncio.to_thread(_query_sync)

    def close(self) -> None:
        """Dispose the SQLAlchemy engine when owned by this pipeline instance."""
        if self._owns_engine:
            release_engine_schema_marker(self._engine)
            self._engine.dispose()


def create_adk_memory_service(settings: CardWatchSettings) -> BaseMemoryService:
    """Create local InMemoryMemoryService or opt-in VertexAiMemoryBankService."""
    if settings.storage_backend == "vertex_agent_engine":
        if not settings.google_cloud_project or not settings.agent_engine_id:
            raise ValueError(
                "GOOGLE_CLOUD_PROJECT and CARDWATCH_AGENT_ENGINE_ID are required when "
                "CARDWATCH_STORAGE_BACKEND=vertex_agent_engine"
            )
        return VertexAiMemoryBankService(
            project=settings.google_cloud_project,
            location=settings.agent_engine_location,
            agent_engine_id=settings.agent_engine_id,
        )
    return InMemoryMemoryService()
