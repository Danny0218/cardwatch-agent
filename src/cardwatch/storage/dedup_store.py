"""Persistent SQLAlchemy anti-spam deduplication store (SQLite locally, Cloud SQL in prod)."""

from __future__ import annotations

import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import (
    CheckConstraint,
    Column,
    Float,
    MetaData,
    String,
    Table,
    and_,
    create_engine,
    delete,
    select,
)
from sqlalchemy.dialects import postgresql, sqlite
from sqlalchemy.engine import Engine
from sqlalchemy.pool import NullPool

from cardwatch.schemas.models import DedupStatus

_metadata = MetaData()
_processed_listings = Table(
    "processed_listings",
    _metadata,
    Column("listing_id", String, primary_key=True, nullable=False),
    Column("rule_id", String, primary_key=True, nullable=False),
    Column("status", String, nullable=False),
    Column("title", String, nullable=False),
    Column("price_usd", Float, nullable=False),
    Column("updated_at", String, nullable=False),
    CheckConstraint("status IN ('notified', 'dismissed')", name="ck_dedup_status"),
)

_ENGINE_CACHE_LOCK = threading.Lock()
_SHARED_ENGINES: dict[str, Engine] = {}
_INITIALIZED_SCHEMAS: set[tuple[int, str]] = set()


def to_sqlalchemy_url(db_path_or_url: str | Path) -> str:
    """Normalize a local SQLite path or async SQLAlchemy URL into a sync SQLAlchemy URL."""
    raw = str(db_path_or_url)
    if "://" in raw:
        raw = raw.replace("sqlite+aiosqlite:///", "sqlite:///")
        raw = raw.replace("postgresql+asyncpg://", "postgresql+psycopg://")
        if raw.startswith("sqlite:///"):
            file_part = raw.removeprefix("sqlite:///")
            if file_part and file_part != ":memory:":
                Path(file_part).parent.mkdir(parents=True, exist_ok=True)
        return raw
    path = Path(raw)
    path.parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{path}"


def acquire_sync_engine(url: str) -> tuple[Engine, bool]:
    """Return `(engine, owns_engine)` reusing a pooled engine for network DBs (e.g., PostgreSQL)."""
    if url.startswith("sqlite:///"):
        if url.endswith(":memory:"):
            return create_engine(url, future=True), True
        return create_engine(url, future=True, poolclass=NullPool), True
    with _ENGINE_CACHE_LOCK:
        engine = _SHARED_ENGINES.get(url)
        if engine is None:
            engine = create_engine(url, future=True, pool_size=2, max_overflow=1, pool_pre_ping=True)
            _SHARED_ENGINES[url] = engine
        return engine, False


def ensure_schema_once(engine: Engine, metadata: MetaData, schema_name: str) -> None:
    """Run `metadata.create_all(engine)` at most once per `(engine, schema_name)`."""
    key = (id(engine), schema_name)
    with _ENGINE_CACHE_LOCK:
        if key in _INITIALIZED_SCHEMAS:
            return
        metadata.create_all(engine)
        _INITIALIZED_SCHEMAS.add(key)


def release_engine_schema_marker(engine: Engine) -> None:
    """Remove schema-initialization markers for a disposed engine."""
    eid = id(engine)
    with _ENGINE_CACHE_LOCK:
        _INITIALIZED_SCHEMAS.difference_update({k for k in _INITIALIZED_SCHEMAS if k[0] == eid})


def dispose_shared_engines() -> None:
    """Dispose all cached shared engines (called on graceful server shutdown)."""
    with _ENGINE_CACHE_LOCK:
        for engine in _SHARED_ENGINES.values():
            eid = id(engine)
            _INITIALIZED_SCHEMAS.difference_update({k for k in _INITIALIZED_SCHEMAS if k[0] == eid})
            engine.dispose()
        _SHARED_ENGINES.clear()


class DedupStore:
    """Tracks processed `(listing_id, rule_id)` pairs via SQLAlchemy across restarts.

    Accepts either a local SQLite file path or a full SQLAlchemy URL (e.g., PostgreSQL /
    Cloud SQL in stateless Cloud Run deployments). Uses native `ON CONFLICT DO UPDATE`
    upserts on SQLite and PostgreSQL to avoid concurrent delete-then-insert races.
    """

    def __init__(self, db_path_or_url: str | Path) -> None:
        self._url = to_sqlalchemy_url(db_path_or_url)
        self._engine, self._owns_engine = acquire_sync_engine(self._url)
        ensure_schema_once(self._engine, _metadata, "dedup")

    def get_status(self, listing_id: str, rule_id: str) -> str | None:
        """Return `'notified'`, `'dismissed'`, or `None` if unseen."""
        stmt = select(_processed_listings.c.status).where(
            and_(
                _processed_listings.c.listing_id == listing_id,
                _processed_listings.c.rule_id == rule_id,
            )
        )
        with self._engine.connect() as conn:
            row = conn.execute(stmt).first()
            return str(row[0]) if row else None

    def is_processed(self, listing_id: str, rule_id: str) -> bool:
        """Return True if the listing was already notified or dismissed for this rule."""
        return self.get_status(listing_id, rule_id) is not None

    def is_notified(self, listing_id: str, rule_id: str) -> bool:
        """Return True if the listing was previously notified for this rule."""
        return self.get_status(listing_id, rule_id) == "notified"

    def mark_status(
        self,
        listing_id: str,
        rule_id: str,
        *,
        status: DedupStatus,
        title: str,
        price_usd: float,
    ) -> None:
        """Atomically record or update a listing as `'notified'` or `'dismissed'`."""
        now = datetime.now(timezone.utc).isoformat()
        values = {
            "listing_id": listing_id,
            "rule_id": rule_id,
            "status": status,
            "title": title,
            "price_usd": price_usd,
            "updated_at": now,
        }
        dialect = self._engine.dialect.name
        with self._engine.begin() as conn:
            if dialect == "sqlite":
                stmt = sqlite.insert(_processed_listings).values(**values)
                stmt = stmt.on_conflict_do_update(
                    index_elements=["listing_id", "rule_id"],
                    set_={"status": status, "title": title, "price_usd": price_usd, "updated_at": now},
                )
                conn.execute(stmt)
            elif dialect == "postgresql":
                stmt_pg = postgresql.insert(_processed_listings).values(**values)
                stmt_pg = stmt_pg.on_conflict_do_update(
                    index_elements=["listing_id", "rule_id"],
                    set_={"status": status, "title": title, "price_usd": price_usd, "updated_at": now},
                )
                conn.execute(stmt_pg)
            else:
                conn.execute(
                    delete(_processed_listings).where(
                        and_(
                            _processed_listings.c.listing_id == listing_id,
                            _processed_listings.c.rule_id == rule_id,
                        )
                    )
                )
                conn.execute(_processed_listings.insert().values(**values))

    def mark_notified(
        self,
        listing_id: str,
        rule_id: str,
        *,
        title: str,
        price_usd: float,
    ) -> None:
        """Convenience wrapper to record a listing as notified."""
        self.mark_status(
            listing_id=listing_id,
            rule_id=rule_id,
            status="notified",
            title=title,
            price_usd=price_usd,
        )

    def filter_new_ids(self, listing_ids: list[str], rule_id: str) -> list[str]:
        """Return only listing IDs that have not yet been notified or dismissed."""
        if not listing_ids:
            return []
        stmt = select(_processed_listings.c.listing_id).where(
            and_(
                _processed_listings.c.rule_id == rule_id,
                _processed_listings.c.listing_id.in_(listing_ids),
            )
        )
        with self._engine.connect() as conn:
            seen = {str(r[0]) for r in conn.execute(stmt).fetchall()}
        return [lid for lid in listing_ids if lid not in seen]

    def list_records(self, rule_id: str | None = None) -> list[dict[str, Any]]:
        """List stored dedup records for auditing or testing."""
        stmt = select(_processed_listings).order_by(_processed_listings.c.updated_at.desc())
        if rule_id:
            stmt = stmt.where(_processed_listings.c.rule_id == rule_id)
        with self._engine.connect() as conn:
            return [dict(row._mapping) for row in conn.execute(stmt).fetchall()]

    def close(self) -> None:
        if self._owns_engine:
            release_engine_schema_marker(self._engine)
            self._engine.dispose()

    def __enter__(self) -> DedupStore:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
