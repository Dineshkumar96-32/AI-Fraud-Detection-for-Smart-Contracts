"""
Database Connection & Session Management
-----------------------------------------
Async SQLAlchemy engine using aiosqlite (SQLite) or asyncpg (PostgreSQL).
Provides a session factory and a context-manager helper for safe session use.
"""
import logging
import os
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from sqlalchemy.ext.asyncio import (
    AsyncSession,
    AsyncEngine,
    create_async_engine,
    async_sessionmaker,
)
from sqlalchemy import event, text

from src.db.models import Base
from config.settings import config

logger = logging.getLogger(__name__)

# ── Engine singleton ───────────────────────────────────────────────────

def _make_engine_url(url: str) -> str:
    """
    Convert a sync SQLAlchemy URL to its async driver equivalent.
    sqlite:///...  → sqlite+aiosqlite:///...
    postgresql://  → postgresql+asyncpg://...
    """
    if url.startswith("sqlite:///"):
        # Ensure parent directory exists
        db_path = url.replace("sqlite:///", "")
        os.makedirs(os.path.dirname(db_path) if os.path.dirname(db_path) else ".", exist_ok=True)
        return url.replace("sqlite:///", "sqlite+aiosqlite:///")
    if url.startswith("postgresql://") or url.startswith("postgres://"):
        return url.replace("postgresql://", "postgresql+asyncpg://", 1).replace(
            "postgres://", "postgresql+asyncpg://", 1
        )
    # Already has an async driver specified
    return url


_engine: AsyncEngine | None = None
_session_factory: async_sessionmaker | None = None


def get_engine() -> AsyncEngine:
    global _engine
    if _engine is None:
        async_url = _make_engine_url(config.database.url)
        connect_args = {}
        if "sqlite" in async_url:
            connect_args = {"check_same_thread": False}

        _engine = create_async_engine(
            async_url,
            echo=config.database.echo_sql,
            connect_args=connect_args,
            pool_pre_ping=True,
        )
        logger.info(f"Database engine created: {async_url.split('@')[-1]}")
    return _engine


def get_session_factory() -> async_sessionmaker:
    global _session_factory
    if _session_factory is None:
        _session_factory = async_sessionmaker(
            bind=get_engine(),
            class_=AsyncSession,
            expire_on_commit=False,
            autoflush=False,
            autocommit=False,
        )
    return _session_factory


@asynccontextmanager
async def get_session() -> AsyncGenerator[AsyncSession, None]:
    """
    Async context manager yielding a database session.
    Commits on success, rolls back on any exception.

    Usage:
        async with get_session() as session:
            session.add(record)
    """
    factory = get_session_factory()
    async with factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


async def init_db() -> None:
    """
    Create all tables if they don't already exist.
    Called once on application startup.
    """
    engine = get_engine()
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    logger.info("Database tables initialised (create_all)")


async def drop_all_tables() -> None:
    """
    Drop every table — used in tests and the DELETE /api/v1/transactions endpoint.
    NOT safe to call in production without explicit confirmation.
    """
    engine = get_engine()
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
    logger.warning("All database tables dropped")


async def close_db() -> None:
    """Dispose the engine connection pool on shutdown."""
    global _engine, _session_factory
    if _engine:
        await _engine.dispose()
        _engine = None
        _session_factory = None
        logger.info("Database connection pool closed")
