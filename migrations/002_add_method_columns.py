"""
Migration 002 — ABI Decoder Columns
======================================
Adds method_name and method_sig to the transactions table to store
the resolved ABI function name from the calldata decoder.

These columns are nullable — existing rows are unaffected.

Run:
    python migrations/002_add_method_columns.py
"""
import asyncio
import sys
import os
import logging

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from sqlalchemy import text, inspect
from src.db.connection import get_engine

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

MIGRATION_ID = "002"
MIGRATION_DESCRIPTION = "Add method_name, method_sig columns to transactions"


async def _column_exists(conn, table: str, column: str) -> bool:
    """Check whether a column already exists (SQLite-compatible)."""
    try:
        result = await conn.execute(text(f"SELECT {column} FROM {table} LIMIT 0"))
        return True
    except Exception:
        return False


async def up() -> None:
    """Apply migration — add ABI decoder columns."""
    logger.info(f"[{MIGRATION_ID}] Applying: {MIGRATION_DESCRIPTION}")

    engine = get_engine()
    async with engine.begin() as conn:
        # SQLite and Postgres both support ADD COLUMN IF NOT EXISTS
        # but SQLite syntax differs, so we check first
        if not await _column_exists(conn, "transactions", "method_name"):
            await conn.execute(
                text("ALTER TABLE transactions ADD COLUMN method_name VARCHAR(128)")
            )
            logger.info("[002] Added column: method_name")
        else:
            logger.info("[002] Column method_name already exists — skipped")

        if not await _column_exists(conn, "transactions", "method_sig"):
            await conn.execute(
                text("ALTER TABLE transactions ADD COLUMN method_sig VARCHAR(10)")
            )
            logger.info("[002] Added column: method_sig")
        else:
            logger.info("[002] Column method_sig already exists — skipped")

    logger.info(f"[{MIGRATION_ID}] ✓ Migration complete")


async def down() -> None:
    """
    Rollback — SQLite does not support DROP COLUMN on older versions.
    For Postgres, we drop the columns.
    """
    engine = get_engine()
    async with engine.begin() as conn:
        if "sqlite" in str(engine.url):
            logger.warning("[002] SQLite does not support DROP COLUMN. Skipping rollback.")
            return
        await conn.execute(
            text("ALTER TABLE transactions DROP COLUMN IF EXISTS method_name")
        )
        await conn.execute(
            text("ALTER TABLE transactions DROP COLUMN IF EXISTS method_sig")
        )
    logger.info(f"[{MIGRATION_ID}] ✓ Columns dropped")


if __name__ == "__main__":
    action = sys.argv[1] if len(sys.argv) > 1 else "up"
    if action == "up":
        asyncio.run(up())
    elif action == "down":
        asyncio.run(down())
    else:
        print(f"Unknown action '{action}'. Use 'up' or 'down'.")
        sys.exit(1)
