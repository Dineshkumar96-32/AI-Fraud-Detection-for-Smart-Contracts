"""
Migration 001 — Initial Schema
================================
Creates the baseline tables:
  • transactions  — detection results for every scored transaction
  • model_runs    — audit trail of model train/retrain events

Run:
    python migrations/001_initial_schema.py
Or via Makefile:
    make db-migrate
"""
import asyncio
import sys
import os
import logging

# Allow running as a script from project root
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from sqlalchemy import text
from src.db.connection import get_engine, init_db
from config.settings import config

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

MIGRATION_ID = "001"
MIGRATION_DESCRIPTION = "Initial schema — transactions + model_runs"


async def up() -> None:
    """Apply migration — create all tables."""
    logger.info(f"[{MIGRATION_ID}] Applying: {MIGRATION_DESCRIPTION}")
    await init_db()
    logger.info(f"[{MIGRATION_ID}] ✓ Tables created")

    # Verify tables exist
    engine = get_engine()
    async with engine.connect() as conn:
        if "sqlite" in str(engine.url):
            result = await conn.execute(
                text("SELECT name FROM sqlite_master WHERE type='table'")
            )
        else:
            result = await conn.execute(
                text("SELECT table_name FROM information_schema.tables WHERE table_schema='public'")
            )
        tables = [row[0] for row in result.fetchall()]
        logger.info(f"[{MIGRATION_ID}] Tables in DB: {tables}")

    assert "transactions" in tables, "transactions table not created"
    assert "model_runs" in tables, "model_runs table not created"
    logger.info(f"[{MIGRATION_ID}] ✓ Schema verified")


async def down() -> None:
    """Rollback migration — drop all tables."""
    from src.db.connection import drop_all_tables
    logger.warning(f"[{MIGRATION_ID}] Rolling back: {MIGRATION_DESCRIPTION}")
    await drop_all_tables()
    logger.info(f"[{MIGRATION_ID}] ✓ Tables dropped")


if __name__ == "__main__":
    action = sys.argv[1] if len(sys.argv) > 1 else "up"
    if action == "up":
        asyncio.run(up())
    elif action == "down":
        confirm = input("⚠️  This will DROP all tables. Type 'yes' to confirm: ")
        if confirm.strip().lower() == "yes":
            asyncio.run(down())
        else:
            print("Aborted.")
    else:
        print(f"Unknown action '{action}'. Use 'up' or 'down'.")
        sys.exit(1)
