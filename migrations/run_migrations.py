"""
Migration Runner
-----------------
Discovers and runs all migration scripts in order.

Usage:
    python migrations/run_migrations.py           # run all pending
    python migrations/run_migrations.py --down    # rollback last
    python migrations/run_migrations.py --list    # list migrations
"""
import asyncio
import sys
import os
import importlib.util
import logging
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

MIGRATIONS_DIR = Path(__file__).parent


def _discover_migrations():
    """Return sorted list of (id, path) for all migration files."""
    files = sorted(MIGRATIONS_DIR.glob("[0-9][0-9][0-9]_*.py"))
    return [(f.name.split("_")[0], f) for f in files if f.name != "run_migrations.py"]


def _load_module(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


async def run_all_up():
    migrations = _discover_migrations()
    if not migrations:
        logger.info("No migrations found.")
        return
    for mid, path in migrations:
        logger.info(f"Running migration {mid}: {path.name}")
        mod = _load_module(path)
        await mod.up()
    logger.info(f"✓ Applied {len(migrations)} migration(s)")


async def run_last_down():
    migrations = _discover_migrations()
    if not migrations:
        logger.info("No migrations found.")
        return
    mid, path = migrations[-1]
    logger.info(f"Rolling back migration {mid}: {path.name}")
    mod = _load_module(path)
    await mod.down()
    logger.info(f"✓ Rolled back {mid}")


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else "--up"
    if arg == "--list":
        for mid, path in _discover_migrations():
            print(f"  [{mid}] {path.name}")
    elif arg == "--down":
        asyncio.run(run_last_down())
    else:
        asyncio.run(run_all_up())
