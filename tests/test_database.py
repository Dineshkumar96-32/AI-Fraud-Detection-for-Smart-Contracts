"""
tests/test_database.py
------------------------
Tests for the SQLite database layer:
  • Connection initialisation and table creation
  • Transaction upsert deduplication
  • Batch insert performance
  • Query filters (risk level, anomaly flag, address)
  • Purge / reset operations
  • Model run audit logging
"""
import asyncio
import json
import os
import sys
import pytest
import pytest_asyncio

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# ── Point to an in-memory SQLite for tests ─────────────────────────────
os.environ["DATABASE_URL"] = "sqlite+aiosqlite:///:memory:"
os.environ["DB_ECHO_SQL"] = "false"

from sqlalchemy import text
from src.db.connection import get_engine, init_db, drop_all_tables, get_session
from src.db.models import TransactionRecord, ModelRunRecord
from src.db.repository import (
    upsert_transaction, bulk_upsert_transactions, get_transaction_by_hash,
    get_recent_transactions, get_anomaly_stats, purge_transactions,
    reset_all_transactions, log_model_run, mark_alert_sent,
)
from src.models.detector import DetectionResult
from src.pipeline.ingestion import SyntheticBlockchainGenerator
from src.pipeline.features import extract_features, FEATURE_NAMES
from src.models.detector import AnomalyDetector


# ── Fixtures ───────────────────────────────────────────────────────────

@pytest_asyncio.fixture(scope="module")
async def db():
    """Initialise schema once per module."""
    await init_db()
    yield
    await drop_all_tables()


@pytest_asyncio.fixture(autouse=True)
async def clean_db(db):
    """Wipe all rows before each test for isolation."""
    async with get_session() as session:
        await reset_all_transactions(session)


def _make_result(
    tx_hash: str = "0xabc",
    risk_level: str = "low",
    score: float = 0.3,
    is_anomaly: bool = False,
    from_address: str = "0xsender",
    block_number: int = 18_000_000,
) -> DetectionResult:
    return DetectionResult(
        tx_hash=tx_hash,
        block_number=block_number,
        from_address=from_address,
        to_address="0xrecipient",
        value_eth=1.5,
        gas_price_gwei=25.0,
        isolation_score=score,
        dbscan_label=-1 if is_anomaly else 0,
        ensemble_risk_score=score,
        is_anomaly=is_anomaly,
        risk_level=risk_level,
        anomaly_reasons=["Suspicious activity"] if is_anomaly else [],
        model_version="1.0.0",
    )


# ── Schema tests ───────────────────────────────────────────────────────

class TestDatabaseConnection:
    @pytest.mark.asyncio
    async def test_tables_exist(self, db):
        """Both tables should be created by init_db."""
        engine = get_engine()
        async with engine.connect() as conn:
            result = await conn.execute(
                text("SELECT name FROM sqlite_master WHERE type='table'")
            )
            tables = {row[0] for row in result.fetchall()}
        assert "transactions" in tables
        assert "model_runs" in tables

    @pytest.mark.asyncio
    async def test_session_context_manager(self, db):
        """Session should commit and close without error."""
        async with get_session() as session:
            count = await session.scalar(
                text("SELECT COUNT(*) FROM transactions")
            )
        assert count == 0

    @pytest.mark.asyncio
    async def test_session_rollback_on_error(self, db):
        """Session should rollback gracefully on exception."""
        with pytest.raises(ValueError):
            async with get_session() as session:
                r = _make_result("0xrollback_test")
                await upsert_transaction(session, r)
                raise ValueError("Simulated error")
        # Record should NOT have been committed
        async with get_session() as session:
            rec = await get_transaction_by_hash(session, "0xrollback_test")
        assert rec is None


# ── Upsert / deduplication tests ───────────────────────────────────────

class TestTransactionUpsert:
    @pytest.mark.asyncio
    async def test_insert_single(self, db):
        """Single transaction is inserted correctly."""
        r = _make_result("0xinsert_01", score=0.45)
        async with get_session() as session:
            rec = await upsert_transaction(session, r)
        assert rec.tx_hash == "0xinsert_01"
        assert abs(rec.ensemble_risk_score - 0.45) < 1e-5

    @pytest.mark.asyncio
    async def test_deduplication_on_same_hash(self, db):
        """Re-inserting the same tx_hash updates scores, doesn't duplicate."""
        r1 = _make_result("0xdedup", score=0.3, is_anomaly=False)
        r2 = _make_result("0xdedup", score=0.9, is_anomaly=True, risk_level="critical")

        async with get_session() as session:
            await upsert_transaction(session, r1)
        async with get_session() as session:
            await upsert_transaction(session, r2)

        async with get_session() as session:
            records, total = await get_recent_transactions(session)
        assert total == 1, f"Expected 1 record after dedup, got {total}"
        assert records[0].is_anomaly is True
        assert abs(records[0].ensemble_risk_score - 0.9) < 1e-5

    @pytest.mark.asyncio
    async def test_bulk_insert_100(self, db):
        """Bulk insert of 100 unique transactions."""
        results = [_make_result(f"0x{i:064x}", score=0.1 + (i % 9) * 0.1) for i in range(100)]
        async with get_session() as session:
            await bulk_upsert_transactions(session, results)
        async with get_session() as session:
            _, total = await get_recent_transactions(session, limit=200)
        assert total == 100

    @pytest.mark.asyncio
    async def test_bulk_insert_deduplication(self, db):
        """Repeated upserts for the same hash produce exactly one DB row."""
        # Call upsert individually 5 times with the same hash — each one
        # should hit the UPDATE path after the first INSERT.
        for i in range(5):
            async with get_session() as session:
                await upsert_transaction(
                    session, _make_result("0xdupe_bulk", score=0.1 * (i + 1))
                )
        async with get_session() as session:
            _, total = await get_recent_transactions(session)
        assert total == 1
        # Final score should be from the last upsert (0.5)
        async with get_session() as session:
            rec = await get_transaction_by_hash(session, "0xdupe_bulk")
        assert abs(rec.ensemble_risk_score - 0.5) < 1e-5


# ── Query / filter tests ───────────────────────────────────────────────

class TestTransactionQueries:
    @pytest.mark.asyncio
    async def test_get_by_hash(self, db):
        """Fetch a specific transaction by hash."""
        r = _make_result("0xquery_hash", score=0.77, is_anomaly=True, risk_level="high")
        async with get_session() as session:
            await upsert_transaction(session, r)
        async with get_session() as session:
            rec = await get_transaction_by_hash(session, "0xquery_hash")
        assert rec is not None
        assert abs(rec.ensemble_risk_score - 0.77) < 1e-5

    @pytest.mark.asyncio
    async def test_get_by_hash_not_found(self, db):
        """Returns None for unknown hash."""
        async with get_session() as session:
            rec = await get_transaction_by_hash(session, "0xdoesnotexist")
        assert rec is None

    @pytest.mark.asyncio
    async def test_filter_anomalies_only(self, db):
        """anomalies_only=True returns only is_anomaly=True records."""
        async with get_session() as session:
            await bulk_upsert_transactions(session, [
                _make_result("0xnormal_01", is_anomaly=False),
                _make_result("0xnormal_02", is_anomaly=False),
                _make_result("0xanom_01", is_anomaly=True, risk_level="high", score=0.8),
            ])
        async with get_session() as session:
            records, total = await get_recent_transactions(session, anomalies_only=True)
        assert total == 1
        assert records[0].tx_hash == "0xanom_01"

    @pytest.mark.asyncio
    async def test_filter_by_risk_level(self, db):
        """Filter by specific risk level."""
        async with get_session() as session:
            await bulk_upsert_transactions(session, [
                _make_result("0xlow_01", risk_level="low", score=0.2),
                _make_result("0xmed_01", risk_level="medium", score=0.55),
                _make_result("0xhigh_01", risk_level="high", score=0.75, is_anomaly=True),
            ])
        async with get_session() as session:
            records, total = await get_recent_transactions(
                session, risk_levels=["high"]
            )
        assert total == 1
        assert records[0].risk_level == "high"

    @pytest.mark.asyncio
    async def test_filter_by_address(self, db):
        """Filter by from_address."""
        async with get_session() as session:
            await bulk_upsert_transactions(session, [
                _make_result("0xaddr_01", from_address="0xalice"),
                _make_result("0xaddr_02", from_address="0xbob"),
                _make_result("0xaddr_03", from_address="0xalice"),
            ])
        async with get_session() as session:
            records, total = await get_recent_transactions(
                session, from_address="0xalice"
            )
        assert total == 2
        assert all(r.from_address == "0xalice" for r in records)

    @pytest.mark.asyncio
    async def test_filter_min_score(self, db):
        """Filter by minimum ensemble_risk_score."""
        async with get_session() as session:
            await bulk_upsert_transactions(session, [
                _make_result(f"0xscore_{i}", score=i * 0.1)
                for i in range(10)
            ])
        async with get_session() as session:
            records, total = await get_recent_transactions(
                session, min_score=0.7
            )
        assert total == 3  # 0.7, 0.8, 0.9

    @pytest.mark.asyncio
    async def test_pagination(self, db):
        """limit/offset pagination works correctly."""
        async with get_session() as session:
            await bulk_upsert_transactions(session, [
                _make_result(f"0xpage_{i:04d}") for i in range(25)
            ])
        async with get_session() as session:
            page1, total = await get_recent_transactions(session, limit=10, offset=0)
            page2, _ = await get_recent_transactions(session, limit=10, offset=10)
            page3, _ = await get_recent_transactions(session, limit=10, offset=20)
        assert total == 25
        assert len(page1) == 10
        assert len(page2) == 10
        assert len(page3) == 5
        # No overlap
        hashes1 = {r.tx_hash for r in page1}
        hashes2 = {r.tx_hash for r in page2}
        assert hashes1.isdisjoint(hashes2)


# ── Aggregate stats tests ──────────────────────────────────────────────

class TestAggregateStats:
    @pytest.mark.asyncio
    async def test_anomaly_stats_empty(self, db):
        """Stats on empty DB return zeros."""
        async with get_session() as session:
            stats = await get_anomaly_stats(session)
        assert stats["total_transactions"] == 0
        assert stats["total_anomalies"] == 0
        assert stats["anomaly_rate"] == 0.0

    @pytest.mark.asyncio
    async def test_anomaly_stats_populated(self, db):
        """Stats correctly count and distribute risk levels."""
        async with get_session() as session:
            await bulk_upsert_transactions(session, [
                _make_result("0xs01", risk_level="low",      score=0.1),
                _make_result("0xs02", risk_level="low",      score=0.2),
                _make_result("0xs03", risk_level="medium",   score=0.55),
                _make_result("0xs04", risk_level="high",     score=0.75, is_anomaly=True),
                _make_result("0xs05", risk_level="critical", score=0.9,  is_anomaly=True),
            ])
        async with get_session() as session:
            stats = await get_anomaly_stats(session)
        assert stats["total_transactions"] == 5
        assert stats["total_anomalies"] == 2
        assert abs(stats["anomaly_rate"] - 0.4) < 1e-5
        assert stats["risk_distribution"]["low"] == 2
        assert stats["risk_distribution"]["medium"] == 1
        assert stats["risk_distribution"]["high"] == 1
        assert stats["risk_distribution"]["critical"] == 1


# ── Alert flag tests ───────────────────────────────────────────────────

class TestAlertFlag:
    @pytest.mark.asyncio
    async def test_mark_alert_sent(self, db):
        """mark_alert_sent sets alert_sent=True."""
        r = _make_result("0xalert_01", is_anomaly=True)
        async with get_session() as session:
            await upsert_transaction(session, r)
        async with get_session() as session:
            success = await mark_alert_sent(session, "0xalert_01")
        assert success is True
        async with get_session() as session:
            rec = await get_transaction_by_hash(session, "0xalert_01")
        assert rec.alert_sent is True

    @pytest.mark.asyncio
    async def test_mark_alert_sent_not_found(self, db):
        """mark_alert_sent returns False for non-existent hash."""
        async with get_session() as session:
            success = await mark_alert_sent(session, "0xdoesnotexist")
        assert success is False


# ── Purge / reset tests ────────────────────────────────────────────────

class TestPurge:
    @pytest.mark.asyncio
    async def test_purge_keeps_anomalies(self, db):
        """purge_transactions with keep_anomalies=True preserves anomaly rows."""
        async with get_session() as session:
            await bulk_upsert_transactions(session, [
                _make_result("0xnorm_purge", is_anomaly=False),
                _make_result("0xanom_purge", is_anomaly=True, risk_level="high", score=0.8),
            ])
        async with get_session() as session:
            deleted = await purge_transactions(session, keep_anomalies=True)
        assert deleted == 1
        async with get_session() as session:
            rec = await get_transaction_by_hash(session, "0xanom_purge")
        assert rec is not None

    @pytest.mark.asyncio
    async def test_reset_all(self, db):
        """reset_all_transactions removes every record."""
        async with get_session() as session:
            await bulk_upsert_transactions(session, [
                _make_result(f"0xreset_{i}") for i in range(10)
            ])
        async with get_session() as session:
            count = await reset_all_transactions(session)
        assert count == 10
        async with get_session() as session:
            _, total = await get_recent_transactions(session)
        assert total == 0


# ── Model run audit tests ──────────────────────────────────────────────

class TestModelRunLog:
    @pytest.mark.asyncio
    async def test_log_model_run(self, db):
        """Model run is logged to model_runs table."""
        from sqlalchemy import select
        from src.db.models import ModelRunRecord
        async with get_session() as session:
            run = await log_model_run(
                session,
                version="1.0.0",
                train_samples=5000,
                anomaly_rate=0.05,
                trigger="manual",
                notes="Test run",
            )
        engine = get_engine()
        async with engine.connect() as conn:
            rows = (await conn.execute(
                text("SELECT model_version, train_samples, trigger FROM model_runs")
            )).fetchall()
        assert len(rows) >= 1
        assert rows[-1][0] == "1.0.0"
        assert rows[-1][1] == 5000
        assert rows[-1][2] == "manual"


# ── Integration: real ML results through DB ────────────────────────────

class TestMLToDB:
    @pytest.mark.asyncio
    async def test_real_results_persist_and_retrieve(self, db):
        """Full cycle: generate real ML results, persist, query back."""
        gen = SyntheticBlockchainGenerator(seed=55)
        txs = []
        for _ in range(5):
            txs.extend(gen.next_batch(50))
        X, meta = extract_features(txs)
        det = AnomalyDetector(anomaly_threshold=0.65)
        det.fit(X)
        results = det.score_batch(X, meta, FEATURE_NAMES)

        async with get_session() as session:
            await bulk_upsert_transactions(session, results)

        async with get_session() as session:
            _, total = await get_recent_transactions(session, limit=500)
        assert total == len(results)

        anomaly_results = [r for r in results if r.is_anomaly]
        async with get_session() as session:
            records, anom_total = await get_recent_transactions(
                session, anomalies_only=True, limit=500
            )
        assert anom_total == len(anomaly_results)

        # Verify a random record by hash
        if results:
            target = results[0]
            async with get_session() as session:
                rec = await get_transaction_by_hash(session, target.tx_hash)
            assert rec is not None
            assert abs(rec.ensemble_risk_score - target.ensemble_risk_score) < 1e-4


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short", "--asyncio-mode=auto"])
