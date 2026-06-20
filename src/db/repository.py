"""
Transaction Repository
-----------------------
All database read/write operations for TransactionRecord and ModelRunRecord.
Keeps SQL out of the API layer and pipeline — pure repository pattern.
"""
import json
import logging
from datetime import datetime, timezone
from typing import List, Optional, Dict, Any, Tuple

from sqlalchemy import select, delete, func, desc, and_, or_
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession

from src.db.models import TransactionRecord, ModelRunRecord
from src.models.detector import DetectionResult

logger = logging.getLogger(__name__)


# ── Write operations ───────────────────────────────────────────────────

async def upsert_transaction(
    session: AsyncSession,
    result: DetectionResult,
    input_data: str = "0x",
    gas_limit: int = 21000,
    nonce: int = 0,
    method_name: Optional[str] = None,
    method_sig: Optional[str] = None,
) -> TransactionRecord:
    """
    Insert or update a transaction detection result.
    Deduplication is on tx_hash — re-scoring is idempotent.
    """
    existing = await session.scalar(
        select(TransactionRecord).where(
            TransactionRecord.tx_hash == result.tx_hash
        )
    )

    reasons_json = json.dumps(result.anomaly_reasons)

    if existing:
        # Update scores but preserve on-chain fields
        existing.ensemble_risk_score = result.ensemble_risk_score
        existing.isolation_score = result.isolation_score
        existing.dbscan_label = result.dbscan_label
        existing.is_anomaly = result.is_anomaly
        existing.risk_level = result.risk_level
        existing.anomaly_reasons = reasons_json
        existing.model_version = result.model_version
        existing.method_name = method_name or existing.method_name
        existing.method_sig = method_sig or existing.method_sig
        record = existing
    else:
        record = TransactionRecord(
            tx_hash=result.tx_hash,
            block_number=result.block_number,
            from_address=result.from_address,
            to_address=result.to_address,
            value_eth=result.value_eth,
            gas_price_gwei=result.gas_price_gwei,
            gas_limit=gas_limit,
            nonce=nonce,
            input_data=input_data,
            method_name=method_name,
            method_sig=method_sig,
            isolation_score=result.isolation_score,
            dbscan_label=result.dbscan_label,
            ensemble_risk_score=result.ensemble_risk_score,
            is_anomaly=result.is_anomaly,
            risk_level=result.risk_level,
            anomaly_reasons=reasons_json,
            model_version=result.model_version,
        )
        session.add(record)

    return record


async def bulk_upsert_transactions(
    session: AsyncSession,
    results: List[DetectionResult],
    tx_meta: Optional[Dict[str, Dict]] = None,
) -> int:
    """
    Bulk insert/update a list of detection results.
    tx_meta maps tx_hash → {input_data, gas_limit, nonce, method_name, method_sig}.
    Returns count of newly inserted rows.
    """
    if not results:
        return 0

    meta = tx_meta or {}
    inserted = 0
    for result in results:
        m = meta.get(result.tx_hash, {})
        record = await upsert_transaction(
            session,
            result,
            input_data=m.get("input_data", "0x"),
            gas_limit=m.get("gas_limit", 21000),
            nonce=m.get("nonce", 0),
            method_name=m.get("method_name"),
            method_sig=m.get("method_sig"),
        )
        if record.id is None:
            inserted += 1

    logger.debug(f"Bulk upserted {len(results)} results ({inserted} new)")
    return inserted


async def log_model_run(
    session: AsyncSession,
    version: str,
    train_samples: int,
    anomaly_rate: float,
    trigger: str = "scheduled",
    notes: Optional[str] = None,
) -> ModelRunRecord:
    """Record a model train/retrain event in the audit log."""
    run = ModelRunRecord(
        model_version=version,
        train_samples=train_samples,
        anomaly_rate=anomaly_rate,
        trigger=trigger,
        notes=notes,
    )
    session.add(run)
    return run


# ── Read operations ────────────────────────────────────────────────────

async def get_transaction_by_hash(
    session: AsyncSession, tx_hash: str
) -> Optional[TransactionRecord]:
    """Fetch a single transaction by its hash."""
    return await session.scalar(
        select(TransactionRecord).where(TransactionRecord.tx_hash == tx_hash)
    )


async def get_recent_transactions(
    session: AsyncSession,
    limit: int = 100,
    offset: int = 0,
    anomalies_only: bool = False,
    risk_levels: Optional[List[str]] = None,
    from_address: Optional[str] = None,
    min_score: Optional[float] = None,
) -> Tuple[List[TransactionRecord], int]:
    """
    Paginated query for recent transactions with optional filters.
    Returns (records, total_count).
    """
    stmt = select(TransactionRecord)
    count_stmt = select(func.count()).select_from(TransactionRecord)

    filters = []
    if anomalies_only:
        filters.append(TransactionRecord.is_anomaly.is_(True))
    if risk_levels:
        filters.append(TransactionRecord.risk_level.in_(risk_levels))
    if from_address:
        filters.append(TransactionRecord.from_address == from_address)
    if min_score is not None:
        filters.append(TransactionRecord.ensemble_risk_score >= min_score)

    if filters:
        stmt = stmt.where(and_(*filters))
        count_stmt = count_stmt.where(and_(*filters))

    stmt = stmt.order_by(desc(TransactionRecord.detected_at)).limit(limit).offset(offset)

    records = list((await session.scalars(stmt)).all())
    total = await session.scalar(count_stmt)
    return records, (total or 0)


async def get_anomaly_stats(session: AsyncSession) -> Dict[str, Any]:
    """Aggregate statistics for the dashboard summary endpoint."""
    total = await session.scalar(select(func.count()).select_from(TransactionRecord))
    anomaly_count = await session.scalar(
        select(func.count()).select_from(TransactionRecord).where(
            TransactionRecord.is_anomaly.is_(True)
        )
    )
    avg_score = await session.scalar(
        select(func.avg(TransactionRecord.ensemble_risk_score)).select_from(TransactionRecord)
    )
    # Risk distribution
    risk_rows = (await session.execute(
        select(TransactionRecord.risk_level, func.count())
        .group_by(TransactionRecord.risk_level)
    )).all()
    risk_dist = {row[0]: row[1] for row in risk_rows}

    return {
        "total_transactions": total or 0,
        "total_anomalies": anomaly_count or 0,
        "anomaly_rate": round((anomaly_count or 0) / max(total or 1, 1), 4),
        "avg_risk_score": round(avg_score or 0.0, 4),
        "risk_distribution": {
            "low":      risk_dist.get("low", 0),
            "medium":   risk_dist.get("medium", 0),
            "high":     risk_dist.get("high", 0),
            "critical": risk_dist.get("critical", 0),
        },
    }


async def mark_alert_sent(
    session: AsyncSession, tx_hash: str
) -> bool:
    """Mark a transaction as having triggered an alert. Returns True if found."""
    record = await get_transaction_by_hash(session, tx_hash)
    if record:
        record.alert_sent = True
        return True
    return False


# ── Delete / maintenance ───────────────────────────────────────────────

async def purge_transactions(
    session: AsyncSession,
    older_than_days: Optional[int] = None,
    keep_anomalies: bool = True,
) -> int:
    """
    Delete transaction records.
    If older_than_days is set, only delete records older than that threshold.
    If keep_anomalies is True, anomaly records are preserved regardless.
    Returns count of deleted rows.
    """
    from datetime import timedelta

    stmt = delete(TransactionRecord)
    filters = []

    if older_than_days is not None:
        cutoff = datetime.now(timezone.utc) - timedelta(days=older_than_days)
        filters.append(TransactionRecord.detected_at < cutoff)
    if keep_anomalies:
        filters.append(TransactionRecord.is_anomaly.is_(False))

    if filters:
        stmt = stmt.where(and_(*filters))

    result = await session.execute(stmt)
    deleted = result.rowcount
    logger.info(f"Purged {deleted} transaction records from database")
    return deleted


async def reset_all_transactions(session: AsyncSession) -> int:
    """Hard delete ALL transactions. Used for maintenance/testing only."""
    result = await session.execute(delete(TransactionRecord))
    deleted = result.rowcount
    logger.warning(f"RESET: deleted all {deleted} transaction records")
    return deleted
