"""
Database ORM Models
--------------------
SQLAlchemy declarative models for persisting transaction detection results.
Supports SQLite (dev/default) and PostgreSQL (production) via DATABASE_URL.
"""
from datetime import datetime, timezone
from sqlalchemy import (
    Column, String, Integer, Float, Boolean, Text,
    DateTime, Index, UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase


class Base(DeclarativeBase):
    pass


class TransactionRecord(Base):
    """
    Persisted detection result for a single on-chain transaction.
    Deduplicated on tx_hash — re-scoring the same hash is idempotent.
    """
    __tablename__ = "transactions"

    id = Column(Integer, primary_key=True, autoincrement=True)

    # On-chain identity
    tx_hash        = Column(String(66), nullable=False, unique=True, index=True)
    block_number   = Column(Integer, nullable=False, index=True)
    from_address   = Column(String(42), nullable=False, index=True)
    to_address     = Column(String(42), nullable=True)

    # Value
    value_eth      = Column(Float, nullable=False, default=0.0)
    gas_price_gwei = Column(Float, nullable=False, default=0.0)
    gas_limit      = Column(Integer, nullable=False, default=21000)
    nonce          = Column(Integer, nullable=False, default=0)
    input_data     = Column(Text, nullable=True, default="0x")

    # ABI decoder enrichment (may be null before decoding)
    method_name    = Column(String(128), nullable=True)
    method_sig     = Column(String(10),  nullable=True)

    # ML scores
    isolation_score      = Column(Float, nullable=False, default=0.0)
    dbscan_label         = Column(Integer, nullable=False, default=0)
    ensemble_risk_score  = Column(Float, nullable=False, default=0.0)
    is_anomaly           = Column(Boolean, nullable=False, default=False)
    risk_level           = Column(String(16), nullable=False, default="low")
    anomaly_reasons      = Column(Text, nullable=True)  # JSON array stored as text

    # Meta
    model_version        = Column(String(32), nullable=False, default="1.0.0")
    detected_at          = Column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
        index=True,
    )
    alert_sent           = Column(Boolean, nullable=False, default=False)

    __table_args__ = (
        # Composite index for time-range + risk queries
        Index("ix_tx_detected_risk", "detected_at", "risk_level"),
        Index("ix_tx_block_anomaly", "block_number", "is_anomaly"),
        Index("ix_tx_from_anomaly", "from_address", "is_anomaly"),
    )

    def __repr__(self) -> str:
        return (
            f"<TransactionRecord hash={self.tx_hash[:12]}... "
            f"risk={self.risk_level} score={self.ensemble_risk_score:.3f}>"
        )


class ModelRunRecord(Base):
    """
    Audit trail for every model train/retrain event.
    """
    __tablename__ = "model_runs"

    id              = Column(Integer, primary_key=True, autoincrement=True)
    model_version   = Column(String(32), nullable=False)
    train_samples   = Column(Integer, nullable=False)
    anomaly_rate    = Column(Float, nullable=True)
    trained_at      = Column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )
    trigger         = Column(String(32), nullable=False, default="scheduled")
    notes           = Column(Text, nullable=True)

    def __repr__(self) -> str:
        return (
            f"<ModelRunRecord version={self.model_version} "
            f"samples={self.train_samples} trigger={self.trigger}>"
        )
