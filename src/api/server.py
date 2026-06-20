"""
REST API — AI Fraud Detection System v2
-----------------------------------------
Endpoints:
  GET  /                               Health check
  GET  /health                         Liveness probe
  GET  /api/v1/status                  Full pipeline + model status
  GET  /api/v1/transactions            Recent scored transactions (paginated)
  GET  /api/v1/transactions/{hash}     Single transaction lookup
  DELETE /api/v1/transactions          Purge transaction logs
  GET  /api/v1/anomalies               Recent flagged anomalies
  POST /api/v1/analyze                 On-demand transaction scoring  [auth]
  POST /api/v1/model/retrain           Manual model retrain           [auth]
  GET  /api/v1/model/features          Dynamic feature importance
  POST /api/v1/alerts/test             Test webhook connectivity      [auth]
  GET  /api/v1/metrics                 Prometheus-style counters
  GET  /api/v1/dashboard/summary       Dashboard aggregate stats
"""
import asyncio
import logging
from contextlib import asynccontextmanager
from typing import Optional, List

from fastapi import FastAPI, HTTPException, Query, Depends, Header, Body, Path
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from src.pipeline.orchestrator import get_pipeline, FraudDetectionPipeline
from src.db.connection import get_session, init_db, close_db
from src.db.repository import (
    get_transaction_by_hash as db_get_tx,
    get_recent_transactions as db_get_recent,
    get_anomaly_stats,
    purge_transactions,
    reset_all_transactions,
)
from config.settings import config

logger = logging.getLogger(__name__)

# ── Auth dependency ────────────────────────────────────────────────────

async def verify_api_key(x_api_key: Optional[str] = Header(None, alias="X-API-Key")):
    """
    Require X-API-Key header on protected write endpoints.
    If API_KEY is not configured (empty/None), auth is disabled (dev mode).
    """
    required = config.api.api_key
    if not required:
        return  # Auth disabled — dev mode
    if x_api_key != required:
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API key. Pass X-API-Key header.",
        )


# ── Pydantic models ────────────────────────────────────────────────────

class TransactionInput(BaseModel):
    hash: str = Field(default="0x0000000000000000000000000000000000000000000000000000000000000000")
    block_number: int = Field(default=0)
    from_address: str = Field(..., description="Sender address (0x...)")
    to_address: Optional[str] = Field(default=None)
    value_wei: int = Field(default=0, ge=0)
    gas: int = Field(default=21000, gt=0)
    gas_price: int = Field(default=20_000_000_000, gt=0)
    nonce: int = Field(default=0, ge=0)
    input_data: str = Field(default="0x")

    model_config = {"json_schema_extra": {"example": {
        "from_address": "0xd8dA6BF26964aF9D7eEd9e03E53415D37aA96045",
        "to_address": "0x7a250d5630b4cf539739df2c5dacb4c659f2488d",
        "value_wei": 50_000_000_000_000_000_000,
        "gas": 2_000_000, "gas_price": 500_000_000_000,
        "nonce": 1, "input_data": "0xa9059cbb",
    }}}


class AnalysisResponse(BaseModel):
    tx_hash: str
    block_number: int
    from_address: str
    to_address: Optional[str]
    value_eth: float
    gas_price_gwei: float
    isolation_score: float
    dbscan_label: int
    ensemble_risk_score: float
    is_anomaly: bool
    risk_level: str
    anomaly_reasons: List[str]
    detection_timestamp: str
    model_version: str


class PurgeRequest(BaseModel):
    older_than_days: Optional[int] = Field(
        default=None, ge=1,
        description="Only purge records older than N days. Omit to purge all."
    )
    keep_anomalies: bool = Field(
        default=True,
        description="If True, anomaly records are preserved regardless of age."
    )
    confirm: bool = Field(
        default=False,
        description="Must be True to execute the purge."
    )


# ── Lifespan ───────────────────────────────────────────────────────────

pipeline: Optional[FraudDetectionPipeline] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global pipeline
    pipeline = get_pipeline()
    task = asyncio.create_task(pipeline.run())
    logger.info("Pipeline background task started")
    yield
    pipeline.stop()
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass
    await close_db()
    logger.info("Pipeline and DB stopped")


# ── App ────────────────────────────────────────────────────────────────

app = FastAPI(
    title="AI Fraud Detection — Ethereum On-Chain Anomaly Detection",
    description=(
        "Real-time smart contract fraud detection using Isolation Forest + DBSCAN "
        "ensemble applied to live Ethereum blockchain data. "
        "Write endpoints require `X-API-Key` header when API_KEY is configured."
    ),
    version="2.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=config.api.cors_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _require_pipeline():
    if pipeline is None:
        raise HTTPException(503, "Pipeline not initialised")
    return pipeline


# ── Health ─────────────────────────────────────────────────────────────

@app.get("/", tags=["Health"])
async def root():
    return {"service": "AI Fraud Detection API", "version": "2.0.0", "docs": "/docs"}


@app.get("/health", tags=["Health"])
async def health():
    p = _require_pipeline()
    stats = p.get_stats()
    return {"status": "healthy", "pipeline_running": stats["pipeline"]["status"] == "running"}


# ── Pipeline status ────────────────────────────────────────────────────

@app.get("/api/v1/status", tags=["Pipeline"])
async def get_status():
    """Full pipeline, model, alert, and ingestion status."""
    p = _require_pipeline()
    return p.get_stats()


# ── Transactions ───────────────────────────────────────────────────────

@app.get("/api/v1/transactions", tags=["Data"])
async def get_transactions(
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
    anomalies_only: bool = Query(False),
    risk_level: Optional[str] = Query(None, description="Filter: low|medium|high|critical"),
    from_address: Optional[str] = Query(None),
    min_score: Optional[float] = Query(None, ge=0.0, le=1.0),
    source: str = Query("memory", description="'memory' (fast) or 'db' (persistent)"),
):
    """
    Retrieve recently scored transactions.
    Use source=db to query persistent storage with full filter support.
    """
    p = _require_pipeline()

    if source == "db":
        risk_levels = [risk_level] if risk_level else None
        async with get_session() as session:
            records, total = await db_get_recent(
                session,
                limit=limit, offset=offset,
                anomalies_only=anomalies_only,
                risk_levels=risk_levels,
                from_address=from_address,
                min_score=min_score,
            )
        import json
        return {
            "source": "db",
            "count": len(records),
            "total": total,
            "transactions": [
                {
                    "tx_hash": r.tx_hash,
                    "block_number": r.block_number,
                    "from_address": r.from_address,
                    "to_address": r.to_address,
                    "value_eth": r.value_eth,
                    "gas_price_gwei": r.gas_price_gwei,
                    "method_name": r.method_name,
                    "method_sig": r.method_sig,
                    "isolation_score": r.isolation_score,
                    "dbscan_label": r.dbscan_label,
                    "ensemble_risk_score": r.ensemble_risk_score,
                    "is_anomaly": r.is_anomaly,
                    "risk_level": r.risk_level,
                    "anomaly_reasons": json.loads(r.anomaly_reasons) if r.anomaly_reasons else [],
                    "alert_sent": r.alert_sent,
                    "detected_at": r.detected_at.isoformat() if r.detected_at else None,
                }
                for r in records
            ],
        }

    # Fast in-memory path
    if anomalies_only:
        results = p.get_recent_anomalies(limit=limit)
    else:
        results = p.get_recent_results(limit=limit)

    if risk_level:
        results = [r for r in results if r.risk_level == risk_level]
    if from_address:
        results = [r for r in results if r.from_address == from_address]
    if min_score is not None:
        results = [r for r in results if r.ensemble_risk_score >= min_score]

    return {"source": "memory", "count": len(results), "transactions": [r.to_dict() for r in results]}


@app.get("/api/v1/transactions/{tx_hash}", tags=["Data"])
async def get_transaction(
    tx_hash: str = Path(..., description="Full 0x-prefixed transaction hash"),
):
    """
    Look up a single transaction by its hash.
    Queries the persistent database (not in-memory store).
    """
    import json
    async with get_session() as session:
        record = await db_get_tx(session, tx_hash)

    if record is None:
        raise HTTPException(404, f"Transaction {tx_hash} not found in database")

    return {
        "tx_hash": record.tx_hash,
        "block_number": record.block_number,
        "from_address": record.from_address,
        "to_address": record.to_address,
        "value_eth": record.value_eth,
        "gas_price_gwei": record.gas_price_gwei,
        "gas_limit": record.gas_limit,
        "nonce": record.nonce,
        "input_data": record.input_data,
        "method_name": record.method_name,
        "method_sig": record.method_sig,
        "isolation_score": record.isolation_score,
        "dbscan_label": record.dbscan_label,
        "ensemble_risk_score": record.ensemble_risk_score,
        "is_anomaly": record.is_anomaly,
        "risk_level": record.risk_level,
        "anomaly_reasons": json.loads(record.anomaly_reasons) if record.anomaly_reasons else [],
        "alert_sent": record.alert_sent,
        "model_version": record.model_version,
        "detected_at": record.detected_at.isoformat() if record.detected_at else None,
    }


@app.delete("/api/v1/transactions", tags=["Maintenance"], dependencies=[Depends(verify_api_key)])
async def delete_transactions(body: PurgeRequest = Body(...)):
    """
    Purge transaction records from the database.
    Requires X-API-Key. confirm=true is mandatory to prevent accidents.
    """
    if not body.confirm:
        raise HTTPException(
            400,
            "Set confirm=true in the request body to execute the purge."
        )
    async with get_session() as session:
        if body.older_than_days is None and not body.keep_anomalies:
            # Full wipe
            count = await reset_all_transactions(session)
        else:
            count = await purge_transactions(
                session,
                older_than_days=body.older_than_days,
                keep_anomalies=body.keep_anomalies,
            )
    return {"deleted": count, "keep_anomalies": body.keep_anomalies, "older_than_days": body.older_than_days}


# ── Anomalies ──────────────────────────────────────────────────────────

@app.get("/api/v1/anomalies", tags=["Data"])
async def get_anomalies(limit: int = Query(50, ge=1, le=200)):
    """Recent flagged anomalies from in-memory store."""
    p = _require_pipeline()
    anomalies = p.get_recent_anomalies(limit=limit)
    return {"count": len(anomalies), "anomalies": [r.to_dict() for r in anomalies]}


# ── ML / Analyze ───────────────────────────────────────────────────────

@app.post("/api/v1/analyze", response_model=AnalysisResponse, tags=["ML"],
          dependencies=[Depends(verify_api_key)])
async def analyze_transaction(tx: TransactionInput):
    """
    Score a single transaction on-demand immediately.
    Requires X-API-Key when API_KEY is configured.
    """
    p = _require_pipeline()
    result = p.score_single(tx.model_dump())
    if result is None:
        raise HTTPException(500, "Failed to score transaction")
    return AnalysisResponse(**result.to_dict())


# ── Model management ───────────────────────────────────────────────────

@app.post("/api/v1/model/retrain", tags=["Model"], dependencies=[Depends(verify_api_key)])
async def retrain_model():
    """
    Trigger an immediate model retrain on the accumulated feature buffer.
    Does not wait for the hourly schedule.
    Requires X-API-Key.
    """
    p = _require_pipeline()
    result = await p.manual_retrain()
    if not result["success"]:
        raise HTTPException(400, result.get("reason", "Retrain failed"))
    return result


@app.get("/api/v1/model/features", tags=["Model"])
async def get_feature_importance():
    """
    Returns dynamic feature importance computed from the trained Isolation Forest.
    Replaces the hardcoded chart values in the dashboard.
    """
    p = _require_pipeline()
    return p.get_feature_importance()


# ── Alerts ─────────────────────────────────────────────────────────────

@app.post("/api/v1/alerts/test", tags=["Alerts"], dependencies=[Depends(verify_api_key)])
async def test_alerts():
    """
    Send a dummy critical-risk alert to all configured channels.
    Used to verify Discord/Telegram/Slack webhook connectivity.
    Requires X-API-Key.
    """
    from src.pipeline.alerts import get_alert_engine
    engine = get_alert_engine()
    channels = engine.configured_channels
    if not channels:
        return {
            "success": False,
            "message": "No alert channels configured. "
                       "Set DISCORD_WEBHOOK_URL, TELEGRAM_BOT_TOKEN+TELEGRAM_CHAT_ID, "
                       "or SLACK_WEBHOOK_URL in .env",
            "channels": [],
        }
    payloads = await engine.send_test_alert()
    return {
        "success": any(p.success for p in payloads),
        "channels_attempted": [p.channel for p in payloads],
        "results": [
            {"channel": p.channel, "success": p.success, "error": p.error}
            for p in payloads
        ],
    }


# ── Metrics & Dashboard ────────────────────────────────────────────────

@app.get("/api/v1/metrics", tags=["Monitoring"])
async def get_metrics():
    """Prometheus-compatible flat metric counters."""
    p = _require_pipeline()
    stats = p.get_stats()
    proc = stats["processing"]
    return {
        "fraud_detection_total_transactions": proc["total_transactions"],
        "fraud_detection_total_anomalies": proc["total_anomalies"],
        "fraud_detection_anomaly_rate": proc["anomaly_rate"],
        "fraud_detection_batches_processed": proc["batches_processed"],
        "fraud_detection_model_trained": stats["model"]["is_trained"],
        "fraud_detection_model_train_count": stats["model"]["train_count"],
        "fraud_detection_uptime_seconds": stats["pipeline"]["uptime_seconds"],
        "fraud_detection_alerts_sent": stats["alerts"]["total_sent"],
    }


@app.get("/api/v1/dashboard/summary", tags=["Dashboard"])
async def dashboard_summary():
    """Aggregated stats + DB-backed totals for the live dashboard."""
    p = _require_pipeline()
    recent = p.get_recent_results(limit=500)
    anomalies = p.get_recent_anomalies(limit=50)
    stats = p.get_stats()

    # DB aggregate stats
    db_stats = {}
    try:
        async with get_session() as session:
            db_stats = await get_anomaly_stats(session)
    except Exception as e:
        logger.warning(f"DB stats unavailable: {e}")

    risk_dist = {"low": 0, "medium": 0, "high": 0, "critical": 0}
    score_buckets = [0] * 10
    for r in recent:
        risk_dist[r.risk_level] += 1
        score_buckets[min(int(r.ensemble_risk_score * 10), 9)] += 1

    top_anomalies = sorted(
        [r.to_dict() for r in anomalies],
        key=lambda x: x["ensemble_risk_score"],
        reverse=True,
    )[:10]

    return {
        "stats": stats,
        "db_totals": db_stats,
        "risk_distribution": risk_dist,
        "score_histogram": {f"{i*10}-{(i+1)*10}%": score_buckets[i] for i in range(10)},
        "top_anomalies": top_anomalies,
        "recent_transactions_count": len(recent),
    }
