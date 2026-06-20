"""
Pipeline Orchestrator
-----------------------
Connects ingestion → feature extraction → ML inference → DB persistence → alerts.
Exposes a public API surface for the REST layer.
"""
import asyncio
import logging
import time
import numpy as np
from collections import deque
from typing import List, Dict, Optional
from datetime import datetime

from src.pipeline.ingestion import BlockchainIngester
from src.pipeline.features import extract_features, FEATURE_NAMES
from src.models.detector import AnomalyDetector, DetectionResult
from src.models.abi_decoder import get_decoder
from src.pipeline.alerts import get_alert_engine
from src.db.connection import get_session, init_db
from src.db.repository import (
    bulk_upsert_transactions,
    get_recent_transactions,
    get_transaction_by_hash,
    get_anomaly_stats,
    purge_transactions,
    reset_all_transactions,
    log_model_run,
)
from config.settings import config

logger = logging.getLogger(__name__)


class FraudDetectionPipeline:
    """End-to-end fraud detection pipeline."""

    def __init__(self):
        self._ingester = BlockchainIngester(
            rpc_url=config.blockchain.rpc_url,
            batch_size=config.pipeline.batch_size,
            interval=config.blockchain.ingestion_interval,
        )
        self._detector = AnomalyDetector(
            isolation_contamination=config.ml.isolation_contamination,
            isolation_n_estimators=config.ml.isolation_n_estimators,
            dbscan_eps=config.ml.dbscan_eps,
            dbscan_min_samples=config.ml.dbscan_min_samples,
            isolation_weight=config.ml.isolation_weight,
            dbscan_weight=config.ml.dbscan_weight,
            anomaly_threshold=config.ml.anomaly_threshold,
        )
        self._decoder = get_decoder()
        self._alert_engine = get_alert_engine()

        # In-memory rolling stores (fast API reads)
        self._recent_results: deque = deque(maxlen=5_000)
        self._anomalies: deque = deque(maxlen=1_000)
        self._feature_buffer: List[np.ndarray] = []

        # Stats
        self._total_processed = 0
        self._total_anomalies = 0
        self._batches_processed = 0
        self._started_at: Optional[float] = None
        self._last_retrain: float = time.time()
        self._running = False

    async def _process_batch(self, transactions) -> List[DetectionResult]:
        """Extract features → ML score → persist → alert."""
        if not transactions:
            return []

        X, meta_df = extract_features(transactions)
        if X.shape[0] == 0:
            return []

        results = self._detector.score_batch(X, meta_df, FEATURE_NAMES)

        # Build tx_meta for DB (nonce + input_data from raw txs)
        tx_meta: Dict = {}
        for tx in transactions:
            tx_meta[tx.hash] = {
                "input_data": tx.input_data,
                "gas_limit": tx.gas,
                "nonce": tx.nonce,
            }

        # ABI decode input data for anomalous txs (save API calls for normals)
        anomalous_results = [r for r in results if r.is_anomaly]
        for r in anomalous_results:
            raw_input = tx_meta.get(r.tx_hash, {}).get("input_data", "0x")
            if raw_input not in ("0x", "0x0", ""):
                decoded = await self._decoder.decode(raw_input)
                if not decoded.is_unknown:
                    tx_meta[r.tx_hash]["method_name"] = decoded.method_name
                    tx_meta[r.tx_hash]["method_sig"] = decoded.selector

        # Persist to database
        try:
            async with get_session() as session:
                await bulk_upsert_transactions(session, results, tx_meta)
        except Exception as e:
            logger.error(f"DB persistence error: {e}", exc_info=True)

        # Update in-memory stores
        for r in results:
            self._recent_results.append(r)
            if r.is_anomaly:
                self._anomalies.append(r)

        # Fire alerts for high-risk transactions
        alert_tasks = [
            self._alert_engine.send_alert(r)
            for r in results
            if r.risk_level in {"high", "critical"}
        ]
        if alert_tasks:
            await asyncio.gather(*alert_tasks, return_exceptions=True)

        # Accumulate features for retraining
        self._feature_buffer.append(X)
        self._total_processed += len(results)
        self._total_anomalies += sum(1 for r in results if r.is_anomaly)
        self._batches_processed += 1

        return results

    def _maybe_retrain(self):
        now = time.time()
        since_retrain = now - self._last_retrain
        if since_retrain < config.ml.retrain_interval:
            return
        if not self._feature_buffer:
            return
        X_all = np.vstack(self._feature_buffer)
        if X_all.shape[0] < config.ml.min_samples_for_retrain:
            return
        logger.info(f"Triggering scheduled retrain on {X_all.shape[0]} samples")
        self._detector.retrain(X_all)
        if X_all.shape[0] > 10_000:
            self._feature_buffer = [X_all[-5_000:]]
        self._last_retrain = now

    async def manual_retrain(self) -> Dict:
        """On-demand retrain triggered via POST /api/v1/model/retrain."""
        if not self._feature_buffer:
            return {"success": False, "reason": "No feature data accumulated yet"}
        X_all = np.vstack(self._feature_buffer)
        if X_all.shape[0] < 10:
            return {"success": False, "reason": f"Only {X_all.shape[0]} samples — need at least 10"}
        self._detector.retrain(X_all)
        self._last_retrain = time.time()
        anomaly_rate = self._total_anomalies / max(self._total_processed, 1)
        try:
            async with get_session() as session:
                await log_model_run(
                    session,
                    version=self._detector.model_version,
                    train_samples=X_all.shape[0],
                    anomaly_rate=anomaly_rate,
                    trigger="manual",
                )
        except Exception as e:
            logger.warning(f"Failed to log model run: {e}")
        return {
            "success": True,
            "train_samples": X_all.shape[0],
            "model_version": self._detector.model_version,
            "trigger": "manual",
        }

    def get_feature_importance(self) -> Dict:
        """
        Returns dynamic feature importance metrics from the trained Isolation Forest.
        Falls back to proxy weights if model not yet trained.
        """
        if not self._detector._is_trained:
            return {"source": "not_trained", "features": []}

        # Isolation Forest doesn't expose feature_importances_ directly,
        # but we can approximate via mean depth across estimators.
        try:
            forest = self._detector._isolation_forest
            importances = {}
            for i, estimator in enumerate(forest.estimators_):
                features_used = estimator.tree_.feature
                for feat_idx in features_used:
                    if feat_idx >= 0:  # -2 = leaf node
                        importances[feat_idx] = importances.get(feat_idx, 0) + 1

            total = sum(importances.values()) or 1
            result = []
            for idx, name in enumerate(FEATURE_NAMES):
                raw = importances.get(idx, 0)
                result.append({
                    "feature": name,
                    "importance": round(raw / total, 4),
                    "split_count": raw,
                })
            result.sort(key=lambda x: x["importance"], reverse=True)
            return {"source": "isolation_forest_splits", "features": result}
        except Exception as e:
            logger.warning(f"Feature importance calculation failed: {e}")
            return {"source": "error", "features": [], "error": str(e)}

    async def run(self):
        """Main pipeline loop."""
        # Initialize database on startup
        await init_db()

        self._running = True
        self._started_at = time.time()
        logger.info("🚀 Fraud detection pipeline started")

        for _ in range(3):
            batch = self._ingester.fetch_batch()
            await self._process_batch(batch)
            logger.info("Warm-up batch processed")

        async for transactions in self._ingester.stream():
            if not self._running:
                break
            try:
                results = await self._process_batch(transactions)
                self._maybe_retrain()
                n_anomalies = sum(1 for r in results if r.is_anomaly)
                if n_anomalies:
                    logger.warning(
                        f"⚠️  {n_anomalies}/{len(results)} anomalies "
                        f"| Block ~{results[0].block_number}"
                    )
            except Exception as e:
                logger.error(f"Pipeline error: {e}", exc_info=True)

    def stop(self):
        self._running = False

    # ── Public API surface ────────────────────────────────────────────

    def get_recent_results(self, limit: int = 100) -> List[DetectionResult]:
        return list(self._recent_results)[-limit:]

    def get_recent_anomalies(self, limit: int = 50) -> List[DetectionResult]:
        return list(self._anomalies)[-limit:]

    def get_stats(self) -> Dict:
        uptime = time.time() - self._started_at if self._started_at else 0
        return {
            "pipeline": {
                "status": "running" if self._running else "stopped",
                "uptime_seconds": round(uptime, 1),
                "started_at": (
                    datetime.fromtimestamp(self._started_at).isoformat()
                    if self._started_at else None
                ),
            },
            "ingestion": self._ingester.stats,
            "processing": {
                "total_transactions": self._total_processed,
                "total_anomalies": self._total_anomalies,
                "anomaly_rate": round(
                    self._total_anomalies / max(self._total_processed, 1), 4
                ),
                "batches_processed": self._batches_processed,
            },
            "model": self._detector.status,
            "alerts": self._alert_engine.stats,
            "abi_decoder": self._decoder.stats,
            "thresholds": {
                "anomaly_threshold": config.ml.anomaly_threshold,
                "isolation_contamination": config.ml.isolation_contamination,
            },
        }

    def score_single(self, transaction_data: dict) -> Optional[DetectionResult]:
        from src.pipeline.ingestion import RawTransaction
        try:
            tx = RawTransaction(
                hash=transaction_data.get("hash", "0x0"),
                block_number=transaction_data.get("block_number", 0),
                block_timestamp=transaction_data.get("block_timestamp", int(time.time())),
                from_address=transaction_data.get("from_address", "0x0"),
                to_address=transaction_data.get("to_address"),
                value_wei=int(transaction_data.get("value_wei", 0)),
                gas=int(transaction_data.get("gas", 21_000)),
                gas_price=int(transaction_data.get("gas_price", int(20e9))),
                nonce=int(transaction_data.get("nonce", 0)),
                input_data=transaction_data.get("input_data", "0x"),
                transaction_index=0,
            )
            X, meta_df = extract_features([tx])
            results = self._detector.score_batch(X, meta_df, FEATURE_NAMES)
            return results[0] if results else None
        except Exception as e:
            logger.error(f"Error scoring single transaction: {e}")
            return None


_pipeline: Optional[FraudDetectionPipeline] = None


def get_pipeline() -> FraudDetectionPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = FraudDetectionPipeline()
    return _pipeline
