"""
ML Anomaly Detection Engine
-----------------------------
Implements an ensemble of:
  • Isolation Forest  — tree-based outlier detection (global anomalies)
  • DBSCAN            — density-based clustering (local anomaly detection)

The two scores are blended into a single 0–1 risk score per transaction.
Both models support online-style retraining as new data accumulates.
"""
import os
import time
import logging
import joblib
import numpy as np
from typing import List, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime

from sklearn.ensemble import IsolationForest
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


@dataclass
class DetectionResult:
    """Output of the anomaly detection engine for a single transaction."""
    tx_hash: str
    block_number: int
    from_address: str
    to_address: Optional[str]
    value_eth: float
    gas_price_gwei: float

    # ML Scores
    isolation_score: float      # Raw Isolation Forest anomaly score (0–1)
    dbscan_label: int           # -1 = outlier, ≥0 = cluster id
    ensemble_risk_score: float  # Blended final score (0–1)
    is_anomaly: bool            # Threshold decision

    # Explainability
    risk_level: str             # "low" | "medium" | "high" | "critical"
    anomaly_reasons: List[str]  # Human-readable flags

    # Meta
    detection_timestamp: str = field(
        default_factory=lambda: datetime.utcnow().isoformat()
    )
    model_version: str = "1.0.0"

    def to_dict(self) -> dict:
        return {
            "tx_hash": self.tx_hash,
            "block_number": self.block_number,
            "from_address": self.from_address,
            "to_address": self.to_address,
            "value_eth": round(self.value_eth, 6),
            "gas_price_gwei": round(self.gas_price_gwei, 4),
            "isolation_score": round(self.isolation_score, 4),
            "dbscan_label": self.dbscan_label,
            "ensemble_risk_score": round(self.ensemble_risk_score, 4),
            "is_anomaly": self.is_anomaly,
            "risk_level": self.risk_level,
            "anomaly_reasons": self.anomaly_reasons,
            "detection_timestamp": self.detection_timestamp,
            "model_version": self.model_version,
        }


def _risk_level(score: float) -> str:
    if score >= 0.85:
        return "critical"
    elif score >= 0.70:
        return "high"
    elif score >= 0.50:
        return "medium"
    return "low"


def _isolation_score_to_01(raw_score: float) -> float:
    """
    Convert Isolation Forest's raw score (typically -0.5 to 0.5,
    negative = more anomalous) to 0–1 where 1 = most anomalous.
    """
    # sklearn returns: negative_outlier_factor where more negative = more outlier
    # decision_function returns values: positive = normal, negative = anomaly
    # We flip and normalise to 0–1
    return float(np.clip(0.5 - raw_score, 0.0, 1.0))


def _generate_anomaly_reasons(
    features: np.ndarray,
    feature_names: List[str],
    isolation_score: float,
    dbscan_label: int,
    ensemble_score: float,
) -> List[str]:
    """Generate human-readable anomaly explanations."""
    reasons = []

    if isolation_score > 0.70:
        reasons.append(f"Isolation Forest flagged as statistical outlier (score={isolation_score:.2f})")

    if dbscan_label == -1:
        reasons.append("DBSCAN: transaction falls outside all density clusters")

    # Feature-level checks (indices match FEATURE_NAMES in features.py)
    if features[0] > 4.0:  # log_value_eth > 4 → value_eth > ~54 ETH
        reasons.append(f"Unusually high transaction value")

    if features[2] > 0.5:  # is_zero_value
        reasons.append("Zero-value transaction (potential spam)")

    if features[6] > 3.0:  # gas_price_z_score > 3σ
        reasons.append(f"Gas price is >3σ above batch mean (MEV/front-running indicator)")

    if features[4] > 8.0:  # log_gas_limit → gas > ~2.98M
        reasons.append("Extremely high gas limit (possible complex/malicious contract)")

    if features[9] > 0.5:  # is_high_nonce
        reasons.append("Very high nonce (address has sent thousands of transactions)")

    if features[13] > 7.5:  # high entropy input data
        reasons.append("High-entropy input data (potential obfuscated payload)")

    if features[16] > 0.5:  # high value + high gas simultaneously
        reasons.append("Both value and gas price are in top 10% (flash loan / whale activity)")

    if not reasons:
        if ensemble_score > 0.50:
            reasons.append("Mild multivariate anomaly detected by ensemble")

    return reasons


class AnomalyDetector:
    """
    Ensemble anomaly detector combining Isolation Forest and DBSCAN.
    Supports batch scoring and incremental retraining.
    """

    def __init__(
        self,
        isolation_contamination: float = 0.05,
        isolation_n_estimators: int = 200,
        isolation_random_state: int = 42,
        dbscan_eps: float = 0.5,
        dbscan_min_samples: int = 5,
        isolation_weight: float = 0.6,
        dbscan_weight: float = 0.4,
        anomaly_threshold: float = 0.65,
    ):
        self.isolation_weight = isolation_weight
        self.dbscan_weight = dbscan_weight
        self.anomaly_threshold = anomaly_threshold

        self._scaler = StandardScaler()
        self._isolation_forest = IsolationForest(
            n_estimators=isolation_n_estimators,
            contamination=isolation_contamination,
            random_state=isolation_random_state,
            n_jobs=-1,
        )
        self._dbscan = DBSCAN(
            eps=dbscan_eps,
            min_samples=dbscan_min_samples,
            metric="euclidean",
            n_jobs=-1,
        )

        self._is_trained = False
        self._train_count = 0
        self._last_trained: Optional[float] = None
        self._training_buffer: List[np.ndarray] = []
        self.model_version = "1.0.0"

    def _validate_features(self, X: np.ndarray) -> np.ndarray:
        """Replace NaN/Inf with 0 and ensure float32."""
        return np.nan_to_num(
            X.astype(np.float32), nan=0.0, posinf=10.0, neginf=-10.0
        )

    def fit(self, X: np.ndarray) -> "AnomalyDetector":
        """
        Train both models on a feature matrix.
        Called during initial warm-up and periodic retraining.
        """
        X = self._validate_features(X)
        if X.shape[0] < 10:
            logger.warning(f"Too few samples to train ({X.shape[0]}). Skipping.")
            return self

        logger.info(f"Training anomaly detector on {X.shape[0]} samples...")
        t0 = time.time()

        X_scaled = self._scaler.fit_transform(X)
        self._isolation_forest.fit(X_scaled)

        # DBSCAN fit (we only use it for scoring via predict later)
        self._dbscan.fit(X_scaled)

        self._is_trained = True
        self._train_count += 1
        self._last_trained = time.time()
        elapsed = time.time() - t0

        logger.info(
            f"Training complete in {elapsed:.2f}s "
            f"(run #{self._train_count}, samples={X.shape[0]})"
        )
        return self

    def score_batch(
        self,
        X: np.ndarray,
        meta_df,
        feature_names: List[str],
    ) -> List[DetectionResult]:
        """
        Score a batch of feature vectors and return DetectionResult per row.
        Auto-fits if not yet trained using the current batch as bootstrap data.
        """
        if not self._is_trained:
            logger.info("Model not trained. Bootstrapping on current batch...")
            self.fit(X)

        X = self._validate_features(X)
        X_scaled = self._scaler.transform(X)

        # ── Isolation Forest scoring ──────────────────────────────────
        if_raw = self._isolation_forest.decision_function(X_scaled)
        if_scores = np.array([_isolation_score_to_01(s) for s in if_raw])

        # ── DBSCAN scoring ────────────────────────────────────────────
        # DBSCAN doesn't have a predict_proba; we use label -1 = outlier
        db_labels = self._dbscan.fit_predict(X_scaled)
        # Convert to binary anomaly score: outlier (-1) → 1.0, cluster → 0.0
        db_scores = np.where(db_labels == -1, 1.0, 0.0).astype(float)

        # ── Ensemble blend ────────────────────────────────────────────
        ensemble_scores = (
            self.isolation_weight * if_scores
            + self.dbscan_weight * db_scores
        )
        ensemble_scores = np.clip(ensemble_scores, 0.0, 1.0)

        results = []
        for i in range(len(X)):
            row = meta_df.iloc[i]
            iso_score = float(if_scores[i])
            db_label = int(db_labels[i])
            ens_score = float(ensemble_scores[i])
            is_anomaly = ens_score >= self.anomaly_threshold

            reasons = _generate_anomaly_reasons(
                X[i], feature_names, iso_score, db_label, ens_score
            )

            results.append(DetectionResult(
                tx_hash=str(row.get("hash", f"0x{i:064x}")),
                block_number=int(row.get("block_number", 0)),
                from_address=str(row.get("from_address", "0x0")),
                to_address=str(row.get("to_address", "")) or None,
                value_eth=float(row.get("value_eth", 0.0)),
                gas_price_gwei=float(row.get("gas_price_gwei", 0.0)),
                isolation_score=iso_score,
                dbscan_label=db_label,
                ensemble_risk_score=ens_score,
                is_anomaly=is_anomaly,
                risk_level=_risk_level(ens_score),
                anomaly_reasons=reasons,
                model_version=self.model_version,
            ))

        n_flagged = sum(1 for r in results if r.is_anomaly)
        logger.info(
            f"Scored {len(results)} transactions: "
            f"{n_flagged} anomalies ({100*n_flagged/max(len(results),1):.1f}%)"
        )
        return results

    def retrain(self, X: np.ndarray) -> None:
        """Retrain models on accumulated data (call periodically)."""
        if X.shape[0] >= 100:
            self.fit(X)
        else:
            logger.warning(
                f"Skipping retrain: only {X.shape[0]} samples "
                f"(minimum 100 required)"
            )

    def save(self, directory: str) -> None:
        """Persist trained models to disk."""
        os.makedirs(directory, exist_ok=True)
        joblib.dump(self._scaler, os.path.join(directory, "scaler.joblib"))
        joblib.dump(self._isolation_forest, os.path.join(directory, "isolation_forest.joblib"))
        joblib.dump(self._dbscan, os.path.join(directory, "dbscan.joblib"))
        logger.info(f"Models saved to {directory}")

    def load(self, directory: str) -> None:
        """Load pre-trained models from disk."""
        self._scaler = joblib.load(os.path.join(directory, "scaler.joblib"))
        self._isolation_forest = joblib.load(os.path.join(directory, "isolation_forest.joblib"))
        self._dbscan = joblib.load(os.path.join(directory, "dbscan.joblib"))
        self._is_trained = True
        logger.info(f"Models loaded from {directory}")

    @property
    def status(self) -> dict:
        return {
            "is_trained": self._is_trained,
            "train_count": self._train_count,
            "last_trained": (
                datetime.fromtimestamp(self._last_trained).isoformat()
                if self._last_trained else None
            ),
            "anomaly_threshold": self.anomaly_threshold,
            "isolation_weight": self.isolation_weight,
            "dbscan_weight": self.dbscan_weight,
            "model_version": self.model_version,
        }
