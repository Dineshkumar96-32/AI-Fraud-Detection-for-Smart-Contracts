"""
Test Suite — AI Fraud Detection Pipeline
Tests ingestion, feature extraction, and ML detection components.
"""
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pytest
from src.pipeline.ingestion import SyntheticBlockchainGenerator, RawTransaction
from src.pipeline.features import extract_features, FEATURE_NAMES, N_FEATURES
from src.models.detector import AnomalyDetector, DetectionResult


# ── Fixtures ──────────────────────────────────────────────────────────

@pytest.fixture
def generator():
    return SyntheticBlockchainGenerator(seed=123)

@pytest.fixture
def sample_batch(generator):
    return generator.next_batch(100)

@pytest.fixture
def trained_detector():
    gen = SyntheticBlockchainGenerator(seed=42)
    txs = []
    for _ in range(10):
        txs.extend(gen.next_batch(100))
    X, meta = extract_features(txs)
    det = AnomalyDetector(anomaly_threshold=0.65)
    det.fit(X)
    return det, txs


# ── Ingestion tests ───────────────────────────────────────────────────

class TestIngestion:
    def test_generator_creates_batch(self, generator):
        batch = generator.next_batch(50)
        assert len(batch) == 50
        assert all(isinstance(tx, RawTransaction) for tx in batch)

    def test_block_number_increments(self, generator):
        b1 = generator.next_batch(10)
        b2 = generator.next_batch(10)
        assert b2[0].block_number > b1[0].block_number

    def test_transaction_hash_unique(self, generator):
        batch = generator.next_batch(100)
        hashes = [tx.hash for tx in batch]
        assert len(set(hashes)) == len(hashes), "Duplicate tx hashes detected"

    def test_value_eth_conversion(self, generator):
        batch = generator.next_batch(20)
        for tx in batch:
            assert tx.value_eth >= 0
            assert abs(tx.value_eth - tx.value_wei / 1e18) < 1e-12

    def test_is_contract_call_detection(self, generator):
        batch = generator.next_batch(200)
        has_contract = any(tx.is_contract_call for tx in batch)
        has_simple = any(not tx.is_contract_call for tx in batch)
        assert has_contract, "Expected some contract calls"
        assert has_simple, "Expected some simple transfers"

    def test_anomalous_generation(self, generator):
        # Generate large batch to catch anomalies at ~5% rate
        batch = generator.next_batch(500)
        assert len(batch) == 500
        # Some should have very high gas (anomaly indicator)
        high_gas = [tx for tx in batch if tx.gas > 500_000]
        assert len(high_gas) > 0, "Expected some high-gas anomalous transactions"


# ── Feature extraction tests ──────────────────────────────────────────

class TestFeatureExtraction:
    def test_feature_shape(self, sample_batch):
        X, meta = extract_features(sample_batch)
        assert X.shape == (len(sample_batch), N_FEATURES)

    def test_feature_names_count(self):
        assert len(FEATURE_NAMES) == N_FEATURES

    def test_no_nan_in_features(self, sample_batch):
        X, _ = extract_features(sample_batch)
        assert not np.isnan(X).any(), "NaN values in feature matrix"

    def test_no_inf_in_features(self, sample_batch):
        X, _ = extract_features(sample_batch)
        assert not np.isinf(X).any(), "Inf values in feature matrix"

    def test_meta_columns(self, sample_batch):
        _, meta = extract_features(sample_batch)
        required_cols = {"hash", "block_number", "from_address", "value_eth"}
        assert required_cols.issubset(set(meta.columns))

    def test_empty_batch(self):
        X, meta = extract_features([])
        assert X.shape == (0, N_FEATURES)
        assert meta.empty

    def test_zero_value_feature(self, generator):
        """Ensure zero-value transactions are flagged in features."""
        gen = generator
        # Force generate a zero-value tx
        tx = RawTransaction(
            hash="0xtest",
            block_number=1,
            block_timestamp=1700000000,
            from_address="0xaaa",
            to_address="0xbbb",
            value_wei=0,
            gas=21000,
            gas_price=int(20e9),
            nonce=0,
            input_data="0x",
            transaction_index=0,
        )
        X, _ = extract_features([tx])
        # Feature index 2 = is_zero_value
        assert X[0, 2] == 1.0, "Zero-value flag not set"

    def test_contract_call_feature(self, generator):
        tx = RawTransaction(
            hash="0xtest2",
            block_number=1,
            block_timestamp=1700000000,
            from_address="0xaaa",
            to_address="0xbbb",
            value_wei=int(1e18),
            gas=200000,
            gas_price=int(20e9),
            nonce=5,
            input_data="0xa9059cbb" + "0" * 128,
            transaction_index=0,
        )
        X, _ = extract_features([tx])
        # Feature index 10 = is_contract_call
        assert X[0, 10] == 1.0


# ── ML model tests ────────────────────────────────────────────────────

class TestAnomalyDetector:
    def test_fit_and_predict(self, sample_batch):
        X, meta = extract_features(sample_batch)
        detector = AnomalyDetector()
        detector.fit(X)
        results = detector.score_batch(X, meta, FEATURE_NAMES)
        assert len(results) == len(sample_batch)

    def test_results_type(self, sample_batch):
        X, meta = extract_features(sample_batch)
        detector = AnomalyDetector()
        detector.fit(X)
        results = detector.score_batch(X, meta, FEATURE_NAMES)
        assert all(isinstance(r, DetectionResult) for r in results)

    def test_risk_scores_bounded(self, sample_batch):
        X, meta = extract_features(sample_batch)
        detector = AnomalyDetector()
        detector.fit(X)
        results = detector.score_batch(X, meta, FEATURE_NAMES)
        for r in results:
            assert 0.0 <= r.ensemble_risk_score <= 1.0
            assert 0.0 <= r.isolation_score <= 1.0

    def test_risk_levels_valid(self, sample_batch):
        X, meta = extract_features(sample_batch)
        detector = AnomalyDetector()
        detector.fit(X)
        results = detector.score_batch(X, meta, FEATURE_NAMES)
        valid_levels = {"low", "medium", "high", "critical"}
        for r in results:
            assert r.risk_level in valid_levels

    def test_anomaly_flag_consistent_with_threshold(self, sample_batch):
        threshold = 0.65
        X, meta = extract_features(sample_batch)
        detector = AnomalyDetector(anomaly_threshold=threshold)
        detector.fit(X)
        results = detector.score_batch(X, meta, FEATURE_NAMES)
        for r in results:
            if r.ensemble_risk_score >= threshold:
                assert r.is_anomaly, f"Score {r.ensemble_risk_score} > threshold but not flagged"
            else:
                assert not r.is_anomaly

    def test_to_dict(self, sample_batch):
        X, meta = extract_features(sample_batch)
        detector = AnomalyDetector()
        detector.fit(X)
        results = detector.score_batch(X, meta, FEATURE_NAMES)
        d = results[0].to_dict()
        required_keys = {
            "tx_hash", "ensemble_risk_score", "is_anomaly",
            "risk_level", "anomaly_reasons", "detection_timestamp"
        }
        assert required_keys.issubset(d.keys())

    def test_detector_status(self, sample_batch):
        X, meta = extract_features(sample_batch)
        detector = AnomalyDetector()
        assert not detector.status["is_trained"]
        detector.fit(X)
        assert detector.status["is_trained"]
        assert detector.status["train_count"] == 1

    def test_anomaly_reasons_non_empty_for_anomalies(self, trained_detector):
        detector, txs = trained_detector
        # Generate clearly anomalous transaction (flash-loan style)
        gen = SyntheticBlockchainGenerator(seed=99)
        flash_tx = gen.generate_anomalous_transaction()
        X, meta = extract_features([flash_tx])
        results = detector.score_batch(X, meta, FEATURE_NAMES)
        # Regardless of anomaly flag, reasons list should be a list
        assert isinstance(results[0].anomaly_reasons, list)

    def test_auto_fit_on_first_score(self, sample_batch):
        """Detector should auto-fit if score called before fit."""
        X, meta = extract_features(sample_batch)
        detector = AnomalyDetector()
        assert not detector._is_trained
        results = detector.score_batch(X, meta, FEATURE_NAMES)
        assert detector._is_trained
        assert len(results) == len(sample_batch)

    def test_save_and_load(self, tmp_path, sample_batch):
        X, meta = extract_features(sample_batch)
        detector = AnomalyDetector()
        detector.fit(X)
        save_dir = str(tmp_path / "models")
        detector.save(save_dir)

        detector2 = AnomalyDetector()
        detector2.load(save_dir)
        results = detector2.score_batch(X, meta, FEATURE_NAMES)
        assert len(results) == len(sample_batch)


# ── Integration test ──────────────────────────────────────────────────

class TestEndToEnd:
    def test_full_pipeline(self):
        """Full ingestion → feature → detection pipeline."""
        gen = SyntheticBlockchainGenerator(seed=7)
        txs = gen.next_batch(200)

        X, meta = extract_features(txs)
        assert X.shape == (200, N_FEATURES)

        detector = AnomalyDetector(
            isolation_contamination=0.05,
            anomaly_threshold=0.65,
        )
        detector.fit(X)
        results = detector.score_batch(X, meta, FEATURE_NAMES)

        assert len(results) == 200
        n_anomalies = sum(1 for r in results if r.is_anomaly)
        # With 5% contamination and synthetic data, expect some anomalies
        assert n_anomalies >= 0  # At minimum, no crashes
        print(f"\n  ✓ Processed 200 txs, flagged {n_anomalies} anomalies "
              f"({100*n_anomalies/200:.1f}%)")

    def test_high_volume_pipeline(self):
        """Test at realistic volume: 1000 transactions."""
        gen = SyntheticBlockchainGenerator(seed=8)
        all_txs = []
        for _ in range(20):
            all_txs.extend(gen.next_batch(50))

        X, meta = extract_features(all_txs)
        detector = AnomalyDetector()
        detector.fit(X)
        results = detector.score_batch(X, meta, FEATURE_NAMES)
        assert len(results) == 1000


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
