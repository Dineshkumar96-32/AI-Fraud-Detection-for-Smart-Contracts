"""
tests/test_detector.py
------------------------
Unit tests for the ML anomaly detection engine:
  - Isolation Forest ensemble weight distributions
  - DBSCAN cluster assignment constraints
  - Score bounding and threshold behaviour
  - Ensemble blending arithmetic
  - Retrain lifecycle and model persistence
  - Edge cases: single sample, NaN/Inf, extreme values
"""
import os, sys, tempfile
import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.models.detector import (
    AnomalyDetector, DetectionResult,
    _risk_level, _isolation_score_to_01, _generate_anomaly_reasons,
)
from src.pipeline.ingestion import SyntheticBlockchainGenerator, RawTransaction
from src.pipeline.features import extract_features, FEATURE_NAMES, N_FEATURES


# ── Fixtures ───────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def normal_X():
    gen = SyntheticBlockchainGenerator(seed=1)
    txs = []
    for _ in range(20): txs.extend(gen.next_batch(50))
    X, _ = extract_features(txs)
    return X


@pytest.fixture(scope="module")
def trained_detector(normal_X):
    det = AnomalyDetector(
        isolation_contamination=0.05, isolation_n_estimators=100,
        dbscan_eps=0.5, dbscan_min_samples=5,
        isolation_weight=0.6, dbscan_weight=0.4, anomaly_threshold=0.65,
    )
    det.fit(normal_X)
    return det


@pytest.fixture(scope="module")
def scored_results(trained_detector):
    gen = SyntheticBlockchainGenerator(seed=2)
    txs = []
    for _ in range(10): txs.extend(gen.next_batch(50))
    X, meta = extract_features(txs)
    return trained_detector.score_batch(X, meta, FEATURE_NAMES), X


# ── Score helper tests ────────────────────────────────────────────────

class TestScoreHelpers:
    def test_isolation_to_01_normal(self):
        assert 0.0 <= _isolation_score_to_01(0.1) <= 0.5

    def test_isolation_to_01_anomaly(self):
        assert _isolation_score_to_01(-0.4) >= 0.7

    def test_isolation_clipped_upper(self):
        assert _isolation_score_to_01(-999) == 1.0

    def test_isolation_clipped_lower(self):
        assert _isolation_score_to_01(999) == 0.0

    @pytest.mark.parametrize("score,expected", [
        (0.0, "low"), (0.49, "low"),
        (0.50, "medium"), (0.69, "medium"),
        (0.70, "high"), (0.84, "high"),
        (0.85, "critical"), (1.0, "critical"),
    ])
    def test_risk_level_mapping(self, score, expected):
        assert _risk_level(score) == expected

    def test_risk_level_boundary_699_is_medium(self):
        assert _risk_level(0.699) == "medium"

    def test_risk_level_boundary_700_is_high(self):
        assert _risk_level(0.700) == "high"

    def test_risk_level_boundary_849_is_high(self):
        assert _risk_level(0.849) == "high"

    def test_risk_level_boundary_850_is_critical(self):
        assert _risk_level(0.850) == "critical"


# ── Isolation Forest weights ──────────────────────────────────────────

class TestIsolationForestWeights:
    def test_default_weights_sum_to_one(self):
        det = AnomalyDetector(isolation_weight=0.6, dbscan_weight=0.4)
        assert abs(det.isolation_weight + det.dbscan_weight - 1.0) < 1e-9

    def test_custom_weights_preserved(self):
        det = AnomalyDetector(isolation_weight=0.7, dbscan_weight=0.3)
        assert det.isolation_weight == 0.7
        assert det.dbscan_weight == 0.3

    def test_ensemble_blend_arithmetic(self, trained_detector):
        """Verify ensemble = clip(0.6*IF + 0.4*DBSCAN, 0, 1) for each row."""
        gen = SyntheticBlockchainGenerator(seed=77)
        txs = gen.next_batch(50)
        X, meta = extract_features(txs)
        X_clean = np.nan_to_num(X.astype(np.float32), nan=0.0)
        X_scaled = trained_detector._scaler.transform(X_clean)

        raw_if = trained_detector._isolation_forest.decision_function(X_scaled)
        if_scores = np.array([_isolation_score_to_01(s) for s in raw_if])
        db_labels = trained_detector._dbscan.fit_predict(X_scaled)
        db_scores = np.where(db_labels == -1, 1.0, 0.0).astype(float)
        expected = np.clip(0.6 * if_scores + 0.4 * db_scores, 0.0, 1.0)

        results = trained_detector.score_batch(X, meta, FEATURE_NAMES)
        for i, r in enumerate(results):
            assert abs(r.ensemble_risk_score - expected[i]) < 1e-4, (
                f"Row {i}: expected {expected[i]:.4f}, got {r.ensemble_risk_score:.4f}"
            )

    def test_n_estimators_respected(self):
        det = AnomalyDetector(isolation_n_estimators=50)
        gen = SyntheticBlockchainGenerator(seed=3)
        txs = gen.next_batch(100)
        X, _ = extract_features(txs)
        det.fit(X)
        assert len(det._isolation_forest.estimators_) == 50

    def test_higher_contamination_more_anomalies(self):
        gen = SyntheticBlockchainGenerator(seed=4)
        txs = []
        for _ in range(10): txs.extend(gen.next_batch(50))
        X, meta = extract_features(txs)
        det_low = AnomalyDetector(isolation_contamination=0.02, anomaly_threshold=0.65)
        det_high = AnomalyDetector(isolation_contamination=0.20, anomaly_threshold=0.65)
        det_low.fit(X); det_high.fit(X)
        n_low = sum(1 for r in det_low.score_batch(X, meta, FEATURE_NAMES) if r.is_anomaly)
        n_high = sum(1 for r in det_high.score_batch(X, meta, FEATURE_NAMES) if r.is_anomaly)
        assert n_high >= n_low


# ── DBSCAN cluster assignment ─────────────────────────────────────────

class TestDBSCANClusters:
    def test_outlier_label_minus_one(self, scored_results):
        """DBSCAN label -1 → DB contributes 1.0 → ensemble ≥ 0.4."""
        results, _ = scored_results
        for r in results:
            if r.dbscan_label == -1:
                assert r.ensemble_risk_score >= 0.4 - 1e-6

    def test_cluster_member_label_non_negative(self, scored_results):
        results, _ = scored_results
        cluster_members = [r for r in results if r.dbscan_label >= 0]
        assert len(cluster_members) > 0

    def test_dbscan_label_is_int(self, scored_results):
        results, _ = scored_results
        for r in results:
            assert isinstance(r.dbscan_label, int)

    def test_tighter_eps_more_outliers(self):
        gen = SyntheticBlockchainGenerator(seed=5)
        txs = []
        for _ in range(10): txs.extend(gen.next_batch(50))
        X, meta = extract_features(txs)
        det_tight = AnomalyDetector(dbscan_eps=0.1, dbscan_min_samples=5)
        det_loose = AnomalyDetector(dbscan_eps=2.0, dbscan_min_samples=5)
        det_tight.fit(X); det_loose.fit(X)
        o_tight = sum(1 for r in det_tight.score_batch(X, meta, FEATURE_NAMES) if r.dbscan_label == -1)
        o_loose = sum(1 for r in det_loose.score_batch(X, meta, FEATURE_NAMES) if r.dbscan_label == -1)
        assert o_tight >= o_loose

    def test_higher_min_samples_more_noise(self):
        gen = SyntheticBlockchainGenerator(seed=6)
        txs = []
        for _ in range(5): txs.extend(gen.next_batch(50))
        X, meta = extract_features(txs)
        det_low = AnomalyDetector(dbscan_eps=0.5, dbscan_min_samples=2)
        det_high = AnomalyDetector(dbscan_eps=0.5, dbscan_min_samples=20)
        det_low.fit(X); det_high.fit(X)
        o_low = sum(1 for r in det_low.score_batch(X, meta, FEATURE_NAMES) if r.dbscan_label == -1)
        o_high = sum(1 for r in det_high.score_batch(X, meta, FEATURE_NAMES) if r.dbscan_label == -1)
        assert o_high >= o_low


# ── Score bounds and thresholds ───────────────────────────────────────

class TestScoreBoundsAndThresholds:
    def test_all_scores_in_0_1(self, scored_results):
        results, _ = scored_results
        for r in results:
            assert 0.0 <= r.ensemble_risk_score <= 1.0
            assert 0.0 <= r.isolation_score <= 1.0

    def test_anomaly_flag_consistent_with_threshold(self, trained_detector, normal_X):
        gen = SyntheticBlockchainGenerator(seed=7)
        txs = gen.next_batch(100)
        X, meta = extract_features(txs)
        threshold = trained_detector.anomaly_threshold
        for r in trained_detector.score_batch(X, meta, FEATURE_NAMES):
            if r.ensemble_risk_score >= threshold:
                assert r.is_anomaly
            else:
                assert not r.is_anomaly

    def test_lower_threshold_more_flags(self):
        gen = SyntheticBlockchainGenerator(seed=8)
        txs = []
        for _ in range(10): txs.extend(gen.next_batch(50))
        X, meta = extract_features(txs)
        det_strict = AnomalyDetector(anomaly_threshold=0.90)
        det_lenient = AnomalyDetector(anomaly_threshold=0.30)
        det_strict.fit(X); det_lenient.fit(X)
        strict = sum(1 for r in det_strict.score_batch(X, meta, FEATURE_NAMES) if r.is_anomaly)
        lenient = sum(1 for r in det_lenient.score_batch(X, meta, FEATURE_NAMES) if r.is_anomaly)
        assert lenient >= strict

    def test_nan_inf_extreme_handled(self, trained_detector):
        X_bad = np.array([
            [np.inf, -np.inf, np.nan, 0.0, 1e30] + [0.0] * 12,
            [0.0] * N_FEATURES,
            [1e-15] * N_FEATURES,
        ], dtype=np.float32)
        gen = SyntheticBlockchainGenerator(seed=0)
        _, meta = extract_features(gen.next_batch(3))
        results = trained_detector.score_batch(X_bad, meta, FEATURE_NAMES)
        assert len(results) == 3
        for r in results:
            assert 0.0 <= r.ensemble_risk_score <= 1.0

    def test_all_zero_features(self, trained_detector):
        X = np.zeros((5, N_FEATURES), dtype=np.float32)
        _, meta = extract_features(SyntheticBlockchainGenerator(seed=0).next_batch(5))
        results = trained_detector.score_batch(X, meta, FEATURE_NAMES)
        assert len(results) == 5

    def test_single_sample_scoring(self, trained_detector):
        txs = SyntheticBlockchainGenerator(seed=0).next_batch(1)
        X, meta = extract_features(txs)
        results = trained_detector.score_batch(X, meta, FEATURE_NAMES)
        assert len(results) == 1
        assert isinstance(results[0].is_anomaly, bool)


# ── Anomaly reasons ────────────────────────────────────────────────────

class TestAnomalyReasons:
    def test_reasons_always_list(self, scored_results):
        results, _ = scored_results
        for r in results: assert isinstance(r.anomaly_reasons, list)

    def test_generate_reasons_zero_value(self):
        features = np.zeros(N_FEATURES, dtype=np.float32)
        features[2] = 1.0   # is_zero_value
        features[6] = 4.0   # gas_price_z_score > 3σ
        features[9] = 1.0   # is_high_nonce
        reasons = _generate_anomaly_reasons(features, FEATURE_NAMES, 0.8, -1, 0.85)
        assert any("zero" in r.lower() for r in reasons)
        assert any("gas" in r.lower() for r in reasons)
        assert any("nonce" in r.lower() for r in reasons)
        assert any("dbscan" in r.lower() for r in reasons)
        assert any("isolation" in r.lower() for r in reasons)

    def test_generate_reasons_high_value(self):
        features = np.zeros(N_FEATURES, dtype=np.float32)
        features[0] = 5.0   # log_value_eth > 4 → very high value
        reasons = _generate_anomaly_reasons(features, FEATURE_NAMES, 0.5, 0, 0.4)
        assert any("value" in r.lower() for r in reasons)

    def test_generate_reasons_high_entropy(self):
        features = np.zeros(N_FEATURES, dtype=np.float32)
        features[13] = 8.0  # input_data_entropy > 7.5
        reasons = _generate_anomaly_reasons(features, FEATURE_NAMES, 0.4, 0, 0.3)
        assert any("entropy" in r.lower() or "input" in r.lower() for r in reasons)

    def test_generate_reasons_extreme_gas(self):
        features = np.zeros(N_FEATURES, dtype=np.float32)
        features[4] = 9.0   # log_gas_limit → gas > 8k
        reasons = _generate_anomaly_reasons(features, FEATURE_NAMES, 0.3, 0, 0.25)
        assert any("gas" in r.lower() for r in reasons)


# ── Model lifecycle ────────────────────────────────────────────────────

class TestModelLifecycle:
    def test_auto_fit_on_first_score(self):
        det = AnomalyDetector()
        assert not det._is_trained
        txs = SyntheticBlockchainGenerator(seed=9).next_batch(50)
        X, meta = extract_features(txs)
        results = det.score_batch(X, meta, FEATURE_NAMES)
        assert det._is_trained
        assert len(results) == 50

    def test_train_count_increments(self, normal_X):
        det = AnomalyDetector()
        det.fit(normal_X)
        assert det._train_count == 1
        det.fit(normal_X)
        assert det._train_count == 2

    def test_last_trained_set_after_fit(self, normal_X):
        det = AnomalyDetector()
        assert det._last_trained is None
        det.fit(normal_X)
        assert det._last_trained is not None

    def test_status_dict_structure(self, trained_detector):
        s = trained_detector.status
        for key in ("is_trained","train_count","last_trained","anomaly_threshold",
                    "isolation_weight","dbscan_weight","model_version"):
            assert key in s
        assert s["is_trained"] is True

    def test_save_and_load_roundtrip(self, trained_detector):
        gen = SyntheticBlockchainGenerator(seed=11)
        txs = gen.next_batch(50)
        X, meta = extract_features(txs)
        orig = trained_detector.score_batch(X, meta, FEATURE_NAMES)
        with tempfile.TemporaryDirectory() as tmpdir:
            trained_detector.save(tmpdir)
            det2 = AnomalyDetector()
            det2.load(tmpdir)
            reloaded = det2.score_batch(X, meta, FEATURE_NAMES)
        for o, r in zip(orig, reloaded):
            assert abs(o.ensemble_risk_score - r.ensemble_risk_score) < 1e-4

    def test_retrain_skipped_insufficient_data(self, normal_X):
        det = AnomalyDetector()
        det.fit(normal_X)
        old_count = det._train_count
        det.retrain(normal_X[:5])  # < 100 — should skip
        assert det._train_count == old_count

    def test_fit_too_few_samples_no_crash(self):
        det = AnomalyDetector()
        tiny_X = np.random.rand(3, N_FEATURES).astype(np.float32)
        det.fit(tiny_X)  # Logs warning, doesn't crash
        assert not det._is_trained

    def test_to_dict_keys(self, scored_results):
        results, _ = scored_results
        d = results[0].to_dict()
        required = {"tx_hash","block_number","from_address","to_address",
                    "value_eth","gas_price_gwei","isolation_score","dbscan_label",
                    "ensemble_risk_score","is_anomaly","risk_level",
                    "anomaly_reasons","detection_timestamp","model_version"}
        assert required.issubset(d.keys())
        assert isinstance(d["anomaly_reasons"], list)
        assert isinstance(d["is_anomaly"], bool)


# ── Anomaly detection rate ────────────────────────────────────────────

class TestAnomalyDetectionRate:
    def test_rate_reasonable_on_synthetic(self):
        gen = SyntheticBlockchainGenerator(seed=12)
        txs = []
        for _ in range(20): txs.extend(gen.next_batch(50))
        X, meta = extract_features(txs)
        det = AnomalyDetector(isolation_contamination=0.05, anomaly_threshold=0.65)
        det.fit(X)
        results = det.score_batch(X, meta, FEATURE_NAMES)
        rate = sum(1 for r in results if r.is_anomaly) / len(results)
        assert 0.0 <= rate <= 0.30, f"Anomaly rate {rate:.2%} out of expected range"

    def test_low_risk_dominates_normal_data(self):
        gen = SyntheticBlockchainGenerator(seed=13)
        txs = []
        for _ in range(10): txs.extend(gen.next_batch(50))
        X, meta = extract_features(txs)
        det = AnomalyDetector()
        det.fit(X)
        results = det.score_batch(X, meta, FEATURE_NAMES)
        n_low = sum(1 for r in results if r.risk_level == "low")
        assert n_low > len(results) * 0.4


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
