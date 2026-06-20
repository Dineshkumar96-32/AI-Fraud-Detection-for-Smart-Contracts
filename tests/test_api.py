"""
tests/test_api.py
-------------------
FastAPI endpoint integration tests using httpx AsyncClient.
Tests all routes including auth, CORS, filtering, and error handling.
"""
import asyncio
import json
import os
import sys
import pytest
import pytest_asyncio
from unittest.mock import AsyncMock, MagicMock, patch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

os.environ["DATABASE_URL"] = "sqlite+aiosqlite:///:memory:"
os.environ["API_KEY"] = "test-secret-key-123"

from httpx import AsyncClient, ASGITransport
from src.models.detector import DetectionResult
from config.settings import config


# ── Mock result factory ────────────────────────────────────────────────

def _mock_result(
    tx_hash="0xabc123", risk_level="low", score=0.3, is_anomaly=False,
) -> DetectionResult:
    return DetectionResult(
        tx_hash=tx_hash, block_number=18_500_000,
        from_address="0xsender0000000000000000000000000000000001",
        to_address="0xrecipient00000000000000000000000000000001",
        value_eth=1.0, gas_price_gwei=20.0,
        isolation_score=score, dbscan_label=-1 if is_anomaly else 0,
        ensemble_risk_score=score, is_anomaly=is_anomaly,
        risk_level=risk_level,
        anomaly_reasons=["Gas anomaly"] if is_anomaly else [],
        model_version="1.0.0",
    )


def _make_mock_pipeline(results=None, anomalies=None):
    results = results or [_mock_result()]
    anomalies = anomalies or []
    mock = MagicMock()
    mock.get_recent_results.return_value = results
    mock.get_recent_anomalies.return_value = anomalies
    mock.score_single.return_value = _mock_result(
        "0xscored", "high", 0.8, True
    )
    mock.get_stats.return_value = {
        "pipeline": {"status": "running", "uptime_seconds": 120.0, "started_at": "2025-01-01T00:00:00"},
        "ingestion": {"mode": "synthetic", "total_ingested": 500, "last_block": 18500001, "rpc_url": None},
        "processing": {"total_transactions": 500, "total_anomalies": 25, "anomaly_rate": 0.05, "batches_processed": 10},
        "model": {"is_trained": True, "train_count": 1, "last_trained": "2025-01-01T00:00:00",
                  "anomaly_threshold": 0.65, "isolation_weight": 0.6, "dbscan_weight": 0.4, "model_version": "1.0.0"},
        "alerts": {"total_sent": 0, "discord": 0, "telegram": 0, "slack": 0,
                   "suppressed_cooldown": 0, "suppressed_rate_limit": 0, "failed": 0, "configured_channels": []},
        "abi_decoder": {"local_hits": 0, "api_hits": 0, "misses": 0, "errors": 0, "cache_size": 50},
        "thresholds": {"anomaly_threshold": 0.65, "isolation_contamination": 0.05},
    }
    mock.manual_retrain = AsyncMock(return_value={
        "success": True, "train_samples": 1000, "model_version": "1.0.0", "trigger": "manual"
    })
    mock.get_feature_importance.return_value = {
        "source": "isolation_forest_splits",
        "features": [
            {"feature": "gas_price_z_score", "importance": 0.18, "split_count": 3600},
            {"feature": "log_gas_limit", "importance": 0.15, "split_count": 3000},
        ],
    }
    return mock


# ── Client fixture ─────────────────────────────────────────────────────

@pytest_asyncio.fixture
async def client():
    from src.api import server as server_module

    mock_pipeline = _make_mock_pipeline(
        results=[
            _mock_result("0xaaa", score=0.2),
            _mock_result("0xbbb", "medium", 0.55),
            _mock_result("0xccc", "high", 0.8, True),
        ],
        anomalies=[_mock_result("0xccc", "high", 0.8, True)],
    )

    with patch.object(server_module, "pipeline", mock_pipeline), \
         patch.object(server_module, "get_anomaly_stats", AsyncMock(return_value={
             "total_transactions": 500, "total_anomalies": 25,
             "anomaly_rate": 0.05, "avg_risk_score": 0.29,
             "risk_distribution": {"low": 400, "medium": 75, "high": 24, "critical": 1},
         })):
        transport = ASGITransport(app=server_module.app)
        async with AsyncClient(transport=transport, base_url="http://test") as ac:
            yield ac, mock_pipeline


VALID_TX = {
    "from_address": "0xd8dA6BF26964aF9D7eEd9e03E53415D37aA96045",
    "to_address": "0x7a250d5630b4cf539739df2c5dacb4c659f2488d",
    "value_wei": 50_000_000_000_000_000_000,
    "gas": 2_000_000, "gas_price": 500_000_000_000, "nonce": 1,
    "input_data": "0xa9059cbb",
}
AUTH = {"X-API-Key": "test-secret-key-123"}


# ── Health ─────────────────────────────────────────────────────────────

class TestHealthEndpoints:
    @pytest.mark.asyncio
    async def test_root(self, client):
        ac, _ = client
        resp = await ac.get("/")
        assert resp.status_code == 200
        data = resp.json()
        assert data["service"] == "AI Fraud Detection API"
        assert "docs" in data

    @pytest.mark.asyncio
    async def test_health_running(self, client):
        ac, _ = client
        resp = await ac.get("/health")
        assert resp.status_code == 200
        assert resp.json()["pipeline_running"] is True

    @pytest.mark.asyncio
    async def test_docs_accessible(self, client):
        ac, _ = client
        resp = await ac.get("/docs")
        assert resp.status_code == 200


# ── Status ─────────────────────────────────────────────────────────────

class TestStatusEndpoint:
    @pytest.mark.asyncio
    async def test_status_structure(self, client):
        ac, mock = client
        resp = await ac.get("/api/v1/status")
        assert resp.status_code == 200
        data = resp.json()
        for key in ("pipeline", "processing", "model", "alerts", "abi_decoder"):
            assert key in data, f"Missing key: {key}"
        mock.get_stats.assert_called()

    @pytest.mark.asyncio
    async def test_status_values(self, client):
        ac, _ = client
        data = (await ac.get("/api/v1/status")).json()
        assert data["pipeline"]["status"] == "running"
        assert data["processing"]["total_transactions"] == 500
        assert data["model"]["is_trained"] is True


# ── Transactions ───────────────────────────────────────────────────────

class TestTransactionsEndpoint:
    @pytest.mark.asyncio
    async def test_default_returns_memory_results(self, client):
        ac, mock = client
        resp = await ac.get("/api/v1/transactions")
        assert resp.status_code == 200
        data = resp.json()
        assert data["source"] == "memory"
        assert "transactions" in data
        mock.get_recent_results.assert_called()

    @pytest.mark.asyncio
    async def test_anomalies_only_flag(self, client):
        ac, mock = client
        await ac.get("/api/v1/transactions?anomalies_only=true")
        mock.get_recent_anomalies.assert_called()

    @pytest.mark.asyncio
    async def test_risk_level_filter(self, client):
        ac, _ = client
        resp = await ac.get("/api/v1/transactions?risk_level=high")
        assert resp.status_code == 200
        for tx in resp.json()["transactions"]:
            assert tx["risk_level"] == "high"

    @pytest.mark.asyncio
    async def test_min_score_filter(self, client):
        ac, _ = client
        resp = await ac.get("/api/v1/transactions?min_score=0.7")
        assert resp.status_code == 200
        for tx in resp.json()["transactions"]:
            assert tx["ensemble_risk_score"] >= 0.7

    @pytest.mark.asyncio
    async def test_limit_too_large_rejected(self, client):
        ac, _ = client
        resp = await ac.get("/api/v1/transactions?limit=9999")
        assert resp.status_code == 422

    @pytest.mark.asyncio
    async def test_single_tx_not_found(self, client):
        ac, _ = client
        from src.api import server as server_module
        with patch.object(server_module, "db_get_tx", AsyncMock(return_value=None)):
            resp = await ac.get("/api/v1/transactions/0xnotfound")
        assert resp.status_code == 404
        assert "not found" in resp.json()["detail"].lower()


# ── Anomalies ──────────────────────────────────────────────────────────

class TestAnomaliesEndpoint:
    @pytest.mark.asyncio
    async def test_get_anomalies(self, client):
        ac, mock = client
        resp = await ac.get("/api/v1/anomalies")
        assert resp.status_code == 200
        data = resp.json()
        assert "anomalies" in data and "count" in data
        mock.get_recent_anomalies.assert_called()

    @pytest.mark.asyncio
    async def test_all_results_are_anomalies(self, client):
        ac, _ = client
        for tx in (await ac.get("/api/v1/anomalies")).json()["anomalies"]:
            assert tx["is_anomaly"] is True


# ── Analyze (auth-protected) ───────────────────────────────────────────

class TestAnalyzeEndpoint:
    @pytest.mark.asyncio
    async def test_analyze_with_valid_key(self, client):
        ac, mock = client
        resp = await ac.post("/api/v1/analyze", json=VALID_TX, headers=AUTH)
        assert resp.status_code == 200
        data = resp.json()
        required = {"tx_hash","block_number","from_address","to_address","value_eth",
                    "gas_price_gwei","isolation_score","dbscan_label",
                    "ensemble_risk_score","is_anomaly","risk_level",
                    "anomaly_reasons","detection_timestamp","model_version"}
        assert required.issubset(data.keys())
        mock.score_single.assert_called_once()

    @pytest.mark.asyncio
    async def test_analyze_no_key_rejected(self, client):
        ac, _ = client
        assert (await ac.post("/api/v1/analyze", json=VALID_TX)).status_code == 401

    @pytest.mark.asyncio
    async def test_analyze_wrong_key_rejected(self, client):
        ac, _ = client
        resp = await ac.post("/api/v1/analyze", json=VALID_TX, headers={"X-API-Key": "bad"})
        assert resp.status_code == 401

    @pytest.mark.asyncio
    async def test_analyze_missing_from_address(self, client):
        ac, _ = client
        resp = await ac.post("/api/v1/analyze", json={"value_wei": 100}, headers=AUTH)
        assert resp.status_code == 422

    @pytest.mark.asyncio
    async def test_analyze_score_bounds(self, client):
        ac, _ = client
        data = (await ac.post("/api/v1/analyze", json=VALID_TX, headers=AUTH)).json()
        assert 0.0 <= data["ensemble_risk_score"] <= 1.0
        assert 0.0 <= data["isolation_score"] <= 1.0

    @pytest.mark.asyncio
    async def test_analyze_reasons_is_list(self, client):
        ac, _ = client
        data = (await ac.post("/api/v1/analyze", json=VALID_TX, headers=AUTH)).json()
        assert isinstance(data["anomaly_reasons"], list)


# ── Model endpoints ────────────────────────────────────────────────────

class TestModelEndpoints:
    @pytest.mark.asyncio
    async def test_retrain_with_auth(self, client):
        ac, mock = client
        resp = await ac.post("/api/v1/model/retrain", headers=AUTH)
        assert resp.status_code == 200
        data = resp.json()
        assert data["success"] is True
        assert data["trigger"] == "manual"
        mock.manual_retrain.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_retrain_no_auth(self, client):
        ac, _ = client
        assert (await ac.post("/api/v1/model/retrain")).status_code == 401

    @pytest.mark.asyncio
    async def test_feature_importance_structure(self, client):
        ac, mock = client
        resp = await ac.get("/api/v1/model/features")
        assert resp.status_code == 200
        data = resp.json()
        assert "source" in data and "features" in data
        assert isinstance(data["features"], list)
        for f in data["features"]:
            assert "feature" in f
            assert "importance" in f
        mock.get_feature_importance.assert_called_once()

    @pytest.mark.asyncio
    async def test_feature_importance_no_auth_required(self, client):
        """Feature importance is a public read endpoint."""
        ac, _ = client
        assert (await ac.get("/api/v1/model/features")).status_code == 200


# ── Alerts test ────────────────────────────────────────────────────────

class TestAlertEndpoints:
    @pytest.mark.asyncio
    async def test_alert_test_no_channels_configured(self, client):
        ac, _ = client
        from src.pipeline import alerts as alerts_module
        mock_engine = MagicMock()
        mock_engine.configured_channels = []
        mock_engine.send_test_alert = AsyncMock(return_value=[])
        with patch.object(alerts_module, "_alert_engine", mock_engine):
            resp = await ac.post("/api/v1/alerts/test", headers=AUTH)
        assert resp.status_code == 200
        data = resp.json()
        assert data["success"] is False
        assert "No alert channels" in data["message"]

    @pytest.mark.asyncio
    async def test_alert_test_no_auth(self, client):
        ac, _ = client
        assert (await ac.post("/api/v1/alerts/test")).status_code == 401


# ── Delete transactions ────────────────────────────────────────────────

class TestDeleteEndpoint:
    @pytest.mark.asyncio
    async def test_delete_no_confirm_rejected(self, client):
        ac, _ = client
        resp = await ac.request(
            "DELETE", "/api/v1/transactions",
            json={"confirm": False},
            headers=AUTH,
        )
        assert resp.status_code == 400

    @pytest.mark.asyncio
    async def test_delete_no_auth_rejected(self, client):
        ac, _ = client
        resp = await ac.request(
            "DELETE", "/api/v1/transactions",
            json={"confirm": True},
        )
        assert resp.status_code == 401

    @pytest.mark.asyncio
    async def test_delete_with_auth_and_confirm(self, client):
        ac, _ = client
        from src.api import server as server_module
        with patch.object(server_module, "reset_all_transactions", AsyncMock(return_value=42)), \
             patch.object(server_module, "purge_transactions", AsyncMock(return_value=42)):
            resp = await ac.request(
                "DELETE", "/api/v1/transactions",
                json={"confirm": True, "keep_anomalies": False},
                headers=AUTH,
            )
        assert resp.status_code == 200
        assert "deleted" in resp.json()

# ── Metrics ────────────────────────────────────────────────────────────

class TestMetricsEndpoint:
    @pytest.mark.asyncio
    async def test_metrics_keys(self, client):
        ac, _ = client
        data = (await ac.get("/api/v1/metrics")).json()
        required = {
            "fraud_detection_total_transactions",
            "fraud_detection_total_anomalies",
            "fraud_detection_anomaly_rate",
            "fraud_detection_batches_processed",
            "fraud_detection_model_trained",
            "fraud_detection_model_train_count",
            "fraud_detection_uptime_seconds",
            "fraud_detection_alerts_sent",
        }
        assert required.issubset(data.keys())

    @pytest.mark.asyncio
    async def test_metrics_types(self, client):
        ac, _ = client
        data = (await ac.get("/api/v1/metrics")).json()
        assert isinstance(data["fraud_detection_total_transactions"], int)
        assert isinstance(data["fraud_detection_anomaly_rate"], float)
        assert isinstance(data["fraud_detection_model_trained"], bool)


# ── Dashboard ──────────────────────────────────────────────────────────

class TestDashboardEndpoint:
    @pytest.mark.asyncio
    async def test_dashboard_structure(self, client):
        ac, _ = client
        data = (await ac.get("/api/v1/dashboard/summary")).json()
        for key in ("stats", "risk_distribution", "score_histogram", "top_anomalies"):
            assert key in data

    @pytest.mark.asyncio
    async def test_risk_distribution_keys(self, client):
        ac, _ = client
        dist = (await ac.get("/api/v1/dashboard/summary")).json()["risk_distribution"]
        assert set(dist.keys()) == {"low", "medium", "high", "critical"}

    @pytest.mark.asyncio
    async def test_score_histogram_10_buckets(self, client):
        ac, _ = client
        hist = (await ac.get("/api/v1/dashboard/summary")).json()["score_histogram"]
        assert len(hist) == 10
        assert "0-10%" in hist


# ── CORS ───────────────────────────────────────────────────────────────

class TestCORSMiddleware:
    @pytest.mark.asyncio
    async def test_cors_header_present(self, client):
        ac, _ = client
        resp = await ac.get(
            "/api/v1/status",
            headers={"Origin": "http://localhost:3000"},
        )
        assert "access-control-allow-origin" in resp.headers

    @pytest.mark.asyncio
    async def test_cors_preflight(self, client):
        ac, _ = client
        resp = await ac.options(
            "/api/v1/transactions",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Method": "GET",
            },
        )
        assert resp.status_code in (200, 204)


# ── Auth disabled mode ─────────────────────────────────────────────────

class TestAuthDisabled:
    @pytest.mark.asyncio
    async def test_analyze_works_without_key_when_api_key_unset(self):
        """When API_KEY env is blank, protected endpoints accept any call."""
        from src.api import server as server_module
        mock_pipeline = _make_mock_pipeline()
        saved = config.api.api_key
        config.api.api_key = None
        try:
            with patch.object(server_module, "pipeline", mock_pipeline):
                transport = ASGITransport(app=server_module.app)
                async with AsyncClient(transport=transport, base_url="http://test") as ac:
                    resp = await ac.post("/api/v1/analyze", json={
                        "from_address": "0xd8dA6BF26964aF9D7eEd9e03E53415D37aA96045",
                        "value_wei": 1000,
                    })
            assert resp.status_code == 200
        finally:
            config.api.api_key = saved


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short", "--asyncio-mode=auto"])
