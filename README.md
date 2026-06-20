# AI Fraud Detection for Smart Contracts

An on-chain anomaly detection system combining machine learning with live blockchain data ingestion to identify suspicious Ethereum transactions in real time.

```
┌─────────────────────────────────────────────────────────────────────┐
│                    DETECTION PIPELINE                                │
│                                                                      │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────────────┐  │
│  │  Blockchain  │───▶│   Feature    │───▶│    ML Inference      │  │
│  │  Ingestion   │    │  Extraction  │    │  (Ensemble Model)    │  │
│  │              │    │              │    │                      │  │
│  │ • Live RPC   │    │ • 17 features│    │ • Isolation Forest   │  │
│  │ • Synthetic  │    │ • Value/Gas  │    │ • DBSCAN Clustering  │  │
│  │   fallback   │    │ • Nonce/Time │    │ • Risk Score 0–1     │  │
│  └──────────────┘    │ • Entropy    │    │ • Threshold: 0.65    │  │
│                      └──────────────┘    └──────────┬───────────┘  │
│                                                      │               │
│                                          ┌──────────▼───────────┐  │
│                                          │     REST API          │  │
│                                          │   (FastAPI)           │  │
│                                          │                       │  │
│                                          │ GET  /anomalies       │  │
│                                          │ GET  /transactions    │  │
│                                          │ POST /analyze         │  │
│                                          │ GET  /status          │  │
│                                          └───────────────────────┘  │
└─────────────────────────────────────────────────────────────────────┘
```

## Features

**Machine Learning Engine**
- **Isolation Forest** — tree-based outlier detection for global anomalies with configurable contamination rate
- **DBSCAN** — density-based clustering to catch local anomalies and transaction clusters
- **Ensemble scoring** — weighted blend (IF×0.6 + DBSCAN×0.4) into a single 0–1 risk score
- **Auto-retraining** — models retrain hourly on accumulated data without downtime
- **Explainability** — human-readable anomaly reasons per flagged transaction

**Blockchain Pipeline**
- Live Ethereum ingestion via JSON-RPC (Web3.py)
- Automatic fallback to synthetic data generator when no RPC is available
- 17-dimensional feature vector: value, gas statistics, nonce patterns, input entropy, interaction terms
- Batch processing with async streaming

**REST API (FastAPI)**
- `GET  /api/v1/status`          — pipeline health, model status, ingestion stats
- `GET  /api/v1/transactions`    — recent scored transactions (paginated, filterable)
- `GET  /api/v1/anomalies`       — recent flagged anomalies only
- `POST /api/v1/analyze`         — score any transaction on-demand
- `GET  /api/v1/metrics`         — Prometheus-compatible metric counters
- `GET  /api/v1/dashboard/summary` — aggregated stats for UI dashboard
- Interactive Swagger docs at `/docs`

**Live Dashboard**
- Real-time transaction feed with risk score timeline
- Risk distribution donut chart + score histogram
- Feature importance visualization
- Filterable transaction table with anomaly highlighting
- Auto-refreshes every 3 seconds with simulated new blocks

## Anomaly Types Detected

| Anomaly | Description | Key Signals |
|---|---|---|
| Flash Loan | Enormous value + complex contract call | `value_eth > 1000`, `gas > 500k`, high input entropy |
| Gas Manipulation | Extreme gas price for MEV/front-running | `gas_price_z_score > 3σ` |
| Zero-Value Spam | Dust attack or address poisoning | `value_wei == 0`, high nonce |
| Sandwich Attack | Same address rapid DeFi interactions | high value + high gas simultaneously |
| Wash Trading | Repeated self-trades on DEX | whale address, repeated DeFi calls |
| Malicious Contract | Obfuscated payload | high Shannon entropy of `input_data` |

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure (optional)

```bash
cp .env.example .env
# Edit .env to add your Infura/Alchemy RPC endpoint
# Without a key, the system runs on synthetic data (demo mode)
```

### 3. Run the server

```bash
python main.py
# API: http://localhost:8000
# Docs: http://localhost:8000/docs
```

### 4. Open the dashboard

```bash
cd dashboard && python -m http.server 3000
# Dashboard: http://localhost:3000
```

### 5. Analyze a transaction

```bash
curl -X POST http://localhost:8000/api/v1/analyze \
  -H "Content-Type: application/json" \
  -d '{
    "from_address": "0xYourAddress",
    "to_address": "0x7a250d5630b4cf539739df2c5dacb4c659f2488d",
    "value_wei": 50000000000000000000,
    "gas": 2000000,
    "gas_price": 500000000000,
    "nonce": 1
  }'
```

**Response:**
```json
{
  "tx_hash": "0x...",
  "ensemble_risk_score": 0.847,
  "is_anomaly": true,
  "risk_level": "critical",
  "anomaly_reasons": [
    "Gas price is >3σ above batch mean (MEV/front-running indicator)",
    "Both value and gas price are in top 10% (flash loan / whale activity)",
    "Extreme gas limit (possible complex/malicious contract)"
  ],
  "isolation_score": 0.823,
  "dbscan_label": -1
}
```

## Docker

```bash
# Start the full stack
docker-compose up -d

# API at   http://localhost:8000
# Docs at  http://localhost:8000/docs
# Board at http://localhost:3000
```

## Development

```bash
make test          # Run all 26 tests
make smoke         # Quick smoke test (requires running server)
make lint          # Flake8 lint
make format        # Black format
make clean         # Remove __pycache__, logs, saved models
```

## Project Structure

```
ai-fraud-detection/
├── main.py                      # Entry point — starts uvicorn
├── config/
│   └── settings.py              # Typed config from .env
├── src/
│   ├── pipeline/
│   │   ├── ingestion.py         # Blockchain ingestion + synthetic generator
│   │   ├── features.py          # 17-feature extraction from raw txs
│   │   └── orchestrator.py      # Async pipeline loop + result store
│   ├── models/
│   │   └── detector.py          # Isolation Forest + DBSCAN ensemble
│   ├── api/
│   │   └── server.py            # FastAPI app + all endpoints
│   └── utils/
│       └── logging.py           # Rotating file + console logging
├── dashboard/
│   └── index.html               # Self-contained live dashboard
├── tests/
│   └── test_pipeline.py         # 26 unit + integration tests
├── Dockerfile
├── docker-compose.yml
├── Makefile
└── requirements.txt
```

## Feature Vector (17 dimensions)

| # | Feature | Description |
|---|---|---|
| 0 | `log_value_eth` | Log-scaled transaction value |
| 1 | `value_to_gas_ratio` | Value efficiency relative to gas cost |
| 2 | `is_zero_value` | Binary flag for zero-value transactions |
| 3 | `log_gas_price_gwei` | Log-scaled gas price |
| 4 | `log_gas_limit` | Log-scaled gas limit |
| 5 | `gas_efficiency` | Gas limit relative to base 21k |
| 6 | `gas_price_z_score` | Deviation from batch mean gas price |
| 7 | `log_nonce` | Log-scaled nonce (proxy for address activity) |
| 8 | `nonce_velocity` | Nonce relative to block position |
| 9 | `is_high_nonce` | Binary flag for nonce > 1000 |
| 10 | `is_contract_call` | Binary flag for contract interaction |
| 11 | `is_contract_creation` | Binary flag for contract deployment |
| 12 | `input_data_length` | Log-scaled calldata length |
| 13 | `input_data_entropy` | Shannon entropy of calldata bytes |
| 14 | `tx_position_in_block` | Relative position within block (0–1) |
| 15 | `value_x_gas_price` | Interaction term: value × gas price |
| 16 | `high_value_high_gas` | Both value and gas in top 10th percentile |

## Configuration Reference

| Variable | Default | Description |
|---|---|---|
| `ETH_RPC_URL` | llamarpc.com | Ethereum JSON-RPC endpoint |
| `ANOMALY_THRESHOLD` | 0.65 | Risk score cutoff for anomaly flag |
| `ISOLATION_CONTAMINATION` | 0.05 | Expected fraud rate for IF training |
| `MODEL_RETRAIN_INTERVAL` | 3600 | Seconds between model retrains |
| `BATCH_SIZE` | 100 | Transactions per ingestion batch |
| `INGESTION_INTERVAL` | 15 | Seconds between blockchain polls |
| `API_PORT` | 8000 | HTTP server port |
| `LOG_LEVEL` | INFO | Logging verbosity |

## Tech Stack

- **Python 3.11+** · **scikit-learn** · **NumPy** · **Pandas**
- **Web3.py** for Ethereum RPC
- **FastAPI** + **Uvicorn** for the API layer
- **Joblib** for model persistence
- Vanilla JS + Canvas API for the dashboard (zero dependencies)
