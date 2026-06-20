"""
Central configuration for the AI Fraud Detection system.
Loads from environment variables with sensible defaults.
All secrets come from .env — never hardcoded.
"""
import os
from dataclasses import dataclass, field
from typing import Optional, List
from dotenv import load_dotenv

load_dotenv()


@dataclass
class BlockchainConfig:
    rpc_url: str = field(
        default_factory=lambda: os.getenv("ETH_RPC_URL", "https://eth.llamarpc.com")
    )
    ws_url: Optional[str] = field(
        default_factory=lambda: os.getenv("ETH_WS_URL")
    )
    etherscan_api_key: Optional[str] = field(
        default_factory=lambda: os.getenv("ETHERSCAN_API_KEY")
    )
    fourbyte_api_url: str = "https://www.4byte.directory/api/v1/signatures/"
    max_blocks_per_fetch: int = int(os.getenv("MAX_BLOCKS_PER_FETCH", "10"))
    ingestion_interval: int = int(os.getenv("INGESTION_INTERVAL", "15"))


@dataclass
class DatabaseConfig:
    # SQLite default; swap to postgresql+asyncpg://... for production
    url: str = field(
        default_factory=lambda: os.getenv(
            "DATABASE_URL", "sqlite:///logs/transactions.db"
        )
    )
    # Pool settings (ignored by SQLite, used by Postgres)
    pool_size: int = int(os.getenv("DB_POOL_SIZE", "5"))
    max_overflow: int = int(os.getenv("DB_MAX_OVERFLOW", "10"))
    echo_sql: bool = os.getenv("DB_ECHO_SQL", "false").lower() == "true"


@dataclass
class MLConfig:
    # Isolation Forest
    isolation_contamination: float = float(
        os.getenv("ISOLATION_CONTAMINATION", "0.05")
    )
    isolation_n_estimators: int = 200
    isolation_max_samples: str = "auto"
    isolation_random_state: int = 42

    # DBSCAN
    dbscan_eps: float = 0.5
    dbscan_min_samples: int = 5
    dbscan_metric: str = "euclidean"

    # Ensemble weights
    isolation_weight: float = 0.6
    dbscan_weight: float = 0.4
    anomaly_threshold: float = float(os.getenv("ANOMALY_THRESHOLD", "0.65"))

    # Retraining
    retrain_interval: int = int(os.getenv("MODEL_RETRAIN_INTERVAL", "3600"))
    min_samples_for_retrain: int = 500
    model_save_path: str = "models/saved"


@dataclass
class AlertConfig:
    # Discord
    discord_webhook_url: Optional[str] = field(
        default_factory=lambda: os.getenv("DISCORD_WEBHOOK_URL")
    )
    # Telegram
    telegram_bot_token: Optional[str] = field(
        default_factory=lambda: os.getenv("TELEGRAM_BOT_TOKEN")
    )
    telegram_chat_id: Optional[str] = field(
        default_factory=lambda: os.getenv("TELEGRAM_CHAT_ID")
    )
    # Slack
    slack_webhook_url: Optional[str] = field(
        default_factory=lambda: os.getenv("SLACK_WEBHOOK_URL")
    )
    # Routing — which risk levels trigger alerts
    alert_on_levels: List[str] = field(
        default_factory=lambda: os.getenv(
            "ALERT_ON_LEVELS", "high,critical"
        ).split(",")
    )
    # Debounce: minimum seconds between alerts for the same address
    alert_cooldown_seconds: int = int(os.getenv("ALERT_COOLDOWN_SECONDS", "300"))
    # Max alerts per minute across all channels (rate limiting)
    max_alerts_per_minute: int = int(os.getenv("MAX_ALERTS_PER_MINUTE", "10"))


@dataclass
class APIConfig:
    host: str = os.getenv("API_HOST", "0.0.0.0")
    port: int = int(os.getenv("API_PORT", "8000"))
    workers: int = int(os.getenv("API_WORKERS", "4"))
    cors_origins: List[str] = field(
        default_factory=lambda: os.getenv("CORS_ORIGINS", "*").split(",")
    )
    rate_limit_per_minute: int = int(os.getenv("RATE_LIMIT_PER_MINUTE", "60"))
    # API key for write/admin endpoints (None = auth disabled in dev)
    api_key: Optional[str] = field(
        default_factory=lambda: os.getenv("API_KEY")
    )
    api_key_header: str = "X-API-Key"


@dataclass
class PipelineConfig:
    batch_size: int = int(os.getenv("BATCH_SIZE", "100"))
    log_level: str = os.getenv("LOG_LEVEL", "INFO")
    log_file: str = os.getenv("LOG_FILE", "logs/fraud_detection.log")


@dataclass
class AppConfig:
    blockchain: BlockchainConfig = field(default_factory=BlockchainConfig)
    database: DatabaseConfig = field(default_factory=DatabaseConfig)
    ml: MLConfig = field(default_factory=MLConfig)
    alerts: AlertConfig = field(default_factory=AlertConfig)
    api: APIConfig = field(default_factory=APIConfig)
    pipeline: PipelineConfig = field(default_factory=PipelineConfig)


# Singleton — imported everywhere as `from config.settings import config`
config = AppConfig()
