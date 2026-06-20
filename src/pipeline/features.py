"""
Feature Extraction Module
--------------------------
Transforms raw blockchain transactions into ML-ready feature vectors.

Feature categories:
  1. Value features      — transaction amount, gas cost ratios
  2. Gas features        — gas price, gas limit, efficiency
  3. Address features    — nonce patterns, address activity
  4. Temporal features   — timing patterns within blocks
  5. Contract features   — input data complexity, call depth proxies
  6. Network features    — normalized graph-level statistics
"""
import logging
import numpy as np
import pandas as pd
from typing import List, Dict, Tuple
from dataclasses import dataclass

from src.pipeline.ingestion import RawTransaction

logger = logging.getLogger(__name__)

# Feature names in the order they appear in the feature vector
FEATURE_NAMES = [
    # Value features
    "log_value_eth",
    "value_to_gas_ratio",
    "is_zero_value",

    # Gas features
    "log_gas_price_gwei",
    "log_gas_limit",
    "gas_efficiency",         # gas_used / gas_limit proxy
    "gas_price_z_score",      # deviation from batch mean

    # Address features
    "log_nonce",
    "nonce_velocity",         # nonce relative to block position
    "is_high_nonce",          # nonce > 1000

    # Transaction type features
    "is_contract_call",
    "is_contract_creation",
    "input_data_length",
    "input_data_entropy",     # Shannon entropy of input bytes

    # Temporal features
    "tx_position_in_block",   # relative position 0-1

    # Interaction features
    "value_x_gas_price",      # interaction term
    "high_value_high_gas",    # both above 90th percentile
]

N_FEATURES = len(FEATURE_NAMES)


def _shannon_entropy(hex_string: str) -> float:
    """Compute byte-level Shannon entropy of hex-encoded data."""
    if not hex_string or hex_string in ("0x", "0x0", ""):
        return 0.0
    # Strip 0x prefix and work at byte level
    data = hex_string[2:] if hex_string.startswith("0x") else hex_string
    if not data:
        return 0.0
    # Pair into bytes
    pairs = [data[i:i+2] for i in range(0, len(data)-1, 2)]
    total = len(pairs)
    if total == 0:
        return 0.0
    counts = {}
    for b in pairs:
        counts[b] = counts.get(b, 0) + 1
    entropy = 0.0
    for count in counts.values():
        p = count / total
        if p > 0:
            entropy -= p * np.log2(p)
    return float(entropy)


def extract_features(transactions: List[RawTransaction]) -> Tuple[np.ndarray, pd.DataFrame]:
    """
    Extract ML feature matrix from a batch of raw transactions.

    Returns:
        X       — numpy array of shape (n_transactions, N_FEATURES)
        meta_df — DataFrame with tx metadata for result annotation
    """
    if not transactions:
        return np.zeros((0, N_FEATURES)), pd.DataFrame()

    records = [tx.to_dict() for tx in transactions]
    df = pd.DataFrame(records)

    # ── Compute batch-level statistics for normalization ──────────────
    batch_gas_price_mean = df["gas_price_gwei"].mean()
    batch_gas_price_std = df["gas_price_gwei"].std() + 1e-8
    batch_size = len(df)

    features = np.zeros((len(df), N_FEATURES), dtype=np.float32)

    for idx, (_, row) in enumerate(df.iterrows()):
        value_eth = float(row.get("value_eth", 0)) + 1e-18
        gas_price_gwei = float(row.get("gas_price_gwei", 0)) + 1e-9
        gas_limit = int(row.get("gas", 21_000))
        nonce = int(row.get("nonce", 0))
        input_data = str(row.get("input_data", "0x"))
        tx_index = int(row.get("transaction_index", 0))
        is_contract_call = bool(row.get("is_contract_call", False))
        is_contract_creation = bool(row.get("is_contract_creation", False))

        # Derived values
        input_len = max(len(input_data) - 2, 0)  # strip 0x
        gas_tx_cost = gas_price_gwei * gas_limit
        value_to_gas = value_eth / (gas_tx_cost / 1e9 + 1e-18)
        gas_efficiency = min(gas_limit / 21_000, 100.0)  # cap at 100x base
        gas_z_score = (gas_price_gwei - batch_gas_price_mean) / batch_gas_price_std

        # Value features
        features[idx, 0] = np.log1p(value_eth)
        features[idx, 1] = np.log1p(value_to_gas)
        features[idx, 2] = 1.0 if value_eth < 1e-15 else 0.0

        # Gas features
        features[idx, 3] = np.log1p(gas_price_gwei)
        features[idx, 4] = np.log1p(gas_limit)
        features[idx, 5] = np.log1p(gas_efficiency)
        features[idx, 6] = float(np.clip(gas_z_score, -10, 10))

        # Address features
        features[idx, 7] = np.log1p(nonce)
        features[idx, 8] = float(tx_index) / max(batch_size, 1)
        features[idx, 9] = 1.0 if nonce > 1_000 else 0.0

        # Type features
        features[idx, 10] = 1.0 if is_contract_call else 0.0
        features[idx, 11] = 1.0 if is_contract_creation else 0.0
        features[idx, 12] = np.log1p(input_len)
        features[idx, 13] = _shannon_entropy(input_data)

        # Temporal
        features[idx, 14] = features[idx, 8]  # same as nonce_velocity

        # Interaction terms
        features[idx, 15] = features[idx, 0] * features[idx, 3]  # log_value * log_gas
        features[idx, 16] = 1.0 if (
            value_eth > np.percentile([r.get("value_eth", 0) for r in records], 90)
            and gas_price_gwei > np.percentile([r.get("gas_price_gwei", 0) for r in records], 90)
        ) else 0.0

    # Replace any NaN/Inf that crept in
    features = np.nan_to_num(features, nan=0.0, posinf=10.0, neginf=-10.0)

    # Build metadata DataFrame for result annotation
    meta_df = df[["hash", "block_number", "from_address", "to_address",
                  "value_eth", "gas_price_gwei", "gas", "nonce",
                  "is_contract_call", "is_contract_creation"]].copy()
    meta_df = meta_df.reset_index(drop=True)

    logger.debug(
        f"Extracted features: shape={features.shape}, "
        f"nan_count={np.isnan(features).sum()}"
    )
    return features, meta_df


def describe_features(X: np.ndarray) -> Dict:
    """Return summary statistics for a feature matrix."""
    if X.shape[0] == 0:
        return {}
    return {
        name: {
            "mean": float(np.mean(X[:, i])),
            "std": float(np.std(X[:, i])),
            "min": float(np.min(X[:, i])),
            "max": float(np.max(X[:, i])),
        }
        for i, name in enumerate(FEATURE_NAMES)
    }
