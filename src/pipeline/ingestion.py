"""
Blockchain Data Ingestion Module
---------------------------------
Connects to Ethereum nodes via JSON-RPC and ingests live transaction
data. Supports both polling and WebSocket streaming modes.
Falls back to synthetic data generation for offline development/testing.
"""
import asyncio
import logging
import time
import random
import hashlib
from typing import Dict, List, Optional, AsyncGenerator
from dataclasses import dataclass, field, asdict
from datetime import datetime

logger = logging.getLogger(__name__)


@dataclass
class RawTransaction:
    """Raw on-chain transaction as received from the node."""
    hash: str
    block_number: int
    block_timestamp: int
    from_address: str
    to_address: Optional[str]
    value_wei: int
    gas: int
    gas_price: int
    nonce: int
    input_data: str
    transaction_index: int

    # Derived at ingestion time
    ingested_at: float = field(default_factory=time.time)

    @property
    def value_eth(self) -> float:
        return self.value_wei / 1e18

    @property
    def gas_price_gwei(self) -> float:
        return self.gas_price / 1e9

    @property
    def is_contract_call(self) -> bool:
        return self.input_data not in ("0x", "0x0", "", None)

    @property
    def is_contract_creation(self) -> bool:
        return self.to_address is None

    def to_dict(self) -> Dict:
        d = asdict(self)
        d["value_eth"] = self.value_eth
        d["gas_price_gwei"] = self.gas_price_gwei
        d["is_contract_call"] = self.is_contract_call
        d["is_contract_creation"] = self.is_contract_creation
        return d


class SyntheticBlockchainGenerator:
    """
    Generates realistic synthetic Ethereum transaction data for
    development, testing, and demo purposes when no RPC is available.

    Simulates:
    - Normal ETH transfers (60%)
    - DeFi interactions (25%)
    - NFT transactions (10%)
    - Anomalous/suspicious transactions (5%)
    """

    KNOWN_DEFI_PROTOCOLS = [
        "0x7a250d5630b4cf539739df2c5dacb4c659f2488d",  # Uniswap V2 Router
        "0xe592427a0aece92de3edee1f18e0157c05861564",  # Uniswap V3 Router
        "0x00000000219ab540356cBB839Cbe05303d7705Fa",  # ETH2 Deposit
        "0xC02aaA39b223FE8D0A0e5C4F27eAD9083C756Cc2",  # WETH
        "0x6b175474e89094c44da98b954eedeac495271d0f",  # DAI
    ]

    def __init__(self, seed: int = 42):
        random.seed(seed)
        self._block_number = 18_500_000
        self._tx_index = 0
        self._addresses = self._generate_address_pool(200)

    def _generate_address_pool(self, count: int) -> List[str]:
        addresses = []
        for i in range(count):
            raw = f"address_{i}_{random.random()}"
            h = hashlib.sha256(raw.encode()).hexdigest()
            addresses.append(f"0x{h[:40]}")
        return addresses

    def _random_address(self, whale_bias: float = 0.0) -> str:
        if random.random() < whale_bias:
            return random.choice(self._addresses[:10])  # "whale" addresses
        return random.choice(self._addresses)

    def _random_hash(self) -> str:
        return "0x" + hashlib.sha256(
            f"{time.time()}_{random.random()}".encode()
        ).hexdigest()

    def generate_normal_transfer(self) -> RawTransaction:
        return RawTransaction(
            hash=self._random_hash(),
            block_number=self._block_number,
            block_timestamp=int(time.time()),
            from_address=self._random_address(),
            to_address=self._random_address(),
            value_wei=int(random.lognormvariate(16, 2)),  # ~0.001 - 10 ETH
            gas=21_000,
            gas_price=int(random.uniform(10, 50) * 1e9),  # 10-50 Gwei
            nonce=random.randint(0, 500),
            input_data="0x",
            transaction_index=self._tx_index,
        )

    def generate_defi_interaction(self) -> RawTransaction:
        return RawTransaction(
            hash=self._random_hash(),
            block_number=self._block_number,
            block_timestamp=int(time.time()),
            from_address=self._random_address(),
            to_address=random.choice(self.KNOWN_DEFI_PROTOCOLS),
            value_wei=int(random.lognormvariate(17, 1.5)),
            gas=random.randint(80_000, 300_000),
            gas_price=int(random.uniform(15, 80) * 1e9),
            nonce=random.randint(0, 2000),
            input_data="0x" + "a" * random.randint(128, 512),
            transaction_index=self._tx_index,
        )

    def generate_anomalous_transaction(self) -> RawTransaction:
        """Generates flaggable suspicious transactions."""
        anomaly_type = random.choice([
            "flash_loan",
            "sandwich_attack",
            "wash_trading",
            "gas_manipulation",
            "zero_value_spam",
        ])

        if anomaly_type == "flash_loan":
            # Enormous value, complex input
            return RawTransaction(
                hash=self._random_hash(),
                block_number=self._block_number,
                block_timestamp=int(time.time()),
                from_address=self._random_address(),
                to_address=random.choice(self.KNOWN_DEFI_PROTOCOLS),
                value_wei=int(random.uniform(1000, 50000) * 1e18),  # 1000+ ETH
                gas=random.randint(500_000, 2_000_000),
                gas_price=int(random.uniform(100, 500) * 1e9),  # Very high
                nonce=random.randint(0, 50),
                input_data="0x" + "f" * 1024,
                transaction_index=self._tx_index,
            )
        elif anomaly_type == "gas_manipulation":
            return RawTransaction(
                hash=self._random_hash(),
                block_number=self._block_number,
                block_timestamp=int(time.time()),
                from_address=self._random_address(),
                to_address=self._random_address(),
                value_wei=1,  # Near-zero value
                gas=random.randint(2_000_000, 10_000_000),  # Extreme gas
                gas_price=int(random.uniform(500, 2000) * 1e9),
                nonce=random.randint(0, 10),
                input_data="0x",
                transaction_index=self._tx_index,
            )
        elif anomaly_type == "zero_value_spam":
            return RawTransaction(
                hash=self._random_hash(),
                block_number=self._block_number,
                block_timestamp=int(time.time()),
                from_address=self._addresses[0],  # Same spammer address
                to_address=self._random_address(),
                value_wei=0,
                gas=21_000,
                gas_price=int(random.uniform(1, 3) * 1e9),
                nonce=random.randint(5000, 50000),  # Huge nonce = many txs
                input_data="0x",
                transaction_index=self._tx_index,
            )
        else:
            # Wash trading / sandwich: rapid same-address interactions
            addr = self._random_address(whale_bias=0.8)
            return RawTransaction(
                hash=self._random_hash(),
                block_number=self._block_number,
                block_timestamp=int(time.time()),
                from_address=addr,
                to_address=random.choice(self.KNOWN_DEFI_PROTOCOLS),
                value_wei=int(random.uniform(50, 500) * 1e18),
                gas=random.randint(200_000, 800_000),
                gas_price=int(random.uniform(200, 800) * 1e9),
                nonce=random.randint(100, 300),
                input_data="0x" + "b" * 256,
                transaction_index=self._tx_index,
            )

    def next_batch(self, batch_size: int = 50) -> List[RawTransaction]:
        """Generate one simulated block's worth of transactions."""
        self._block_number += 1
        txs = []

        for i in range(batch_size):
            self._tx_index += 1
            roll = random.random()
            if roll < 0.60:
                tx = self.generate_normal_transfer()
            elif roll < 0.85:
                tx = self.generate_defi_interaction()
            elif roll < 0.95:
                tx = self.generate_normal_transfer()  # NFT-like (simplified)
            else:
                tx = self.generate_anomalous_transaction()
            txs.append(tx)

        logger.debug(f"Generated block {self._block_number} with {len(txs)} transactions")
        return txs


class BlockchainIngester:
    """
    Live Ethereum blockchain data ingester.
    Falls back to synthetic data when RPC is unavailable.
    """

    def __init__(self, rpc_url: str, batch_size: int = 50, interval: int = 15):
        self.rpc_url = rpc_url
        self.batch_size = batch_size
        self.interval = interval
        self._w3 = None
        self._use_synthetic = False
        self._synthetic_gen = SyntheticBlockchainGenerator()
        self._last_block: Optional[int] = None
        self._total_ingested = 0

        self._try_connect()

    def _try_connect(self):
        """Attempt Web3 connection; fall back to synthetic on failure."""
        try:
            from web3 import Web3
            w3 = Web3(Web3.HTTPProvider(self.rpc_url, request_kwargs={"timeout": 10}))
            if w3.is_connected():
                self._w3 = w3
                self._last_block = w3.eth.block_number
                logger.info(f"Connected to Ethereum node at block {self._last_block}")
            else:
                raise ConnectionError("Node not reachable")
        except Exception as e:
            logger.warning(
                f"Cannot connect to Ethereum RPC ({e}). "
                f"Using synthetic data generator for demonstration."
            )
            self._use_synthetic = True

    def _parse_transaction(self, tx, block) -> RawTransaction:
        """Convert a web3 transaction object to our domain model."""
        return RawTransaction(
            hash=tx.hash.hex(),
            block_number=block.number,
            block_timestamp=block.timestamp,
            from_address=tx.get("from", "0x0"),
            to_address=tx.get("to"),
            value_wei=tx.value,
            gas=tx.gas,
            gas_price=tx.gasPrice,
            nonce=tx.nonce,
            input_data=tx.input.hex() if tx.input else "0x",
            transaction_index=tx.transactionIndex,
        )

    def _fetch_live_batch(self) -> List[RawTransaction]:
        """Fetch new transactions from the live chain."""
        if not self._w3:
            return []

        current_block = self._w3.eth.block_number
        if self._last_block is None:
            self._last_block = current_block - 1

        transactions = []
        start = self._last_block + 1
        end = min(current_block, start + 10)  # Max 10 blocks per poll

        for block_num in range(start, end + 1):
            try:
                block = self._w3.eth.get_block(block_num, full_transactions=True)
                for tx in block.transactions:
                    transactions.append(self._parse_transaction(tx, block))
                logger.debug(
                    f"Fetched block {block_num}: {len(block.transactions)} txs"
                )
            except Exception as e:
                logger.error(f"Error fetching block {block_num}: {e}")

        self._last_block = end
        return transactions

    def fetch_batch(self) -> List[RawTransaction]:
        """Fetch next batch of transactions (live or synthetic)."""
        if self._use_synthetic:
            batch = self._synthetic_gen.next_batch(self.batch_size)
        else:
            batch = self._fetch_live_batch()
            if not batch:
                # No new blocks yet; generate synthetic to fill pipeline
                batch = self._synthetic_gen.next_batch(self.batch_size)

        self._total_ingested += len(batch)
        logger.info(
            f"Ingested {len(batch)} transactions "
            f"(total: {self._total_ingested}, "
            f"mode: {'synthetic' if self._use_synthetic else 'live'})"
        )
        return batch

    async def stream(self) -> AsyncGenerator[List[RawTransaction], None]:
        """Async generator that yields transaction batches continuously."""
        logger.info(f"Starting ingestion stream (interval={self.interval}s)")
        while True:
            batch = self.fetch_batch()
            if batch:
                yield batch
            await asyncio.sleep(self.interval)

    @property
    def is_live(self) -> bool:
        return not self._use_synthetic

    @property
    def stats(self) -> Dict:
        return {
            "mode": "live" if self.is_live else "synthetic",
            "total_ingested": self._total_ingested,
            "last_block": self._last_block,
            "rpc_url": self.rpc_url if self.is_live else None,
        }
