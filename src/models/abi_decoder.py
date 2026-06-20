"""
ABI Decoder & Signature Registry
----------------------------------
Decodes Ethereum transaction `input_data` (calldata) by:
  1. Looking up the 4-byte method selector in a local registry of common signatures.
  2. Falling back to the public 4byte.directory API for unknown selectors.
  3. Caching resolved signatures in memory to avoid redundant network calls.

Usage:
    decoder = ABIDecoder()
    result = await decoder.decode("0xa9059cbb000000...")
    # → DecodedCall(selector="0xa9059cbb", name="transfer", ...)
"""
import asyncio
import logging
from dataclasses import dataclass, field
from typing import Optional, Dict
from datetime import datetime, timezone

import aiohttp

from config.settings import config

logger = logging.getLogger(__name__)


@dataclass
class DecodedCall:
    """Result of decoding a transaction's input_data."""
    selector: str               # First 4 bytes, e.g. "0xa9059cbb"
    method_name: Optional[str]  # Human-readable name, e.g. "transfer"
    full_signature: Optional[str]  # Full ABI sig, e.g. "transfer(address,uint256)"
    source: str                 # "local_registry" | "4byte_api" | "unknown"
    resolved_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    is_unknown: bool = False

    def to_dict(self) -> Dict:
        return {
            "selector": self.selector,
            "method_name": self.method_name,
            "full_signature": self.full_signature,
            "source": self.source,
            "is_unknown": self.is_unknown,
        }


# ── Local registry of the 50 most-common Ethereum method signatures ────

LOCAL_SIGNATURE_REGISTRY: Dict[str, str] = {
    # ERC-20
    "0xa9059cbb": "transfer(address,uint256)",
    "0x23b872dd": "transferFrom(address,address,uint256)",
    "0x095ea7b3": "approve(address,uint256)",
    "0x70a08231": "balanceOf(address)",
    "0xdd62ed3e": "allowance(address,address)",
    "0x18160ddd": "totalSupply()",
    "0x313ce567": "decimals()",
    "0x06fdde03": "name()",
    "0x95d89b41": "symbol()",
    # ERC-721 / NFT
    "0x42842e0e": "safeTransferFrom(address,address,uint256)",
    "0xb88d4fde": "safeTransferFrom(address,address,uint256,bytes)",
    "0x6352211e": "ownerOf(uint256)",
    "0xc87b56dd": "tokenURI(uint256)",
    "0x2f745c59": "tokenOfOwnerByIndex(address,uint256)",
    "0x4f6ccce7": "tokenByIndex(uint256)",
    # Uniswap V2 Router
    "0x38ed1739": "swapExactTokensForTokens(uint256,uint256,address[],address,uint256)",
    "0x8803dbee": "swapTokensForExactTokens(uint256,uint256,address[],address,uint256)",
    "0x7ff36ab5": "swapExactETHForTokens(uint256,address[],address,uint256)",
    "0x18cbafe5": "swapExactTokensForETH(uint256,uint256,address[],address,uint256)",
    "0xe8e33700": "addLiquidity(address,address,uint256,uint256,uint256,uint256,address,uint256)",
    "0xf305d719": "addLiquidityETH(address,uint256,uint256,uint256,address,uint256)",
    "0xbaa2abde": "removeLiquidity(address,address,uint256,uint256,uint256,address,uint256)",
    # Uniswap V3
    "0x414bf389": "exactInputSingle((address,address,uint24,address,uint256,uint256,uint256,uint160))",
    "0xc04b8d59": "exactInput((bytes,address,uint256,uint256,uint256))",
    "0xdb3e2198": "exactOutputSingle((address,address,uint24,address,uint256,uint256,uint256,uint160))",
    # WETH
    "0xd0e30db0": "deposit()",
    "0x2e1a7d4d": "withdraw(uint256)",
    # Aave / Lending
    "0xe8eda9df": "deposit(address,uint256,address,uint16)",
    "0x69328dec": "withdraw(address,uint256,address)",
    "0xc858f5f9": "borrow(address,uint256,uint256,uint16,address)",
    "0x573ade81": "repay(address,uint256,uint256,address)",
    # Flash loans
    "0x5cffe9de": "flashLoan(address,address[],uint256[],uint256[],address,bytes,uint16)",
    "0xab9c4b5d": "flashLoanSimple(address,address,uint256,bytes,uint16)",
    # Compound
    "0xa0712d68": "mint(uint256)",
    "0xdb006a75": "redeem(uint256)",
    "0x852a12e3": "redeemUnderlying(uint256)",
    "0xf5e3c462": "repayBorrowBehalf(address,uint256)",
    # Proxy / Upgradeable
    "0x3659cfe6": "upgradeTo(address)",
    "0x4f1ef286": "upgradeToAndCall(address,bytes)",
    # Governance
    "0xb61d27f6": "execute(address,uint256,bytes)",
    "0xfe0d94c1": "execute(uint256)",
    "0x160cbed7": "castVote(uint256,uint8)",
    # Gnosis Safe / Multisig
    "0x6a761202": "execTransaction(address,uint256,bytes,uint8,uint256,uint256,uint256,address,address,bytes)",
    # ENS
    "0x59d1d43c": "setText(bytes32,string,string)",
    "0x1896f70a": "setResolver(bytes32,address)",
    # Misc utility
    "0x12065fe0": "getBalance()",
    "0x893d20e8": "getOwner()",
    "0x8da5cb5b": "owner()",
    "0xf2fde38b": "transferOwnership(address)",
    "0x715018a6": "renounceOwnership()",
}


class ABIDecoder:
    """
    Decodes Ethereum calldata selectors to human-readable method names.
    Thread-safe; safe for concurrent async use.
    """

    def __init__(
        self,
        fourbyte_api_url: str = "https://www.4byte.directory/api/v1/signatures/",
        request_timeout: float = 5.0,
        max_cache_size: int = 10_000,
    ):
        self._api_url = fourbyte_api_url
        self._timeout = aiohttp.ClientTimeout(total=request_timeout)
        self._cache: Dict[str, DecodedCall] = {}
        self._max_cache = max_cache_size
        self._api_lock = asyncio.Lock()
        self._stats = {"local_hits": 0, "api_hits": 0, "misses": 0, "errors": 0}

        # Pre-populate cache from local registry
        for selector, sig in LOCAL_SIGNATURE_REGISTRY.items():
            method_name = sig.split("(")[0]
            self._cache[selector] = DecodedCall(
                selector=selector,
                method_name=method_name,
                full_signature=sig,
                source="local_registry",
            )
        logger.debug(f"ABI decoder initialised with {len(self._cache)} local signatures")

    def _extract_selector(self, input_data: str) -> Optional[str]:
        """Extract the 4-byte selector from input_data hex string."""
        if not input_data or input_data in ("0x", "0x0", ""):
            return None
        clean = input_data.lower()
        if not clean.startswith("0x"):
            clean = "0x" + clean
        if len(clean) < 10:  # Need at least 0x + 8 hex chars
            return None
        return clean[:10]

    async def _fetch_from_4byte(self, selector: str) -> Optional[DecodedCall]:
        """Query the 4byte.directory API for an unknown selector."""
        url = f"{self._api_url}?hex_signature={selector}"
        try:
            async with self._api_lock:
                async with aiohttp.ClientSession(timeout=self._timeout) as session:
                    async with session.get(url) as resp:
                        if resp.status != 200:
                            logger.debug(f"4byte API returned {resp.status} for {selector}")
                            return None
                        data = await resp.json()

            results = data.get("results", [])
            if not results:
                return None

            # Pick the most popular / oldest entry (lowest id = oldest)
            best = min(results, key=lambda x: x.get("id", 999999))
            full_sig = best.get("text_signature", "")
            method_name = full_sig.split("(")[0] if full_sig else None

            self._stats["api_hits"] += 1
            logger.debug(f"4byte resolved {selector} → {full_sig}")
            return DecodedCall(
                selector=selector,
                method_name=method_name,
                full_signature=full_sig,
                source="4byte_api",
            )
        except asyncio.TimeoutError:
            logger.debug(f"4byte API timeout for {selector}")
            self._stats["errors"] += 1
            return None
        except Exception as e:
            logger.debug(f"4byte API error for {selector}: {e}")
            self._stats["errors"] += 1
            return None

    async def decode(self, input_data: str) -> DecodedCall:
        """
        Decode the input_data of a transaction.
        Returns a DecodedCall with method name if resolved, or an unknown marker.
        """
        selector = self._extract_selector(input_data)

        if selector is None:
            return DecodedCall(
                selector="0x",
                method_name=None,
                full_signature=None,
                source="unknown",
                is_unknown=True,
            )

        # 1. Check in-memory cache (includes pre-loaded local registry)
        if selector in self._cache:
            self._stats["local_hits"] += 1
            return self._cache[selector]

        # 2. Query 4byte.directory API
        result = await self._fetch_from_4byte(selector)

        if result is None:
            # Unknown selector — cache the miss to avoid repeated API calls
            result = DecodedCall(
                selector=selector,
                method_name=None,
                full_signature=None,
                source="unknown",
                is_unknown=True,
            )
            self._stats["misses"] += 1

        # Cache the result (evict if too large)
        if len(self._cache) >= self._max_cache:
            # Remove a quarter of entries (LRU-lite: just remove arbitrary entries)
            evict_keys = list(self._cache.keys())[:self._max_cache // 4]
            for k in evict_keys:
                del self._cache[k]

        self._cache[selector] = result
        return result

    async def decode_batch(self, input_data_list: list) -> list:
        """Decode a list of input_data strings concurrently."""
        return await asyncio.gather(*[self.decode(d) for d in input_data_list])

    def lookup_local(self, selector: str) -> Optional[str]:
        """Synchronous local-only lookup. Returns method name or None."""
        entry = LOCAL_SIGNATURE_REGISTRY.get(selector.lower())
        return entry.split("(")[0] if entry else None

    @property
    def stats(self) -> Dict:
        return {**self._stats, "cache_size": len(self._cache)}

    @property
    def registry_size(self) -> int:
        return len(LOCAL_SIGNATURE_REGISTRY)


# Module-level singleton — shared across the application
_decoder: Optional[ABIDecoder] = None


def get_decoder() -> ABIDecoder:
    global _decoder
    if _decoder is None:
        _decoder = ABIDecoder(
            fourbyte_api_url=config.blockchain.fourbyte_api_url,
        )
    return _decoder
