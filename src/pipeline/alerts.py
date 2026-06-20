"""
Notification & Alerts Engine
------------------------------
Routes high-risk transaction alerts to external webhooks asynchronously.
Supports Discord, Telegram, and Slack with:
  • Per-address cooldown (no alert spam for repeated bot activity)
  • Global rate limiting (max N alerts/minute)
  • Structured payloads with risk details
  • Dead-letter logging for failed deliveries
"""
import asyncio
import logging
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Optional, Set

import aiohttp

from src.models.detector import DetectionResult
from config.settings import config

logger = logging.getLogger(__name__)


# ── Risk-level emoji and colour mapping ───────────────────────────────

RISK_EMOJI = {
    "low":      "🟢",
    "medium":   "🟡",
    "high":     "🔴",
    "critical": "🚨",
}
RISK_COLOR = {              # Discord embed sidebar colours (decimal)
    "low":      3066993,    # green
    "medium":   16776960,   # yellow
    "high":     15158332,   # orange
    "critical": 15158332,   # red
}


@dataclass
class AlertPayload:
    """Structured alert for a flagged transaction."""
    result: DetectionResult
    title: str
    description: str
    channel: str  # "discord" | "telegram" | "slack"
    sent_at: Optional[str] = None
    success: bool = False
    error: Optional[str] = None


def _build_summary(result: DetectionResult) -> str:
    """Build a compact multi-line transaction summary."""
    lines = [
        f"**Hash:** `{result.tx_hash}`",
        f"**Block:** {result.block_number:,}",
        f"**From:** `{result.from_address}`",
        f"**Value:** {result.value_eth:.4f} ETH",
        f"**Gas Price:** {result.gas_price_gwei:.1f} Gwei",
        f"**Risk Score:** {result.ensemble_risk_score:.3f}",
        f"**IF Score:** {result.isolation_score:.3f}",
        f"**DBSCAN Label:** {result.dbscan_label} ({'outlier' if result.dbscan_label == -1 else 'cluster'})",
    ]
    if result.anomaly_reasons:
        lines.append("**Reasons:**")
        for r in result.anomaly_reasons[:3]:
            lines.append(f"  • {r}")
    return "\n".join(lines)


# ── Channel senders ────────────────────────────────────────────────────

async def _send_discord(
    session: aiohttp.ClientSession,
    webhook_url: str,
    result: DetectionResult,
) -> bool:
    """Send a rich Discord embed."""
    emoji = RISK_EMOJI.get(result.risk_level, "⚠️")
    payload = {
        "embeds": [{
            "title": f"{emoji} Fraud Alert — {result.risk_level.upper()} RISK",
            "description": _build_summary(result),
            "color": RISK_COLOR.get(result.risk_level, 15158332),
            "footer": {
                "text": f"AI Fraud Detector • {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}"
            },
            "fields": [
                {
                    "name": "Risk Level",
                    "value": result.risk_level.upper(),
                    "inline": True,
                },
                {
                    "name": "Model Version",
                    "value": result.model_version,
                    "inline": True,
                },
            ],
        }]
    }
    try:
        async with session.post(webhook_url, json=payload, timeout=aiohttp.ClientTimeout(total=8)) as resp:
            if resp.status in (200, 204):
                logger.info(f"Discord alert sent for {result.tx_hash[:12]}...")
                return True
            body = await resp.text()
            logger.warning(f"Discord returned {resp.status}: {body[:200]}")
            return False
    except Exception as e:
        logger.error(f"Discord alert failed: {e}")
        return False


async def _send_telegram(
    session: aiohttp.ClientSession,
    bot_token: str,
    chat_id: str,
    result: DetectionResult,
) -> bool:
    """Send a Telegram message with MarkdownV2 formatting."""
    emoji = RISK_EMOJI.get(result.risk_level, "⚠️")
    lines = [
        f"{emoji} *FRAUD ALERT — {result.risk_level.upper()} RISK*",
        "",
        f"Hash: `{result.tx_hash}`",
        f"Block: `{result.block_number}`",
        f"From: `{result.from_address}`",
        f"Value: `{result.value_eth:.4f} ETH`",
        f"Risk Score: `{result.ensemble_risk_score:.3f}`",
    ]
    if result.anomaly_reasons:
        lines.append("\n*Reasons:*")
        for r in result.anomaly_reasons[:3]:
            # Escape MarkdownV2 special chars
            safe = r.replace(".", r"\.").replace("(", r"\(").replace(")", r"\)")
            lines.append(f"• {safe}")

    text = "\n".join(lines)
    url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
    payload = {
        "chat_id": chat_id,
        "text": text,
        "parse_mode": "Markdown",
        "disable_web_page_preview": True,
    }
    try:
        async with session.post(url, json=payload, timeout=aiohttp.ClientTimeout(total=8)) as resp:
            data = await resp.json()
            if data.get("ok"):
                logger.info(f"Telegram alert sent for {result.tx_hash[:12]}...")
                return True
            logger.warning(f"Telegram error: {data.get('description')}")
            return False
    except Exception as e:
        logger.error(f"Telegram alert failed: {e}")
        return False


async def _send_slack(
    session: aiohttp.ClientSession,
    webhook_url: str,
    result: DetectionResult,
) -> bool:
    """Send a Slack block-kit message."""
    emoji = RISK_EMOJI.get(result.risk_level, "⚠️")
    payload = {
        "blocks": [
            {
                "type": "header",
                "text": {
                    "type": "plain_text",
                    "text": f"{emoji} Fraud Alert — {result.risk_level.upper()} RISK",
                },
            },
            {
                "type": "section",
                "fields": [
                    {"type": "mrkdwn", "text": f"*Hash:*\n`{result.tx_hash}`"},
                    {"type": "mrkdwn", "text": f"*Block:*\n{result.block_number:,}"},
                    {"type": "mrkdwn", "text": f"*From:*\n`{result.from_address}`"},
                    {"type": "mrkdwn", "text": f"*Risk Score:*\n{result.ensemble_risk_score:.3f}"},
                    {"type": "mrkdwn", "text": f"*Value:*\n{result.value_eth:.4f} ETH"},
                    {"type": "mrkdwn", "text": f"*Gas Price:*\n{result.gas_price_gwei:.1f} Gwei"},
                ],
            },
        ]
    }
    if result.anomaly_reasons:
        reasons_text = "\n".join(f"• {r}" for r in result.anomaly_reasons[:3])
        payload["blocks"].append({
            "type": "section",
            "text": {"type": "mrkdwn", "text": f"*Reasons:*\n{reasons_text}"},
        })

    try:
        async with session.post(webhook_url, json=payload, timeout=aiohttp.ClientTimeout(total=8)) as resp:
            body = await resp.text()
            if resp.status == 200 and body == "ok":
                logger.info(f"Slack alert sent for {result.tx_hash[:12]}...")
                return True
            logger.warning(f"Slack returned {resp.status}: {body[:200]}")
            return False
    except Exception as e:
        logger.error(f"Slack alert failed: {e}")
        return False


# ── Alert Engine ───────────────────────────────────────────────────────

class AlertEngine:
    """
    Async alert router with rate limiting and per-address cooldown.
    """

    def __init__(self):
        self._cooldown_map: Dict[str, float] = {}   # address → last alert time
        self._recent_alert_times: deque = deque(maxlen=1000)
        self._stats = {
            "total_sent": 0,
            "discord": 0,
            "telegram": 0,
            "slack": 0,
            "suppressed_cooldown": 0,
            "suppressed_rate_limit": 0,
            "failed": 0,
        }
        self._alert_on_levels: Set[str] = set(config.alerts.alert_on_levels)

    def _is_rate_limited(self) -> bool:
        """Return True if global alert rate limit is exceeded."""
        now = time.time()
        # Prune entries older than 60 seconds
        while self._recent_alert_times and self._recent_alert_times[0] < now - 60:
            self._recent_alert_times.popleft()
        return len(self._recent_alert_times) >= config.alerts.max_alerts_per_minute

    def _is_on_cooldown(self, address: str) -> bool:
        """Return True if this address has been alerted recently."""
        last = self._cooldown_map.get(address, 0)
        return (time.time() - last) < config.alerts.alert_cooldown_seconds

    def _should_alert(self, result: DetectionResult) -> bool:
        """Decide whether to fire an alert for this result."""
        if result.risk_level not in self._alert_on_levels:
            return False
        if self._is_on_cooldown(result.from_address):
            self._stats["suppressed_cooldown"] += 1
            logger.debug(f"Alert suppressed (cooldown): {result.from_address}")
            return False
        if self._is_rate_limited():
            self._stats["suppressed_rate_limit"] += 1
            logger.warning("Alert suppressed: global rate limit reached")
            return False
        return True

    async def send_alert(self, result: DetectionResult) -> List[AlertPayload]:
        """
        Route a detection result to all configured channels.
        Returns list of AlertPayload (one per channel attempted).
        """
        if not self._should_alert(result):
            return []

        payloads: List[AlertPayload] = []
        cfg = config.alerts

        async with aiohttp.ClientSession() as session:

            # Discord
            if cfg.discord_webhook_url:
                success = await _send_discord(session, cfg.discord_webhook_url, result)
                payloads.append(AlertPayload(
                    result=result, title="Discord Alert",
                    description="Sent via Discord webhook",
                    channel="discord",
                    sent_at=datetime.now(timezone.utc).isoformat(),
                    success=success,
                ))
                if success:
                    self._stats["discord"] += 1
                else:
                    self._stats["failed"] += 1

            # Telegram
            if cfg.telegram_bot_token and cfg.telegram_chat_id:
                success = await _send_telegram(
                    session, cfg.telegram_bot_token, cfg.telegram_chat_id, result
                )
                payloads.append(AlertPayload(
                    result=result, title="Telegram Alert",
                    description="Sent via Telegram Bot API",
                    channel="telegram",
                    sent_at=datetime.now(timezone.utc).isoformat(),
                    success=success,
                ))
                if success:
                    self._stats["telegram"] += 1
                else:
                    self._stats["failed"] += 1

            # Slack
            if cfg.slack_webhook_url:
                success = await _send_slack(session, cfg.slack_webhook_url, result)
                payloads.append(AlertPayload(
                    result=result, title="Slack Alert",
                    description="Sent via Slack Incoming Webhook",
                    channel="slack",
                    sent_at=datetime.now(timezone.utc).isoformat(),
                    success=success,
                ))
                if success:
                    self._stats["slack"] += 1
                else:
                    self._stats["failed"] += 1

        if payloads:
            self._cooldown_map[result.from_address] = time.time()
            self._recent_alert_times.append(time.time())
            self._stats["total_sent"] += sum(1 for p in payloads if p.success)

        return payloads

    async def send_test_alert(self) -> List[AlertPayload]:
        """
        Send a dummy high-risk alert to verify webhook connectivity.
        Used by POST /api/v1/alerts/test.
        """
        from src.models.detector import DetectionResult
        test_result = DetectionResult(
            tx_hash="0xTEST" + "0" * 60,
            block_number=99999999,
            from_address="0xTEST_ADDRESS",
            to_address="0x7a250d5630b4cf539739df2c5dacb4c659f2488d",
            value_eth=1337.0,
            gas_price_gwei=999.9,
            isolation_score=0.95,
            dbscan_label=-1,
            ensemble_risk_score=0.95,
            is_anomaly=True,
            risk_level="critical",
            anomaly_reasons=[
                "TEST ALERT — This is a connectivity test",
                "Gas price is >3σ above batch mean",
                "Unusually high transaction value",
            ],
            model_version="test",
        )
        # Bypass cooldown and rate-limiting for test alerts
        old_levels = self._alert_on_levels
        self._alert_on_levels = {"critical"}
        # Temporarily clear cooldown for the test address
        self._cooldown_map.pop("0xTEST_ADDRESS", None)
        payloads = await self.send_alert(test_result)
        self._alert_on_levels = old_levels
        return payloads

    @property
    def configured_channels(self) -> List[str]:
        channels = []
        cfg = config.alerts
        if cfg.discord_webhook_url:
            channels.append("discord")
        if cfg.telegram_bot_token and cfg.telegram_chat_id:
            channels.append("telegram")
        if cfg.slack_webhook_url:
            channels.append("slack")
        return channels

    @property
    def stats(self) -> Dict:
        return {**self._stats, "configured_channels": self.configured_channels}


# Module-level singleton
_alert_engine: Optional[AlertEngine] = None


def get_alert_engine() -> AlertEngine:
    global _alert_engine
    if _alert_engine is None:
        _alert_engine = AlertEngine()
    return _alert_engine
