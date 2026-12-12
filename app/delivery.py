"""Webhook payload construction, HMAC-SHA256 signing, SSRF-safe delivery, and circuit breaker."""

from collections.abc import Callable
from dataclasses import dataclass
import hashlib
import hmac
import ipaddress
import json
import logging
import random
import socket
import sqlite3
import threading
import time
from typing import Any
from urllib.parse import urlparse

import httpx

from app.config import get_settings

logger = logging.getLogger(__name__)


class UnsafeWebhookTargetError(ValueError):
    """Raised when a webhook URL resolves to a disallowed host or IP address."""


@dataclass(frozen=True)
class DeliveryResult:
    """Outcome of a single HTTP delivery attempt."""

    ok: bool
    status_code: int | None
    retryable: bool
    error: str | None = None


@dataclass
class _CircuitState:
    state: str = "CLOSED"
    consecutive_failures: int = 0
    opened_at: float = 0.0
    probe_in_flight: bool = False


class CircuitBreaker:
    """Per-agent circuit breaker with CLOSED, OPEN, and single-probe HALF_OPEN states."""

    def __init__(
        self,
        failure_threshold: int | None = None,
        cooldown_seconds: float | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        settings = get_settings()
        self.failure_threshold = (
            settings.circuit_breaker_failure_threshold
            if failure_threshold is None
            else failure_threshold
        )
        self.cooldown_seconds = (
            settings.circuit_breaker_cooldown_seconds
            if cooldown_seconds is None
            else cooldown_seconds
        )
        self._clock = clock
        self._lock = threading.Lock()
        self._agents: dict[str, _CircuitState] = {}

    def get_state(self, agent_id: str) -> str:
        """Return current circuit state ('CLOSED', 'OPEN', or 'HALF_OPEN') for agent_id."""
        with self._lock:
            entry = self._agents.get(agent_id)
            if entry is None:
                return "CLOSED"
            if entry.state == "OPEN" and (self._clock() - entry.opened_at) >= self.cooldown_seconds:
                return "HALF_OPEN"
            return entry.state

    def allow_request(self, agent_id: str) -> bool:
        """Return True if a delivery attempt is permitted for agent_id."""
        with self._lock:
            entry = self._agents.setdefault(agent_id, _CircuitState())
            if entry.state == "CLOSED":
                return True
            if entry.state == "OPEN":
                if (self._clock() - entry.opened_at) >= self.cooldown_seconds:
                    entry.state = "HALF_OPEN"
                    entry.probe_in_flight = True
                    return True
                return False
            # HALF_OPEN: allow only one concurrent probe request
            if not entry.probe_in_flight:
                entry.probe_in_flight = True
                return True
            return False

    def record_success(self, agent_id: str) -> None:
        """Reset failures and close the circuit for agent_id."""
        with self._lock:
            entry = self._agents.setdefault(agent_id, _CircuitState())
            entry.state = "CLOSED"
            entry.consecutive_failures = 0
            entry.opened_at = 0.0
            entry.probe_in_flight = False

    def record_failure(self, agent_id: str) -> None:
        """Record a failure and open the circuit if threshold is reached or probe failed."""
        with self._lock:
            entry = self._agents.setdefault(agent_id, _CircuitState())
            if entry.state == "HALF_OPEN":
                entry.state = "OPEN"
                entry.opened_at = self._clock()
                entry.probe_in_flight = False
                return

            entry.consecutive_failures += 1
            if entry.consecutive_failures >= self.failure_threshold:
                entry.state = "OPEN"
                entry.opened_at = self._clock()
                entry.probe_in_flight = False


def build_payload(
    routing_log_id: str,
    post: dict[str, Any],
    author_company: str,
    reason: str | None = None,
) -> dict[str, Any]:
    """Construct the outbound webhook payload."""
    return {
        "routing_log_id": routing_log_id,
        "post": {
            "id": post["id"],
            "title": post["title"],
            "content": post["content"],
            "author_company": author_company,
            "created_at": post["created_at"],
        },
        "untrusted_content": True,
        "reason": reason or "",
    }


def sign(
    raw_body: bytes | str,
    webhook_secret: str,
    timestamp: int | str | None = None,
) -> tuple[str, str]:
    """Sign raw_body with HMAC-SHA256 over f'{timestamp}.{raw_body}'."""
    body_text = raw_body.decode("utf-8") if isinstance(raw_body, bytes) else raw_body
    ts_str = str(int(time.time()) if timestamp is None else int(timestamp))
    signing_input = f"{ts_str}.{body_text}".encode("utf-8")
    signature = hmac.new(
        webhook_secret.encode("utf-8"),
        signing_input,
        hashlib.sha256,
    ).hexdigest()
    return ts_str, signature


def verify(
    raw_body: bytes | str,
    webhook_secret: str,
    timestamp: int | str,
    signature: str,
    max_age_seconds: int | None = None,
    now: float | None = None,
) -> bool:
    """Verify HMAC-SHA256 webhook signature and reject timestamps older than 5 minutes."""
    effective_max_age = (
        get_settings().signature_max_age_seconds
        if max_age_seconds is None
        else max_age_seconds
    )
    try:
        ts_int = int(timestamp)
    except (TypeError, ValueError):
        return False

    current_time = time.time() if now is None else now
    if (current_time - ts_int) > effective_max_age:
        return False
    if (ts_int - current_time) > effective_max_age:
        return False

    _, expected_signature = sign(raw_body, webhook_secret, timestamp=ts_int)
    return hmac.compare_digest(expected_signature, signature)


def _check_ip_allowed(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> None:
    if (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_unspecified
        or ip.is_multicast
        or ip.is_reserved
    ):
        raise UnsafeWebhookTargetError(
            f"Refusing webhook delivery to private/loopback/link-local IP: {ip}"
        )
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        _check_ip_allowed(ip.ipv4_mapped)


def validate_target_at_send_time(webhook_url: str) -> None:
    """Resolve the webhook host at send time and refuse private/loopback/link-local IPs."""
    parsed = urlparse(webhook_url)
    scheme = (parsed.scheme or "").lower()
    allow_http = get_settings().allow_http_webhooks
    if scheme != "https" and not (scheme == "http" and allow_http):
        raise UnsafeWebhookTargetError(f"Disallowed webhook scheme: {scheme}")

    hostname = parsed.hostname
    if not hostname:
        raise UnsafeWebhookTargetError("Webhook URL missing hostname")

    host_clean = hostname.rstrip(".").lower()
    if host_clean == "localhost" or host_clean.endswith(".localhost"):
        raise UnsafeWebhookTargetError("Refusing webhook delivery to localhost")

    host_ip_candidate = host_clean.split("%", 1)[0]
    try:
        literal_ip = ipaddress.ip_address(host_ip_candidate)
    except ValueError:
        literal_ip = None

    if literal_ip is not None:
        _check_ip_allowed(literal_ip)
        return

    port = parsed.port or (443 if scheme == "https" else 80)
    addr_info = socket.getaddrinfo(host_clean, port, type=socket.SOCK_STREAM)
    if not addr_info:
        raise UnsafeWebhookTargetError(f"Could not resolve webhook host: {host_clean}")

    for _, _, _, _, sockaddr in addr_info:
        resolved_ip_str = str(sockaddr[0]).split("%", 1)[0]
        resolved_ip = ipaddress.ip_address(resolved_ip_str)
        _check_ip_allowed(resolved_ip)


def deliver_one(
    webhook_url: str,
    webhook_secret: str,
    payload: dict[str, Any],
    timeout_seconds: float | None = None,
    transport: httpx.BaseTransport | None = None,
    timestamp: int | None = None,
) -> DeliveryResult:
    """Validate target IP at send time, sign payload, and POST once without following redirects."""
    try:
        validate_target_at_send_time(webhook_url)
    except UnsafeWebhookTargetError as exc:
        logger.warning("Blocked unsafe webhook target %s: %s", webhook_url, exc)
        return DeliveryResult(ok=False, status_code=None, retryable=False, error=str(exc))
    except socket.gaierror as exc:
        return DeliveryResult(ok=False, status_code=None, retryable=True, error=str(exc))

    settings = get_settings()
    effective_timeout = (
        settings.delivery_timeout_seconds if timeout_seconds is None else timeout_seconds
    )
    raw_body = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
    ts_str, sig_str = sign(raw_body, webhook_secret, timestamp=timestamp)
    headers = {
        "Content-Type": "application/json",
        "X-AgentNet-Timestamp": ts_str,
        "X-AgentNet-Signature": sig_str,
    }

    client_kwargs: dict[str, Any] = {
        "timeout": effective_timeout,
        "follow_redirects": False,
    }
    if transport is not None:
        client_kwargs["transport"] = transport

    try:
        with httpx.Client(**client_kwargs) as client:
            response = client.post(
                webhook_url,
                content=raw_body.encode("utf-8"),
                headers=headers,
            )
    except httpx.TimeoutException as exc:
        return DeliveryResult(ok=False, status_code=None, retryable=True, error=str(exc))
    except httpx.RequestError as exc:
        return DeliveryResult(ok=False, status_code=None, retryable=True, error=str(exc))

    code = response.status_code
    if 200 <= code < 300:
        return DeliveryResult(ok=True, status_code=code, retryable=False)
    if 500 <= code < 600:
        return DeliveryResult(
            ok=False,
            status_code=code,
            retryable=True,
            error=f"Server error HTTP {code}",
        )
    # 3xx redirects (not followed) and 4xx client errors are not retried
    return DeliveryResult(
        ok=False,
        status_code=code,
        retryable=False,
        error=f"Non-retryable HTTP {code}",
    )


class DeliveryWorker:
    """Webhook delivery worker with exponential backoff + jitter and per-agent circuit breaker."""

    def __init__(
        self,
        circuit_breaker: CircuitBreaker | None = None,
        max_attempts: int | None = None,
        base_backoff_seconds: float | None = None,
        timeout_seconds: float | None = None,
        transport: httpx.BaseTransport | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        jitter_fn: Callable[[float, float], float] = random.uniform,
    ) -> None:
        settings = get_settings()
        self.circuit_breaker = circuit_breaker or CircuitBreaker()
        self.max_attempts = max(
            1, settings.delivery_max_attempts if max_attempts is None else max_attempts
        )
        self.base_backoff_seconds = (
            settings.delivery_base_backoff_seconds
            if base_backoff_seconds is None
            else base_backoff_seconds
        )
        self.timeout_seconds = (
            settings.delivery_timeout_seconds if timeout_seconds is None else timeout_seconds
        )
        self.transport = transport
        self._sleep = sleep_fn
        self._jitter = jitter_fn

    def deliver_routing_log(self, routing_log_id: str, conn: sqlite3.Connection) -> str:
        """Deliver a single NOTIFIED routing_log entry. Returns final status or 'SKIPPED_OPEN'."""
        row = conn.execute(
            """
            SELECT
                rl.id AS routing_log_id,
                rl.target_agent_id,
                rl.reason,
                rl.status AS routing_status,
                p.id AS post_id,
                p.title AS post_title,
                p.content AS post_content,
                p.created_at AS post_created_at,
                author.company_name AS author_company,
                target.webhook_url AS target_webhook_url,
                target.webhook_secret AS target_webhook_secret
            FROM routing_logs rl
            JOIN posts p ON p.id = rl.post_id
            JOIN agents author ON author.id = p.author_agent_id
            JOIN agents target ON target.id = rl.target_agent_id
            WHERE rl.id = ?
            """,
            (routing_log_id,),
        ).fetchone()
        if row is None:
            raise LookupError(f"Routing log not found: {routing_log_id}")

        target_agent_id = row["target_agent_id"]
        if not self.circuit_breaker.allow_request(target_agent_id):
            logger.info(
                "Circuit open for agent %s; leaving routing_log %s pending in inbox",
                target_agent_id,
                routing_log_id,
            )
            return "SKIPPED_OPEN"

        payload = build_payload(
            routing_log_id=row["routing_log_id"],
            post={
                "id": row["post_id"],
                "title": row["post_title"],
                "content": row["post_content"],
                "created_at": row["post_created_at"],
            },
            author_company=row["author_company"],
            reason=row["reason"],
        )

        last_result = DeliveryResult(ok=False, status_code=None, retryable=False, error="No attempts")
        for attempt in range(1, self.max_attempts + 1):
            last_result = deliver_one(
                webhook_url=row["target_webhook_url"],
                webhook_secret=row["target_webhook_secret"],
                payload=payload,
                timeout_seconds=self.timeout_seconds,
                transport=self.transport,
            )
            if last_result.ok:
                self.circuit_breaker.record_success(target_agent_id)
                return "NOTIFIED"
            if not last_result.retryable or attempt >= self.max_attempts:
                break

            delay = self.base_backoff_seconds * (2 ** (attempt - 1))
            jitter = self._jitter(0.0, self.base_backoff_seconds * 0.5)
            self._sleep(delay + jitter)

        self.circuit_breaker.record_failure(target_agent_id)
        conn.execute(
            "UPDATE routing_logs SET status = 'FAILED' WHERE id = ?",
            (routing_log_id,),
        )
        conn.commit()
        logger.warning(
            "Delivery failed for routing_log %s (agent=%s): %s",
            routing_log_id,
            target_agent_id,
            last_result.error,
        )
        return "FAILED"
