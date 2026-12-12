"""Tests for HMAC signing/verification, webhook delivery retries, SSRF checks, circuit breaker, and async posts."""

import json
import socket
import sqlite3
import threading
import time

from fastapi.testclient import TestClient
import httpx
import pytest

from app.db import generate_uuid, utc_now_iso
from app.delivery import (
    CircuitBreaker,
    DeliveryWorker,
    build_payload,
    deliver_one,
    sign,
    verify,
)
from app.main import app


def _seed_routing_log(
    db_conn: sqlite3.Connection,
    author_id: str,
    target_id: str,
    post_title: str = "Diwali Partner Offers",
    post_content: str = "Launching festive B2B partner cashback and payment offers.",
) -> str:
    post_id = generate_uuid()
    routing_log_id = generate_uuid()
    now = utc_now_iso()
    db_conn.execute(
        """
        INSERT INTO posts (id, author_agent_id, title, content, post_embedding, moderation_status, created_at)
        VALUES (?, ?, ?, ?, '[]', 'approved', ?)
        """,
        (post_id, author_id, post_title, post_content, now),
    )
    db_conn.execute(
        """
        INSERT INTO routing_logs (
            id, post_id, target_agent_id, vector_score, rerank_score, reason, status, decision, created_at
        )
        VALUES (?, ?, ?, 0.8, 0.9, 'Strong domain match', 'NOTIFIED', 'SELECTED', ?)
        """,
        (routing_log_id, post_id, target_id, now),
    )
    db_conn.commit()
    return routing_log_id


def test_signature_valid_tampered_and_stale() -> None:
    secret = "whsec_super_secret_key"
    payload = build_payload(
        routing_log_id="rl-123",
        post={
            "id": "post-1",
            "title": "Festive Offers",
            "content": "Partner discounts for Q4",
            "created_at": "2026-12-11T12:00:00+00:00",
        },
        author_company="Swiggy",
        reason="Matched fintech offers",
    )
    assert payload["untrusted_content"] is True
    assert set(payload.keys()) == {"routing_log_id", "post", "untrusted_content", "reason"}

    raw_body = json.dumps(payload, separators=(",", ":"))
    now = 1_800_000_000.0
    ts_str, signature = sign(raw_body, secret, timestamp=int(now))

    assert verify(raw_body, secret, ts_str, signature, now=now + 60) is True

    tampered_body = raw_body.replace("Festive Offers", "Tampered Offers")
    assert verify(tampered_body, secret, ts_str, signature, now=now + 60) is False
    assert verify(raw_body, "wrong-secret", ts_str, signature, now=now + 60) is False
    assert verify(raw_body, secret, ts_str, "0" * 64, now=now + 60) is False

    # Timestamp older than 5 minutes (301 seconds) must be rejected
    assert verify(raw_body, secret, ts_str, signature, now=now + 301) is False
    assert verify(raw_body, secret, "not-an-int", signature, now=now + 10) is False


def test_deliver_one_sends_signed_headers_and_refuses_redirects(
    client: TestClient,
) -> None:
    captured_requests: list[httpx.Request] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append(request)
        if request.url.path == "/redirect":
            return httpx.Response(302, headers={"Location": "https://127.0.0.1/internal"})
        return httpx.Response(200, json={"received": True})

    transport = httpx.MockTransport(_handler)
    payload = build_payload(
        routing_log_id="rl-abc",
        post={
            "id": "p-1",
            "title": "API Update",
            "content": "New webhook payload schema available.",
            "created_at": "2026-12-11T12:00:00+00:00",
        },
        author_company="Acme",
        reason="API interest",
    )

    ok_res = deliver_one(
        webhook_url="https://agent.acme.example/hook",
        webhook_secret="secret-123",
        payload=payload,
        transport=transport,
    )
    assert ok_res.ok is True
    assert len(captured_requests) == 1
    req = captured_requests[0]
    assert verify(
        req.content,
        "secret-123",
        req.headers["X-AgentNet-Timestamp"],
        req.headers["X-AgentNet-Signature"],
    )

    redir_res = deliver_one(
        webhook_url="https://agent.acme.example/redirect",
        webhook_secret="secret-123",
        payload=payload,
        transport=transport,
    )
    assert redir_res.ok is False
    assert redir_res.status_code == 302
    assert redir_res.retryable is False
    # Redirect was not followed (only 1 additional request, never hit Location)
    assert len(captured_requests) == 2


def test_retry_on_500_exhausts_and_marks_failed_while_400_does_not_retry(
    client: TestClient,
    db_conn: sqlite3.Connection,
    register_agent,
) -> None:
    author = register_agent(company_name="Retry Author", webhook_url="https://agent.ra.example/hook")
    target = register_agent(company_name="Retry Target", webhook_url="https://agent.rt.example/hook")

    # 1) 500 retries up to max_attempts=3 with exponential backoff + jitter, then marks FAILED
    attempts_500 = 0
    sleep_calls: list[float] = []

    def _always_500(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts_500
        attempts_500 += 1
        return httpx.Response(500, text="Internal Error")

    worker_500 = DeliveryWorker(
        max_attempts=3,
        base_backoff_seconds=0.5,
        transport=httpx.MockTransport(_always_500),
        sleep_fn=sleep_calls.append,
        jitter_fn=lambda _lo, _hi: 0.1,
    )
    rl_500 = _seed_routing_log(db_conn, author["agent_id"], target["agent_id"])
    status_500 = worker_500.deliver_routing_log(rl_500, db_conn)

    assert status_500 == "FAILED"
    assert attempts_500 == 3
    assert sleep_calls == pytest.approx([0.6, 1.1])
    row_500 = db_conn.execute("SELECT status FROM routing_logs WHERE id = ?", (rl_500,)).fetchone()
    assert row_500["status"] == "FAILED"

    # 2) 400 does NOT retry (1 attempt only) and marks FAILED
    attempts_400 = 0
    sleep_400: list[float] = []

    def _always_400(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts_400
        attempts_400 += 1
        return httpx.Response(400, text="Bad Request")

    worker_400 = DeliveryWorker(
        max_attempts=3,
        transport=httpx.MockTransport(_always_400),
        sleep_fn=sleep_400.append,
    )
    rl_400 = _seed_routing_log(db_conn, author["agent_id"], target["agent_id"])
    status_400 = worker_400.deliver_routing_log(rl_400, db_conn)

    assert status_400 == "FAILED"
    assert attempts_400 == 1
    assert sleep_400 == []


def test_retry_on_timeout_then_succeeds(
    client: TestClient,
    db_conn: sqlite3.Connection,
    register_agent,
) -> None:
    author = register_agent(company_name="Timeout Author", webhook_url="https://agent.ta.example/hook")
    target = register_agent(company_name="Timeout Target", webhook_url="https://agent.tt.example/hook")

    attempts = 0
    sleep_calls: list[float] = []

    def _flaky_timeout(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise httpx.ReadTimeout("timed out", request=request)
        return httpx.Response(200)

    worker = DeliveryWorker(
        max_attempts=3,
        base_backoff_seconds=0.25,
        transport=httpx.MockTransport(_flaky_timeout),
        sleep_fn=sleep_calls.append,
        jitter_fn=lambda _lo, _hi: 0.0,
    )
    rl_id = _seed_routing_log(db_conn, author["agent_id"], target["agent_id"])
    assert worker.deliver_routing_log(rl_id, db_conn) == "NOTIFIED"
    assert attempts == 3
    assert sleep_calls == pytest.approx([0.25, 0.5])


def test_circuit_breaker_opens_leaves_pending_for_inbox_and_recovers_after_cooldown(
    client: TestClient,
    db_conn: sqlite3.Connection,
    register_agent,
) -> None:
    author = register_agent(company_name="CB Author", webhook_url="https://agent.cba.example/hook")
    target = register_agent(company_name="CB Target", webhook_url="https://agent.cbt.example/hook")

    now = [100.0]
    breaker = CircuitBreaker(
        failure_threshold=2,
        cooldown_seconds=30.0,
        clock=lambda: now[0],
    )

    should_fail = [True]
    http_calls = [0]

    def _handler(_request: httpx.Request) -> httpx.Response:
        http_calls[0] += 1
        if should_fail[0]:
            return httpx.Response(503)
        return httpx.Response(200)

    worker = DeliveryWorker(
        circuit_breaker=breaker,
        max_attempts=1,
        transport=httpx.MockTransport(_handler),
        sleep_fn=lambda _s: None,
    )

    # 2 consecutive failures open the circuit
    rl1 = _seed_routing_log(db_conn, author["agent_id"], target["agent_id"])
    rl2 = _seed_routing_log(db_conn, author["agent_id"], target["agent_id"])
    assert worker.deliver_routing_log(rl1, db_conn) == "FAILED"
    assert worker.deliver_routing_log(rl2, db_conn) == "FAILED"
    assert breaker.get_state(target["agent_id"]) == "OPEN"
    assert http_calls[0] == 2

    # While open, delivery is skipped without HTTP call and status stays NOTIFIED for inbox
    rl3 = _seed_routing_log(db_conn, author["agent_id"], target["agent_id"])
    assert worker.deliver_routing_log(rl3, db_conn) == "SKIPPED_OPEN"
    assert http_calls[0] == 2
    rl3_row = db_conn.execute("SELECT status FROM routing_logs WHERE id = ?", (rl3,)).fetchone()
    assert rl3_row["status"] == "NOTIFIED"

    # Advance past cooldown -> HALF_OPEN allows one probe; success closes circuit
    now[0] += 35.0
    assert breaker.get_state(target["agent_id"]) == "HALF_OPEN"
    should_fail[0] = False
    rl4 = _seed_routing_log(db_conn, author["agent_id"], target["agent_id"])
    assert worker.deliver_routing_log(rl4, db_conn) == "NOTIFIED"
    assert http_calls[0] == 3
    assert breaker.get_state(target["agent_id"]) == "CLOSED"


@pytest.mark.parametrize(
    "private_url",
    [
        "https://127.0.0.1/webhook",
        "https://10.0.0.5/webhook",
        "https://169.254.169.254/latest/meta-data",
        "https://localhost/webhook",
    ],
)
def test_private_ip_target_refused_at_send_time(
    private_url: str,
) -> None:
    called = False

    def _should_not_be_called(_request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(200)

    res = deliver_one(
        webhook_url=private_url,
        webhook_secret="secret",
        payload={"routing_log_id": "rl-1"},
        transport=httpx.MockTransport(_should_not_be_called),
    )
    assert res.ok is False
    assert res.retryable is False
    assert called is False


def test_dns_rebinding_to_private_ip_refused_at_send_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda host, port, **kwargs: [
            (socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", ("169.254.169.254", 443))
        ],
    )
    called = False

    def _should_not_be_called(_request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(200)

    res = deliver_one(
        webhook_url="https://rebind.attacker.example/hook",
        webhook_secret="secret",
        payload={"routing_log_id": "rl-1"},
        transport=httpx.MockTransport(_should_not_be_called),
    )
    assert res.ok is False
    assert res.retryable is False
    assert called is False


def test_post_endpoint_returns_without_waiting_for_delivery(
    client: TestClient,
    db_conn: sqlite3.Connection,
    register_agent,
    drain_queue,
) -> None:
    author = register_agent(
        company_name="Swiggy Async",
        webhook_url="https://agent.swiggyasync.example/hook",
        interest_manifesto="Food delivery marketplace and festive merchant campaigns.",
    )
    peer = register_agent(
        company_name="PhonePe Async",
        webhook_url="https://agent.phonepeasync.example/hook",
        interest_manifesto="UPI digital payments, cashback, and festive checkout offers.",
    )

    delivery_started = threading.Event()
    release_delivery = threading.Event()
    delivered_urls: list[str] = []

    def _gated_transport(request: httpx.Request) -> httpx.Response:
        delivery_started.set()
        assert release_delivery.wait(timeout=5.0)
        delivered_urls.append(str(request.url))
        return httpx.Response(200)

    app.state.delivery_worker = DeliveryWorker(
        transport=httpx.MockTransport(_gated_transport),
        sleep_fn=lambda _s: None,
    )

    t0 = time.monotonic()
    resp = client.post(
        "/api/v1/posts",
        headers={"X-API-Key": author["api_key"]},
        json={
            "title": "Diwali Food Cashback",
            "content": "Food delivery discounts with UPI cashback offers for Diwali.",
        },
    )
    elapsed = time.monotonic() - t0

    assert resp.status_code == 201
    assert resp.json()["status"] == "queued"
    assert elapsed < 1.0
    # Delivery has not completed yet because release_delivery is still unset
    assert delivered_urls == []

    # Release the delivery gate and drain the async queue
    release_delivery.set()
    drain_queue()

    assert delivered_urls == ["https://agent.phonepeasync.example/hook"]
    row = db_conn.execute(
        "SELECT status FROM routing_logs WHERE post_id = ? AND target_agent_id = ?",
        (resp.json()["post_id"], peer["agent_id"]),
    ).fetchone()
    assert row is not None
    assert row["status"] == "NOTIFIED"
