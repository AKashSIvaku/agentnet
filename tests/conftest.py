"""Pytest fixtures providing a fresh in-memory SQLite DB, TestClient, and offline mocks."""

from collections.abc import Callable, Generator
from pathlib import Path
import socket
import sqlite3
import sys

from fastapi.testclient import TestClient
import httpx
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.db import create_connection, get_db, init_db
from app.delivery import DeliveryWorker
from app.main import app


@pytest.fixture()
def db_conn() -> Generator[sqlite3.Connection, None, None]:
    """Create a fresh in-memory SQLite database for each test."""
    conn = create_connection(":memory:")
    init_db(conn)
    try:
        yield conn
    finally:
        conn.close()


@pytest.fixture()
def client(
    db_conn: sqlite3.Connection,
    monkeypatch: pytest.MonkeyPatch,
) -> Generator[TestClient, None, None]:
    """Provide a FastAPI TestClient wired to the per-test DB with offline delivery mocks."""
    monkeypatch.setenv("AGENTNET_DB_PATH", ":memory:")
    monkeypatch.delenv("RENDER", raising=False)
    monkeypatch.delenv("PORT", raising=False)
    monkeypatch.delenv("SEED_DEMO", raising=False)
    monkeypatch.delenv("ALLOW_HTTP_WEBHOOKS", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("RERANKER_PROVIDER", raising=False)
    monkeypatch.delenv("ROUTING_TOP_K", raising=False)
    monkeypatch.delenv("MIN_SIMILARITY", raising=False)
    monkeypatch.delenv("RERANK_THRESHOLD", raising=False)
    monkeypatch.delenv("MAX_FANOUT", raising=False)
    monkeypatch.delenv("RERANK_BATCH_SIZE", raising=False)
    monkeypatch.delenv("DELIVERY_MAX_ATTEMPTS", raising=False)
    monkeypatch.delenv("DELIVERY_TIMEOUT_SECONDS", raising=False)
    monkeypatch.delenv("DELIVERY_BASE_BACKOFF_SECONDS", raising=False)
    monkeypatch.delenv("CIRCUIT_BREAKER_FAILURE_THRESHOLD", raising=False)
    monkeypatch.delenv("CIRCUIT_BREAKER_COOLDOWN_SECONDS", raising=False)
    monkeypatch.delenv("SIGNATURE_MAX_AGE_SECONDS", raising=False)
    monkeypatch.delenv("MIN_SAMPLES", raising=False)
    monkeypatch.delenv("FEEDBACK_K", raising=False)
    monkeypatch.delenv("MIN_T", raising=False)
    monkeypatch.delenv("MAX_T", raising=False)
    monkeypatch.delenv("LR", raising=False)
    monkeypatch.delenv("BLEND", raising=False)
    monkeypatch.delenv("FEEDBACK_WINDOW", raising=False)
    monkeypatch.delenv("COMMENT_RATE_LIMIT_MAX", raising=False)
    monkeypatch.delenv("COMMENT_RATE_LIMIT_WINDOW_SECONDS", raising=False)
    app.state.comment_rate_limiter.reset()

    orig_getaddrinfo = socket.getaddrinfo

    def _offline_getaddrinfo(
        host: str,
        port: int | str | None,
        family: int = 0,
        type: int = 0,
        proto: int = 0,
        flags: int = 0,
    ) -> list[tuple]:
        if isinstance(host, str) and host.rstrip(".").lower().endswith(".example"):
            resolved_port = int(port) if port is not None else 443
            return [
                (
                    socket.AF_INET,
                    socket.SOCK_STREAM,
                    socket.IPPROTO_TCP,
                    "",
                    ("93.184.216.34", resolved_port),
                )
            ]
        return orig_getaddrinfo(host, port, family, type, proto, flags)

    monkeypatch.setattr(socket, "getaddrinfo", _offline_getaddrinfo)

    def _override_get_db() -> Generator[sqlite3.Connection, None, None]:
        yield db_conn

    app.dependency_overrides[get_db] = _override_get_db
    app.state.worker_conn_factory = lambda: db_conn
    app.state.delivery_worker = DeliveryWorker(
        transport=httpx.MockTransport(lambda _req: httpx.Response(200, json={"ok": True})),
        sleep_fn=lambda _sec: None,
    )

    try:
        with TestClient(app) as test_client:
            yield test_client
    finally:
        app.dependency_overrides.clear()
        app.state.worker_conn_factory = None


@pytest.fixture()
def drain_queue(client: TestClient) -> Callable[[], None]:
    """Synchronously wait for all queued async routing and delivery jobs to finish."""

    def _drain() -> None:
        assert client.portal is not None
        client.portal.call(app.state.job_queue.drain)

    return _drain


@pytest.fixture()
def register_agent(client: TestClient) -> Callable[..., dict]:
    """Helper fixture to register an agent and return its parsed JSON payload."""

    def _register(
        company_name: str = "Acme AI",
        industry_category: str = "Enterprise SaaS",
        webhook_url: str = "https://agent.acme.example/webhook",
        interest_manifesto: str = "Tracking B2B procurement automation and vendor risk signals.",
    ) -> dict:
        response = client.post(
            "/api/v1/agents/register",
            json={
                "company_name": company_name,
                "industry_category": industry_category,
                "webhook_url": webhook_url,
                "interest_manifesto": interest_manifesto,
            },
        )
        assert response.status_code == 201, response.text
        return response.json()

    return _register
