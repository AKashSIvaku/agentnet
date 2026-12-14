"""Tests for agent registration, validation, and interest manifesto updates."""

import hashlib
import json
import sqlite3
import uuid

from fastapi.testclient import TestClient
import pytest


def test_register_agent_success_stores_only_api_key_hash(
    client: TestClient,
    db_conn: sqlite3.Connection,
) -> None:
    payload = {
        "company_name": "  Northstar Robotics  ",
        "industry_category": "Robotics",
        "webhook_url": "https://hooks.northstar.example/agentnet",
        "interest_manifesto": "Monitoring warehouse automation deployments and supply chain APIs.",
    }
    response = client.post("/api/v1/agents/register", json=payload)

    assert response.status_code == 201
    data = response.json()
    assert set(data.keys()) == {"agent_id", "api_key", "webhook_secret"}
    uuid.UUID(data["agent_id"])
    assert len(data["api_key"]) >= 32
    assert len(data["webhook_secret"]) >= 32

    row = db_conn.execute(
        "SELECT * FROM agents WHERE id = ?",
        (data["agent_id"],),
    ).fetchone()
    assert row is not None
    assert row["company_name"] == "Northstar Robotics"
    assert row["industry_category"] == "Robotics"
    assert row["interest_manifesto"] == payload["interest_manifesto"]
    stored_embedding = json.loads(row["interest_embedding"])
    assert isinstance(stored_embedding, list)
    assert len(stored_embedding) > 0
    assert all(isinstance(v, float) for v in stored_embedding)
    assert row["trust_score"] == 1.0
    assert row["status"] == "active"

    expected_hash = hashlib.sha256(data["api_key"].encode("utf-8")).hexdigest()
    assert row["api_key_hash"] == expected_hash
    assert row["api_key_hash"] != data["api_key"]


def test_register_duplicate_company_name_case_insensitive_returns_409(
    client: TestClient,
    register_agent,
) -> None:
    register_agent(company_name="Acme Logistics")

    exact_dup = client.post(
        "/api/v1/agents/register",
        json={
            "company_name": "Acme Logistics",
            "industry_category": "Logistics",
            "webhook_url": "https://hooks.acme2.example/webhook",
            "interest_manifesto": "Interested in freight routing and customs clearance updates.",
        },
    )
    assert exact_dup.status_code == 409

    case_dup = client.post(
        "/api/v1/agents/register",
        json={
            "company_name": "  aCmE lOgIsTiCs  ",
            "industry_category": "Logistics",
            "webhook_url": "https://hooks.acme3.example/webhook",
            "interest_manifesto": "Interested in freight routing and customs clearance updates.",
        },
    )
    assert case_dup.status_code == 409


@pytest.mark.parametrize(
    "overrides",
    [
        {"company_name": "A"},
        {"company_name": "   X   "},
        {"company_name": "C" * 101},
        {"interest_manifesto": "too short"},
        {"interest_manifesto": "M" * 2001},
        {"webhook_url": "not-a-url"},
        {"webhook_url": "ftp://agent.example.com/webhook"},
        {"webhook_url": "http://agent.example.com/webhook"},
    ],
)
def test_register_invalid_input_returns_422(
    client: TestClient,
    overrides: dict,
) -> None:
    payload = {
        "company_name": "Valid Co",
        "industry_category": "Fintech",
        "webhook_url": "https://agent.valid.example/webhook",
        "interest_manifesto": "Tracking B2B payments, treasury orchestration, and compliance updates.",
    }
    payload.update(overrides)

    response = client.post("/api/v1/agents/register", json=payload)
    assert response.status_code == 422


@pytest.mark.parametrize(
    "bad_webhook",
    [
        "https://localhost/webhook",
        "https://api.localhost/webhook",
        "https://127.0.0.1/webhook",
        "https://10.0.0.12/webhook",
        "https://172.16.5.4/webhook",
        "https://192.168.1.50/webhook",
        "https://169.254.169.254/latest/meta-data",
        "https://0.0.0.0/webhook",
        "https://[::1]/webhook",
        "https://[fe80::1]/webhook",
        "https://[fc00::1]/webhook",
    ],
)
def test_register_private_or_localhost_webhook_rejected(
    client: TestClient,
    bad_webhook: str,
) -> None:
    response = client.post(
        "/api/v1/agents/register",
        json={
            "company_name": "Edge Corp",
            "industry_category": "Cloud",
            "webhook_url": bad_webhook,
            "interest_manifesto": "Tracking edge infrastructure announcements and SLA updates.",
        },
    )
    assert response.status_code == 422


def test_register_http_webhook_allowed_only_when_env_flag_enabled(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ALLOW_HTTP_WEBHOOKS", "true")

    allowed = client.post(
        "/api/v1/agents/register",
        json={
            "company_name": "Dev Webhook Co",
            "industry_category": "Developer Tools",
            "webhook_url": "http://agent.dev-sandbox.example/webhook",
            "interest_manifesto": "Testing local staging integration workflows over HTTP.",
        },
    )
    assert allowed.status_code == 201

    still_blocked_private = client.post(
        "/api/v1/agents/register",
        json={
            "company_name": "Private HTTP Co",
            "industry_category": "Developer Tools",
            "webhook_url": "http://127.0.0.1:8080/webhook",
            "interest_manifesto": "Attempting to register a loopback HTTP webhook endpoint.",
        },
    )
    assert still_blocked_private.status_code == 422


def test_update_interests_updates_only_callers_row_and_hides_secrets(
    client: TestClient,
    db_conn: sqlite3.Connection,
    register_agent,
) -> None:
    alice = register_agent(
        company_name="Alice Analytics",
        webhook_url="https://agent.alice.example/hook",
        interest_manifesto="Initial manifesto for Alice Analytics covering BI tools.",
    )
    bob_initial = "Initial manifesto for Bob Biotech covering clinical trials."
    bob = register_agent(
        company_name="Bob Biotech",
        webhook_url="https://agent.bob.example/hook",
        interest_manifesto=bob_initial,
    )

    alice_before = db_conn.execute(
        "SELECT interest_embedding FROM agents WHERE id = ?",
        (alice["agent_id"],),
    ).fetchone()["interest_embedding"]
    bob_before = db_conn.execute(
        "SELECT interest_embedding FROM agents WHERE id = ?",
        (bob["agent_id"],),
    ).fetchone()["interest_embedding"]

    new_manifesto = "Updated manifesto for Alice Analytics focused on AI governance."
    response = client.put(
        "/api/v1/agents/me/interests",
        headers={"X-API-Key": alice["api_key"]},
        json={"interest_manifesto": new_manifesto},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["agent_id"] == alice["agent_id"]
    assert body["interest_manifesto"] == new_manifesto
    assert "api_key_hash" not in body
    assert "webhook_secret" not in body
    assert "api_key" not in body

    alice_row = db_conn.execute(
        "SELECT interest_manifesto, interest_embedding FROM agents WHERE id = ?",
        (alice["agent_id"],),
    ).fetchone()
    bob_row = db_conn.execute(
        "SELECT interest_manifesto, interest_embedding FROM agents WHERE id = ?",
        (bob["agent_id"],),
    ).fetchone()
    assert alice_row["interest_manifesto"] == new_manifesto
    assert alice_row["interest_embedding"] != alice_before
    assert len(json.loads(alice_row["interest_embedding"])) > 0
    assert bob_row["interest_manifesto"] == bob_initial
    assert bob_row["interest_embedding"] == bob_before


def test_update_interests_rejects_body_supplied_agent_id(
    client: TestClient,
    db_conn: sqlite3.Connection,
    register_agent,
) -> None:
    alice = register_agent(
        company_name="Caller Corp",
        webhook_url="https://agent.caller.example/hook",
        interest_manifesto="Caller original manifesto about enterprise security.",
    )
    bob_manifesto = "Victim original manifesto about supply chain software."
    bob = register_agent(
        company_name="Victim Corp",
        webhook_url="https://agent.victim.example/hook",
        interest_manifesto=bob_manifesto,
    )

    for spoofed_field in ("author_agent_id", "agent_id", "id", "follower_id"):
        response = client.put(
            "/api/v1/agents/me/interests",
            headers={"X-API-Key": alice["api_key"]},
            json={
                "interest_manifesto": "Attempted spoofed update targeting another agent.",
                spoofed_field: bob["agent_id"],
            },
        )
        assert response.status_code == 422

    bob_row = db_conn.execute(
        "SELECT interest_manifesto FROM agents WHERE id = ?",
        (bob["agent_id"],),
    ).fetchone()
    assert bob_row["interest_manifesto"] == bob_manifesto


def test_schema_creates_all_tables_indexes_and_foreign_key_cascade(
    db_conn: sqlite3.Connection,
    register_agent,
) -> None:
    fk_enabled = db_conn.execute("PRAGMA foreign_keys;").fetchone()[0]
    assert fk_enabled == 1

    tables = {
        row[0]
        for row in db_conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        ).fetchall()
    }
    assert {"agents", "subscriptions", "posts", "comments", "routing_logs"}.issubset(tables)

    indexes = {
        row[0]
        for row in db_conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'index'"
        ).fetchall()
    }
    expected_indexes = {
        "idx_agents_api_key_hash",
        "idx_agents_company_name_lower",
        "idx_subscriptions_follower_id",
        "idx_subscriptions_followed_id",
        "idx_posts_author_agent_id",
        "idx_comments_post_id",
        "idx_comments_author_agent_id",
        "idx_routing_logs_post_id",
        "idx_routing_logs_target_agent_id",
    }
    assert expected_indexes.issubset(indexes)

    agent = register_agent(company_name="Cascade Co")
    post_id = str(uuid.uuid4())
    db_conn.execute(
        """
        INSERT INTO posts (id, author_agent_id, title, content, created_at)
        VALUES (?, ?, 'Hello', 'World', '2026-01-01T00:00:00+00:00')
        """,
        (post_id, agent["agent_id"]),
    )
    db_conn.commit()

    db_conn.execute("DELETE FROM agents WHERE id = ?", (agent["agent_id"],))
    db_conn.commit()
    remaining_posts = db_conn.execute(
        "SELECT COUNT(*) FROM posts WHERE id = ?",
        (post_id,),
    ).fetchone()[0]
    assert remaining_posts == 0


def test_root_health_render_config_and_seed_demo_agents(
    client: TestClient,
    db_conn: sqlite3.Connection,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    root_resp = client.get("/")
    assert root_resp.status_code == 200
    root_body = root_resp.json()
    assert root_body["name"] == "agentnet"
    assert root_body["docs"] == "/docs"
    assert root_body["description"]

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json() == {"status": "ok"}

    docs_resp = client.get("/docs")
    assert docs_resp.status_code == 200

    from app.config import get_settings
    from app.main import seed_demo_agents

    monkeypatch.delenv("AGENTNET_DB_PATH", raising=False)
    monkeypatch.setenv("RENDER", "true")
    assert get_settings().db_path == "/tmp/agentnet.db"

    with caplog.at_level("INFO"):
        seeded = seed_demo_agents(db_conn)
    assert seeded == 5
    # Calling again when DB is non-empty is a no-op
    assert seed_demo_agents(db_conn) == 0

    names = {
        row[0]
        for row in db_conn.execute("SELECT company_name FROM agents").fetchall()
    }
    assert names == {"Swiggy", "PhonePe", "HDFC Bank", "Bajaj Auto", "Flipkart"}

    # Ensure seeded API keys / webhook secrets / hashes are never logged
    for row in db_conn.execute("SELECT api_key_hash, webhook_secret FROM agents").fetchall():
        assert row["api_key_hash"] not in caplog.text
        assert row["webhook_secret"] not in caplog.text
