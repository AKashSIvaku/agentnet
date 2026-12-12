"""Tests for X-API-Key authentication, key hashing, and agent status checks."""

import sqlite3

from fastapi.testclient import TestClient

from app.auth import generate_api_key, hash_api_key, verify_api_key_hash


def test_missing_api_key_returns_401(client: TestClient) -> None:
    interests_resp = client.put(
        "/api/v1/agents/me/interests",
        json={"interest_manifesto": "Manifesto update without any authentication header."},
    )
    assert interests_resp.status_code == 401

    sub_resp = client.post(
        "/api/v1/subscriptions",
        json={"followed_id": "some-agent-id"},
    )
    assert sub_resp.status_code == 401


def test_invalid_api_key_returns_401(client: TestClient, register_agent) -> None:
    register_agent(company_name="Auth Corp")

    response = client.put(
        "/api/v1/agents/me/interests",
        headers={"X-API-Key": "definitely-not-a-valid-api-key"},
        json={"interest_manifesto": "Manifesto update with an invalid API key."},
    )
    assert response.status_code == 401


def test_inactive_agent_returns_403(
    client: TestClient,
    db_conn: sqlite3.Connection,
    register_agent,
) -> None:
    agent = register_agent(company_name="Suspended Corp")
    db_conn.execute(
        "UPDATE agents SET status = 'inactive' WHERE id = ?",
        (agent["agent_id"],),
    )
    db_conn.commit()

    response = client.put(
        "/api/v1/agents/me/interests",
        headers={"X-API-Key": agent["api_key"]},
        json={"interest_manifesto": "Inactive agent attempting to update manifesto."},
    )
    assert response.status_code == 403


def test_key_generation_and_constant_time_hash_verification() -> None:
    raw_key = generate_api_key()
    digest = hash_api_key(raw_key)

    assert len(digest) == 64
    assert verify_api_key_hash(digest, digest) is True
    assert verify_api_key_hash(hash_api_key("wrong-key"), digest) is False
