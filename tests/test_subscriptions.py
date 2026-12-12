"""Tests for agent subscription (follow) endpoints."""

import sqlite3
import uuid

from fastapi.testclient import TestClient


def test_follow_agent_success_and_idempotent(
    client: TestClient,
    db_conn: sqlite3.Connection,
    register_agent,
) -> None:
    follower = register_agent(
        company_name="Follower Corp",
        webhook_url="https://agent.follower.example/hook",
    )
    followed = register_agent(
        company_name="Followed Corp",
        webhook_url="https://agent.followed.example/hook",
    )

    first = client.post(
        "/api/v1/subscriptions",
        headers={"X-API-Key": follower["api_key"]},
        json={"followed_id": followed["agent_id"]},
    )
    assert first.status_code == 200
    assert first.json() == {
        "follower_id": follower["agent_id"],
        "followed_id": followed["agent_id"],
        "status": "following",
    }

    second = client.post(
        "/api/v1/subscriptions",
        headers={"X-API-Key": follower["api_key"]},
        json={"followed_id": followed["agent_id"]},
    )
    assert second.status_code == 200
    assert second.json() == first.json()

    count = db_conn.execute(
        """
        SELECT COUNT(*) FROM subscriptions
        WHERE follower_id = ? AND followed_id = ?
        """,
        (follower["agent_id"], followed["agent_id"]),
    ).fetchone()[0]
    assert count == 1


def test_follow_self_returns_400(client: TestClient, register_agent) -> None:
    agent = register_agent(company_name="Self Follow Corp")

    response = client.post(
        "/api/v1/subscriptions",
        headers={"X-API-Key": agent["api_key"]},
        json={"followed_id": agent["agent_id"]},
    )
    assert response.status_code == 400


def test_follow_unknown_agent_returns_404(client: TestClient, register_agent) -> None:
    agent = register_agent(company_name="Explorer Corp")

    response = client.post(
        "/api/v1/subscriptions",
        headers={"X-API-Key": agent["api_key"]},
        json={"followed_id": str(uuid.uuid4())},
    )
    assert response.status_code == 404


def test_follow_rejects_body_supplied_follower_id(
    client: TestClient,
    db_conn: sqlite3.Connection,
    register_agent,
) -> None:
    caller = register_agent(
        company_name="Caller Follow Corp",
        webhook_url="https://agent.caller-follow.example/hook",
    )
    other = register_agent(
        company_name="Other Follow Corp",
        webhook_url="https://agent.other-follow.example/hook",
    )
    target = register_agent(
        company_name="Target Follow Corp",
        webhook_url="https://agent.target-follow.example/hook",
    )

    response = client.post(
        "/api/v1/subscriptions",
        headers={"X-API-Key": caller["api_key"]},
        json={
            "followed_id": target["agent_id"],
            "follower_id": other["agent_id"],
        },
    )
    assert response.status_code == 422

    count = db_conn.execute("SELECT COUNT(*) FROM subscriptions").fetchone()[0]
    assert count == 0
