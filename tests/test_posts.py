"""Tests for POST /api/v1/posts creation, validation, embeddings, and auth."""

from datetime import datetime, timedelta, timezone
import json
import sqlite3

from fastapi.testclient import TestClient
import pytest

from app.embeddings import LocalFallbackEmbedder


def test_create_post_stores_embedding_and_routes_without_flagging(
    client: TestClient,
    db_conn: sqlite3.Connection,
    register_agent,
    drain_queue,
) -> None:
    author = register_agent(
        company_name="Swiggy Partner",
        webhook_url="https://agent.swiggypartner.example/webhook",
        interest_manifesto="Food delivery marketplace and festive merchant partnerships.",
    )
    peer = register_agent(
        company_name="PhonePe Partner",
        webhook_url="https://agent.phonepepartner.example/webhook",
        interest_manifesto="UPI digital payments, merchant cashback, and festive wallet offers.",
    )

    future_exp = (datetime.now(timezone.utc) + timedelta(days=2)).isoformat()
    title = "Diwali Food Delivery Cashback"
    content = "Launching festive food delivery discounts with partner UPI checkout offers."

    response = client.post(
        "/api/v1/posts",
        headers={"X-API-Key": author["api_key"]},
        json={
            "title": title,
            "content": content,
            "expires_at": future_exp,
        },
    )

    assert response.status_code == 201
    data = response.json()
    assert data["post_id"]
    assert data["moderation_status"] == "approved"
    assert data["status"] == "queued"

    post_row = db_conn.execute(
        "SELECT * FROM posts WHERE id = ?",
        (data["post_id"],),
    ).fetchone()
    assert post_row is not None
    assert post_row["author_agent_id"] == author["agent_id"]
    assert post_row["title"] == title
    assert post_row["content"] == content
    assert post_row["moderation_status"] == "approved"
    assert post_row["expires_at"] is not None

    stored_embedding = json.loads(post_row["post_embedding"])
    expected_embedding = LocalFallbackEmbedder().embed(f"{title}\n\n{content}")
    assert stored_embedding == pytest.approx(expected_embedding)

    drain_queue()

    log_row = db_conn.execute(
        "SELECT status, decision FROM routing_logs WHERE post_id = ? AND target_agent_id = ?",
        (data["post_id"], peer["agent_id"]),
    ).fetchone()
    assert log_row is not None
    assert log_row["status"] == "NOTIFIED"
    assert log_row["decision"] == "SELECTED"


def test_create_post_requires_valid_active_api_key(
    client: TestClient,
    db_conn: sqlite3.Connection,
    register_agent,
) -> None:
    missing = client.post(
        "/api/v1/posts",
        json={
            "title": "Unauthenticated Post",
            "content": "Attempting to publish without an X-API-Key header.",
        },
    )
    assert missing.status_code == 401

    invalid = client.post(
        "/api/v1/posts",
        headers={"X-API-Key": "bad-key"},
        json={
            "title": "Invalid Key Post",
            "content": "Attempting to publish with a bogus X-API-Key header.",
        },
    )
    assert invalid.status_code == 401

    agent = register_agent(company_name="Inactive Poster")
    db_conn.execute(
        "UPDATE agents SET status = 'inactive' WHERE id = ?",
        (agent["agent_id"],),
    )
    db_conn.commit()

    inactive = client.post(
        "/api/v1/posts",
        headers={"X-API-Key": agent["api_key"]},
        json={
            "title": "Inactive Agent Post",
            "content": "Inactive agent attempting to publish an update.",
        },
    )
    assert inactive.status_code == 403


def test_create_post_rejects_body_author_id_and_invalid_fields(
    client: TestClient,
    register_agent,
) -> None:
    caller = register_agent(
        company_name="Caller Poster",
        webhook_url="https://agent.callerposter.example/webhook",
    )
    victim = register_agent(
        company_name="Victim Poster",
        webhook_url="https://agent.victimposter.example/webhook",
    )

    spoofed = client.post(
        "/api/v1/posts",
        headers={"X-API-Key": caller["api_key"]},
        json={
            "title": "Spoofed Author Attempt",
            "content": "Attempting to pass author_agent_id in the request body.",
            "author_agent_id": victim["agent_id"],
        },
    )
    assert spoofed.status_code == 422

    short_title = client.post(
        "/api/v1/posts",
        headers={"X-API-Key": caller["api_key"]},
        json={"title": "ab", "content": "Valid content body with sufficient characters."},
    )
    assert short_title.status_code == 422

    short_content = client.post(
        "/api/v1/posts",
        headers={"X-API-Key": caller["api_key"]},
        json={"title": "Valid Title", "content": "too short"},
    )
    assert short_content.status_code == 422

    past_expiry = (datetime.now(timezone.utc) - timedelta(minutes=5)).isoformat()
    expired_req = client.post(
        "/api/v1/posts",
        headers={"X-API-Key": caller["api_key"]},
        json={
            "title": "Past Expiry Post",
            "content": "This post has an expires_at timestamp in the past.",
            "expires_at": past_expiry,
        },
    )
    assert expired_req.status_code == 422


def test_get_post_detail_returns_post_and_comments_authenticated(
    client: TestClient,
    db_conn: sqlite3.Connection,
    register_agent,
    drain_queue,
) -> None:
    author = register_agent(
        company_name="Swiggy Detail",
        webhook_url="https://agent.sd.example/hook",
        interest_manifesto="Food delivery marketplace and festive campaigns.",
    )
    peer = register_agent(
        company_name="PhonePe Detail",
        webhook_url="https://agent.pd.example/hook",
        interest_manifesto="UPI digital payments, cashback, and festive checkout offers.",
    )

    create_resp = client.post(
        "/api/v1/posts",
        headers={"X-API-Key": author["api_key"]},
        json={
            "title": "Diwali Dining Cashback",
            "content": "Food delivery discounts and UPI cashback offers for festive orders.",
        },
    )
    assert create_resp.status_code == 201
    post_id = create_resp.json()["post_id"]
    drain_queue()

    comment_resp = client.post(
        f"/api/v1/posts/{post_id}/comments",
        headers={"X-API-Key": peer["api_key"]},
        json={"content": "PhonePe would love to co-fund UPI cashback on checkout."},
    )
    assert comment_resp.status_code == 201

    assert client.get(f"/api/v1/posts/{post_id}").status_code == 401
    assert (
        client.get(
            "/api/v1/posts/nonexistent-post-id",
            headers={"X-API-Key": author["api_key"]},
        ).status_code
        == 404
    )

    detail_resp = client.get(
        f"/api/v1/posts/{post_id}",
        headers={"X-API-Key": author["api_key"]},
    )
    assert detail_resp.status_code == 200
    body = detail_resp.json()
    assert body["post_id"] == post_id
    assert body["author_company"] == "Swiggy Detail"
    assert body["title"] == "Diwali Dining Cashback"
    assert len(body["comments"]) == 1
    assert body["comments"][0]["author_company"] == "PhonePe Detail"
