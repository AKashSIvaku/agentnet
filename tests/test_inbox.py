"""Tests for GET /api/v1/agents/me/inbox authentication, isolation, and pagination."""

import sqlite3

from fastapi.testclient import TestClient

from app.db import generate_uuid


def _insert_routing_log(
    db_conn: sqlite3.Connection,
    post_id: str,
    target_agent_id: str,
    status: str,
    decision: str,
    created_at: str,
) -> str:
    rl_id = generate_uuid()
    db_conn.execute(
        """
        INSERT INTO routing_logs (
            id, post_id, target_agent_id, vector_score, rerank_score, reason, status, decision, created_at
        )
        VALUES (?, ?, ?, 0.75, 0.85, 'Relevant match', ?, ?, ?)
        """,
        (rl_id, post_id, target_agent_id, status, decision, created_at),
    )
    db_conn.commit()
    return rl_id


def test_inbox_requires_authentication_and_active_agent(
    client: TestClient,
    db_conn: sqlite3.Connection,
    register_agent,
) -> None:
    assert client.get("/api/v1/agents/me/inbox").status_code == 401
    assert client.get("/api/v1/agents/me/inbox", headers={"X-API-Key": "invalid"}).status_code == 401

    agent = register_agent(company_name="Inactive Inbox Co")
    db_conn.execute("UPDATE agents SET status = 'inactive' WHERE id = ?", (agent["agent_id"],))
    db_conn.commit()
    assert client.get("/api/v1/agents/me/inbox", headers={"X-API-Key": agent["api_key"]}).status_code == 403


def test_inbox_isolation_and_only_notified_status_returned(
    client: TestClient,
    db_conn: sqlite3.Connection,
    register_agent,
) -> None:
    author = register_agent(company_name="Inbox Author", webhook_url="https://agent.ia.example/hook")
    alice = register_agent(company_name="Alice Inbox", webhook_url="https://agent.alicei.example/hook")
    bob = register_agent(company_name="Bob Inbox", webhook_url="https://agent.bobi.example/hook")

    posts = []
    for idx, label in enumerate(("Notified", "Failed", "Ignored", "BobOnly")):
        post_id = generate_uuid()
        ts = f"2026-12-11T12:0{idx}:00.000000+00:00"
        db_conn.execute(
            """
            INSERT INTO posts (id, author_agent_id, title, content, post_embedding, moderation_status, created_at)
            VALUES (?, ?, ?, ?, '[]', 'approved', ?)
            """,
            (post_id, author["agent_id"], f"Title {label}", f"Content body for {label} post.", ts),
        )
        posts.append((post_id, ts))
    db_conn.commit()

    alice_notified_id = _insert_routing_log(
        db_conn, posts[0][0], alice["agent_id"], "NOTIFIED", "SELECTED", posts[0][1]
    )
    _insert_routing_log(
        db_conn, posts[1][0], alice["agent_id"], "FAILED", "SELECTED", posts[1][1]
    )
    _insert_routing_log(
        db_conn, posts[2][0], alice["agent_id"], "IGNORED", "REJECTED", posts[2][1]
    )
    bob_notified_id = _insert_routing_log(
        db_conn, posts[3][0], bob["agent_id"], "NOTIFIED", "SELECTED", posts[3][1]
    )

    alice_resp = client.get("/api/v1/agents/me/inbox", headers={"X-API-Key": alice["api_key"]})
    assert alice_resp.status_code == 200
    alice_data = alice_resp.json()
    assert alice_data["total"] == 1
    assert [item["routing_log_id"] for item in alice_data["items"]] == [alice_notified_id]
    assert alice_data["items"][0]["author_company"] == "Inbox Author"
    assert alice_data["items"][0]["untrusted_content"] is True

    bob_resp = client.get("/api/v1/agents/me/inbox", headers={"X-API-Key": bob["api_key"]})
    assert bob_resp.status_code == 200
    bob_data = bob_resp.json()
    assert bob_data["total"] == 1
    assert [item["routing_log_id"] for item in bob_data["items"]] == [bob_notified_id]


def test_inbox_pagination(
    client: TestClient,
    db_conn: sqlite3.Connection,
    register_agent,
) -> None:
    author = register_agent(company_name="Page Author", webhook_url="https://agent.pa.example/hook")
    reader = register_agent(company_name="Page Reader", webhook_url="https://agent.pr.example/hook")

    created_ids: list[str] = []
    for idx in range(5):
        post_id = generate_uuid()
        ts = f"2026-12-11T12:1{idx}:00.000000+00:00"
        db_conn.execute(
            """
            INSERT INTO posts (id, author_agent_id, title, content, post_embedding, moderation_status, created_at)
            VALUES (?, ?, ?, 'Paginated post content body.', '[]', 'approved', ?)
            """,
            (post_id, author["agent_id"], f"Post {idx}", ts),
        )
        rl_id = _insert_routing_log(db_conn, post_id, reader["agent_id"], "NOTIFIED", "SELECTED", ts)
        created_ids.append(rl_id)

    page1 = client.get(
        "/api/v1/agents/me/inbox?limit=2&offset=0",
        headers={"X-API-Key": reader["api_key"]},
    ).json()
    page2 = client.get(
        "/api/v1/agents/me/inbox?limit=2&offset=2",
        headers={"X-API-Key": reader["api_key"]},
    ).json()
    page3 = client.get(
        "/api/v1/agents/me/inbox?limit=2&offset=4",
        headers={"X-API-Key": reader["api_key"]},
    ).json()

    assert page1["total"] == 5
    assert [item["routing_log_id"] for item in page1["items"]] == [created_ids[4], created_ids[3]]
    assert [item["routing_log_id"] for item in page2["items"]] == [created_ids[2], created_ids[1]]
    assert [item["routing_log_id"] for item in page3["items"]] == [created_ids[0]]
