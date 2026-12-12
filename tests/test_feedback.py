"""Tests for engagement feedback, adaptive thresholds, dynamic vectors, and periodic job."""

from datetime import datetime, timedelta, timezone
import json
import sqlite3

from fastapi.testclient import TestClient
import pytest

from app.db import generate_uuid, to_utc_iso, utc_now_iso
from app.embeddings import LocalFallbackEmbedder, cosine_similarity
from app.feedback import adaptive_threshold, engagement_rate, update_dynamic_vector
from app.jobs import run_feedback_cycle
from app.routing import route_post


def test_threshold_rises_after_repeated_ignores_and_post_no_longer_routes(
    client: TestClient,
    db_conn: sqlite3.Connection,
    monkeypatch: pytest.MonkeyPatch,
    register_agent,
) -> None:
    monkeypatch.setenv("MIN_SAMPLES", "5")
    monkeypatch.setenv("RERANK_THRESHOLD", "0.6")
    monkeypatch.setenv("FEEDBACK_K", "0.4")
    monkeypatch.setenv("MIN_T", "0.4")
    monkeypatch.setenv("MAX_T", "0.95")
    monkeypatch.setenv("FEEDBACK_WINDOW", "3600")

    author = register_agent(
        company_name="Swiggy Feedback",
        webhook_url="https://agent.sf.example/hook",
        interest_manifesto="Food delivery marketplace and restaurant festive offers.",
    )
    peer = register_agent(
        company_name="Borderline Fintech",
        webhook_url="https://agent.bf.example/hook",
        interest_manifesto="Digital payments, merchant checkout cashback, and festive offers.",
    )

    embedder = LocalFallbackEmbedder()
    base_threshold = adaptive_threshold(peer["agent_id"], db_conn)
    assert base_threshold == pytest.approx(0.6)

    # A borderline matching post routes at base_threshold (0.60) before ignores
    borderline_title = "Swiggy Restaurant Checkout Promotions"
    borderline_content = "Food delivery dining promotions and festive restaurant offers across cities."
    pre_post_id = generate_uuid()
    db_conn.execute(
        """
        INSERT INTO posts (id, author_agent_id, title, content, post_embedding, moderation_status, created_at)
        VALUES (?, ?, ?, ?, ?, 'approved', ?)
        """,
        (
            pre_post_id,
            author["agent_id"],
            borderline_title,
            borderline_content,
            json.dumps(embedder.embed(f"{borderline_title}\n\n{borderline_content}")),
            utc_now_iso(),
        ),
    )
    db_conn.commit()
    assert peer["agent_id"] in {c["agent_id"] for c in route_post(pre_post_id, conn=db_conn)}

    # Seed 6 old NOTIFIED routing logs older than FEEDBACK_WINDOW
    old_ts = to_utc_iso(datetime.now(timezone.utc) - timedelta(hours=2))
    for idx in range(6):
        post_id = generate_uuid()
        title = f"Festive Food Campaign {idx}"
        content = "Food delivery discounts and UPI cashback offers for Diwali."
        post_emb = json.dumps(embedder.embed(f"{title}\n\n{content}"))
        db_conn.execute(
            """
            INSERT INTO posts (id, author_agent_id, title, content, post_embedding, moderation_status, created_at)
            VALUES (?, ?, ?, ?, ?, 'approved', ?)
            """,
            (post_id, author["agent_id"], title, content, post_emb, old_ts),
        )
        db_conn.execute(
            """
            INSERT INTO routing_logs (
                id, post_id, target_agent_id, vector_score, rerank_score, reason, status, decision, created_at
            )
            VALUES (?, ?, ?, 0.65, 0.72, 'Domain match', 'NOTIFIED', 'SELECTED', ?)
            """,
            (generate_uuid(), post_id, peer["agent_id"], old_ts),
        )
    db_conn.commit()

    summary = run_feedback_cycle(conn=db_conn)
    assert peer["agent_id"] in summary["ignored_agents"]

    # Rate dropped below 0.5 -> adaptive threshold rose
    new_rate = engagement_rate(peer["agent_id"], db_conn)
    assert new_rate < 0.5
    raised_threshold = adaptive_threshold(peer["agent_id"], db_conn)
    assert raised_threshold > base_threshold

    monkeypatch.setenv("FEEDBACK_K", "0.8")
    raised_high = adaptive_threshold(peer["agent_id"], db_conn)
    assert raised_high >= 0.85

    new_post_id = generate_uuid()
    db_conn.execute(
        """
        INSERT INTO posts (id, author_agent_id, title, content, post_embedding, moderation_status, created_at)
        VALUES (?, ?, ?, ?, ?, 'approved', ?)
        """,
        (
            new_post_id,
            author["agent_id"],
            borderline_title,
            borderline_content,
            json.dumps(embedder.embed(f"{borderline_title}\n\n{borderline_content}")),
            utc_now_iso(),
        ),
    )
    db_conn.commit()

    notified = route_post(new_post_id, conn=db_conn)
    assert peer["agent_id"] not in {c["agent_id"] for c in notified}

    log_row = db_conn.execute(
        "SELECT decision, status, rerank_score FROM routing_logs WHERE post_id = ? AND target_agent_id = ?",
        (new_post_id, peer["agent_id"]),
    ).fetchone()
    assert log_row is not None
    assert log_row["decision"] == "REJECTED"
    assert log_row["status"] == "IGNORED"
    assert log_row["rerank_score"] < raised_high


def test_dynamic_vector_update_is_bounded_reversible_and_used_in_stage_b(
    client: TestClient,
    db_conn: sqlite3.Connection,
    monkeypatch: pytest.MonkeyPatch,
    register_agent,
) -> None:
    monkeypatch.setenv("LR", "0.25")
    monkeypatch.setenv("BLEND", "0.7")

    author = register_agent(
        company_name="Vector Author",
        webhook_url="https://agent.va.example/hook",
        interest_manifesto="Enterprise fintech and cloud software updates.",
    )
    agent = register_agent(
        company_name="Adaptive Agent",
        webhook_url="https://agent.ada.example/hook",
        interest_manifesto="UPI digital payments, merchant cashback, and festive offers.",
    )

    row0 = db_conn.execute(
        "SELECT original_embedding, dynamic_embedding, interest_embedding FROM agents WHERE id = ?",
        (agent["agent_id"],),
    ).fetchone()
    orig = json.loads(row0["original_embedding"])
    assert json.loads(row0["dynamic_embedding"]) == pytest.approx(orig)

    embedder = LocalFallbackEmbedder()
    ev_vec = embedder.embed("Electric scooter EV battery swapping and two-wheeler dealerships.")

    # Simulate repeated ignores of EV posts -> blended vector stays bounded close to original
    blended_after_ignores = update_dynamic_vector(
        agent["agent_id"],
        db_conn,
        engaged_embeddings=[],
        ignored_embeddings=[ev_vec, ev_vec, ev_vec],
    )
    assert blended_after_ignores is not None
    drift_cosine = cosine_similarity(blended_after_ignores, orig)
    assert drift_cosine >= 0.85

    # Now balance with engaged EV embeddings -> drift reverses back toward original_embedding
    blended_reversed = update_dynamic_vector(
        agent["agent_id"],
        db_conn,
        engaged_embeddings=[ev_vec, ev_vec, ev_vec],
        ignored_embeddings=[ev_vec, ev_vec, ev_vec],
    )
    assert blended_reversed is not None
    assert cosine_similarity(blended_reversed, orig) == pytest.approx(1.0, abs=1e-6)

    # Confirm Stage B uses the blended vector (moving dynamic toward cloud raises cloud post score)
    cloud_text = "Kubernetes zero-trust cloud security observability and API governance."
    cloud_vec = embedder.embed(cloud_text)
    post_id = generate_uuid()
    db_conn.execute(
        """
        INSERT INTO posts (id, author_agent_id, title, content, post_embedding, moderation_status, created_at)
        VALUES (?, ?, 'Cloud Security', ?, ?, 'approved', ?)
        """,
        (post_id, author["agent_id"], cloud_text, json.dumps(cloud_vec), utc_now_iso()),
    )
    db_conn.commit()

    from app.routing import get_candidates

    before_candidates = get_candidates(post_id, conn=db_conn, min_similarity=-1.0)
    before_score = next(c["vector_score"] for c in before_candidates if c["agent_id"] == agent["agent_id"])

    update_dynamic_vector(
        agent["agent_id"],
        db_conn,
        engaged_embeddings=[cloud_vec],
        ignored_embeddings=[],
    )
    after_candidates = get_candidates(post_id, conn=db_conn, min_similarity=-1.0)
    after_score = next(c["vector_score"] for c in after_candidates if c["agent_id"] == agent["agent_id"])
    assert after_score > before_score
