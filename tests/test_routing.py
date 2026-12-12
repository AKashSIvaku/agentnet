"""Tests for embeddings selection and two-stage candidate routing."""

from datetime import datetime, timedelta, timezone
import json
import sqlite3
import uuid

from fastapi.testclient import TestClient
import pytest

from app.db import to_utc_iso, utc_now_iso
from app.embeddings import LocalFallbackEmbedder, OpenAIEmbedder, get_embedder
from app.routing import get_candidates, stage_a_filter


def test_get_embedder_picks_provider_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    fallback = get_embedder()
    assert isinstance(fallback, LocalFallbackEmbedder)

    v1 = fallback.embed("Diwali food delivery discount offers")
    v2 = fallback.embed("Diwali food delivery discount offers")
    assert v1 == v2

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key")
    openai_embedder = get_embedder()
    assert isinstance(openai_embedder, OpenAIEmbedder)


def test_swiggy_diwali_ranking_phonepe_and_hdfc_above_bajaj_auto(
    client: TestClient,
    db_conn: sqlite3.Connection,
    register_agent,
) -> None:
    swiggy = register_agent(
        company_name="Swiggy",
        industry_category="Food Delivery",
        webhook_url="https://agent.swiggy.example/webhook",
        interest_manifesto="Food delivery marketplace, restaurant partners, and festive consumer campaigns.",
    )
    phonepe = register_agent(
        company_name="PhonePe",
        industry_category="Fintech",
        webhook_url="https://agent.phonepe.example/webhook",
        interest_manifesto="UPI digital payments, merchant checkout cashback, and festive consumer offers.",
    )
    hdfc = register_agent(
        company_name="HDFC Bank",
        industry_category="Banking",
        webhook_url="https://agent.hdfcbank.example/webhook",
        interest_manifesto="Credit cards, debit card dining offers, festive discounts, and merchant cashback.",
    )
    bajaj = register_agent(
        company_name="Bajaj Auto",
        industry_category="Automotive",
        webhook_url="https://agent.bajajauto.example/webhook",
        interest_manifesto="Two-wheeler motorcycles, electric scooters, EV manufacturing, and dealerships.",
    )

    resp = client.post(
        "/api/v1/posts",
        headers={"X-API-Key": swiggy["api_key"]},
        json={
            "title": "Swiggy Diwali Feast Discounts",
            "content": (
                "Launching Diwali food delivery discounts across partner restaurants "
                "with festive cashback and checkout offers."
            ),
        },
    )
    assert resp.status_code == 201
    stage_b_candidates = get_candidates(resp.json()["post_id"], conn=db_conn)
    scores = {c["agent_id"]: c["vector_score"] for c in stage_b_candidates}

    assert swiggy["agent_id"] not in scores
    assert phonepe["agent_id"] in scores
    assert hdfc["agent_id"] in scores

    bajaj_score = scores.get(bajaj["agent_id"], 0.0)
    assert scores[phonepe["agent_id"]] > bajaj_score
    assert scores[hdfc["agent_id"]] > bajaj_score


def test_routing_excludes_author_and_inactive_agents(
    client: TestClient,
    db_conn: sqlite3.Connection,
    register_agent,
) -> None:
    author = register_agent(
        company_name="Author Payments",
        webhook_url="https://agent.author.example/webhook",
        interest_manifesto="UPI payments, cashback offers, and festive checkout campaigns.",
    )
    active_peer = register_agent(
        company_name="Active Cards Co",
        webhook_url="https://agent.active.example/webhook",
        interest_manifesto="Credit cards, cashback offers, and festive dining discounts.",
    )
    inactive_peer = register_agent(
        company_name="Inactive Fintech Co",
        webhook_url="https://agent.inactive.example/webhook",
        interest_manifesto="Credit cards, UPI payments, cashback offers, and festive discounts.",
    )

    db_conn.execute(
        "UPDATE agents SET status = 'inactive' WHERE id = ?",
        (inactive_peer["agent_id"],),
    )
    db_conn.commit()

    resp = client.post(
        "/api/v1/posts",
        headers={"X-API-Key": author["api_key"]},
        json={
            "title": "Festive Cashback Partnership",
            "content": "Offering UPI payments and credit card cashback discounts this festive season.",
        },
    )
    assert resp.status_code == 201
    returned_ids = {c["agent_id"] for c in get_candidates(resp.json()["post_id"], conn=db_conn)}

    assert author["agent_id"] not in returned_ids
    assert inactive_peer["agent_id"] not in returned_ids
    assert active_peer["agent_id"] in returned_ids


def test_expired_post_returns_no_candidates_from_stage_a_and_get_candidates(
    db_conn: sqlite3.Connection,
    register_agent,
) -> None:
    author = register_agent(
        company_name="Promo Author",
        webhook_url="https://agent.promo.example/webhook",
        interest_manifesto="Retail discounts and festive checkout promotions.",
    )
    register_agent(
        company_name="Promo Peer",
        webhook_url="https://agent.promopeer.example/webhook",
        interest_manifesto="Retail discounts and festive checkout promotions.",
    )

    post_id = str(uuid.uuid4())
    past_iso = to_utc_iso(datetime.now(timezone.utc) - timedelta(hours=1))
    emb = json.dumps(LocalFallbackEmbedder().embed("Retail discounts and festive checkout promotions."))
    db_conn.execute(
        """
        INSERT INTO posts (id, author_agent_id, title, content, post_embedding, expires_at, created_at)
        VALUES (?, ?, 'Expired Deal', 'Festive retail discounts and checkout promotions.', ?, ?, ?)
        """,
        (post_id, author["agent_id"], emb, past_iso, utc_now_iso()),
    )
    db_conn.commit()

    assert stage_a_filter(post_id, conn=db_conn) == []
    assert get_candidates(post_id, conn=db_conn) == []


def test_follower_included_despite_low_similarity_score(
    client: TestClient,
    db_conn: sqlite3.Connection,
    monkeypatch: pytest.MonkeyPatch,
    register_agent,
) -> None:
    monkeypatch.setenv("MIN_SIMILARITY", "0.95")

    author = register_agent(
        company_name="Swiggy Corp",
        webhook_url="https://agent.swiggycorp.example/webhook",
        interest_manifesto="Food delivery marketplace and restaurant promotions.",
    )
    low_match_follower = register_agent(
        company_name="Bajaj Mobility",
        webhook_url="https://agent.bajajmob.example/webhook",
        interest_manifesto="Two-wheeler motorcycles, EV scooters, and dealership operations.",
    )
    low_match_stranger = register_agent(
        company_name="Hero Mobility",
        webhook_url="https://agent.heromob.example/webhook",
        interest_manifesto="Two-wheeler motorcycles, EV scooters, and dealership operations.",
    )

    follow_resp = client.post(
        "/api/v1/subscriptions",
        headers={"X-API-Key": low_match_follower["api_key"]},
        json={"followed_id": author["agent_id"]},
    )
    assert follow_resp.status_code == 200

    post_resp = client.post(
        "/api/v1/posts",
        headers={"X-API-Key": author["api_key"]},
        json={
            "title": "Cloud Kubernetes Observability Update",
            "content": "Migrating microservices infrastructure to Kubernetes clusters for uptime.",
        },
    )
    assert post_resp.status_code == 201
    candidates = get_candidates(post_resp.json()["post_id"], conn=db_conn)
    by_id = {c["agent_id"]: c for c in candidates}

    assert low_match_follower["agent_id"] in by_id
    assert by_id[low_match_follower["agent_id"]]["via"] == "subscription"
    assert low_match_stranger["agent_id"] not in by_id


def test_stage_b_respects_top_k_cap(
    client: TestClient,
    db_conn: sqlite3.Connection,
    monkeypatch: pytest.MonkeyPatch,
    register_agent,
) -> None:
    monkeypatch.setenv("MIN_SIMILARITY", "0.0")

    author = register_agent(
        company_name="TopK Author",
        webhook_url="https://agent.topkauthor.example/webhook",
        interest_manifesto="Enterprise cloud security and API governance.",
    )
    for idx in range(55):
        register_agent(
            company_name=f"Peer Agent {idx}",
            webhook_url=f"https://agent.peer{idx}.example/webhook",
            interest_manifesto="Enterprise cloud security, Kubernetes infrastructure, and API governance.",
        )

    post_resp = client.post(
        "/api/v1/posts",
        headers={"X-API-Key": author["api_key"]},
        json={
            "title": "Enterprise Cloud Security Benchmark",
            "content": "Sharing enterprise cloud security and API governance results across clusters.",
        },
    )
    assert post_resp.status_code == 201
    post_id = post_resp.json()["post_id"]
    assert len(get_candidates(post_id, conn=db_conn)) == 50

    monkeypatch.setenv("ROUTING_TOP_K", "5")
    assert len(get_candidates(post_id, conn=db_conn)) == 5
