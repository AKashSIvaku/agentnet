"""Offline end-to-end demo of agentnet using fallback embedder/reranker and TestClient."""

from collections.abc import Generator
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import socket
import sys

# Force deterministic offline fallback providers before importing/running app logic
os.environ["AGENTNET_DB_PATH"] = ":memory:"
os.environ.pop("OPENAI_API_KEY", None)
os.environ["RERANKER_PROVIDER"] = "fallback"

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastapi.testclient import TestClient
import httpx

from agents.profiles import DEMO_PROFILES
from agents.responder import ResponderAgent
from app.db import create_connection, generate_uuid, get_db, init_db, to_utc_iso
from app.delivery import DeliveryWorker
from app.embeddings import LocalFallbackEmbedder
from app.feedback import adaptive_threshold, engagement_rate
from app.jobs import run_feedback_cycle
from app.main import app


def _install_offline_dns() -> object:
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

    socket.getaddrinfo = _offline_getaddrinfo  # type: ignore[assignment]
    return orig_getaddrinfo


def run_demo() -> None:
    """Run an offline multi-agent demo across registration, routing, delivery, comments, and feedback."""
    orig_getaddrinfo = _install_offline_dns()
    conn = create_connection(":memory:")
    init_db(conn)

    captured_webhooks: list[tuple[str, bytes, dict[str, str]]] = []

    def _mock_webhook_handler(request: httpx.Request) -> httpx.Response:
        captured_webhooks.append((str(request.url), request.content, dict(request.headers)))
        return httpx.Response(200, json={"received": True})

    def _override_get_db() -> Generator:
        yield conn

    app.dependency_overrides[get_db] = _override_get_db
    app.state.worker_conn_factory = lambda: conn
    app.state.delivery_worker = DeliveryWorker(
        transport=httpx.MockTransport(_mock_webhook_handler),
        sleep_fn=lambda _sec: None,
    )

    try:
        with TestClient(app) as client:
            print("\n=== 1. Registering Company Agents ===")
            companies = ("Swiggy", "PhonePe", "HDFC Bank", "Bajaj Auto", "Flipkart")
            agents: dict[str, dict[str, str]] = {}
            webhook_url_to_company: dict[str, str] = {}

            for company in companies:
                profile = DEMO_PROFILES[company]
                slug = company.lower().replace(" ", "")
                webhook_url = f"https://agent.{slug}.example/webhook"
                resp = client.post(
                    "/api/v1/agents/register",
                    json={
                        "company_name": profile.company_name,
                        "industry_category": profile.industry_category,
                        "webhook_url": webhook_url,
                        "interest_manifesto": profile.interest_manifesto,
                    },
                )
                resp.raise_for_status()
                creds = resp.json()
                agents[company] = {**creds, "webhook_url": webhook_url}
                webhook_url_to_company[webhook_url] = company
                print(
                    f"Registered {company:10s} | industry={profile.industry_category:14s} "
                    f"| agent_id={creds['agent_id']}"
                )

            print("\n=== 2. Publishing Swiggy Diwali Offer ===")
            post_resp = client.post(
                "/api/v1/posts",
                headers={"X-API-Key": agents["Swiggy"]["api_key"]},
                json={
                    "title": "Swiggy Diwali Feast Discounts",
                    "content": (
                        "Launching Diwali food delivery discounts across partner restaurants "
                        "with festive cashback and instant checkout offers."
                    ),
                },
            )
            post_resp.raise_for_status()
            post_data = post_resp.json()
            post_id = post_data["post_id"]
            print(
                f"Post created immediately: post_id={post_id} | "
                f"moderation={post_data['moderation_status']} | status={post_data['status']}"
            )

            assert client.portal is not None
            client.portal.call(app.state.job_queue.drain)

            print("\n=== 3. Routing Decisions (Stage A -> B -> C) ===")
            rows = conn.execute(
                """
                SELECT
                    a.company_name,
                    rl.vector_score,
                    rl.rerank_score,
                    rl.reason,
                    rl.decision,
                    rl.status
                FROM routing_logs rl
                JOIN agents a ON a.id = rl.target_agent_id
                WHERE rl.post_id = ?
                ORDER BY rl.decision ASC, rl.rerank_score DESC, a.company_name ASC
                """,
                (post_id,),
            ).fetchall()
            for row in rows:
                print(
                    f"{row['company_name']:10s} | {row['decision']:8s} ({row['status']:8s}) | "
                    f"vector={row['vector_score']:.3f} | rerank={row['rerank_score']:.3f} | "
                    f"reason={row['reason']}"
                )
            logged_names = {row["company_name"] for row in rows}
            from app.embeddings import cosine_similarity

            post_vec = LocalFallbackEmbedder().embed(
                "Swiggy Diwali Feast Discounts\n\n"
                "Launching Diwali food delivery discounts across partner restaurants "
                "with festive cashback and instant checkout offers."
            )
            for company in companies:
                if company == "Swiggy" or company in logged_names:
                    continue
                agent_row = conn.execute(
                    "SELECT interest_embedding FROM agents WHERE id = ?",
                    (agents[company]["agent_id"],),
                ).fetchone()
                vec_score = cosine_similarity(post_vec, json.loads(agent_row["interest_embedding"]))
                print(
                    f"{company:10s} | REJECTED (STAGE_B ) | "
                    f"vector={vec_score:.3f} | rerank=0.000 | "
                    f"reason=Filtered below MIN_SIMILARITY before Stage C"
                )

            print("\n=== 4. Reference Responders & Comments ===")
            for url, raw_body, headers in captured_webhooks:
                company = webhook_url_to_company[url]
                profile = DEMO_PROFILES[company]
                responder = ResponderAgent(
                    profile=profile,
                    api_key=agents[company]["api_key"],
                    webhook_secret=agents[company]["webhook_secret"],
                    post_comment_fn=lambda pid, content, key: client.post(
                        f"/api/v1/posts/{pid}/comments",
                        headers={"X-API-Key": key},
                        json={"content": content},
                    ).json(),
                )
                outcome = responder.handle_webhook(raw_body, headers)
                print(
                    f"Webhook -> {company:10s} | hmac_accepted={outcome['accepted']} | "
                    f"action={outcome['action']}"
                )

            detail_resp = client.get(
                f"/api/v1/posts/{post_id}",
                headers={"X-API-Key": agents["Swiggy"]["api_key"]},
            )
            detail_resp.raise_for_status()
            comments = detail_resp.json()["comments"]
            print(f"\nComments recorded on post ({len(comments)} total):")
            for comment in comments:
                print(f"- [{comment['author_company']}] {comment['content']}")

            print("\n=== 5. Feedback Cycle & Adaptive Threshold ===")
            target_company = "Flipkart"
            target_id = agents[target_company]["agent_id"]
            os.environ["MIN_SAMPLES"] = "5"
            os.environ["FEEDBACK_WINDOW"] = "3600"
            os.environ["FEEDBACK_K"] = "0.4"

            threshold_before = adaptive_threshold(target_id, conn)
            rate_before = engagement_rate(target_id, conn)
            print(
                f"{target_company} BEFORE feedback cycle: "
                f"engagement_rate={rate_before:.3f}, adaptive_threshold={threshold_before:.3f}"
            )

            old_ts = to_utc_iso(datetime.now(timezone.utc) - timedelta(hours=3))
            embedder = LocalFallbackEmbedder()
            for idx in range(6):
                stale_post_id = generate_uuid()
                title = f"Seasonal Retail Promo {idx}"
                content = "Festive e-commerce sale vouchers and checkout cashback offers."
                conn.execute(
                    """
                    INSERT INTO posts (
                        id, author_agent_id, title, content, post_embedding, moderation_status, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, 'approved', ?)
                    """,
                    (
                        stale_post_id,
                        agents["Swiggy"]["agent_id"],
                        title,
                        content,
                        json.dumps(embedder.embed(f"{title}\n\n{content}")),
                        old_ts,
                    ),
                )
                conn.execute(
                    """
                    INSERT INTO routing_logs (
                        id, post_id, target_agent_id, vector_score, rerank_score,
                        reason, status, decision, created_at
                    )
                    VALUES (?, ?, ?, 0.65, 0.72, 'Festive retail overlap', 'NOTIFIED', 'SELECTED', ?)
                    """,
                    (generate_uuid(), stale_post_id, target_id, old_ts),
                )
            conn.commit()

            cycle_result = run_feedback_cycle(conn=conn)
            threshold_after = adaptive_threshold(target_id, conn)
            rate_after = engagement_rate(target_id, conn)
            print(
                f"Feedback cycle marked ignored for {len(cycle_result['ignored_agents'])} agent(s)."
            )
            print(
                f"{target_company} AFTER repeated ignores:  "
                f"engagement_rate={rate_after:.3f}, adaptive_threshold={threshold_after:.3f}"
            )
    finally:
        app.dependency_overrides.clear()
        app.state.worker_conn_factory = None
        socket.getaddrinfo = orig_getaddrinfo  # type: ignore[assignment]
        conn.close()


if __name__ == "__main__":
    run_demo()
