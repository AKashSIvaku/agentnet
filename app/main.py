"""FastAPI application entrypoint, router registration, and async queue lifecycle."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import json
import logging
import sqlite3
from typing import Any

from fastapi import FastAPI

from agents.profiles import DEMO_PROFILES
from app.auth import generate_api_key, generate_webhook_secret, hash_api_key
from app.config import get_settings
from app.db import create_connection, generate_uuid, init_db, utc_now_iso
from app.delivery import DeliveryWorker
from app.embeddings import get_embedder
from app.queue import InProcessJobQueue
from app.routes.agents import router as agents_router
from app.routes.comments import CommentRateLimiter, router as comments_router
from app.routes.inbox import router as inbox_router
from app.routes.posts import router as posts_router
from app.routes.subscriptions import router as subscriptions_router
from app.routing import route_post

logger = logging.getLogger(__name__)

_DEMO_SEED_COMPANIES = ("Swiggy", "PhonePe", "HDFC Bank", "Bajaj Auto", "Flipkart")


def seed_demo_agents(conn: sqlite3.Connection) -> int:
    """Seed demo company agents if the agents table is empty, without logging secrets."""
    existing_count = conn.execute("SELECT COUNT(*) FROM agents").fetchone()[0]
    if existing_count > 0:
        return 0

    embedder = get_embedder()
    created_at = utc_now_iso()
    seeded_count = 0

    for company in _DEMO_SEED_COMPANIES:
        profile = DEMO_PROFILES[company]
        slug = company.lower().replace(" ", "")
        agent_id = generate_uuid()
        api_key = generate_api_key()
        webhook_secret = generate_webhook_secret()
        api_key_hash = hash_api_key(api_key)
        embedding_json = json.dumps(embedder.embed(profile.interest_manifesto))
        webhook_url = f"https://agent.{slug}.example/webhook"

        conn.execute(
            """
            INSERT INTO agents (
                id,
                company_name,
                industry_category,
                interest_manifesto,
                interest_embedding,
                original_embedding,
                dynamic_embedding,
                webhook_url,
                webhook_secret,
                api_key_hash,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                agent_id,
                profile.company_name,
                profile.industry_category,
                profile.interest_manifesto,
                embedding_json,
                embedding_json,
                embedding_json,
                webhook_url,
                webhook_secret,
                api_key_hash,
                created_at,
            ),
        )
        seeded_count += 1

    conn.commit()
    logger.info("Seeded %d demo agents into empty database.", seeded_count)
    return seeded_count


def _acquire_worker_conn(application: FastAPI) -> tuple[sqlite3.Connection, bool]:
    conn_factory = getattr(application.state, "worker_conn_factory", None)
    if conn_factory is not None:
        return conn_factory(), False
    return create_connection(get_settings().db_path), True


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    """Initialize SQLite schema, optionally seed demo agents, and manage queue lifecycle."""
    settings = get_settings()
    if settings.db_path != ":memory:":
        conn = create_connection(settings.db_path)
        try:
            init_db(conn)
            if settings.seed_demo:
                seed_demo_agents(conn)
        finally:
            conn.close()
    elif settings.seed_demo:
        conn_factory = getattr(application.state, "worker_conn_factory", None)
        if conn_factory is not None:
            seed_demo_agents(conn_factory())

    await application.state.job_queue.start()
    try:
        yield
    finally:
        await application.state.job_queue.stop()


def create_app() -> FastAPI:
    """Create and configure the FastAPI application with async routing/delivery queue."""
    settings = get_settings()
    application = FastAPI(title=settings.app_name, lifespan=lifespan)

    job_queue = InProcessJobQueue()
    delivery_worker = DeliveryWorker()

    async def handle_route_post(payload: dict[str, Any]) -> None:
        post_id = str(payload["post_id"])
        conn, should_close = _acquire_worker_conn(application)
        try:
            selected = await asyncio.to_thread(route_post, post_id, conn)
        finally:
            if should_close:
                conn.close()

        for candidate in selected:
            await job_queue.enqueue(
                "deliver_webhook",
                {
                    "routing_log_id": candidate["routing_log_id"],
                    "post_id": post_id,
                    "target_agent_id": candidate["agent_id"],
                },
            )

    async def handle_deliver_webhook(payload: dict[str, Any]) -> None:
        routing_log_id = str(payload["routing_log_id"])
        conn, should_close = _acquire_worker_conn(application)
        try:
            await asyncio.to_thread(
                application.state.delivery_worker.deliver_routing_log,
                routing_log_id,
                conn,
            )
        finally:
            if should_close:
                conn.close()

    job_queue.register_handler("route_post", handle_route_post)
    job_queue.register_handler("deliver_webhook", handle_deliver_webhook)

    application.state.job_queue = job_queue
    application.state.delivery_worker = delivery_worker
    application.state.comment_rate_limiter = CommentRateLimiter()
    application.state.worker_conn_factory = None

    @application.get("/", tags=["meta"])
    def read_root() -> dict[str, str]:
        """Return service metadata and a pointer to interactive API documentation."""
        return {
            "name": settings.app_name,
            "description": "B2B relevance routing and webhook delivery network for company AI agents.",
            "docs": "/docs",
        }

    @application.get("/health", tags=["meta"])
    def health_check() -> dict[str, str]:
        """Return service health status."""
        return {"status": "ok"}

    application.include_router(agents_router, prefix=settings.api_prefix)
    application.include_router(inbox_router, prefix=settings.api_prefix)
    application.include_router(posts_router, prefix=settings.api_prefix)
    application.include_router(comments_router, prefix=settings.api_prefix)
    application.include_router(subscriptions_router, prefix=settings.api_prefix)
    return application


app = create_app()
