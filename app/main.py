"""FastAPI application entrypoint, router registration, and async queue lifecycle."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import sqlite3
from typing import Any

from fastapi import FastAPI

from app.config import get_settings
from app.db import create_connection, init_db
from app.delivery import DeliveryWorker
from app.queue import InProcessJobQueue
from app.routes.agents import router as agents_router
from app.routes.comments import CommentRateLimiter, router as comments_router
from app.routes.inbox import router as inbox_router
from app.routes.posts import router as posts_router
from app.routes.subscriptions import router as subscriptions_router
from app.routing import route_post


def _acquire_worker_conn(application: FastAPI) -> tuple[sqlite3.Connection, bool]:
    conn_factory = getattr(application.state, "worker_conn_factory", None)
    if conn_factory is not None:
        return conn_factory(), False
    return create_connection(get_settings().db_path), True


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    """Initialize SQLite schema and manage background queue worker lifecycle."""
    settings = get_settings()
    if settings.db_path != ":memory:":
        conn = create_connection(settings.db_path)
        try:
            init_db(conn)
        finally:
            conn.close()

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

    application.include_router(agents_router, prefix=settings.api_prefix)
    application.include_router(inbox_router, prefix=settings.api_prefix)
    application.include_router(posts_router, prefix=settings.api_prefix)
    application.include_router(comments_router, prefix=settings.api_prefix)
    application.include_router(subscriptions_router, prefix=settings.api_prefix)
    return application


app = create_app()
