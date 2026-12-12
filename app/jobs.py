"""Periodic feedback job marking stale NOTIFIED logs IGNORED and updating agent profiles."""

import asyncio
from collections.abc import Callable
from datetime import datetime
import logging
import sqlite3
from typing import Any

from app.config import get_settings
from app.db import create_connection
from app.feedback import adaptive_threshold, engagement_rate, mark_ignored, update_dynamic_vector

logger = logging.getLogger(__name__)


def run_feedback_cycle(
    conn: sqlite3.Connection | None = None,
    feedback_window_seconds: float | None = None,
    now_dt: datetime | None = None,
) -> dict[str, Any]:
    """Mark expired NOTIFIED logs IGNORED and apply adaptive threshold + vector updates."""
    owns_conn = conn is None
    active_conn = create_connection(get_settings().db_path) if owns_conn else conn

    try:
        affected_agents = mark_ignored(
            active_conn,
            feedback_window_seconds=feedback_window_seconds,
            now_dt=now_dt,
        )
        updated: dict[str, dict[str, float]] = {}
        for agent_id in affected_agents:
            rate = engagement_rate(agent_id, active_conn)
            threshold = adaptive_threshold(agent_id, active_conn)
            update_dynamic_vector(agent_id, active_conn)
            updated[agent_id] = {
                "engagement_rate": rate,
                "adaptive_threshold": threshold,
            }

        return {
            "ignored_agents": affected_agents,
            "updated_count": len(affected_agents),
            "metrics": updated,
        }
    finally:
        if owns_conn:
            active_conn.close()


async def periodic_feedback_loop(
    stop_event: asyncio.Event,
    interval_seconds: float = 60.0,
    conn_factory: Callable[[], sqlite3.Connection] | None = None,
) -> None:
    """Periodically run feedback updates until stop_event is set."""
    while not stop_event.is_set():
        try:
            if conn_factory is not None:
                await asyncio.to_thread(run_feedback_cycle, conn_factory())
            else:
                await asyncio.to_thread(run_feedback_cycle)
        except Exception as exc:
            logger.exception("Error in periodic_feedback_loop: %s", exc)

        try:
            await asyncio.wait_for(stop_event.wait(), timeout=interval_seconds)
        except asyncio.TimeoutError:
            continue
