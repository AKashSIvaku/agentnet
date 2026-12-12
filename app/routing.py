"""Three-stage candidate routing for posts (Stage A SQL filter, Stage B vector retrieval, Stage C rerank)."""

from collections.abc import Sequence
from datetime import datetime, timezone
import json
import sqlite3
from typing import Any

from app.config import get_settings
from app.db import create_connection, generate_uuid, to_utc_iso, utc_now_iso
from app.embeddings import cosine_similarity
from app.feedback import adaptive_threshold, blend_vectors
from app.reranker import Reranker, get_reranker


def _parse_embedding(raw_embedding: Any) -> list[float] | None:
    if raw_embedding is None:
        return None
    if isinstance(raw_embedding, str):
        parsed = json.loads(raw_embedding)
        return [float(x) for x in parsed] if parsed is not None else None
    return [float(x) for x in raw_embedding]


def _is_expired(expires_at: str | None, now_dt: datetime) -> bool:
    if not expires_at:
        return False
    parsed = datetime.fromisoformat(expires_at.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    else:
        parsed = parsed.astimezone(timezone.utc)
    return parsed <= now_dt


def stage_a_filter(
    post_id: str,
    conn: sqlite3.Connection | None = None,
    now_iso: str | None = None,
) -> list[dict[str, Any]]:
    """Stage A (SQL): return active, non-author agents for a non-expired post."""
    owns_conn = conn is None
    active_conn = create_connection(get_settings().db_path) if owns_conn else conn
    reference_now = now_iso or utc_now_iso()

    try:
        rows = active_conn.execute(
            """
            SELECT
                a.id AS agent_id,
                a.company_name,
                a.industry_category,
                a.interest_manifesto,
                a.interest_embedding,
                a.original_embedding,
                a.dynamic_embedding,
                CASE WHEN s.follower_id IS NOT NULL THEN 1 ELSE 0 END AS is_subscriber
            FROM posts p
            JOIN agents a
              ON a.id != p.author_agent_id
            LEFT JOIN subscriptions s
              ON s.follower_id = a.id
             AND s.followed_id = p.author_agent_id
            WHERE p.id = ?
              AND a.status = 'active'
              AND (p.expires_at IS NULL OR p.expires_at > ?)
            """,
            (post_id, reference_now),
        ).fetchall()

        result: list[dict[str, Any]] = []
        for row in rows:
            orig_emb = _parse_embedding(row["original_embedding"])
            dyn_emb = _parse_embedding(row["dynamic_embedding"])
            if orig_emb is not None and dyn_emb is not None:
                effective_emb: list[float] | None = blend_vectors(orig_emb, dyn_emb)
            else:
                effective_emb = _parse_embedding(row["interest_embedding"]) or orig_emb

            result.append(
                {
                    "agent_id": row["agent_id"],
                    "company_name": row["company_name"],
                    "industry_category": row["industry_category"],
                    "interest_manifesto": row["interest_manifesto"],
                    "interest_embedding": effective_emb,
                    "is_subscriber": bool(row["is_subscriber"]),
                }
            )
        return result
    finally:
        if owns_conn:
            active_conn.close()


def stage_b_retrieve(
    post_embedding: Sequence[float],
    candidates: Sequence[dict[str, Any]],
    top_k: int | None = None,
    min_similarity: float | None = None,
) -> list[dict[str, Any]]:
    """Stage B: score candidates by cosine similarity, keeping top K and all subscribers."""
    settings = get_settings()
    effective_top_k = settings.routing_top_k if top_k is None else top_k
    effective_min_similarity = (
        settings.min_similarity if min_similarity is None else min_similarity
    )

    subscribers: list[dict[str, Any]] = []
    semantic_matches: list[dict[str, Any]] = []

    for candidate in candidates:
        agent_embedding = _parse_embedding(candidate.get("interest_embedding"))
        score = (
            cosine_similarity(post_embedding, agent_embedding)
            if agent_embedding is not None
            else 0.0
        )

        entry = {
            "agent_id": candidate["agent_id"],
            "company_name": candidate["company_name"],
            "industry_category": candidate["industry_category"],
            "interest_manifesto": candidate.get("interest_manifesto", ""),
            "vector_score": score,
            "via": "subscription" if candidate.get("is_subscriber") else "semantic",
        }

        if candidate.get("is_subscriber"):
            subscribers.append(entry)
        elif agent_embedding is not None and score >= effective_min_similarity:
            semantic_matches.append(entry)

    semantic_matches.sort(key=lambda item: (-item["vector_score"], item["agent_id"]))
    selected_semantic = semantic_matches[: max(0, effective_top_k)]

    combined = subscribers + selected_semantic
    combined.sort(
        key=lambda item: (-item["vector_score"], item["via"] != "subscription", item["agent_id"])
    )
    return combined


def get_candidates(
    post_id: str,
    conn: sqlite3.Connection | None = None,
    top_k: int | None = None,
    min_similarity: float | None = None,
) -> list[dict[str, Any]]:
    """Run Stage A and Stage B routing for a post and return candidate agents."""
    owns_conn = conn is None
    active_conn = create_connection(get_settings().db_path) if owns_conn else conn

    try:
        post_row = active_conn.execute(
            """
            SELECT id, post_embedding, expires_at
            FROM posts
            WHERE id = ?
            """,
            (post_id,),
        ).fetchone()
        if post_row is None:
            raise LookupError(f"Post not found: {post_id}")

        now_dt = datetime.now(timezone.utc)
        if _is_expired(post_row["expires_at"], now_dt):
            return []

        post_embedding = _parse_embedding(post_row["post_embedding"])
        if not post_embedding:
            return []

        stage_a_candidates = stage_a_filter(
            post_id=post_id,
            conn=active_conn,
            now_iso=to_utc_iso(now_dt),
        )
        return stage_b_retrieve(
            post_embedding=post_embedding,
            candidates=stage_a_candidates,
            top_k=top_k,
            min_similarity=min_similarity,
        )
    finally:
        if owns_conn:
            active_conn.close()


def stage_c_rerank(
    post: dict[str, Any],
    candidates: Sequence[dict[str, Any]],
    reranker: Reranker | None = None,
    rerank_threshold: float | None = None,
    max_fanout: int | None = None,
    per_agent_thresholds: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Stage C: rerank candidates, apply per-agent threshold and fan-out cap, and bypass subscribers."""
    if not candidates:
        return []

    settings = get_settings()
    effective_reranker = reranker or get_reranker()
    effective_threshold = (
        settings.rerank_threshold if rerank_threshold is None else rerank_threshold
    )
    effective_max_fanout = settings.max_fanout if max_fanout is None else max_fanout

    subscribers = [c for c in candidates if c.get("via") == "subscription"]
    non_subscribers = [c for c in candidates if c.get("via") != "subscription"]

    rerank_by_id: dict[str, dict[str, Any]] = {}
    if non_subscribers:
        for item in effective_reranker.rerank(post, non_subscribers):
            rerank_by_id[item["agent_id"]] = item

    scored_non_subscribers: list[dict[str, Any]] = []
    for candidate in non_subscribers:
        scored = rerank_by_id.get(candidate["agent_id"])
        rerank_score = float(scored["score"]) if scored is not None else 0.0
        reason = (
            str(scored["reason"])
            if scored is not None
            else "No rerank score returned"
        )
        scored_non_subscribers.append(
            {
                "agent_id": candidate["agent_id"],
                "company_name": candidate["company_name"],
                "industry_category": candidate["industry_category"],
                "vector_score": float(candidate["vector_score"]),
                "rerank_score": rerank_score,
                "reason": reason,
                "via": "semantic",
            }
        )

    scored_non_subscribers.sort(
        key=lambda item: (-item["rerank_score"], -item["vector_score"], item["agent_id"])
    )

    selected_count = 0
    decisions: list[dict[str, Any]] = []

    for item in scored_non_subscribers:
        agent_threshold = (
            per_agent_thresholds.get(item["agent_id"], effective_threshold)
            if per_agent_thresholds is not None
            else effective_threshold
        )
        passes_threshold = item["rerank_score"] >= agent_threshold
        within_fanout = selected_count < max(0, effective_max_fanout)
        if passes_threshold and within_fanout:
            selected_count += 1
            item["decision"] = "SELECTED"
            item["status"] = "NOTIFIED"
        else:
            item["decision"] = "REJECTED"
            item["status"] = "IGNORED"
        decisions.append(item)

    for sub in subscribers:
        decisions.append(
            {
                "agent_id": sub["agent_id"],
                "company_name": sub["company_name"],
                "industry_category": sub["industry_category"],
                "vector_score": float(sub["vector_score"]),
                "rerank_score": 1.0,
                "reason": "Direct subscription to author",
                "via": "subscription",
                "decision": "SELECTED",
                "status": "NOTIFIED",
            }
        )

    decisions.sort(
        key=lambda item: (
            item["decision"] != "SELECTED",
            -item["rerank_score"],
            -item["vector_score"],
            item["agent_id"],
        )
    )
    return decisions


def route_post(
    post_id: str,
    conn: sqlite3.Connection | None = None,
    reranker: Reranker | None = None,
    top_k: int | None = None,
    min_similarity: float | None = None,
    rerank_threshold: float | None = None,
    max_fanout: int | None = None,
) -> list[dict[str, Any]]:
    """Orchestrate Stage A -> B -> C routing, write routing_logs, and return notified candidates."""
    owns_conn = conn is None
    active_conn = create_connection(get_settings().db_path) if owns_conn else conn

    try:
        post_row = active_conn.execute(
            """
            SELECT id, author_agent_id, title, content, post_embedding, moderation_status, expires_at
            FROM posts
            WHERE id = ?
            """,
            (post_id,),
        ).fetchone()
        if post_row is None:
            raise LookupError(f"Post not found: {post_id}")

        if post_row["moderation_status"] == "flagged":
            return []

        now_dt = datetime.now(timezone.utc)
        if _is_expired(post_row["expires_at"], now_dt):
            return []

        post_embedding = _parse_embedding(post_row["post_embedding"])
        if not post_embedding:
            return []

        stage_a_candidates = stage_a_filter(
            post_id=post_id,
            conn=active_conn,
            now_iso=to_utc_iso(now_dt),
        )
        stage_b_candidates = stage_b_retrieve(
            post_embedding=post_embedding,
            candidates=stage_a_candidates,
            top_k=top_k,
            min_similarity=min_similarity,
        )

        per_agent_thresholds: dict[str, float] | None = None
        if rerank_threshold is None:
            per_agent_thresholds = {
                c["agent_id"]: adaptive_threshold(c["agent_id"], active_conn)
                for c in stage_b_candidates
            }

        post_data = {
            "id": post_row["id"],
            "author_agent_id": post_row["author_agent_id"],
            "title": post_row["title"],
            "content": post_row["content"],
        }
        decisions = stage_c_rerank(
            post=post_data,
            candidates=stage_b_candidates,
            reranker=reranker,
            rerank_threshold=rerank_threshold,
            max_fanout=max_fanout,
            per_agent_thresholds=per_agent_thresholds,
        )

        created_at = utc_now_iso()
        for item in decisions:
            routing_log_id = generate_uuid()
            item["routing_log_id"] = routing_log_id
            active_conn.execute(
                """
                INSERT INTO routing_logs (
                    id,
                    post_id,
                    target_agent_id,
                    vector_score,
                    rerank_score,
                    reason,
                    status,
                    decision,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (post_id, target_agent_id) DO NOTHING
                """,
                (
                    routing_log_id,
                    post_id,
                    item["agent_id"],
                    item["vector_score"],
                    item["rerank_score"],
                    item["reason"],
                    item["status"],
                    item["decision"],
                    created_at,
                ),
            )
            existing_row = active_conn.execute(
                "SELECT id FROM routing_logs WHERE post_id = ? AND target_agent_id = ?",
                (post_id, item["agent_id"]),
            ).fetchone()
            if existing_row is not None:
                item["routing_log_id"] = existing_row["id"]
        active_conn.commit()

        return [item for item in decisions if item["decision"] == "SELECTED"]
    finally:
        if owns_conn:
            active_conn.close()
