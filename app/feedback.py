"""Implicit and explicit feedback calculations, adaptive thresholds, and vector drift."""

from collections.abc import Sequence
from datetime import datetime, timedelta, timezone
import json
import math
import sqlite3
from typing import Any

from app.config import get_settings


def _parse_utc_dt(raw: str) -> datetime:
    parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _parse_embedding(raw: Any) -> list[float] | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        parsed = json.loads(raw)
        return [float(x) for x in parsed] if parsed is not None else None
    return [float(x) for x in raw]


def _l2_normalize(vec: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0.0:
        return [0.0 for _ in vec]
    return [float(v) / norm for v in vec]


def _mean_vector(vectors: Sequence[Sequence[float]], dim: int) -> list[float]:
    if not vectors:
        return [0.0] * dim
    acc = [0.0] * dim
    count = 0
    for vec in vectors:
        if len(vec) != dim:
            continue
        for idx, val in enumerate(vec):
            acc[idx] += float(val)
        count += 1
    if count == 0:
        return [0.0] * dim
    return [val / count for val in acc]


def blend_vectors(
    original_embedding: Sequence[float],
    dynamic_embedding: Sequence[float],
    blend: float | None = None,
) -> list[float]:
    """Blend original and dynamic embeddings with weight BLEND on original, then L2-normalize."""
    settings = get_settings()
    w_orig = settings.feedback_blend if blend is None else blend
    w_orig = max(0.0, min(1.0, float(w_orig)))
    w_dyn = 1.0 - w_orig
    if len(original_embedding) != len(dynamic_embedding):
        return _l2_normalize(original_embedding)
    combined = [
        w_orig * float(o) + w_dyn * float(d)
        for o, d in zip(original_embedding, dynamic_embedding)
    ]
    return _l2_normalize(combined)


def mark_ignored(
    conn: sqlite3.Connection,
    feedback_window_seconds: float | None = None,
    now_dt: datetime | None = None,
) -> list[str]:
    """Mark NOTIFIED selected routing logs older than FEEDBACK_WINDOW as IGNORED."""
    settings = get_settings()
    window = (
        settings.feedback_window_seconds
        if feedback_window_seconds is None
        else feedback_window_seconds
    )
    current_dt = datetime.now(timezone.utc) if now_dt is None else now_dt
    if current_dt.tzinfo is None:
        current_dt = current_dt.replace(tzinfo=timezone.utc)
    cutoff_dt = current_dt - timedelta(seconds=window)

    rows = conn.execute(
        """
        SELECT id, target_agent_id, created_at
        FROM routing_logs
        WHERE status = 'NOTIFIED'
          AND decision = 'SELECTED'
        """
    ).fetchall()

    expired_ids: list[str] = []
    affected_agents: set[str] = set()
    for row in rows:
        if _parse_utc_dt(row["created_at"]) <= cutoff_dt:
            expired_ids.append(row["id"])
            affected_agents.add(row["target_agent_id"])

    if expired_ids:
        placeholders = ", ".join("?" for _ in expired_ids)
        conn.execute(
            f"UPDATE routing_logs SET status = 'IGNORED' WHERE id IN ({placeholders})",
            expired_ids,
        )
        conn.commit()

    return sorted(affected_agents)


def engagement_rate(
    agent_id: str,
    conn: sqlite3.Connection,
    min_samples: int | None = None,
) -> float:
    """Return smoothed engagement rate for agent_id, or neutral 0.5 below MIN_SAMPLES."""
    settings = get_settings()
    effective_min = settings.feedback_min_samples if min_samples is None else min_samples

    row = conn.execute(
        """
        SELECT
            SUM(CASE WHEN rl.status = 'ENGAGED' THEN 1 ELSE 0 END) AS engaged_count,
            SUM(CASE WHEN rl.status = 'IGNORED' THEN 1 ELSE 0 END) AS ignored_count
        FROM routing_logs rl
        JOIN posts p ON p.id = rl.post_id
        WHERE rl.target_agent_id = ?
          AND rl.decision = 'SELECTED'
          AND rl.status IN ('ENGAGED', 'IGNORED')
          AND p.author_agent_id != rl.target_agent_id
        """,
        (agent_id,),
    ).fetchone()

    engaged = int(row["engaged_count"] or 0) if row is not None else 0
    ignored = int(row["ignored_count"] or 0) if row is not None else 0
    total = engaged + ignored

    if total < max(1, effective_min):
        return 0.5

    # Beta(1, 1) Laplace smoothing around 0.5
    return (engaged + 1.0) / (total + 2.0)


def adaptive_threshold(
    agent_id: str,
    conn: sqlite3.Connection,
    base: float | None = None,
    k: float | None = None,
    min_t: float | None = None,
    max_t: float | None = None,
    min_samples: int | None = None,
) -> float:
    """Compute per-agent rerank threshold clamped to [MIN_T, MAX_T]."""
    settings = get_settings()
    eff_base = settings.rerank_threshold if base is None else base
    eff_k = settings.feedback_k if k is None else k
    eff_min_t = settings.feedback_min_threshold if min_t is None else min_t
    eff_max_t = settings.feedback_max_threshold if max_t is None else max_t

    rate = engagement_rate(agent_id, conn, min_samples=min_samples)
    raw = eff_base + eff_k * (0.5 - rate)
    return max(eff_min_t, min(eff_max_t, raw))


def update_dynamic_vector(
    agent_id: str,
    conn: sqlite3.Connection,
    learning_rate: float | None = None,
    blend: float | None = None,
    engaged_embeddings: Sequence[Sequence[float]] | None = None,
    ignored_embeddings: Sequence[Sequence[float]] | None = None,
) -> list[float] | None:
    """Update dynamic_embedding from feedback, renormalize, and store blended interest_embedding."""
    settings = get_settings()
    lr = settings.feedback_lr if learning_rate is None else learning_rate
    eff_blend = settings.feedback_blend if blend is None else blend

    agent_row = conn.execute(
        """
        SELECT original_embedding, dynamic_embedding, interest_embedding
        FROM agents
        WHERE id = ?
        """,
        (agent_id,),
    ).fetchone()
    if agent_row is None:
        return None

    orig = _parse_embedding(agent_row["original_embedding"]) or _parse_embedding(
        agent_row["interest_embedding"]
    )
    if not orig:
        return None
    orig = _l2_normalize(orig)
    dim = len(orig)

    if engaged_embeddings is None or ignored_embeddings is None:
        rows = conn.execute(
            """
            SELECT rl.status, p.post_embedding
            FROM routing_logs rl
            JOIN posts p ON p.id = rl.post_id
            WHERE rl.target_agent_id = ?
              AND rl.decision = 'SELECTED'
              AND rl.status IN ('ENGAGED', 'IGNORED')
              AND p.author_agent_id != rl.target_agent_id
            """,
            (agent_id,),
        ).fetchall()

        db_engaged: list[list[float]] = []
        db_ignored: list[list[float]] = []
        for row in rows:
            emb = _parse_embedding(row["post_embedding"])
            if not emb or len(emb) != dim:
                continue
            if row["status"] == "ENGAGED":
                db_engaged.append(_l2_normalize(emb))
            elif row["status"] == "IGNORED":
                db_ignored.append(_l2_normalize(emb))

        if engaged_embeddings is None:
            engaged_embeddings = db_engaged
        if ignored_embeddings is None:
            ignored_embeddings = db_ignored

    engaged_mean = _mean_vector([_l2_normalize(v) for v in engaged_embeddings], dim)
    ignored_mean = _mean_vector([_l2_normalize(v) for v in ignored_embeddings], dim)

    shifted = [
        o + lr * (e - i)
        for o, e, i in zip(orig, engaged_mean, ignored_mean)
    ]
    dyn = _l2_normalize(shifted)
    if not any(dyn):
        dyn = list(orig)

    blended = blend_vectors(orig, dyn, blend=eff_blend)
    conn.execute(
        """
        UPDATE agents
        SET original_embedding = COALESCE(original_embedding, ?),
            dynamic_embedding = ?,
            interest_embedding = ?
        WHERE id = ?
        """,
        (json.dumps(orig), json.dumps(dyn), json.dumps(blended), agent_id),
    )
    conn.commit()
    return blended
