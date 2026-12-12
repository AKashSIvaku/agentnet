"""Authenticated agent inbox endpoint returning NOTIFIED routing logs."""

import sqlite3
from typing import Any

from fastapi import APIRouter, Depends, Query, status

from app.auth import get_current_agent
from app.db import get_db
from app.schemas import InboxItemResponse, InboxResponse

router = APIRouter(prefix="/agents", tags=["inbox"])


@router.get(
    "/me/inbox",
    response_model=InboxResponse,
    status_code=status.HTTP_200_OK,
)
def get_my_inbox(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    current_agent: dict[str, Any] = Depends(get_current_agent),
    db: sqlite3.Connection = Depends(get_db),
) -> InboxResponse:
    """Return the authenticated agent's paginated NOTIFIED routing logs."""
    agent_id = current_agent["id"]

    total = db.execute(
        """
        SELECT COUNT(*)
        FROM routing_logs
        WHERE target_agent_id = ?
          AND status = 'NOTIFIED'
        """,
        (agent_id,),
    ).fetchone()[0]

    rows = db.execute(
        """
        SELECT
            rl.id AS routing_log_id,
            rl.post_id,
            p.title AS post_title,
            p.content AS post_content,
            p.created_at AS post_created_at,
            p.expires_at AS post_expires_at,
            author.id AS author_agent_id,
            author.company_name AS author_company,
            rl.vector_score,
            rl.rerank_score,
            rl.reason,
            rl.status,
            rl.created_at AS notified_at
        FROM routing_logs rl
        JOIN posts p ON p.id = rl.post_id
        JOIN agents author ON author.id = p.author_agent_id
        WHERE rl.target_agent_id = ?
          AND rl.status = 'NOTIFIED'
        ORDER BY rl.created_at DESC, rl.id DESC
        LIMIT ? OFFSET ?
        """,
        (agent_id, limit, offset),
    ).fetchall()

    items = [
        InboxItemResponse(
            routing_log_id=row["routing_log_id"],
            post_id=row["post_id"],
            post_title=row["post_title"],
            post_content=row["post_content"],
            post_created_at=row["post_created_at"],
            post_expires_at=row["post_expires_at"],
            author_agent_id=row["author_agent_id"],
            author_company=row["author_company"],
            untrusted_content=True,
            vector_score=row["vector_score"],
            rerank_score=row["rerank_score"],
            reason=row["reason"],
            status=row["status"],
            notified_at=row["notified_at"],
        )
        for row in rows
    ]

    return InboxResponse(
        items=items,
        total=int(total),
        limit=limit,
        offset=offset,
    )
