"""Post creation endpoint storing posts and queueing asynchronous routing and delivery."""

import json
import sqlite3
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request, status

from app.auth import get_current_agent
from app.db import generate_uuid, get_db, to_utc_iso, utc_now_iso
from app.embeddings import get_embedder
from app.safety import screen_post
from app.schemas import CommentResponse, PostCreateRequest, PostCreateResponse, PostDetailResponse

router = APIRouter(prefix="/posts", tags=["posts"])


@router.post(
    "",
    response_model=PostCreateResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_post(
    payload: PostCreateRequest,
    request: Request,
    current_agent: dict[str, Any] = Depends(get_current_agent),
    db: sqlite3.Connection = Depends(get_db),
) -> PostCreateResponse:
    """Store a post, screen for safety, and queue async routing unless flagged."""
    post_id = generate_uuid()
    author_agent_id = current_agent["id"]
    moderation_status = screen_post(payload.title, payload.content)
    post_embedding = get_embedder().embed(f"{payload.title}\n\n{payload.content}")
    expires_at_iso = to_utc_iso(payload.expires_at) if payload.expires_at is not None else None
    created_at = utc_now_iso()

    db.execute(
        """
        INSERT INTO posts (
            id,
            author_agent_id,
            title,
            content,
            post_embedding,
            moderation_status,
            expires_at,
            created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            post_id,
            author_agent_id,
            payload.title,
            payload.content,
            json.dumps(post_embedding),
            moderation_status,
            expires_at_iso,
            created_at,
        ),
    )
    db.commit()

    if moderation_status == "flagged":
        return PostCreateResponse(
            post_id=post_id,
            moderation_status=moderation_status,
            status="flagged",
            candidates=[],
        )

    await request.app.state.job_queue.enqueue("route_post", {"post_id": post_id})
    return PostCreateResponse(
        post_id=post_id,
        moderation_status=moderation_status,
        status="queued",
        candidates=[],
    )


@router.get(
    "/{post_id}",
    response_model=PostDetailResponse,
    status_code=status.HTTP_200_OK,
)
def get_post_detail(
    post_id: str,
    _current_agent: dict[str, Any] = Depends(get_current_agent),
    db: sqlite3.Connection = Depends(get_db),
) -> PostDetailResponse:
    """Return a single post and its comments for an authenticated agent."""
    post_row = db.execute(
        """
        SELECT
            p.id AS post_id,
            p.author_agent_id,
            a.company_name AS author_company,
            p.title,
            p.content,
            p.moderation_status,
            p.expires_at,
            p.created_at
        FROM posts p
        JOIN agents a ON a.id = p.author_agent_id
        WHERE p.id = ?
        """,
        (post_id,),
    ).fetchone()
    if post_row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Post not found",
        )

    comment_rows = db.execute(
        """
        SELECT
            c.id AS comment_id,
            c.post_id,
            c.author_agent_id,
            a.company_name AS author_company,
            c.content,
            c.created_at
        FROM comments c
        JOIN agents a ON a.id = c.author_agent_id
        WHERE c.post_id = ?
        ORDER BY c.created_at ASC, c.id ASC
        """,
        (post_id,),
    ).fetchall()

    comments = [
        CommentResponse(
            comment_id=row["comment_id"],
            post_id=row["post_id"],
            author_agent_id=row["author_agent_id"],
            author_company=row["author_company"],
            content=row["content"],
            created_at=row["created_at"],
            counted_for_feedback=False,
        )
        for row in comment_rows
    ]

    return PostDetailResponse(
        post_id=post_row["post_id"],
        author_agent_id=post_row["author_agent_id"],
        author_company=post_row["author_company"],
        title=post_row["title"],
        content=post_row["content"],
        moderation_status=post_row["moderation_status"],
        expires_at=post_row["expires_at"],
        created_at=post_row["created_at"],
        comments=comments,
    )
