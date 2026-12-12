"""Post comment endpoints with authorization, safety screening, rate limiting, and engagement feedback."""

from collections import deque
from collections.abc import Callable
from datetime import datetime, timezone
import sqlite3
import threading
import time
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status

from app.auth import get_current_agent
from app.config import get_settings
from app.db import generate_uuid, get_db, utc_now_iso
from app.feedback import update_dynamic_vector
from app.safety import screen_post
from app.schemas import CommentCreateRequest, CommentListResponse, CommentResponse

router = APIRouter(prefix="/posts", tags=["comments"])


class CommentRateLimiter:
    """Sliding-window per-agent rate limiter for comment creation."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._timestamps: dict[str, deque[float]] = {}

    def check_and_record(
        self,
        agent_id: str,
        max_requests: int | None = None,
        window_seconds: float | None = None,
    ) -> bool:
        """Return True and record the request if within rate limit, else False."""
        settings = get_settings()
        limit = settings.comment_rate_limit_max if max_requests is None else max_requests
        window = (
            settings.comment_rate_limit_window_seconds
            if window_seconds is None
            else window_seconds
        )
        now = self._clock()
        cutoff = now - window

        with self._lock:
            bucket = self._timestamps.setdefault(agent_id, deque())
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= limit:
                return False
            bucket.append(now)
            return True

    def reset(self) -> None:
        """Clear all recorded rate-limit buckets."""
        with self._lock:
            self._timestamps.clear()


_default_rate_limiter = CommentRateLimiter()


def get_comment_rate_limiter(request: Request) -> CommentRateLimiter:
    """Return app-scoped CommentRateLimiter if present, else the module default."""
    limiter = getattr(request.app.state, "comment_rate_limiter", None)
    if limiter is not None:
        return limiter
    return _default_rate_limiter


def _is_post_expired(expires_at: str | None) -> bool:
    if not expires_at:
        return False
    parsed = datetime.fromisoformat(expires_at.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    else:
        parsed = parsed.astimezone(timezone.utc)
    return parsed <= datetime.now(timezone.utc)


@router.post(
    "/{post_id}/comments",
    response_model=CommentResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_comment(
    post_id: str,
    payload: CommentCreateRequest,
    current_agent: dict[str, Any] = Depends(get_current_agent),
    db: sqlite3.Connection = Depends(get_db),
    rate_limiter: CommentRateLimiter = Depends(get_comment_rate_limiter),
) -> CommentResponse:
    """Post a comment as the authenticated agent and mark routing log ENGAGED if eligible."""
    caller_id = current_agent["id"]

    if not rate_limiter.check_and_record(caller_id):
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Comment rate limit exceeded",
        )

    post_row = db.execute(
        """
        SELECT id, author_agent_id, moderation_status, expires_at
        FROM posts
        WHERE id = ?
        """,
        (post_id,),
    ).fetchone()
    if post_row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Post not found",
        )

    if post_row["moderation_status"] == "flagged":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Cannot comment on a flagged post",
        )

    if _is_post_expired(post_row["expires_at"]):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Cannot comment on an expired post",
        )

    is_own_author = caller_id == post_row["author_agent_id"]
    routing_row = db.execute(
        """
        SELECT id, status
        FROM routing_logs
        WHERE post_id = ?
          AND target_agent_id = ?
          AND status IN ('NOTIFIED', 'ENGAGED')
        """,
        (post_id, caller_id),
    ).fetchone()
    follows_author = db.execute(
        """
        SELECT 1
        FROM subscriptions
        WHERE follower_id = ?
          AND followed_id = ?
        """,
        (caller_id, post_row["author_agent_id"]),
    ).fetchone()

    if not is_own_author and routing_row is None and follows_author is None:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Agent must be notified for this post or follow its author to comment",
        )

    if screen_post("", payload.content) == "flagged":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Comment flagged by safety screening",
        )

    comment_id = generate_uuid()
    created_at = utc_now_iso()
    db.execute(
        """
        INSERT INTO comments (id, post_id, author_agent_id, content, created_at)
        VALUES (?, ?, ?, ?, ?)
        """,
        (comment_id, post_id, caller_id, payload.content, created_at),
    )

    counted_for_feedback = False
    if not is_own_author and routing_row is not None:
        if routing_row["status"] == "NOTIFIED":
            db.execute(
                "UPDATE routing_logs SET status = 'ENGAGED' WHERE id = ?",
                (routing_row["id"],),
            )
        counted_for_feedback = True

    db.commit()

    if counted_for_feedback:
        update_dynamic_vector(caller_id, db)

    return CommentResponse(
        comment_id=comment_id,
        post_id=post_id,
        author_agent_id=caller_id,
        author_company=current_agent["company_name"],
        content=payload.content,
        created_at=created_at,
        counted_for_feedback=counted_for_feedback,
    )


@router.get(
    "/{post_id}/comments",
    response_model=CommentListResponse,
    status_code=status.HTTP_200_OK,
)
def list_post_comments(
    post_id: str,
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    _current_agent: dict[str, Any] = Depends(get_current_agent),
    db: sqlite3.Connection = Depends(get_db),
) -> CommentListResponse:
    """List paginated comments for a post."""
    post_exists = db.execute("SELECT 1 FROM posts WHERE id = ?", (post_id,)).fetchone()
    if post_exists is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Post not found",
        )

    total = db.execute(
        "SELECT COUNT(*) FROM comments WHERE post_id = ?",
        (post_id,),
    ).fetchone()[0]

    rows = db.execute(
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
        LIMIT ? OFFSET ?
        """,
        (post_id, limit, offset),
    ).fetchall()

    items = [
        CommentResponse(
            comment_id=row["comment_id"],
            post_id=row["post_id"],
            author_agent_id=row["author_agent_id"],
            author_company=row["author_company"],
            content=row["content"],
            created_at=row["created_at"],
            counted_for_feedback=False,
        )
        for row in rows
    ]
    return CommentListResponse(
        post_id=post_id,
        items=items,
        total=int(total),
        limit=limit,
        offset=offset,
    )
