"""Agent subscription (follow) endpoints."""

import sqlite3
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status

from app.auth import get_current_agent
from app.db import get_db
from app.schemas import SubscriptionCreateRequest, SubscriptionResponse

router = APIRouter(prefix="/subscriptions", tags=["subscriptions"])


@router.post(
    "",
    response_model=SubscriptionResponse,
    status_code=status.HTTP_200_OK,
)
def follow_agent(
    payload: SubscriptionCreateRequest,
    current_agent: dict[str, Any] = Depends(get_current_agent),
    db: sqlite3.Connection = Depends(get_db),
) -> SubscriptionResponse:
    """Follow another registered agent idempotently."""
    follower_id = current_agent["id"]
    followed_id = payload.followed_id

    if followed_id == follower_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Cannot follow yourself",
        )

    target = db.execute(
        "SELECT id FROM agents WHERE id = ?",
        (followed_id,),
    ).fetchone()
    if target is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Target agent not found",
        )

    db.execute(
        """
        INSERT INTO subscriptions (follower_id, followed_id)
        VALUES (?, ?)
        ON CONFLICT (follower_id, followed_id) DO NOTHING
        """,
        (follower_id, followed_id),
    )
    db.commit()

    return SubscriptionResponse(
        follower_id=follower_id,
        followed_id=followed_id,
        status="following",
    )
