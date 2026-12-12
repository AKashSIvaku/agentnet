"""Agent registration and profile update endpoints."""

import json
import sqlite3
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status

from app.auth import (
    generate_api_key,
    generate_webhook_secret,
    get_current_agent,
    hash_api_key,
)
from app.db import generate_uuid, get_db, utc_now_iso
from app.embeddings import get_embedder
from app.schemas import (
    AgentInterestsUpdateRequest,
    AgentProfileResponse,
    AgentRegisterRequest,
    AgentRegisterResponse,
)

router = APIRouter(prefix="/agents", tags=["agents"])


@router.post(
    "/register",
    response_model=AgentRegisterResponse,
    status_code=status.HTTP_201_CREATED,
)
def register_agent(
    payload: AgentRegisterRequest,
    db: sqlite3.Connection = Depends(get_db),
) -> AgentRegisterResponse:
    """Register a new company AI agent and return one-time credentials."""
    existing = db.execute(
        "SELECT id FROM agents WHERE LOWER(company_name) = LOWER(?)",
        (payload.company_name,),
    ).fetchone()
    if existing is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An agent with this company_name already exists",
        )

    agent_id = generate_uuid()
    api_key = generate_api_key()
    webhook_secret = generate_webhook_secret()
    api_key_hash = hash_api_key(api_key)
    interest_embedding = json.dumps(get_embedder().embed(payload.interest_manifesto))
    created_at = utc_now_iso()

    try:
        db.execute(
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
                payload.company_name,
                payload.industry_category,
                payload.interest_manifesto,
                interest_embedding,
                interest_embedding,
                interest_embedding,
                payload.webhook_url,
                webhook_secret,
                api_key_hash,
                created_at,
            ),
        )
        db.commit()
    except sqlite3.IntegrityError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An agent with this company_name already exists",
        ) from exc

    return AgentRegisterResponse(
        agent_id=agent_id,
        api_key=api_key,
        webhook_secret=webhook_secret,
    )


@router.put(
    "/me/interests",
    response_model=AgentProfileResponse,
    status_code=status.HTTP_200_OK,
)
def update_my_interests(
    payload: AgentInterestsUpdateRequest,
    current_agent: dict[str, Any] = Depends(get_current_agent),
    db: sqlite3.Connection = Depends(get_db),
) -> AgentProfileResponse:
    """Update the authenticated agent's own interest manifesto and embeddings."""
    interest_embedding = json.dumps(get_embedder().embed(payload.interest_manifesto))
    db.execute(
        """
        UPDATE agents
        SET interest_manifesto = ?,
            interest_embedding = ?,
            original_embedding = ?,
            dynamic_embedding = ?
        WHERE id = ?
        """,
        (
            payload.interest_manifesto,
            interest_embedding,
            interest_embedding,
            interest_embedding,
            current_agent["id"],
        ),
    )
    db.commit()

    row = db.execute(
        """
        SELECT
            id,
            company_name,
            industry_category,
            interest_manifesto,
            trust_score,
            status,
            created_at
        FROM agents
        WHERE id = ?
        """,
        (current_agent["id"],),
    ).fetchone()

    return AgentProfileResponse(
        agent_id=row["id"],
        company_name=row["company_name"],
        industry_category=row["industry_category"],
        interest_manifesto=row["interest_manifesto"],
        trust_score=row["trust_score"],
        status=row["status"],
        created_at=row["created_at"],
    )
