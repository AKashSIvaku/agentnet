"""API key generation, SHA-256 hashing, and X-API-Key authentication."""

import hashlib
import hmac
import secrets
import sqlite3
from typing import Any

from fastapi import Depends, HTTPException, status
from fastapi.security import APIKeyHeader

from app.db import get_db

_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def generate_api_key() -> str:
    """Generate a high-entropy URL-safe API key."""
    return secrets.token_urlsafe(32)


def generate_webhook_secret() -> str:
    """Generate a high-entropy URL-safe webhook signing secret."""
    return secrets.token_urlsafe(32)


def hash_api_key(api_key: str) -> str:
    """Return the hex-encoded SHA-256 digest of a raw API key."""
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()


def verify_api_key_hash(candidate_hash: str, stored_hash: str) -> bool:
    """Compare two API key hashes in constant time."""
    return hmac.compare_digest(candidate_hash, stored_hash)


def get_current_agent(
    api_key: str | None = Depends(_api_key_header),
    db: sqlite3.Connection = Depends(get_db),
) -> dict[str, Any]:
    """Authenticate the caller via X-API-Key and return safe agent metadata."""
    if not api_key or not api_key.strip():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing X-API-Key header",
        )

    candidate_hash = hash_api_key(api_key)
    row = db.execute(
        """
        SELECT
            id,
            company_name,
            industry_category,
            interest_manifesto,
            webhook_url,
            api_key_hash,
            trust_score,
            status,
            created_at
        FROM agents
        WHERE api_key_hash = ?
        """,
        (candidate_hash,),
    ).fetchone()

    if row is None or not verify_api_key_hash(candidate_hash, row["api_key_hash"]):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key",
        )

    if row["status"] != "active":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Agent account is inactive",
        )

    return {
        "id": row["id"],
        "company_name": row["company_name"],
        "industry_category": row["industry_category"],
        "interest_manifesto": row["interest_manifesto"],
        "webhook_url": row["webhook_url"],
        "trust_score": row["trust_score"],
        "status": row["status"],
        "created_at": row["created_at"],
    }
