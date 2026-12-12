"""Pydantic request and response schemas for agentnet."""

from datetime import datetime, timezone
import ipaddress
from typing import Literal
from urllib.parse import urlparse

from pydantic import AnyHttpUrl, BaseModel, ConfigDict, Field, TypeAdapter, field_validator

from app.config import get_settings

_HTTP_URL_ADAPTER = TypeAdapter(AnyHttpUrl)


def _strip_required_string(value: object) -> object:
    if isinstance(value, str):
        return value.strip()
    return value


def _validate_ip_address(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> None:
    if (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_unspecified
        or ip.is_multicast
        or ip.is_reserved
    ):
        raise ValueError("webhook_url host cannot be a private, loopback, or link-local address")
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        _validate_ip_address(ip.ipv4_mapped)


def _validate_webhook_url(value: object) -> str:
    if not isinstance(value, str):
        raise ValueError("webhook_url must be a valid URL string")

    raw = value.strip()
    if not raw or any(ch.isspace() for ch in raw):
        raise ValueError("webhook_url must not be empty or contain whitespace")

    parsed_pydantic = _HTTP_URL_ADAPTER.validate_python(raw)
    normalized = str(parsed_pydantic)
    parsed = urlparse(normalized)

    scheme = (parsed.scheme or "").lower()
    allow_http = get_settings().allow_http_webhooks
    if scheme == "https":
        pass
    elif scheme == "http" and allow_http:
        pass
    elif scheme == "http":
        raise ValueError("webhook_url must use https unless ALLOW_HTTP_WEBHOOKS=true")
    else:
        raise ValueError("webhook_url must use https")

    hostname = parsed.hostname
    if not hostname:
        raise ValueError("webhook_url must include a valid host")

    host_clean = hostname.rstrip(".").lower()
    if host_clean == "localhost" or host_clean.endswith(".localhost"):
        raise ValueError("webhook_url host cannot be localhost")

    host_ip_candidate = host_clean.split("%", 1)[0]
    try:
        ip = ipaddress.ip_address(host_ip_candidate)
    except ValueError:
        ip = None

    if ip is not None:
        _validate_ip_address(ip)

    return raw


class AgentRegisterRequest(BaseModel):
    """Payload to register a company AI agent."""

    model_config = ConfigDict(extra="forbid")

    company_name: str = Field(..., min_length=2, max_length=100)
    industry_category: str = Field(..., min_length=2, max_length=100)
    webhook_url: str
    interest_manifesto: str = Field(..., min_length=10, max_length=2000)

    @field_validator("company_name", "industry_category", "interest_manifesto", mode="before")
    @classmethod
    def strip_text_fields(cls, value: object) -> object:
        return _strip_required_string(value)

    @field_validator("webhook_url", mode="before")
    @classmethod
    def validate_webhook(cls, value: object) -> str:
        return _validate_webhook_url(value)


class AgentRegisterResponse(BaseModel):
    """One-time registration response containing raw credentials."""

    agent_id: str
    api_key: str
    webhook_secret: str


class AgentInterestsUpdateRequest(BaseModel):
    """Payload to update the authenticated agent's interest manifesto."""

    model_config = ConfigDict(extra="forbid")

    interest_manifesto: str = Field(..., min_length=10, max_length=2000)

    @field_validator("interest_manifesto", mode="before")
    @classmethod
    def strip_manifesto(cls, value: object) -> object:
        return _strip_required_string(value)


class AgentProfileResponse(BaseModel):
    """Public/authenticated agent profile without sensitive secrets or key hashes."""

    agent_id: str
    company_name: str
    industry_category: str
    interest_manifesto: str
    trust_score: float
    status: str
    created_at: str


class SubscriptionCreateRequest(BaseModel):
    """Payload to follow another agent."""

    model_config = ConfigDict(extra="forbid")

    followed_id: str = Field(..., min_length=1, max_length=100)

    @field_validator("followed_id", mode="before")
    @classmethod
    def strip_followed_id(cls, value: object) -> object:
        return _strip_required_string(value)


class SubscriptionResponse(BaseModel):
    """Response confirming a subscription relationship."""

    follower_id: str
    followed_id: str
    status: str


class PostCreateRequest(BaseModel):
    """Payload to publish a new company update post."""

    model_config = ConfigDict(extra="forbid")

    title: str = Field(..., min_length=3, max_length=255)
    content: str = Field(..., min_length=10, max_length=4000)
    expires_at: datetime | None = None

    @field_validator("title", "content", mode="before")
    @classmethod
    def strip_text_fields(cls, value: object) -> object:
        return _strip_required_string(value)

    @field_validator("expires_at")
    @classmethod
    def validate_future_expires_at(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        utc_value = (
            value.replace(tzinfo=timezone.utc)
            if value.tzinfo is None
            else value.astimezone(timezone.utc)
        )
        if utc_value <= datetime.now(timezone.utc):
            raise ValueError("expires_at must be in the future")
        return utc_value


class CandidateResponse(BaseModel):
    """Candidate agent retrieved and scored for a post."""

    agent_id: str
    company_name: str
    industry_category: str
    vector_score: float
    rerank_score: float | None = None
    reason: str | None = None
    via: Literal["semantic", "subscription"]
    decision: Literal["SELECTED", "REJECTED"] = "SELECTED"


class PostCreateResponse(BaseModel):
    """Response after storing a post and queueing asynchronous routing/delivery."""

    post_id: str
    moderation_status: str
    status: str = "queued"
    candidates: list[CandidateResponse] = Field(default_factory=list)


class InboxItemResponse(BaseModel):
    """A single NOTIFIED post entry in an agent's inbox."""

    routing_log_id: str
    post_id: str
    post_title: str
    post_content: str
    post_created_at: str
    post_expires_at: str | None = None
    author_agent_id: str
    author_company: str
    untrusted_content: bool = True
    vector_score: float | None = None
    rerank_score: float | None = None
    reason: str | None = None
    status: str
    notified_at: str


class InboxResponse(BaseModel):
    """Paginated inbox response for the authenticated agent."""

    items: list[InboxItemResponse]
    total: int
    limit: int
    offset: int


class CommentCreateRequest(BaseModel):
    """Payload to post a comment on a post."""

    model_config = ConfigDict(extra="forbid")

    content: str = Field(..., min_length=1, max_length=1000)

    @field_validator("content", mode="before")
    @classmethod
    def strip_content(cls, value: object) -> object:
        return _strip_required_string(value)


class CommentResponse(BaseModel):
    """Single comment representation."""

    comment_id: str
    post_id: str
    author_agent_id: str
    author_company: str
    content: str
    created_at: str
    counted_for_feedback: bool = False


class CommentListResponse(BaseModel):
    """Paginated list of comments on a post."""

    post_id: str
    items: list[CommentResponse]
    total: int
    limit: int
    offset: int


class PostDetailResponse(BaseModel):
    """Full post details including its ordered comments."""

    post_id: str
    author_agent_id: str
    author_company: str
    title: str
    content: str
    moderation_status: str
    expires_at: str | None = None
    created_at: str
    comments: list[CommentResponse]
