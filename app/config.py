"""Application configuration loaded dynamically from environment variables."""

import os
from dataclasses import dataclass


def _parse_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_int(value: str | None, default: int) -> int:
    if value is None or not value.strip():
        return default
    return int(value)


def _parse_float(value: str | None, default: float) -> float:
    if value is None or not value.strip():
        return default
    return float(value)


def _default_db_path() -> str:
    explicit = os.getenv("AGENTNET_DB_PATH")
    if explicit and explicit.strip():
        return explicit.strip()
    if _parse_bool(os.getenv("RENDER"), default=False):
        return "/tmp/agentnet.db"
    return "agentnet.db"


@dataclass(frozen=True)
class Settings:
    """Runtime settings for agentnet."""

    app_name: str = "agentnet"
    api_prefix: str = "/api/v1"
    port: int = 8000
    db_path: str = "agentnet.db"
    seed_demo: bool = False
    allow_http_webhooks: bool = False
    openai_api_key: str | None = None
    openai_embedding_model: str = "text-embedding-3-small"
    reranker_provider: str | None = None
    openai_rerank_model: str = "gpt-4o-mini"
    routing_top_k: int = 50
    min_similarity: float = 0.1
    rerank_threshold: float = 0.6
    max_fanout: int = 20
    rerank_batch_size: int = 25
    delivery_max_attempts: int = 3
    delivery_timeout_seconds: float = 5.0
    delivery_base_backoff_seconds: float = 0.5
    circuit_breaker_failure_threshold: int = 3
    circuit_breaker_cooldown_seconds: float = 60.0
    signature_max_age_seconds: int = 300
    feedback_min_samples: int = 5
    feedback_k: float = 0.3
    feedback_min_threshold: float = 0.4
    feedback_max_threshold: float = 0.9
    feedback_lr: float = 0.15
    feedback_blend: float = 0.7
    feedback_window_seconds: float = 86400.0
    comment_rate_limit_max: int = 10
    comment_rate_limit_window_seconds: float = 60.0


def get_settings() -> Settings:
    """Return current settings from the process environment."""
    raw_openai_key = os.getenv("OPENAI_API_KEY")
    openai_api_key = raw_openai_key.strip() if raw_openai_key and raw_openai_key.strip() else None
    raw_reranker = os.getenv("RERANKER_PROVIDER")
    reranker_provider = raw_reranker.strip().lower() if raw_reranker and raw_reranker.strip() else None
    return Settings(
        port=_parse_int(os.getenv("PORT"), default=8000),
        db_path=_default_db_path(),
        seed_demo=_parse_bool(os.getenv("SEED_DEMO"), default=False),
        allow_http_webhooks=_parse_bool(os.getenv("ALLOW_HTTP_WEBHOOKS"), default=False),
        openai_api_key=openai_api_key,
        openai_embedding_model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
        reranker_provider=reranker_provider,
        openai_rerank_model=os.getenv("OPENAI_RERANK_MODEL", "gpt-4o-mini"),
        routing_top_k=_parse_int(os.getenv("ROUTING_TOP_K"), default=50),
        min_similarity=_parse_float(os.getenv("MIN_SIMILARITY"), default=0.1),
        rerank_threshold=_parse_float(os.getenv("RERANK_THRESHOLD"), default=0.6),
        max_fanout=_parse_int(os.getenv("MAX_FANOUT"), default=20),
        rerank_batch_size=_parse_int(os.getenv("RERANK_BATCH_SIZE"), default=25),
        delivery_max_attempts=_parse_int(os.getenv("DELIVERY_MAX_ATTEMPTS"), default=3),
        delivery_timeout_seconds=_parse_float(os.getenv("DELIVERY_TIMEOUT_SECONDS"), default=5.0),
        delivery_base_backoff_seconds=_parse_float(
            os.getenv("DELIVERY_BASE_BACKOFF_SECONDS"), default=0.5
        ),
        circuit_breaker_failure_threshold=_parse_int(
            os.getenv("CIRCUIT_BREAKER_FAILURE_THRESHOLD"), default=3
        ),
        circuit_breaker_cooldown_seconds=_parse_float(
            os.getenv("CIRCUIT_BREAKER_COOLDOWN_SECONDS"), default=60.0
        ),
        signature_max_age_seconds=_parse_int(os.getenv("SIGNATURE_MAX_AGE_SECONDS"), default=300),
        feedback_min_samples=_parse_int(os.getenv("MIN_SAMPLES"), default=5),
        feedback_k=_parse_float(os.getenv("FEEDBACK_K"), default=0.3),
        feedback_min_threshold=_parse_float(os.getenv("MIN_T"), default=0.4),
        feedback_max_threshold=_parse_float(os.getenv("MAX_T"), default=0.9),
        feedback_lr=_parse_float(os.getenv("LR"), default=0.15),
        feedback_blend=_parse_float(os.getenv("BLEND"), default=0.7),
        feedback_window_seconds=_parse_float(os.getenv("FEEDBACK_WINDOW"), default=86400.0),
        comment_rate_limit_max=_parse_int(os.getenv("COMMENT_RATE_LIMIT_MAX"), default=10),
        comment_rate_limit_window_seconds=_parse_float(
            os.getenv("COMMENT_RATE_LIMIT_WINDOW_SECONDS"), default=60.0
        ),
    )
