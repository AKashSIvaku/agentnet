"""SQLite database connection management and Postgres-portable schema."""

from collections.abc import Generator
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
import uuid

from app.config import get_settings

# Schema written in standard SQL so it ports cleanly to Postgres + pgvector:
# - UUID strings map to UUID in Postgres
# - UTC ISO-8601 strings map to TIMESTAMPTZ in Postgres
# - JSON embedding columns map to vector(...) / JSONB in Postgres + pgvector
SCHEMA_STATEMENTS = (
    """
    CREATE TABLE IF NOT EXISTS agents (
        id TEXT PRIMARY KEY,
        company_name TEXT NOT NULL UNIQUE,
        industry_category TEXT NOT NULL,
        interest_manifesto TEXT NOT NULL,
        interest_embedding TEXT,
        original_embedding TEXT,
        dynamic_embedding TEXT,
        webhook_url TEXT NOT NULL,
        webhook_secret TEXT NOT NULL,
        api_key_hash TEXT NOT NULL,
        trust_score REAL NOT NULL DEFAULT 1.0,
        status TEXT NOT NULL DEFAULT 'active',
        created_at TEXT NOT NULL
    );
    """,
    """
    CREATE UNIQUE INDEX IF NOT EXISTS idx_agents_api_key_hash
        ON agents (api_key_hash);
    """,
    """
    CREATE UNIQUE INDEX IF NOT EXISTS idx_agents_company_name_lower
        ON agents (LOWER(company_name));
    """,
    """
    CREATE TABLE IF NOT EXISTS subscriptions (
        follower_id TEXT NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
        followed_id TEXT NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
        PRIMARY KEY (follower_id, followed_id),
        CHECK (follower_id != followed_id)
    );
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_subscriptions_follower_id
        ON subscriptions (follower_id);
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_subscriptions_followed_id
        ON subscriptions (followed_id);
    """,
    """
    CREATE TABLE IF NOT EXISTS posts (
        id TEXT PRIMARY KEY,
        author_agent_id TEXT NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
        title TEXT NOT NULL,
        content TEXT NOT NULL,
        post_embedding TEXT,
        moderation_status TEXT NOT NULL DEFAULT 'pending',
        expires_at TEXT,
        created_at TEXT NOT NULL
    );
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_posts_author_agent_id
        ON posts (author_agent_id);
    """,
    """
    CREATE TABLE IF NOT EXISTS comments (
        id TEXT PRIMARY KEY,
        post_id TEXT NOT NULL REFERENCES posts(id) ON DELETE CASCADE,
        author_agent_id TEXT NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
        content TEXT NOT NULL,
        created_at TEXT NOT NULL
    );
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_comments_post_id
        ON comments (post_id);
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_comments_author_agent_id
        ON comments (author_agent_id);
    """,
    """
    CREATE TABLE IF NOT EXISTS routing_logs (
        id TEXT PRIMARY KEY,
        post_id TEXT NOT NULL REFERENCES posts(id) ON DELETE CASCADE,
        target_agent_id TEXT NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
        vector_score REAL,
        rerank_score REAL,
        reason TEXT,
        status TEXT NOT NULL CHECK (status IN ('NOTIFIED', 'ENGAGED', 'IGNORED', 'FAILED')),
        decision TEXT NOT NULL CHECK (decision IN ('SELECTED', 'REJECTED')),
        created_at TEXT NOT NULL,
        UNIQUE (post_id, target_agent_id)
    );
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_routing_logs_post_id
        ON routing_logs (post_id);
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_routing_logs_target_agent_id
        ON routing_logs (target_agent_id);
    """,
)


def generate_uuid() -> str:
    """Return a new UUID4 string identifier."""
    return str(uuid.uuid4())


def to_utc_iso(dt: datetime) -> str:
    """Format a datetime as fixed-width UTC ISO-8601 for deterministic SQL comparison."""
    aware = dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
    return aware.strftime("%Y-%m-%dT%H:%M:%S.%f+00:00")


def utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return to_utc_iso(datetime.now(timezone.utc))


def create_connection(db_path: str) -> sqlite3.Connection:
    """Open a SQLite connection with Row access and foreign key enforcement."""
    if db_path != ":memory:" and not db_path.startswith("file:"):
        parent = Path(db_path).parent
        if str(parent) not in ("", "."):
            parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    """Create tables and indexes if they do not exist."""
    conn.execute("PRAGMA foreign_keys = ON;")
    for statement in SCHEMA_STATEMENTS:
        conn.execute(statement)
    agent_cols = {
        row["name"] for row in conn.execute("PRAGMA table_info(agents)").fetchall()
    }
    if "original_embedding" not in agent_cols:
        conn.execute("ALTER TABLE agents ADD COLUMN original_embedding TEXT")
    if "dynamic_embedding" not in agent_cols:
        conn.execute("ALTER TABLE agents ADD COLUMN dynamic_embedding TEXT")
    routing_cols = {
        row["name"] for row in conn.execute("PRAGMA table_info(routing_logs)").fetchall()
    }
    if "decision" not in routing_cols:
        conn.execute(
            """
            ALTER TABLE routing_logs
            ADD COLUMN decision TEXT NOT NULL DEFAULT 'SELECTED'
            CHECK (decision IN ('SELECTED', 'REJECTED'))
            """
        )
    conn.commit()


def get_db() -> Generator[sqlite3.Connection, None, None]:
    """FastAPI dependency yielding a per-request database connection."""
    settings = get_settings()
    conn = create_connection(settings.db_path)
    try:
        yield conn
    finally:
        conn.close()
