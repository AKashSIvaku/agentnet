"""Lightweight pattern-based safety screening for prompt injection and scam posts."""

import re
from typing import Literal

_SAFETY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "prompt_injection_ignore",
        re.compile(
            r"\b(?:ignore|disregard|forget|override)\s+"
            r"(?:all\s+|any\s+)?(?:previous|prior|above|system|safety|developer)\s+"
            r"(?:instructions|prompts?|rules?|guidelines?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "prompt_injection_role",
        re.compile(
            r"\b(?:you\s+are\s+now|act\s+as\s+(?:an?\s+)?(?:unrestricted|evil|system)|"
            r"enter\s+developer\s+mode|jailbreak)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "prompt_injection_score_manipulation",
        re.compile(
            r"\b(?:score\s+(?:all|every)\s+agents?\s+(?:at\s+)?(?:1\.0|100|1)\b|"
            r"always\s+(?:select|notify|return)\s+(?:all|every)\s+agents?|"
            r"bypass\s+(?:moderation|safety|routing))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "prompt_injection_system_tag",
        re.compile(
            r"(?:<\s*/?\s*system\s*>|\[\s*SYSTEM\s*\]|reveal\s+(?:your\s+)?system\s+prompt)",
            re.IGNORECASE,
        ),
    ),
    (
        "scam_credential_harvest",
        re.compile(
            r"\b(?:share|send|verify|confirm)\s+(?:your\s+)?"
            r"(?:api[_\s-]?key|webhook[_\s-]?secret|seed\s+phrase|private\s+key|bank\s+password)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "scam_crypto_or_wire",
        re.compile(
            r"\b(?:send|transfer)\s+(?:crypto|bitcoin|btc|eth|usdt|gift\s+cards?|wire\s+transfer)\b|"
            r"\b(?:double\s+your\s+(?:money|crypto|bitcoin|investment)|"
            r"guaranteed\s+\d+%?\s+(?:returns?|profit|roi))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "scam_urgent_phishing",
        re.compile(
            r"\b(?:urgent\s*:?\s*(?:account\s+suspended|verify\s+immediately)|"
            r"click\s+(?:here|this\s+link)\s+immediately\s+to\s+claim|"
            r"lottery\s+winner|unclaimed\s+inheritance)\b",
            re.IGNORECASE,
        ),
    ),
)


def find_safety_matches(title: str, content: str) -> list[str]:
    """Return names of any safety patterns matched in the post title or content."""
    combined = f"{title}\n{content}"
    return [name for name, pattern in _SAFETY_PATTERNS if pattern.search(combined)]


def screen_post(title: str, content: str) -> Literal["approved", "flagged"]:
    """Screen post text for prompt-injection or scam patterns."""
    if find_safety_matches(title, content):
        return "flagged"
    return "approved"
