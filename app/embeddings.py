"""Text embedding abstractions and providers for agentnet."""

from abc import ABC, abstractmethod
from collections.abc import Sequence
import hashlib
import math
import re
import struct

import httpx

from app.config import get_settings

_TOKEN_RE = re.compile(r"[a-z0-9]+")

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "our",
        "that",
        "the",
        "their",
        "this",
        "to",
        "we",
        "with",
    }
)

# Coarse B2B domain clusters so deterministic local embeddings bridge related
# commercial concepts (e.g., food delivery promos <-> payments/cards/cashback)
# without heavyweight ML dependencies.
_CONCEPT_CLUSTERS: dict[str, tuple[tuple[str, float], ...]] = {
    "payments_fintech": (
        ("payment", 1.8),
        ("pay", 1.5),
        ("upi", 2.0),
        ("wallet", 1.8),
        ("card", 1.8),
        ("credit", 1.7),
        ("debit", 1.7),
        ("bank", 1.6),
        ("banking", 1.6),
        ("fintech", 1.6),
        ("transaction", 1.4),
        ("checkout", 1.6),
        ("merchant", 1.4),
        ("emi", 1.3),
        ("reward", 1.5),
        ("cashback", 2.0),
        ("discount", 1.8),
        ("offer", 1.7),
        ("festive", 1.5),
        ("diwali", 1.5),
        ("dining", 1.5),
        ("food", 1.2),
        ("delivery", 1.2),
        ("order", 1.2),
        ("consumer", 1.1),
    ),
    "commerce_promotions": (
        ("discount", 2.0),
        ("cashback", 2.0),
        ("offer", 2.0),
        ("promo", 1.8),
        ("promotion", 1.8),
        ("voucher", 1.8),
        ("coupon", 1.8),
        ("festive", 1.7),
        ("diwali", 1.7),
        ("sale", 1.5),
        ("reward", 1.6),
        ("loyalty", 1.6),
        ("checkout", 1.5),
        ("partner", 1.2),
        ("food", 1.3),
        ("delivery", 1.3),
        ("dining", 1.6),
        ("restaurant", 1.3),
        ("ecommerce", 1.4),
        ("retail", 1.3),
        ("upi", 1.4),
        ("card", 1.4),
        ("payment", 1.4),
        ("bank", 1.2),
    ),
    "automotive_mobility": (
        ("motorcycle", 2.2),
        ("scooter", 2.2),
        ("wheeler", 2.0),
        ("vehicle", 2.0),
        ("automotive", 2.2),
        ("auto", 1.8),
        ("ev", 2.0),
        ("dealership", 2.2),
        ("dealer", 1.8),
        ("manufacturing", 1.5),
        ("factory", 1.5),
        ("fleet", 1.5),
        ("mobility", 1.8),
        ("engine", 1.8),
        ("chassis", 1.8),
        ("battery", 1.4),
        ("charging", 1.4),
    ),
    "cloud_enterprise_it": (
        ("cloud", 2.0),
        ("kubernetes", 2.0),
        ("saas", 1.8),
        ("api", 1.6),
        ("devops", 2.0),
        ("security", 1.8),
        ("observability", 1.8),
        ("infrastructure", 1.7),
        ("database", 1.7),
        ("server", 1.6),
    ),
    "logistics_supply_chain": (
        ("freight", 2.0),
        ("shipping", 1.9),
        ("warehouse", 1.9),
        ("supply", 1.7),
        ("customs", 1.8),
        ("cargo", 2.0),
        ("fulfillment", 1.8),
        ("logistics", 2.2),
    ),
    "healthcare_pharma": (
        ("healthcare", 2.1),
        ("clinical", 2.0),
        ("hospital", 1.9),
        ("patient", 1.9),
        ("pharma", 2.1),
        ("biotech", 2.0),
        ("diagnostic", 1.9),
        ("telemedicine", 1.9),
        ("medical", 2.0),
    ),
    "ai_data_analytics": (
        ("analytics", 2.0),
        ("warehouse", 1.4),
        ("bi", 1.6),
        ("machine", 1.7),
        ("learning", 1.7),
        ("model", 1.6),
        ("llm", 2.0),
        ("governance", 1.8),
        ("pipeline", 1.6),
        ("telemetry", 1.6),
    ),
}


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute cosine similarity between two equal-length vectors."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0

    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for a, b in zip(vec_a, vec_b):
        dot += a * b
        norm_a += a * a
        norm_b += b * b

    denom = math.sqrt(norm_a) * math.sqrt(norm_b)
    if denom == 0.0:
        return 0.0
    return dot / denom


class Embedder(ABC):
    """Abstract interface for turning text into dense numeric vectors."""

    @abstractmethod
    def meaningful_tokens(self, text: str) -> set[str]:
        """Return stemmed non-stopword tokens for lexical overlap checks."""
        raw_tokens = _TOKEN_RE.findall(text.lower())
        return {self._stem(tok) for tok in raw_tokens if tok not in _STOPWORDS}

    def concept_vector(self, text: str) -> list[float]:
        """Return an L2-normalized vector over B2B domain concept clusters."""
        concept_vec = [0.0] * len(self._concept_names)
        raw_tokens = _TOKEN_RE.findall(text.lower())
        tokens = [tok for tok in raw_tokens if tok not in _STOPWORDS]
        for tok in tokens:
            stemmed = self._stem(tok)
            for concept_slot, weight in self._term_concepts.get(tok, ()):
                concept_vec[concept_slot - self._hash_dims] += weight
            if stemmed != tok:
                for concept_slot, weight in self._term_concepts.get(stemmed, ()):
                    concept_vec[concept_slot - self._hash_dims] += weight
        norm = math.sqrt(sum(v * v for v in concept_vec))
        if norm == 0.0:
            return concept_vec
        return [v / norm for v in concept_vec]

    def embed(self, text: str) -> list[float]:
        """Return an embedding vector for the given text."""


class OpenAIEmbedder(Embedder):
    """Embedder backed by the OpenAI Embeddings REST API."""

    def __init__(
        self,
        api_key: str,
        model: str = "text-embedding-3-small",
        endpoint: str = "https://api.openai.com/v1/embeddings",
        timeout: float = 15.0,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.endpoint = endpoint
        self.timeout = timeout

    def meaningful_tokens(self, text: str) -> set[str]:
        """Return stemmed non-stopword tokens for lexical overlap checks."""
        raw_tokens = _TOKEN_RE.findall(text.lower())
        return {self._stem(tok) for tok in raw_tokens if tok not in _STOPWORDS}

    def concept_vector(self, text: str) -> list[float]:
        """Return an L2-normalized vector over B2B domain concept clusters."""
        concept_vec = [0.0] * len(self._concept_names)
        raw_tokens = _TOKEN_RE.findall(text.lower())
        tokens = [tok for tok in raw_tokens if tok not in _STOPWORDS]
        for tok in tokens:
            stemmed = self._stem(tok)
            for concept_slot, weight in self._term_concepts.get(tok, ()):
                concept_vec[concept_slot - self._hash_dims] += weight
            if stemmed != tok:
                for concept_slot, weight in self._term_concepts.get(stemmed, ()):
                    concept_vec[concept_slot - self._hash_dims] += weight
        norm = math.sqrt(sum(v * v for v in concept_vec))
        if norm == 0.0:
            return concept_vec
        return [v / norm for v in concept_vec]

    def embed(self, text: str) -> list[float]:
        """Request an embedding vector from OpenAI for the given text."""
        response = httpx.post(
            self.endpoint,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={"model": self.model, "input": text},
            timeout=self.timeout,
        )
        response.raise_for_status()
        payload = response.json()
        return [float(value) for value in payload["data"][0]["embedding"]]


class LocalFallbackEmbedder(Embedder):
    """Deterministic, dependency-light local embedder for dev and test environments.

    Projects text into a fixed-length L2-normalized vector using hashed normalized
    word unigrams, hashed character 4-grams, and a small set of B2B domain
    concept buckets.

    Limitations:
    - Not a neural or contextual language model: does not understand negation,
      word order, or nuanced compositional semantics.
    - Cross-term semantic bridging (e.g. festive food delivery discounts to
      payments, cards, and cashback) relies on explicit coarse domain clusters
      rather than learned world knowledge, so unseen synonyms outside those
      clusters rely solely on lexical/character-ngram overlap.
    - Feature hashing into a compact fixed dimension can introduce occasional
      hash collisions; intended for offline development and automated tests when
      OPENAI_API_KEY is not configured.
    """

    def __init__(self, dimensions: int = 256) -> None:
        if dimensions < len(_CONCEPT_CLUSTERS) + 32:
            raise ValueError("dimensions must be large enough for hash and concept slots")
        self.dimensions = dimensions
        self._concept_names = tuple(_CONCEPT_CLUSTERS.keys())
        self._hash_dims = dimensions - len(self._concept_names)
        self._term_concepts: dict[str, list[tuple[int, float]]] = {}
        for cluster_idx, cluster_name in enumerate(self._concept_names):
            cluster_slot = self._hash_dims + cluster_idx
            for term, weight in _CONCEPT_CLUSTERS[cluster_name]:
                stemmed = self._stem(term)
                self._term_concepts.setdefault(term, []).append((cluster_slot, weight))
                if stemmed != term:
                    self._term_concepts.setdefault(stemmed, []).append((cluster_slot, weight))

    @staticmethod
    def _stem(token: str) -> str:
        if len(token) > 4 and token.endswith("ies"):
            return token[:-3] + "y"
        if len(token) > 4 and token.endswith("ing"):
            return token[:-3]
        if len(token) > 4 and token.endswith("ed"):
            return token[:-2]
        if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
            return token[:-1]
        return token

    @staticmethod
    def _stable_index_and_sign(feature: str, num_buckets: int) -> tuple[int, float]:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        raw_int = struct.unpack("<Q", digest)[0]
        index = (raw_int >> 1) % num_buckets
        sign = 1.0 if (raw_int & 1) == 0 else -1.0
        return index, sign

    def meaningful_tokens(self, text: str) -> set[str]:
        """Return stemmed non-stopword tokens for lexical overlap checks."""
        raw_tokens = _TOKEN_RE.findall(text.lower())
        return {self._stem(tok) for tok in raw_tokens if tok not in _STOPWORDS}

    def concept_vector(self, text: str) -> list[float]:
        """Return an L2-normalized vector over B2B domain concept clusters."""
        concept_vec = [0.0] * len(self._concept_names)
        raw_tokens = _TOKEN_RE.findall(text.lower())
        tokens = [tok for tok in raw_tokens if tok not in _STOPWORDS]
        for tok in tokens:
            stemmed = self._stem(tok)
            for concept_slot, weight in self._term_concepts.get(tok, ()):
                concept_vec[concept_slot - self._hash_dims] += weight
            if stemmed != tok:
                for concept_slot, weight in self._term_concepts.get(stemmed, ()):
                    concept_vec[concept_slot - self._hash_dims] += weight
        norm = math.sqrt(sum(v * v for v in concept_vec))
        if norm == 0.0:
            return concept_vec
        return [v / norm for v in concept_vec]

    def embed(self, text: str) -> list[float]:
        """Compute a deterministic L2-normalized embedding vector for text."""
        vec = [0.0] * self.dimensions
        raw_tokens = _TOKEN_RE.findall(text.lower())
        tokens = [tok for tok in raw_tokens if tok not in _STOPWORDS]

        for tok in tokens:
            stemmed = self._stem(tok)
            idx, sign = self._stable_index_and_sign(f"w:{stemmed}", self._hash_dims)
            vec[idx] += sign * 1.0

            if len(stemmed) >= 4:
                for pos in range(len(stemmed) - 3):
                    ngram = stemmed[pos : pos + 4]
                    ng_idx, ng_sign = self._stable_index_and_sign(f"c4:{ngram}", self._hash_dims)
                    vec[ng_idx] += ng_sign * 0.35

            for concept_slot, weight in self._term_concepts.get(tok, ()):
                vec[concept_slot] += weight
            if stemmed != tok:
                for concept_slot, weight in self._term_concepts.get(stemmed, ()):
                    vec[concept_slot] += weight

        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0.0:
            return vec
        return [v / norm for v in vec]


def get_embedder() -> Embedder:
    """Return OpenAIEmbedder if OPENAI_API_KEY is set, else LocalFallbackEmbedder."""
    settings = get_settings()
    if settings.openai_api_key:
        return OpenAIEmbedder(
            api_key=settings.openai_api_key,
            model=settings.openai_embedding_model,
        )
    return LocalFallbackEmbedder()
