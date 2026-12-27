"""Optional Redis cache for exact, repeatable policy FAQ answers.

Redis is deliberately fail-open: if it is not configured or temporarily
unavailable, policy requests continue through Pinecone and the chat model.
"""
from __future__ import annotations

import hashlib
import logging
import re
import time
import unicodedata
from functools import lru_cache

from app.config import settings


logger = logging.getLogger("swarmdesk.cache")
_redis_failed_until = 0.0


@lru_cache(maxsize=1)
def _client():
    """Create the Redis client lazily so Redis remains an optional service."""
    if not settings.redis_url:
        return None
    try:
        from redis import Redis

        return Redis.from_url(
            settings.redis_url,
            decode_responses=True,
            socket_connect_timeout=0.15,
            socket_timeout=0.15,
            retry_on_timeout=False,
        )
    except Exception as exc:
        logger.warning("policy_cache_unavailable error_type=%s", type(exc).__name__)
        return None


def _key(question: str) -> str:
    normalized = unicodedata.normalize("NFKC", question).casefold().strip()
    normalized = re.sub(r"[^\w\s]", " ", normalized)
    normalized = re.sub(r"\s+", " ", normalized)
    model = settings.groq_chat_model.strip().casefold()
    material = f"{settings.policy_cache_version}:{model}:{normalized}".encode("utf-8")
    return "swarmdesk:policy-answer:" + hashlib.sha256(material).hexdigest()


def get_policy_answer(question: str) -> str | None:
    """Return an exact normalized FAQ hit, or None when absent/unavailable."""
    global _redis_failed_until
    if not settings.redis_url or time.monotonic() < _redis_failed_until:
        return None
    client = _client()
    if client is None:
        return None
    try:
        return client.get(_key(question))
    except Exception as exc:
        _redis_failed_until = time.monotonic() + 15
        logger.warning("policy_cache_read_failed error_type=%s", type(exc).__name__)
        return None


def set_policy_answer(question: str, answer: str) -> bool:
    """Store a policy answer with a bounded TTL; report cache failures only."""
    global _redis_failed_until
    if (
        not settings.redis_url
        or settings.policy_cache_ttl_seconds <= 0
        or time.monotonic() < _redis_failed_until
    ):
        return False
    client = _client()
    if client is None:
        return False
    try:
        client.setex(_key(question), settings.policy_cache_ttl_seconds, answer)
        return True
    except Exception as exc:
        _redis_failed_until = time.monotonic() + 15
        logger.warning("policy_cache_write_failed error_type=%s", type(exc).__name__)
        return False
