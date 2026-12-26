"""Optional Redis cache & rate limiter with automatic thread-safe in-memory fallback."""

import json
import logging
import os
import threading
import time
from typing import Any

logger = logging.getLogger("medic_chatbot.cache")

REDIS_URL = (os.environ.get("REDIS_URL") or "").strip()
ANSWER_CACHE_TTL = int(os.environ.get("REDIS_CACHE_TTL", "3600"))
WEB_CACHE_TTL = int(os.environ.get("REDIS_WEB_CACHE_TTL", "86400"))
MEMORY_CACHE_MAX = 256


class CacheManager:
    """Uses Redis when REDIS_URL is configured and reachable; otherwise falls back to RAM."""

    def __init__(self, url: str = "") -> None:
        self._url = url
        self._client: Any = None
        self._connected = False
        self._lock = threading.Lock()
        self._mem: dict[str, tuple[float, Any]] = {}
        self._rate_mem: dict[str, tuple[float, int]] = {}
        if self._url:
            self._connect()

    def _connect(self) -> None:
        try:
            import redis  # type: ignore[import-not-found]

            client = redis.Redis.from_url(
                self._url,
                decode_responses=True,
                socket_connect_timeout=0.5,
                socket_timeout=0.5,
            )
            client.ping()
            self._client = client
            self._connected = True
            logger.info("Connected to Redis cache (%s).", self._url)
        except Exception as exc:
            self._client = None
            self._connected = False
            logger.warning("Redis unavailable (%s) — using in-memory cache fallback.", exc)

    def status(self) -> dict[str, Any]:
        return {
            "backend": "redis" if self._connected else "memory",
            "configured": bool(self._url),
            "connected": self._connected,
        }

    def get_json(self, key: str) -> Any:
        if self._connected and self._client is not None:
            try:
                raw = self._client.get(key)
                return json.loads(raw) if raw is not None else None
            except Exception:
                self._connected = False
        now = time.time()
        with self._lock:
            entry = self._mem.get(key)
            if not entry:
                return None
            expires_at, value = entry
            if expires_at < now:
                self._mem.pop(key, None)
                return None
            return value

    def set_json(self, key: str, value: Any, ttl_seconds: int) -> None:
        if self._connected and self._client is not None:
            try:
                self._client.setex(key, ttl_seconds, json.dumps(value, ensure_ascii=False))
                return
            except Exception:
                self._connected = False
        with self._lock:
            if len(self._mem) >= MEMORY_CACHE_MAX:
                oldest = next(iter(self._mem))
                self._mem.pop(oldest, None)
            self._mem[key] = (time.time() + ttl_seconds, value)

    def delete_prefix(self, prefix: str) -> None:
        if self._connected and self._client is not None:
            try:
                keys = list(self._client.scan_iter(match=f"{prefix}*"))
                if keys:
                    self._client.delete(*keys)
            except Exception:
                self._connected = False
        with self._lock:
            for k in [k for k in self._mem if k.startswith(prefix)]:
                self._mem.pop(k, None)

    def allow_request(self, bucket: str, limit: int = 60, window_seconds: int = 60) -> bool:
        """Simple fixed-window rate limiter. Returns True if request is allowed."""
        key = f"ratelimit:{bucket}"
        if self._connected and self._client is not None:
            try:
                pipe = self._client.pipeline()
                pipe.incr(key)
                pipe.expire(key, window_seconds, nx=True)
                count, _ = pipe.execute()
                return int(count) <= limit
            except Exception:
                self._connected = False
        now = time.time()
        with self._lock:
            entry = self._rate_mem.get(key)
            if not entry or entry[0] < now:
                self._rate_mem[key] = (now + window_seconds, 1)
                return True
            expires_at, count = entry
            next_count = count + 1
            self._rate_mem[key] = (expires_at, next_count)
            return next_count <= limit


# Shared singleton initialized from REDIS_URL environment variable
cache = CacheManager(REDIS_URL)
