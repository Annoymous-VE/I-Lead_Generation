"""Thread-safe pooled HTTP client with URL caching for faster page fetching."""

from __future__ import annotations

import threading
from typing import Any
from urllib.parse import urlparse

import httpx

from pipeline.config import PIPELINE_HTTP_TIMEOUT

# Browser-like headers reduce unnecessary 403 blocks on public career pages
DEFAULT_BROWSER_HEADERS: dict[str, str] = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}


class SharedHTTPPool:
    """Pooled httpx.Client wrapper with thread-safe URL response caching."""

    def __init__(self, timeout: float = PIPELINE_HTTP_TIMEOUT) -> None:
        self._timeout = timeout
        self._lock = threading.Lock()
        self._cache: dict[str, dict[str, Any]] = {}
        self._hits = 0
        self._misses = 0
        self._client = httpx.Client(
            timeout=timeout,
            follow_redirects=True,
            headers=DEFAULT_BROWSER_HEADERS,
            limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
        )

    @property
    def stats(self) -> dict[str, int]:
        """Return cache hit/miss counts for pipeline diagnostics."""
        with self._lock:
            return {"hits": self._hits, "misses": self._misses, "cached_urls": len(self._cache)}

    def get_cached(self, url: str) -> dict[str, Any] | None:
        """Return a shallow copy of cached page info if present."""
        key = (url or "").strip().rstrip("/")
        with self._lock:
            cached = self._cache.get(key)
            if cached is not None:
                self._hits += 1
                return dict(cached)
            return None

    def set_cached(self, url: str, value: dict[str, Any]) -> None:
        """Store page info in cache under normalized URL."""
        key = (url or "").strip().rstrip("/")
        if not key:
            return
        with self._lock:
            self._cache[key] = dict(value)

    def get(self, url: str) -> httpx.Response:
        """Execute a pooled HTTP GET request."""
        with self._lock:
            self._misses += 1
        return self._client.get(url)

    def close(self) -> None:
        """Close underlying HTTP connections."""
        self._client.close()


_GLOBAL_POOL_LOCK = threading.Lock()
_GLOBAL_POOL: SharedHTTPPool | None = None


def get_shared_http_pool() -> SharedHTTPPool:
    """Return the process-wide SharedHTTPPool instance."""
    global _GLOBAL_POOL
    with _GLOBAL_POOL_LOCK:
        if _GLOBAL_POOL is None:
            _GLOBAL_POOL = SharedHTTPPool()
        return _GLOBAL_POOL


def reset_shared_http_pool() -> None:
    """Close and reset the global HTTP pool (useful between tests or runs)."""
    global _GLOBAL_POOL
    with _GLOBAL_POOL_LOCK:
        if _GLOBAL_POOL is not None:
            _GLOBAL_POOL.close()
            _GLOBAL_POOL = None


def extract_domain(url: str) -> str:
    """Extract normalized lowercase domain (without leading 'www.') from a URL."""
    host = (urlparse(url or "").hostname or "").lower().strip(".")
    if host.startswith("www."):
        host = host[4:]
    return host
