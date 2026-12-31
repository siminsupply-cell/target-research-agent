"""Shared resilient HTTP client: timeouts, retries with backoff, rate limiting, SQLite cache."""

import asyncio
import hashlib
import json
import os
import random
import sqlite3
import time
from pathlib import Path
from typing import Any, Self

import httpx

_SECRET_PARAMS = {"api_key"}
_DEFAULT_TTL = 7 * 24 * 3600
_RETRY_AFTER_CAP = 30.0


class UpstreamError(Exception):
    """Raised when the upstream API keeps failing after all retries."""

    def __init__(self, url: str, detail: str):
        self.url = url
        self.detail = detail
        super().__init__(f"Upstream request failed: {url} ({detail})")


def _default_cache_path() -> Path:
    return Path(os.environ.get("CACHE_DIR", ".cache")) / "http_cache.db"


def _cache_key(
    url: str,
    params: dict[str, Any] | None = None,
    *,
    method: str = "GET",
    json_body: dict[str, Any] | None = None,
) -> str:
    if method == "GET" and json_body is None:
        visible = {k: v for k, v in (params or {}).items() if k not in _SECRET_PARAMS}
        canonical = url + "?" + json.dumps(visible, sort_keys=True, default=str)
    else:
        visible = {k: v for k, v in (params or {}).items() if k not in _SECRET_PARAMS}
        canonical = (
            f"{method} {url}?"
            + json.dumps(visible, sort_keys=True, default=str)
            + "\n"
            + json.dumps(json_body, sort_keys=True, default=str)
        )
    return hashlib.sha256(canonical.encode()).hexdigest()


class CachedHttpClient:
    def __init__(
        self,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        cache_path: str | Path | None = None,
        ttl_seconds: float = _DEFAULT_TTL,
        timeout: float = 20.0,
        max_retries: int = 3,
        min_interval: float = 0.0,
        base_delay: float = 1.0,
    ):
        # Always connect directly: ignore Clash/system/shell proxy env vars.
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(timeout),
            transport=transport,
            follow_redirects=True,
            trust_env=False,
        )
        self._ttl = ttl_seconds
        self._max_retries = max_retries
        self._min_interval = min_interval
        self._base_delay = base_delay
        self._rate_lock = asyncio.Lock()
        self._last_request = 0.0

        self._cache_path = Path(cache_path) if cache_path else _default_cache_path()
        self._cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(self._cache_path)
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, body TEXT, fetched_at REAL)"
        )

    async def aclose(self) -> None:
        await self._client.aclose()
        self._db.close()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    def _cache_get(self, key: str) -> str | None:
        row = self._db.execute("SELECT body, fetched_at FROM cache WHERE key = ?", (key,)).fetchone()
        if row and time.time() - row[1] < self._ttl:
            return row[0]
        return None

    def _cache_put(self, key: str, body: str) -> None:
        self._db.execute(
            "INSERT OR REPLACE INTO cache (key, body, fetched_at) VALUES (?, ?, ?)",
            (key, body, time.time()),
        )
        self._db.commit()

    async def _throttle(self) -> None:
        if self._min_interval <= 0:
            return
        async with self._rate_lock:
            wait = self._min_interval - (time.monotonic() - self._last_request)
            if wait > 0:
                await asyncio.sleep(wait)
            self._last_request = time.monotonic()

    def _backoff(self, attempt: int, response: httpx.Response | None) -> float:
        if response is not None:
            retry_after = response.headers.get("Retry-After")
            if retry_after:
                try:
                    return min(float(retry_after), _RETRY_AFTER_CAP)
                except ValueError:
                    pass
        return self._base_delay * (2**attempt) + random.uniform(0, self._base_delay * 0.5)

    async def _request_text(
        self,
        method: str,
        url: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
    ) -> str:
        params = dict(params or {})
        key = _cache_key(url, params, method=method, json_body=json_body)
        cached = self._cache_get(key)
        if cached is not None:
            return cached

        last_exc: Exception | None = None
        last_response: httpx.Response | None = None
        for attempt in range(self._max_retries + 1):
            if attempt > 0:
                await asyncio.sleep(self._backoff(attempt - 1, last_response))
            try:
                await self._throttle()
                response = await self._client.request(
                    method, url, params=params or None, json=json_body
                )
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_exc, last_response = exc, None
                continue
            if response.status_code == 429 or response.status_code >= 500:
                last_exc, last_response = None, response
                continue
            response.raise_for_status()
            self._cache_put(key, response.text)
            return response.text

        if last_response is not None:
            detail = f"HTTP {last_response.status_code} after {self._max_retries + 1} attempts"
        else:
            detail = f"{type(last_exc).__name__}: {str(last_exc) or 'connection failed'}"
        raise UpstreamError(url, detail)

    async def get_text(self, url: str, params: dict[str, Any] | None = None) -> str:
        return await self._request_text("GET", url, params=params)

    async def get_json(self, url: str, params: dict[str, Any] | None = None) -> Any:
        return json.loads(await self.get_text(url, params))

    async def post_json(self, url: str, payload: dict[str, Any]) -> Any:
        return json.loads(await self._request_text("POST", url, json_body=payload))
