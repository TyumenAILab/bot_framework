"""Provider contract and the HTTP helper shared by the sources."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

from botkit.litsearch.models import PlannedQuery, SearchResult

__all__ = [
    "MAX_COOLDOWN",
    "LimitInfo",
    "Provider",
    "ProviderError",
    "exhausted_for",
    "limit_info",
    "request_limited",
]

MAX_COOLDOWN = 31 * 24 * 3600  # a monthly quota may need a month; never pause longer than that
DEFAULT_RATE_COOLDOWN = 60.0  # a plain 429 without any hint


class ProviderError(RuntimeError):
    """Safe-to-log failure: a short reason, never a key, a query or an upstream body.

    ``cooldown`` is set when the source says it is out of requests (rate limit, quota): the number of
    seconds it should be left alone. The search then continues with the other sources.
    """

    def __init__(self, message: str, *, connect_failed: bool = False, cooldown: float | None = None):
        super().__init__(message)
        self.connect_failed = connect_failed
        self.cooldown = None if cooldown is None else min(max(cooldown, 1.0), MAX_COOLDOWN)


class Provider(Protocol):
    name: str

    async def search(self, query: PlannedQuery, limit: int) -> list[SearchResult]: ...


@dataclass(frozen=True)
class LimitInfo:
    remaining: int | None = None  # requests/credits left in the current window
    reset: float | None = None  # seconds until the window resets
    retry_after: float | None = None  # seconds, from ``Retry-After``


def _number(value: str | None) -> float | None:
    try:
        return float(value) if value is not None and value.strip() else None
    except ValueError:
        return None


def limit_info(headers: httpx.Headers) -> LimitInfo:
    """Rate-limit state from the headers the services really send:

    * OpenAlex ``X-RateLimit-Remaining`` / ``X-RateLimit-Reset`` (seconds);
    * Emergent Mind the same, but ``Reset`` is a Unix time, plus ``RateLimit: "monthly";r=2481;t=305344``;
    * alphaXiv ``RateLimit: limit=1500000, remaining=1499999, reset=3600``;
    * ``Retry-After`` in seconds.
    """
    remaining = _number(headers.get("x-ratelimit-remaining"))
    reset = _number(headers.get("x-ratelimit-reset"))
    if reset is not None and reset > 1e9:  # a Unix timestamp, not a delay
        reset = max(0.0, reset - time.time())
    combined = headers.get("ratelimit", "")
    if remaining is None and (m := re.search(r"\b(?:r|remaining)=(\d+)", combined)):
        remaining = float(m.group(1))
    if reset is None and (m := re.search(r"\b(?:t|reset)=(\d+)", combined)):
        reset = float(m.group(1))
    return LimitInfo(
        None if remaining is None else int(remaining), reset, _number(headers.get("retry-after"))
    )


def exhausted_for(headers: httpx.Headers) -> float:
    """After a *successful* answer: how long the source is out of requests (0 if it still has some)."""
    info = limit_info(headers)
    if info.remaining == 0:
        return info.reset or DEFAULT_RATE_COOLDOWN
    return 0.0


def _limit_error(label: str, status: int, headers: httpx.Headers) -> ProviderError | None:
    info = limit_info(headers)
    if info.retry_after is not None and status in (429, 503):
        return ProviderError(
            f"{label} rate limit, retry in {info.retry_after:g} s", cooldown=info.retry_after
        )
    if info.remaining == 0 and status in (402, 403, 429, 503):
        return ProviderError(f"{label} budget exhausted", cooldown=info.reset or DEFAULT_RATE_COOLDOWN)
    if status == 429:
        return ProviderError(f"{label} rate limit (HTTP 429)", cooldown=info.reset or DEFAULT_RATE_COOLDOWN)
    return None


async def request_limited(
    client: httpx.AsyncClient,
    method: str,
    url: str,
    *,
    limit: int,
    timeout: float,
    label: str,
    ok: tuple[int, ...] = (200,),
    **kwargs: Any,
) -> tuple[httpx.Response, bytes]:
    """One request; redirects refused, body capped at ``limit`` bytes, errors without upstream text.
    A rate limit or an exhausted quota becomes a ``ProviderError`` with a ``cooldown``."""
    try:
        async with client.stream(method, url, timeout=timeout, follow_redirects=False, **kwargs) as response:
            if response.status_code not in ok:
                raise _limit_error(label, response.status_code, response.headers) or ProviderError(
                    f"{label} HTTP status {response.status_code}"
                )
            body = bytearray()
            async for chunk in response.aiter_bytes():
                body.extend(chunk)
                if len(body) > limit:
                    raise ProviderError(f"{label} response too large")
            return response, bytes(body)
    except (httpx.ConnectError, httpx.ConnectTimeout):
        raise ProviderError(f"{label} connection failed", connect_failed=True) from None
    except httpx.HTTPError:
        raise ProviderError(f"{label} request failed") from None
