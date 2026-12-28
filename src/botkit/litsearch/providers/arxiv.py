"""arXiv Atom API: no key, one request per 3.1 s for the whole process."""

from __future__ import annotations

import asyncio
import json
import re
import time

import httpx
from defusedxml import ElementTree

from botkit.litsearch.models import SCOPE_ABSTRACT, PlannedQuery, SearchResult

from .base import ProviderError, request_limited

__all__ = ["ArxivProvider", "arxiv_query"]

ENDPOINT = "https://export.arxiv.org/api/query"
MIN_INTERVAL = 3.1
MAX_RESULTS = 50
MAX_ABSTRACT = 10_000
MAX_BODY = 8 * 1024 * 1024
_ATOM = "{http://www.w3.org/2005/Atom}"
_FIELDS = re.compile(r"\b(all|ti|abs|au|cat|co|jr|rn|submittedDate):", re.IGNORECASE)
_VERSION = re.compile(r"v\d+$")

# The limit is per process, not per client: every ArxivProvider reserves its slot here.
_next_slot = 0.0


async def _wait_for_slot(interval: float) -> None:
    global _next_slot
    now = time.monotonic()
    slot = max(now, _next_slot)
    _next_slot = slot + interval  # reserved synchronously, so concurrent callers queue up
    if slot > now:
        await asyncio.sleep(slot - now)


def arxiv_query(q: str) -> str:
    """Add ``all:`` to every term unless the query already uses fields."""
    q = q.strip()
    if _FIELDS.search(q):
        return q
    out, prev_term = [], False
    for t in re.findall(r'"[^"]+"|[^\s"()]+|[()]', q):
        if t in ("AND", "OR", "ANDNOT") or t == ")":
            prev_term = t == ")"
            out.append(t)
            continue
        prefix = "AND " if prev_term else ""
        prev_term = t != "("
        term = t if t == "(" else "all:" + (t if t.startswith('"') else json.dumps(t, ensure_ascii=False))
        out.append(prefix + term)
    return " ".join(out)


def parse_feed(xml: bytes, query: str) -> list[SearchResult]:
    try:
        root = ElementTree.fromstring(xml)
    except ElementTree.ParseError:
        raise ProviderError("arXiv answer is not valid XML") from None
    results = []
    for entry in root.findall(f"{_ATOM}entry"):
        ident = (entry.findtext(f"{_ATOM}id") or "").strip()
        match = re.search(r"/abs/(.+)$", ident)
        if not match:
            continue  # an error entry carries no /abs/ id
        title = " ".join((entry.findtext(f"{_ATOM}title") or "").split())
        summary = " ".join((entry.findtext(f"{_ATOM}summary") or "").split())[:MAX_ABSTRACT]
        results.append(
            SearchResult(
                provider="arxiv",
                query=query,
                rank=len(results),
                title=title,
                url=f"https://arxiv.org/abs/{_VERSION.sub('', match.group(1))}",
                snippet=summary,
                scope=SCOPE_ABSTRACT,
            )
        )
    return results


class ArxivProvider:
    name = "arxiv"

    def __init__(
        self, client: httpx.AsyncClient, *, timeout: float = 35.0, min_interval: float | None = None
    ):
        self.client, self.timeout, self._min_interval = client, timeout, min_interval

    async def search(self, query: PlannedQuery, limit: int) -> list[SearchResult]:
        if query.lookup:
            search_query = f'all:"{query.text.replace(chr(34), " ").strip()}"'
        else:
            search_query = arxiv_query(query.text)
        await _wait_for_slot(MIN_INTERVAL if self._min_interval is None else self._min_interval)
        _, body = await request_limited(
            self.client,
            "GET",
            ENDPOINT,
            limit=MAX_BODY,
            timeout=self.timeout,
            label="arXiv",
            params={
                "search_query": search_query,
                "start": 0,
                "max_results": min(limit, MAX_RESULTS),
                "sortBy": "relevance",
            },
            headers={"User-Agent": "botkit-litsearch"},
        )
        return parse_feed(body, query.text)
