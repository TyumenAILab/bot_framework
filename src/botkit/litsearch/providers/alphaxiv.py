"""alphaXiv: MCP (``discover_papers`` / ``get_paper_content``, needs a key) and keyless REST search."""

from __future__ import annotations

import itertools
import json
import logging
import re
import time
from typing import Any
from urllib.parse import urlsplit

import httpx

from botkit.litsearch.models import (
    SCOPE_ABSTRACT_EXCERPTS,
    SCOPE_DISCOVERY,
    PlannedQuery,
    SearchResult,
)

from .base import ProviderError, exhausted_for, request_limited

__all__ = [
    "PRIORITIZE_VALUES",
    "AlphaXivMCP",
    "AlphaXivProvider",
    "AlphaXivMCPProvider",
    "AlphaXivRestProvider",
    "parse_discover_papers",
    "parse_rest",
]

log = logging.getLogger("botkit.litsearch")

MCP_ENDPOINT = "https://api.alphaxiv.org/mcp/v1"
# Values of discover_papers' ``prioritize`` accepted by the server (checked against its tool schema);
# anything else makes the whole call fail with a validation error.
PRIORITIZE_VALUES = ("historical", "default", "recency", "popular")
_PRIORITIZE_ALIASES = {"recent": "recency", "newest": "recency", "latest": "recency", "popularity": "popular"}
REST_ENDPOINT = "https://api.alphaxiv.org/search/v2/paper/full-text"
PROTOCOL_VERSION = "2025-03-26"
MCP_MAX_BODY = 4 * 1024 * 1024
MCP_TIMEOUT = 90.0
MAX_DESCRIPTION = 2_000
MAX_REST_TEXT = 10_000
MCP_TOOL_COOLDOWN = 300.0  # a tool error that talks about limits: leave the MCP alone for 5 minutes
_LIMIT_TEXT = re.compile(r"quota|rate.?limit|too many requests|usage limit|limit (?:reached|exceeded)", re.I)
_NOT_FOUND = ("paper not found", "paper version not found")
_LINE = re.compile(
    r"^\s*\d+\.\s*\[ID=(?P<id>[^\]\s]+)\]\s*\*\*(?P<title>.+?)\*\*\s*"
    r"\((?P<url>https?://[^)\s]+)\)\s*(?P<desc>.*)$"
)


# ---- MCP -----------------------------------------------------------------------------------------


def _json_rpc_from_body(body: bytes, content_type: str, request_id: int) -> dict[str, Any]:
    """An MCP answer is plain JSON or an SSE stream; take the message that answers ``request_id``."""
    text = body.decode("utf-8", "replace")
    if "text/event-stream" in content_type:
        messages = []
        for event in re.split(r"\r?\n\r?\n", text):
            data = "\n".join(
                line[5:].lstrip() for line in event.splitlines() if line.startswith("data:")
            ).strip()
            if data:
                try:
                    messages.append(json.loads(data))
                except ValueError:
                    continue
    else:
        try:
            parsed = json.loads(text)
        except ValueError:
            raise ProviderError("alphaXiv MCP answer is not valid JSON") from None
        messages = parsed if isinstance(parsed, list) else [parsed]
    for message in messages:
        if isinstance(message, dict) and message.get("id") == request_id:
            return message
    raise ProviderError("alphaXiv MCP gave no answer to the request")


def normalize_prioritize(value: object) -> str | None:
    """A ``prioritize`` value the server accepts, or ``None`` (the parameter is then left out)."""
    if not isinstance(value, str):
        return None
    key = value.strip().lower()
    key = _PRIORITIZE_ALIASES.get(key, key)
    return key if key in PRIORITIZE_VALUES else None


class AlphaXivMCP:
    """Minimal MCP client. Every tool call is a full session: initialize → initialized → call → DELETE."""

    def __init__(self, client: httpx.AsyncClient, api_key: str, *, timeout: float = MCP_TIMEOUT):
        self.client, self.api_key, self.timeout = client, api_key, timeout

    def _headers(self, session: str | None) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        if session:
            headers["Mcp-Session-Id"] = session
        return headers

    async def _post(self, message: dict[str, Any], session: str | None, *, ok: tuple[int, ...] = (200,)):
        return await request_limited(
            self.client,
            "POST",
            MCP_ENDPOINT,
            limit=MCP_MAX_BODY,
            timeout=self.timeout,
            label="alphaXiv MCP",
            ok=ok,
            headers=self._headers(session),
            json=message,
        )

    async def _session_call(self, tool: str, arguments: dict[str, Any]) -> str:
        init = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "botkit-litsearch", "version": "0.1"},
            },
        }
        response, body = await self._post(init, None)
        session = response.headers.get("mcp-session-id")
        try:
            reply = _json_rpc_from_body(body, response.headers.get("content-type", ""), 1)
            if "error" in reply:
                raise ProviderError("alphaXiv MCP refused to initialize")
            await self._post(
                {"jsonrpc": "2.0", "method": "notifications/initialized"}, session, ok=(200, 202)
            )
            call = {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": tool, "arguments": arguments},
            }
            response, body = await self._post(call, session)
            reply = _json_rpc_from_body(body, response.headers.get("content-type", ""), 2)
        finally:
            if session:
                await self._close(session)
        if "error" in reply:
            raise ProviderError(f"alphaXiv MCP tool {tool} failed")
        result = reply.get("result") or {}
        text = "\n".join(
            part["text"]
            for part in result.get("content") or []
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        )
        if result.get("isError"):
            # The server's text is only inspected, never copied into the message (it may echo input).
            if _LIMIT_TEXT.search(text):
                raise ProviderError(f"alphaXiv MCP tool {tool}: limit reached", cooldown=MCP_TOOL_COOLDOWN)
            raise ProviderError(f"alphaXiv MCP tool {tool} reported an error")
        return text

    async def _close(self, session: str) -> None:
        try:
            await self.client.delete(
                MCP_ENDPOINT, headers=self._headers(session), timeout=10.0, follow_redirects=False
            )
        except httpx.HTTPError:
            pass  # the session expires on its own; nothing to do

    async def call_tool(self, tool: str, arguments: dict[str, Any]) -> str:
        """One retry, and only if the connection could not be established at all."""
        for attempt in itertools.count():
            try:
                return await self._session_call(tool, arguments)
            except ProviderError as exc:
                if not exc.connect_failed or attempt >= 1:
                    raise
        raise AssertionError("unreachable")

    async def discover_papers(
        self, question: str, keywords: tuple[str, ...] = (), prioritize: str | None = None
    ) -> str:
        arguments: dict[str, Any] = {"question": question, "keywords": list(keywords), "difficulty": 3}
        if normalize_prioritize(prioritize):
            arguments["prioritize"] = normalize_prioritize(prioritize)
        return await self.call_tool("discover_papers", arguments)

    async def get_paper_text(self, arxiv_id: str) -> str:
        """The paper itself (``fullText``): without it the tool returns a model-written overview."""
        text = await self.call_tool(
            "get_paper_content", {"url": f"https://arxiv.org/abs/{arxiv_id}", "fullText": True}
        )
        if not text.strip():
            raise ProviderError("alphaXiv returned no text")
        if text.lstrip().lower().startswith(_NOT_FOUND):  # arrives without an error flag
            raise ProviderError("alphaXiv does not have this paper")
        return text


def parse_discover_papers(text: str, query: str) -> list[SearchResult]:
    """Numbered lines ``1. [ID=...] **Title** (https://www.alphaxiv.org/abs/...) description``.
    The ID in the label and in the link must agree. ``[ID=`` present but nothing parsed → format error."""
    results = []
    for line in text.splitlines():
        match = _LINE.match(line)
        if not match:
            continue
        ident = match.group("id")
        path = urlsplit(match.group("url")).path.rstrip("/")
        if path.rsplit("/", 1)[-1] != ident:
            continue
        results.append(
            SearchResult(
                provider="alphaxiv",
                query=query,
                rank=len(results),
                title=" ".join(match.group("title").split()),
                url=f"https://arxiv.org/abs/{ident}",
                snippet=match.group("desc").strip().lstrip(".:;- ").strip()[:MAX_DESCRIPTION],
                scope=SCOPE_DISCOVERY,
            )
        )
    if not results and "[ID=" in text:
        raise ProviderError("alphaXiv discover_papers answer has an unexpected format")
    return results


class AlphaXivMCPProvider:
    name = "alphaxiv"

    def __init__(self, mcp: AlphaXivMCP):
        self.mcp = mcp

    async def search(self, query: PlannedQuery, limit: int) -> list[SearchResult]:
        text = await self.mcp.discover_papers(query.text, query.keywords, query.prioritize)
        return parse_discover_papers(text, query.text)[:limit]


# ---- REST ----------------------------------------------------------------------------------------


def parse_rest(data: Any, query: str) -> list[SearchResult]:
    """``[{paperId, title, abstract, snippets: [{pageNumber, snippet}]}]`` → abstract + excerpts."""
    if not isinstance(data, list):
        raise ProviderError("alphaXiv REST answer has an unexpected format")
    results = []
    for record in data:
        if not isinstance(record, dict) or not isinstance(record.get("paperId"), str):
            continue
        parts = [" ".join(str(record.get("abstract") or "").split())]
        seen: set[str] = set()
        for fragment in record.get("snippets") or []:
            if not isinstance(fragment, dict) or not isinstance(fragment.get("snippet"), str):
                continue
            snippet = " ".join(fragment["snippet"].split())
            if not snippet or snippet in seen:  # the service repeats fragments
                continue
            seen.add(snippet)
            parts.append(f"[p. {fragment.get('pageNumber', '?')}] {snippet}")
        results.append(
            SearchResult(
                provider="alphaxiv",
                query=query,
                rank=len(results),
                title=" ".join(str(record.get("title") or "").split()),
                url=f"https://arxiv.org/abs/{record['paperId']}",
                snippet="\n".join(p for p in parts if p)[:MAX_REST_TEXT],
                scope=SCOPE_ABSTRACT_EXCERPTS,
            )
        )
    return results


class AlphaXivRestProvider:
    name = "alphaxiv"

    def __init__(self, client: httpx.AsyncClient, *, timeout: float = 20.0):
        self.client, self.timeout = client, timeout
        self.cooldown_hint = 0.0

    async def search(self, query: PlannedQuery, limit: int) -> list[SearchResult]:
        response, body = await request_limited(
            self.client,
            "GET",
            REST_ENDPOINT,
            limit=MCP_MAX_BODY,
            timeout=self.timeout,
            label="alphaXiv REST",
            params={"q": query.text, "limit": limit},
        )
        self.cooldown_hint = exhausted_for(response.headers)
        try:
            data = json.loads(body)
        except ValueError:
            raise ProviderError("alphaXiv REST answer is not valid JSON") from None
        return parse_rest(data, query.text)[:limit]


class AlphaXivProvider:
    """alphaXiv search: the MCP (``discover_papers``, counted against the key's quota) and, when the MCP is
    rate-limited or fails, the keyless REST search, so the source keeps answering. After a limit error the
    MCP search is skipped for the length of its cooldown. (Reading originals is a separate MCP call.)"""

    name = "alphaxiv"

    def __init__(self, mcp_provider: AlphaXivMCPProvider, rest_provider: AlphaXivRestProvider):
        self.mcp_provider, self.rest_provider = mcp_provider, rest_provider
        self._mcp_paused_until = 0.0
        self.cooldown_hint = 0.0  # the source as a whole is never out: the REST search is the reserve

    @property
    def mcp_paused(self) -> bool:
        return time.monotonic() < self._mcp_paused_until

    async def search(self, query: PlannedQuery, limit: int) -> list[SearchResult]:
        if not self.mcp_paused:
            try:
                return await self.mcp_provider.search(query, limit)
            except ProviderError as exc:
                if exc.cooldown:
                    self._mcp_paused_until = time.monotonic() + exc.cooldown
                    log.warning("alphaXiv MCP search paused for %.0f s (%s); using REST", exc.cooldown, exc)
                else:
                    log.warning("alphaXiv MCP search failed (%s); using REST for this query", exc)
        return await self.rest_provider.search(query, limit)
