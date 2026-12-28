"""The whole search: question → plan → translation → search → selection → reading → source cards.

Stage deadlines use ``asyncio.wait(timeout=...)``: when time is up, unfinished tasks are cancelled and
everything already received is kept (``wait_for`` around ``gather`` would throw all of it away).
"""

from __future__ import annotations

import asyncio
import itertools
import logging
import time
from collections import OrderedDict
from collections.abc import Callable, Coroutine
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import httpx

from .config import LitSearchConfig
from .models import (
    SCOPE_FULL,
    SCOPE_PASSAGES,
    Candidate,
    PlannedQuery,
    QueryBundle,
    SearchResult,
    SourceCard,
)
from .passages import select_passages
from .providers import (
    AlphaXivMCP,
    AlphaXivMCPProvider,
    AlphaXivProvider,
    AlphaXivRestProvider,
    ArxivProvider,
    EmergentMindProvider,
    OpenAlexProvider,
    Provider,
    ProviderError,
)
from .providers.base import MAX_COOLDOWN
from .queries import LLMFunc, plan_queries, translate_queries
from .select import arxiv_id, dedupe_results, source_candidates, trim_candidates
from .terms import plain_query

__all__ = ["LitSearch", "Trace", "search"]

# trace(event, data): called at every stage when given to LitSearch; used for debugging and by the CLI.
Trace = Callable[[str, dict[str, Any]], None]
_SECRET_PARAMS = {"api_key", "key", "token"}
READ_SOURCE = "alphaxiv-read"  # the MCP call that reads originals; paused separately from searching

log = logging.getLogger("botkit.litsearch")


def _mask_url(url: str) -> str:
    """The request URL for the trace, with secret query parameters hidden."""
    parts = urlsplit(url)
    query = urlencode([(k, "***" if k.lower() in _SECRET_PARAMS else v) for k, v in parse_qsl(parts.query)])
    return urlunsplit((parts.scheme, parts.netloc, parts.path, query, ""))


def _result_view(r: SearchResult) -> dict[str, Any]:
    return {
        "rank": r.rank,
        "provider": r.provider,
        "title": r.title,
        "url": r.url,
        "scope": r.scope,
        "snippet": r.snippet,
        "meta": r.meta,
    }


class _Cache:
    """Small in-memory LRU with an optional TTL."""

    def __init__(self, max_entries: int, ttl: float | None = None):
        self.max_entries, self.ttl = max_entries, ttl
        self._data: OrderedDict[Any, tuple[float, Any]] = OrderedDict()

    def get(self, key: Any) -> Any | None:
        item = self._data.get(key)
        if item is None:
            return None
        stamp, value = item
        if self.ttl is not None and time.monotonic() - stamp > self.ttl:
            del self._data[key]
            return None
        self._data.move_to_end(key)
        return value

    def put(self, key: Any, value: Any) -> None:
        if self.max_entries <= 0 or (self.ttl is not None and self.ttl <= 0):
            return
        self._data[key] = (time.monotonic(), value)
        self._data.move_to_end(key)
        while len(self._data) > self.max_entries:
            self._data.popitem(last=False)


async def _run_until(
    jobs: dict[Any, Coroutine[Any, Any, Any]], timeout: float
) -> tuple[dict[Any, Any], dict[Any, BaseException], list[Any]]:
    """Run ``jobs`` concurrently. Returns (finished results, failures, keys cut off by the deadline)."""
    tasks = {asyncio.ensure_future(coro): key for key, coro in jobs.items()}
    if not tasks:
        return {}, {}, []
    done, pending = await asyncio.wait(tasks, timeout=timeout)
    for task in pending:
        task.cancel()
    if pending:
        await asyncio.gather(*pending, return_exceptions=True)
    results: dict[Any, Any] = {}
    failures: dict[Any, BaseException] = {}
    for task in done:
        if task.exception() is not None:
            failures[tasks[task]] = task.exception()  # type: ignore[assignment]
        else:
            results[tasks[task]] = task.result()
    return results, failures, [tasks[t] for t in pending]


class LitSearch:
    """Literature search over arXiv, alphaXiv and Emergent Mind that ends in a list of source cards.

    ``llm`` is an async function ``prompt -> text`` (see :func:`botkit.litsearch.llm_from_provider`).
    """

    def __init__(
        self,
        llm: LLMFunc,
        config: LitSearchConfig | None = None,
        *,
        client: httpx.AsyncClient | None = None,
        providers: dict[str, Provider] | None = None,
        mcp: AlphaXivMCP | None = None,
        trace: Trace | None = None,
    ):
        self.llm = llm
        self.trace = trace
        self.config = config or LitSearchConfig.from_env()
        hooks = {"request": [self._on_request], "response": [self._on_response]} if trace else None
        self.client = client or httpx.AsyncClient(follow_redirects=False, event_hooks=hooks)
        self._owns_client = client is None
        cfg = self.config
        self.mcp = mcp or (
            AlphaXivMCP(self.client, cfg.alphaxiv_api_key) if cfg.alphaxiv_mcp_enabled else None
        )
        if providers is None:
            providers = {}
            if "arxiv" in cfg.providers:
                providers["arxiv"] = ArxivProvider(self.client)
            if "alphaxiv" in cfg.providers:
                rest = AlphaXivRestProvider(self.client)
                providers["alphaxiv"] = (
                    AlphaXivProvider(AlphaXivMCPProvider(self.mcp), rest) if self.mcp else rest
                )
            if cfg.emergentmind_enabled:
                providers["emergentmind"] = EmergentMindProvider(self.client, cfg.emergentmind_api_key)
            if "openalex" in cfg.providers:
                providers["openalex"] = OpenAlexProvider(self.client, cfg.openalex_api_key)
        self.providers = providers
        self._paused: dict[str, tuple[float, str]] = {}  # source → (until, reason)
        self._search_cache = _Cache(512, cfg.cache_ttl)
        self._original_cache = _Cache(32)

    async def aclose(self) -> None:
        if self._owns_client:
            await self.client.aclose()

    async def __aenter__(self) -> LitSearch:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    # -- sources that ran out of requests ---------------------------------------------------------

    def _pause(self, name: str, seconds: float, reason: str) -> None:
        """Leave ``name`` alone for ``seconds`` (a rate limit or a used-up quota); the rest keep working."""
        seconds = min(seconds, MAX_COOLDOWN)
        self._paused[name] = (time.monotonic() + seconds, reason)
        log.warning("Source %s paused for %.0f s: %s", name, seconds, reason)
        self._emit("source_paused", provider=name, seconds=round(seconds), reason=reason)

    def paused(self) -> dict[str, dict[str, Any]]:
        """Sources that are paused now: ``{name: {"seconds_left": ..., "reason": ...}}``. Empty = all work."""
        now = time.monotonic()
        for name in [n for n, (until, _) in self._paused.items() if until <= now]:
            del self._paused[name]  # the pause is over
        return {n: {"seconds_left": round(u - now), "reason": r} for n, (u, r) in self._paused.items()}

    def available_sources(self) -> tuple[str, ...]:
        """Enabled sources that exist and are not paused."""
        paused = self.paused()
        return tuple(n for n in self.config.enabled_providers if n in self.providers and n not in paused)

    # -- trace ----------------------------------------------------------------------------------

    def _emit(self, event: str, **data: Any) -> None:
        if self.trace is None:
            return
        try:
            self.trace(event, data)
        except Exception:  # a broken trace must never break the search
            log.warning("Trace callback failed for event %s", event)

    async def _on_request(self, request: httpx.Request) -> None:
        request.extensions["trace_t0"] = time.monotonic()
        body = request.content.decode("utf-8", "replace") if request.content else ""
        self._emit("http_request", method=request.method, url=_mask_url(str(request.url)), body=body)

    async def _on_response(self, response: httpx.Response) -> None:
        t0 = response.request.extensions.get("trace_t0")
        self._emit(
            "http_response",
            method=response.request.method,
            url=_mask_url(str(response.request.url)),
            status=response.status_code,
            content_type=response.headers.get("content-type", ""),
            seconds=round(time.monotonic() - t0, 2) if t0 else None,
        )

    def _llm_for(self, label: str) -> LLMFunc:
        """The LLM function; with a trace on, every prompt and reply is reported."""
        if self.trace is None:
            return self.llm

        async def call(prompt: str) -> str:
            try:
                reply = await self.llm(prompt)
            except Exception as exc:
                self._emit("llm", label=label, prompt=prompt, reply=None, error=type(exc).__name__)
                raise
            self._emit("llm", label=label, prompt=prompt, reply=reply, error=None)
            return reply

        return call

    # -- stages ---------------------------------------------------------------------------------

    async def plan(self, question: str) -> list[PlannedQuery]:
        """Query plan in English (queries that cannot be translated are left out)."""
        sources = self.available_sources()
        skipped = {n: v for n, v in self.paused().items() if n in self.config.enabled_providers}
        if skipped:
            self._emit("sources_skipped", paused=skipped)
        if not sources:
            log.warning("Every literature source is paused or disabled: %s", sorted(self.paused()))
        plan = await plan_queries(question, self._llm_for("plan"), self.config, sources)
        self._emit("plan", queries=plan)
        translated = await translate_queries(plan, self._llm_for("translate"))
        self._emit("translated", queries=translated, dropped=len(plan) - len(translated))
        return translated

    async def _search_one(
        self, query: PlannedQuery, provider: Provider, sem: asyncio.Semaphore
    ) -> list[SearchResult]:
        key = (
            provider.name,
            self.config.search_limit,
            query.text,
            query.keywords,
            query.prioritize,
            query.lookup,
        )
        cached = self._search_cache.get(key)
        if cached is not None:
            self._emit("search_result", provider=provider.name, query=query, cached=True, results=cached)
            return cached
        async with sem:
            if provider.name in self.paused():  # paused while this request waited for its turn
                return []
            results = await provider.search(query, self.config.search_limit)
        hint = getattr(provider, "cooldown_hint", 0.0)
        if hint:  # the answer was fine, but it used the last request of the quota
            self._pause(provider.name, hint, "limit used up by the last request")
        if results:
            self._search_cache.put(key, results)
        self._emit("search_result", provider=provider.name, query=query, cached=False, results=results)
        return results

    async def search_queries(self, plan: list[PlannedQuery]) -> list[QueryBundle]:
        sem = asyncio.Semaphore(self.config.search_concurrency)
        jobs = {}
        for qi, query in enumerate(plan):
            for name in query.sources:
                if name in self.providers:
                    jobs[(qi, name)] = self._search_one(query, self.providers[name], sem)
        results, failures, cut = await _run_until(jobs, self.config.search_deadline)
        for (qi, name), exc in failures.items():
            reason = str(exc) if _is_safe(exc) else type(exc).__name__
            log.warning("Literature source %s failed: %s", name, reason)
            if isinstance(exc, ProviderError) and exc.cooldown:
                self._pause(name, exc.cooldown, reason)
            self._emit("search_error", provider=name, query=plan[qi], error=reason)
        for qi, name in cut:
            self._emit("search_error", provider=name, query=plan[qi], error="search deadline reached")
        if cut:
            log.warning("Search deadline reached; %d request(s) cancelled", len(cut))
        bundles = []
        for qi, query in enumerate(plan):
            lists = [results[(qi, n)] for n in query.sources if (qi, n) in results]
            # Round-robin over the sources so that no single source's list comes first as a block.
            merged = [r for rank_group in itertools.zip_longest(*lists) for r in rank_group if r is not None]
            deduped = dedupe_results(merged)
            self._emit(
                "bundle",
                query=query,
                per_source={n: len(results.get((qi, n), [])) for n in query.sources if n in self.providers},
                merged=len(merged),
                after_dedupe=len(deduped),
                removed=[r.url for r in merged if r not in deduped],
            )
            if deduped:
                bundles.append(QueryBundle(query, deduped))
        return bundles

    async def _read_original(self, url: str, ident: str) -> str:
        key = f"alphaxiv-original-v1:{url}"
        text = self._original_cache.get(key)
        if text is None:
            assert self.mcp is not None
            if READ_SOURCE in self.paused():
                raise ProviderError("alphaXiv MCP is paused (limit): originals are not read for now")
            try:
                text = await self.mcp.get_paper_text(ident)
            except ProviderError as exc:
                if exc.cooldown:
                    self._pause(READ_SOURCE, exc.cooldown, str(exc))
                raise
            self._original_cache.put(key, text)
        return text

    async def _read(self, question: str, candidate: Candidate, ident: str, sem: asyncio.Semaphore):
        async with sem:
            full = await self._read_original(candidate.result.url, ident)
        selection = select_passages(
            full, f"{question}\n{plain_query(candidate.bundle.query.text)}", self.config.max_page_chars
        )
        return full, selection

    async def read_candidates(self, question: str, candidates: list[Candidate]) -> list[SourceCard]:
        cfg = self.config
        sem = asyncio.Semaphore(cfg.read_concurrency)
        jobs, ids = {}, {}
        if self.mcp is not None:
            for i, c in enumerate(candidates):
                ident = arxiv_id(c.result.url)
                if ident:
                    ids[i] = ident
                    jobs[i] = self._read(question, c, ident, sem)
        results, failures, cut = await _run_until(jobs, cfg.read_deadline)
        cards = []
        for i, c in enumerate(candidates):
            r = c.result
            base = {
                "source_id": f"S{i + 1:02d}",
                "provider": r.provider,
                "category": c.bundle.query.category,
                "query": c.bundle.query.text,
                "title": r.title,
                "url": r.url,
                "snippet": r.snippet,
                "meta": dict(r.meta),
            }
            if i in results:
                full, selection = results[i]
                self._emit(
                    "read",
                    source_id=base["source_id"],
                    url=r.url,
                    outcome="ok",
                    selection_query=f"{question}\n{plain_query(c.bundle.query.text)}",
                    original_chars=len(full),
                    text=selection.text,
                    whole=selection.whole,
                    matched=selection.matched,
                )
                scope = SCOPE_FULL if selection.whole else SCOPE_PASSAGES
                cards.append(
                    SourceCard(
                        **base,
                        text=selection.text,
                        text_chars=len(selection.text),
                        original_text_chars=len(full),
                        status="ok" if selection.text else "empty",
                        fetched_via="alphaxiv_mcp",
                        evidence_scope=scope,
                    )
                )
                continue
            # Only a paper that was meant to be read (arXiv id, MCP on) can have a read error.
            error = None
            if i in failures:
                error = str(failures[i]) if _is_safe(failures[i]) else type(failures[i]).__name__
            elif i in cut:
                error = "read deadline reached"
            text = r.snippet.strip()[: cfg.max_page_chars]
            self._emit(
                "read",
                source_id=base["source_id"],
                url=r.url,
                outcome="failed" if error else ("not_readable" if i not in ids else "pending"),
                error=error or (None if i in ids else "no alphaXiv MCP key or not an arXiv paper"),
            )
            if text:
                status = "ok"
            elif i in failures:
                status = "error"
            elif i in cut:
                status = "skipped"
            else:
                status = "empty"
            cards.append(
                SourceCard(
                    **base,
                    text=text,
                    text_chars=len(text),
                    original_text_chars=None,
                    status=status,
                    fetched_via="snippet" if (i in ids and text) else None,
                    evidence_scope=r.scope,
                    error=error,
                )
            )
        return cards

    # -- entry point ----------------------------------------------------------------------------

    async def search(self, question: str) -> list[SourceCard]:
        """Source cards for ``question`` in number order: every successful one and at most
        ``failed_cards`` unsuccessful ones. Nothing found → ``[]``."""
        question = question.strip()
        if not question:
            return []
        cfg = self.config
        plan = await self.plan(question)
        if not plan:
            return []
        bundles = await self.search_queries(plan)
        candidates = source_candidates(bundles, cfg.pages, cfg.per_query_depth)
        selected = len(candidates)
        candidates = trim_candidates(candidates, cfg.pages, mcp_enabled=cfg.alphaxiv_mcp_enabled)
        self._emit("candidates", selected=selected, kept=candidates)
        if not candidates:
            return []
        cards = await self.read_candidates(question, candidates)
        failed_budget = cfg.failed_cards
        out = []
        for card in cards:
            if card.status == "ok":
                out.append(card)
            elif failed_budget > 0:
                failed_budget -= 1
                out.append(card)
        self._emit("cards", cards=out)
        return out


def _is_safe(exc: BaseException) -> bool:
    from .providers import ProviderError

    return isinstance(exc, ProviderError)


async def search(question: str, *, llm: LLMFunc, config: LitSearchConfig | None = None) -> list[SourceCard]:
    """One-shot helper: build a :class:`LitSearch`, run it, close its HTTP client."""
    async with LitSearch(llm, config) as engine:
        return await engine.search(question)
