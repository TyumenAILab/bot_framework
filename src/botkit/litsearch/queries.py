"""Query plan and translation. The LLM is passed in as an async function ``prompt -> text``."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Awaitable, Callable
from dataclasses import replace
from typing import Any

from .config import LitSearchConfig
from .models import PlannedQuery
from .providers.alphaxiv import normalize_prioritize

__all__ = [
    "LLMFunc",
    "has_cyrillic",
    "llm_from_provider",
    "parse_json_object",
    "plan_queries",
    "translate_queries",
]

log = logging.getLogger("botkit.litsearch")

LLMFunc = Callable[[str], Awaitable[str]]

_CYRILLIC = re.compile(r"[А-Яа-яЁё]")

TRANSLATE_PROMPT = (
    "You translate search queries for English-language scientific paper indexes (arXiv, alphaXiv). "
    "For each input query return a short English keyword query with the same meaning, as a scientist "
    "would type it. Keep names, acronyms and identifiers. Do not add topics. "
    'Return only valid JSON: {"queries": ["..."]} with the same number and order of items.'
)

_SOURCE_RULES = {
    "arxiv": "- arxiv: a boolean query over fields (all:, ti:, abs:) with AND / OR and phrases in double quotes.",
    "alphaxiv": (
        '- alphaxiv: ONE broad query in English in the user\'s own words, plus "keywords": only terms stated '
        "in the question (acronyms and names as written, no guessed expansions), and optionally "
        '"prioritize": one of historical, default, recency, popular (null if unsure).'
    ),
    "emergentmind": "- emergentmind: ONE question in natural language.",
    "openalex": "- openalex: ONE short keyword query in English, no operators or field names.",
}

PLAN_PROMPT = """You plan a search for scientific papers that answer a user's question.
Sources: {sources}.
Rules for the queries (each item is built for the sources it lists):
{rules}
- Write queries in English whenever you can.
- Cover different aspects of the question; do not repeat a query.
- "lookups": up to two exact titles of papers or works named in the question (empty if none).
Return only valid JSON, at most {max_queries} queries:
{{"queries": [{{"query": "...", "sources": ["arxiv"], "category": "academic", "keywords": [], "prioritize": null}}],
  "lookups": ["..."]}}

Question:
{question}
"""


def has_cyrillic(text: str) -> bool:
    return bool(_CYRILLIC.search(text))


def llm_from_provider(provider: Any, **options: Any) -> LLMFunc:
    """Adapt a ``botkit.llm`` provider (``ainvoke``) to the plain function the planner takes."""

    async def call(prompt: str) -> str:
        return (await provider.ainvoke(prompt, **options)).response

    return call


def parse_json_object(raw: str) -> dict[str, Any] | None:
    """The first JSON object in a model answer (fences and prose around it are tolerated)."""
    text = raw.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*([\s\S]*?)\s*```", text, re.IGNORECASE)
    candidates = [fenced.group(1) if fenced else text]
    start, end = text.find("{"), text.rfind("}")
    if 0 <= start < end:
        candidates.append(text[start : end + 1])
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def _strings(value: Any) -> tuple[str, ...]:
    if not isinstance(value, list):
        return ()
    return tuple(s.strip() for s in value if isinstance(s, str) and s.strip())


def _fallback(question: str, sources: tuple[str, ...]) -> list[PlannedQuery]:
    return [PlannedQuery(question.strip(), sources, "academic")] if sources else []


async def plan_queries(
    question: str, llm: LLMFunc, config: LitSearchConfig, sources: tuple[str, ...] | None = None
) -> list[PlannedQuery]:
    """Ask the LLM for the plan. Any failure → the question itself in every source.

    ``sources`` are the sources that can answer right now (default: all enabled ones). A source that is
    paused because its limit is used up is not offered to the model at all.
    """
    enabled = config.enabled_providers if sources is None else sources
    if not enabled:
        return []
    rules = "\n".join(_SOURCE_RULES[name] for name in enabled)
    prompt = PLAN_PROMPT.format(
        sources=", ".join(enabled), rules=rules, max_queries=config.max_queries, question=question
    )
    try:
        data = parse_json_object(await llm(prompt))
    except Exception as exc:  # the planner must never take the search down
        log.warning("Query planning failed (%s); searching the question itself", type(exc).__name__)
        return _fallback(question, enabled)
    if not data or not isinstance(data.get("queries"), list):
        log.warning("Query plan is not valid JSON; searching the question itself")
        return _fallback(question, enabled)

    plan: list[PlannedQuery] = []
    seen: set[tuple[str, tuple[str, ...]]] = set()
    single_taken: set[str] = set()  # every source but arxiv takes one query
    for item in data["queries"]:
        if not isinstance(item, dict) or not isinstance(item.get("query"), str) or not item["query"].strip():
            continue
        sources = tuple(s for s in _strings(item.get("sources")) if s in enabled) or enabled
        text = item["query"].strip()
        key = (text.lower(), tuple(sorted(sources)))  # the same query for the same sources is a repeat
        if key in seen:
            continue
        seen.add(key)
        sources = tuple(s for s in sources if s == "arxiv" or s not in single_taken)
        if not sources:
            continue
        single_taken.update(s for s in sources if s != "arxiv")
        prioritize = normalize_prioritize(item.get("prioritize"))
        plan.append(
            PlannedQuery(
                text=text,
                sources=sources,
                category=str(item.get("category") or "academic").strip() or "academic",
                keywords=_strings(item.get("keywords")),
                prioritize=prioritize,
            )
        )
    lookup_sources = tuple(s for s in enabled if s != "alphaxiv" or not config.alphaxiv_mcp_enabled)
    for title in _strings(data.get("lookups"))[:2]:
        if lookup_sources:
            plan.append(PlannedQuery(title, lookup_sources, "lookup", lookup=True))
    plan = plan[: config.max_queries]
    return plan or _fallback(question, enabled)


async def translate_queries(items: list[PlannedQuery], llm: LLMFunc) -> list[PlannedQuery]:
    """Scientific indexes get English only. Queries with Cyrillic are translated in one call; a query
    whose translation is missing, empty or still Cyrillic is dropped (it does not go to the indexes)."""
    pending = [i for i, q in enumerate(items) if has_cyrillic(q.text)]
    if not pending:
        return [_without_cyrillic_keywords(q) for q in items]
    translated: dict[int, str] = {}
    payload = json.dumps({"queries": [items[i].text for i in pending]}, ensure_ascii=False)
    try:
        data = parse_json_object(await llm(f"{TRANSLATE_PROMPT}\n\n{payload}"))
        result = data.get("queries") if data else None
        if isinstance(result, list) and len(result) == len(pending):
            for i, text in zip(pending, result, strict=True):
                if isinstance(text, str) and text.strip() and not has_cyrillic(text):
                    translated[i] = text.strip()
    except Exception as exc:
        log.warning("Query translation failed (%s); Russian queries are not sent", type(exc).__name__)
    out = []
    for i, q in enumerate(items):
        if i in pending:
            if i not in translated:
                continue
            q = replace(q, text=translated[i])
        out.append(_without_cyrillic_keywords(q))
    return out


def _without_cyrillic_keywords(q: PlannedQuery) -> PlannedQuery:
    kept = tuple(k for k in q.keywords if not has_cyrillic(k))
    return q if kept == q.keywords else replace(q, keywords=kept)
