"""OpenAlex Works API: an all-discipline index with DOIs, venues and abstracts. Works without a key
(anonymous access: 1000 credits a day, with a key 10000; a search costs 10). A rate limit is a source error with a
cooldown, never retried."""

from __future__ import annotations

import json
import re
from typing import Any

import httpx

from botkit.litsearch.models import SCOPE_ABSTRACT, SCOPE_DISCOVERY, PlannedQuery, SearchResult
from botkit.litsearch.terms import plain_query

from .base import ProviderError, exhausted_for, request_limited

__all__ = ["OpenAlexProvider", "reconstruct_abstract", "work_to_result"]

ENDPOINT = "https://api.openalex.org/works"
MAX_PER_PAGE = 200
MAX_BODY = 16 * 1024 * 1024
MAX_ABSTRACT = 10_000
SELECT = "id,doi,title,publication_year,authorships,primary_location,abstract_inverted_index,concepts"
_ARXIV_DOI = re.compile(r"https?://doi\.org/10\.48550/arxiv\.(.+)", re.IGNORECASE)


def reconstruct_abstract(inverted_index: dict[str, list[int]] | None) -> str:
    """OpenAlex returns an abstract as an inverted index: word → positions."""
    if not isinstance(inverted_index, dict):
        return ""
    positions: dict[int, str] = {}
    for word, indexes in inverted_index.items():
        for i in indexes if isinstance(indexes, list) else []:
            positions[i] = word
    return " ".join(positions[i] for i in sorted(positions))[:MAX_ABSTRACT]


def work_to_result(work: dict[str, Any], query: str, rank: int) -> SearchResult:
    doi = work.get("doi") or ""
    arxiv = _ARXIV_DOI.fullmatch(doi)
    # An arXiv preprint gets its arxiv.org address: it dedups against arXiv's own results and its
    # full text can be read through alphaXiv. Anything else is addressed by its DOI.
    url = f"https://arxiv.org/abs/{arxiv.group(1)}" if arxiv else (doi or work.get("id") or "")
    abstract = reconstruct_abstract(work.get("abstract_inverted_index"))
    venue = ((work.get("primary_location") or {}).get("source")) or {}
    concepts = sorted(work.get("concepts") or [], key=lambda c: c.get("score", 0), reverse=True)
    meta = {
        "authors": [
            a["author"]["display_name"]
            for a in work.get("authorships") or []
            if (a.get("author") or {}).get("display_name")
        ],
        "year": work.get("publication_year"),
        "venue": venue.get("display_name"),
        "doi": doi or None,
        "peer_reviewed": venue.get("type") == "journal",
        "key_terms": [c["display_name"] for c in concepts[:5] if c.get("display_name")],
        "openalex_id": work.get("id"),
    }
    return SearchResult(
        provider="openalex",
        query=query,
        rank=rank,
        title=" ".join(str(work.get("title") or "Untitled").split()),
        url=url,
        snippet=abstract,
        scope=SCOPE_ABSTRACT if abstract else SCOPE_DISCOVERY,
        meta=meta,
    )


class OpenAlexProvider:
    name = "openalex"

    def __init__(self, client: httpx.AsyncClient, api_key: str = "", *, timeout: float = 15.0):
        self.client, self.api_key, self.timeout = client, api_key, timeout
        self.cooldown_hint = 0.0

    async def search(self, query: PlannedQuery, limit: int) -> list[SearchResult]:
        terms = plain_query(query.text.replace(",", " "))  # a comma would end the filter value
        if not terms:
            return []
        params: dict[str, Any] = {
            "filter": f"title_and_abstract.search:{terms}",
            "per_page": min(limit, MAX_PER_PAGE),
            "sort": "relevance_score:desc",
            "select": SELECT,
        }
        if self.api_key:
            params["api_key"] = self.api_key
        response, body = await request_limited(
            self.client,
            "GET",
            ENDPOINT,
            limit=MAX_BODY,
            timeout=self.timeout,
            label="OpenAlex",
            params=params,
        )
        self.cooldown_hint = exhausted_for(response.headers)  # the last credits were just spent
        try:
            works = json.loads(body).get("results", [])
        except (ValueError, AttributeError):
            raise ProviderError("OpenAlex answer is not valid JSON") from None
        return [
            work_to_result(w, query.text, i) for i, w in enumerate(w for w in works if isinstance(w, dict))
        ][:limit]
