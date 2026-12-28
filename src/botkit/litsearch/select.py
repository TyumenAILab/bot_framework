"""Choosing papers: URL normalization, dedup inside a query, round-robin across queries."""

from __future__ import annotations

import re
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from .models import Candidate, QueryBundle, SearchResult

__all__ = ["arxiv_id", "dedupe_results", "normalize_url", "source_candidates"]

_VERSION = re.compile(r"v\d+$")
_ARXIV_ID = re.compile(r"(?:\d{4}\.\d{4,5}|[a-z\-]+(?:\.[A-Z]{2})?/\d{7})", re.IGNORECASE)


def normalize_url(url: str) -> str:
    """Dedup key: no fragment, https and no ``vN`` for arxiv.org, no ``utm_*``, no trailing slash."""
    parts = urlsplit(url.strip())
    host = parts.netloc.lower()
    path = parts.path
    scheme = parts.scheme.lower()
    if host in ("arxiv.org", "www.arxiv.org"):
        scheme, host = "https", "arxiv.org"
        path = _VERSION.sub("", path.rstrip("/"))
    query = urlencode([(k, v) for k, v in parse_qsl(parts.query) if not k.lower().startswith("utm_")])
    return urlunsplit((scheme, host, path.rstrip("/"), query, ""))


def arxiv_id(url: str) -> str | None:
    """The arXiv id (without version) of an ``arxiv.org/abs`` or ``alphaxiv.org/abs`` link."""
    parts = urlsplit(url.strip())
    if parts.netloc.lower().removeprefix("www.") not in ("arxiv.org", "alphaxiv.org"):
        return None
    match = re.fullmatch(r"/abs/(.+)", parts.path.rstrip("/"))
    if not match:
        return None
    ident = _VERSION.sub("", match.group(1))
    return ident if _ARXIV_ID.fullmatch(ident) else None


def dedupe_results(results: list[SearchResult]) -> list[SearchResult]:
    """Step 1. One entry per paper in one query's list; the longer snippet wins (with its source)."""
    index: dict[str, int] = {}
    out: list[SearchResult] = []
    for result in results:
        key = normalize_url(result.url)
        if key not in index:
            index[key] = len(out)
            out.append(result)
        elif len(result.snippet.strip()) > len(out[index[key]].snippet.strip()):
            out[index[key]] = result
    return out


def source_candidates(bundles: list[QueryBundle], max_pages: int, fetch_per_query: int) -> list[Candidate]:
    """Step 2. First result of every query, then the second of every query and so on,
    so that one aspect of the question cannot crowd out the others."""
    by_url: dict[str, Candidate] = {}
    out: list[Candidate] = []
    depth = max([0] + [min(len(b.results), fetch_per_query * 3) for b in bundles])
    for rank in range(depth):
        for bundle in bundles:
            if rank >= len(bundle.results):
                continue
            result = bundle.results[rank]
            key = normalize_url(result.url)
            if key in by_url:
                known = by_url[key]
                if len(result.snippet.strip()) > len(known.result.snippet.strip()):
                    known.result, known.bundle = result, bundle
                continue
            if len(out) >= max_pages * 2:
                continue
            by_url[key] = candidate = Candidate(bundle, result)
            out.append(candidate)
    return out


def trim_candidates(candidates: list[Candidate], max_pages: int, *, mcp_enabled: bool) -> list[Candidate]:
    """Step 3. All scientific and the MCP is on → ``max_pages`` papers, else twice as many."""
    all_scientific = all(c.result.source_kind == "scientific" for c in candidates)
    limit = max_pages if (all_scientific and mcp_enabled) else max_pages * 2
    return candidates[:limit]
