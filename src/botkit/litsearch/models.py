"""Data contracts of the literature search: search results, plan items, source cards."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "SCOPE_ABSTRACT",
    "SCOPE_ABSTRACT_EXCERPTS",
    "SCOPE_DISCOVERY",
    "SCOPE_FULL",
    "SCOPE_PASSAGES",
    "Candidate",
    "PlannedQuery",
    "QueryBundle",
    "SearchResult",
    "SourceCard",
]

# What exactly was read. The model must not present an abstract as the whole paper.
SCOPE_FULL = "original paper text"
SCOPE_PASSAGES = "selected verbatim passages from original paper; not exhaustive"
SCOPE_ABSTRACT = "abstract only; original not read"
SCOPE_ABSTRACT_EXCERPTS = "abstract and search excerpts; not the whole paper"
SCOPE_DISCOVERY = "discovery metadata only; original not read"


@dataclass(frozen=True)
class PlannedQuery:
    """One item of the query plan. ``sources`` are provider ids (``arxiv`` ...)."""

    text: str
    sources: tuple[str, ...]
    category: str = "academic"
    keywords: tuple[str, ...] = ()
    prioritize: str | None = None  # alphaXiv discover_papers hint, passed through as is
    lookup: bool = False  # exact title from the question, searched separately


@dataclass(frozen=True)
class SearchResult:
    provider: str  # arxiv | alphaxiv | emergentmind
    query: str
    rank: int
    title: str
    url: str
    snippet: str = ""
    source_kind: str = "scientific"
    scope: str = SCOPE_ABSTRACT  # what ``snippet`` contains
    # Bibliographic data when the source has it (OpenAlex): authors, year, venue, doi, peer_reviewed,
    # key_terms, openalex_id.
    meta: dict[str, Any] = field(default_factory=dict, compare=False)


@dataclass
class QueryBundle:
    """Results of one planned query from every provider that answered, after dedup."""

    query: PlannedQuery
    results: list[SearchResult] = field(default_factory=list)


@dataclass
class Candidate:
    bundle: QueryBundle
    result: SearchResult


@dataclass
class SourceCard:
    source_id: str
    provider: str
    category: str
    query: str
    title: str
    url: str
    snippet: str
    text: str
    text_chars: int
    original_text_chars: int | None
    status: str  # ok | empty | error | skipped
    fetched_via: str | None  # alphaxiv_mcp | snippet | None (nothing was fetched)
    evidence_scope: str
    error: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)  # see SearchResult.meta
