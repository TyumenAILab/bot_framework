"""Parameters of the literature search (defaults are the values of the reference interface)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace

__all__ = ["LitSearchConfig"]

_PROVIDERS = ("arxiv", "alphaxiv", "emergentmind", "openalex")


def _int_env(name: str, default: int | None) -> int | None:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        raise ValueError(f"{name} must be an integer") from None


@dataclass(frozen=True)
class LitSearchConfig:
    search_limit: int = 10  # results per query from one search engine (3-200)
    max_queries: int = 12  # queries in the plan
    max_pages: int | None = None  # papers to read; None = search_limit
    fetch_per_query: int | None = None  # depth of one query's list is 3 x this; None = search_limit
    max_page_chars: int = 14_000  # characters of a paper in a card
    alphaxiv_api_key: str = field(default="", repr=False)
    emergentmind_api_key: str = field(default="", repr=False)
    alphaxiv_mode: str = "mcp"  # "rest" forces the keyless REST search
    providers: tuple[str, ...] = _PROVIDERS  # which sources the plan may use
    openalex_api_key: str = field(default="", repr=False)  # optional: anonymous access is rate-limited
    search_concurrency: int = 8
    read_concurrency: int = 2
    search_timeout: float | None = None  # None = 20 s with Emergent Mind or alphaXiv MCP, else 15 s
    read_timeout: float | None = None  # None = 30 s with alphaXiv MCP, else 20 s
    cache_ttl: float = 3600.0  # successful nonempty search answers; 0 = off
    failed_cards: int = 8  # at most this many unsuccessful cards in the answer

    def __post_init__(self) -> None:
        if not 3 <= self.search_limit <= 200:
            raise ValueError("search_limit must be between 3 and 200")
        if self.max_queries < 1 or self.max_page_chars < 500:
            raise ValueError("max_queries must be >= 1 and max_page_chars >= 500")
        if self.search_concurrency < 1 or self.read_concurrency < 1 or self.cache_ttl < 0:
            raise ValueError("concurrency must be >= 1 and cache_ttl >= 0")
        if self.max_pages is not None and self.max_pages < 1:
            raise ValueError("max_pages must be >= 1")
        if self.fetch_per_query is not None and self.fetch_per_query < 1:
            raise ValueError("fetch_per_query must be >= 1")
        unknown = set(self.providers) - set(_PROVIDERS)
        if unknown:
            raise ValueError(f"Unknown literature providers: {sorted(unknown)}")

    @classmethod
    def from_env(cls, **overrides: object) -> LitSearchConfig:
        """Keys come from ``ALPHAXIV_API_KEY`` / ``EMERGENTMIND_API_KEY``; the rest is optional.

        ``ALPHAXIV_SEARCH_MODE=rest`` turns the MCP off. ``LITSEARCH_SEARCH_LIMIT``,
        ``LITSEARCH_MAX_QUERIES``, ``LITSEARCH_MAX_PAGES`` override the numbers.
        ``LITSEARCH_PROVIDERS=arxiv,openalex`` picks the sources; ``OPENALEX_API_KEY`` is optional.
        """
        values: dict[str, object] = {
            "alphaxiv_api_key": os.environ.get("ALPHAXIV_API_KEY", "").strip(),
            "emergentmind_api_key": os.environ.get("EMERGENTMIND_API_KEY", "").strip(),
            "alphaxiv_mode": os.environ.get("ALPHAXIV_SEARCH_MODE", "mcp").strip().lower() or "mcp",
            "search_limit": _int_env("LITSEARCH_SEARCH_LIMIT", 10),
            "max_queries": _int_env("LITSEARCH_MAX_QUERIES", 12),
            "max_pages": _int_env("LITSEARCH_MAX_PAGES", None),
            "openalex_api_key": os.environ.get("OPENALEX_API_KEY", "").strip(),
        }
        listed = os.environ.get("LITSEARCH_PROVIDERS", "").replace(" ", "")
        if listed:
            values["providers"] = tuple(p for p in listed.split(",") if p)
        values.update(overrides)
        return cls(**values)  # type: ignore[arg-type]

    # -- derived values ---------------------------------------------------------------------

    @property
    def alphaxiv_mcp_enabled(self) -> bool:
        """The MCP reads original papers (and searches, when ``alphaxiv`` is among ``providers``).
        It needs only the key: reading works also when alphaXiv is not used as a search source."""
        return bool(self.alphaxiv_api_key) and self.alphaxiv_mode != "rest"

    @property
    def emergentmind_enabled(self) -> bool:
        return "emergentmind" in self.providers and bool(self.emergentmind_api_key)

    @property
    def enabled_providers(self) -> tuple[str, ...]:
        """Sources that can answer: arXiv and alphaXiv need no key (alphaXiv falls back to REST)."""
        out = []
        for name in self.providers:
            if name == "emergentmind" and not self.emergentmind_enabled:
                continue
            out.append(name)
        return tuple(out)

    @property
    def pages(self) -> int:
        return self.max_pages or self.search_limit

    @property
    def per_query_depth(self) -> int:
        return self.fetch_per_query or self.search_limit

    @property
    def search_deadline(self) -> float:
        if self.search_timeout is not None:
            return self.search_timeout
        return 20.0 if (self.emergentmind_enabled or self.alphaxiv_mcp_enabled) else 15.0

    @property
    def read_deadline(self) -> float:
        if self.read_timeout is not None:
            return self.read_timeout
        return 30.0 if self.alphaxiv_mcp_enabled else 20.0

    def with_(self, **changes: object) -> LitSearchConfig:
        return replace(self, **changes)  # type: ignore[arg-type]
