"""Literature search: question → query plan → arXiv / alphaXiv / Emergent Mind / OpenAlex → source cards.

The module ends at the list of cards (``SourceCard``): extracting facts and answering with citations is
the caller's job. See ``docs/Поиск литературы — как пользоваться.md``.
"""

from .config import LitSearchConfig
from .models import (
    SCOPE_ABSTRACT,
    SCOPE_ABSTRACT_EXCERPTS,
    SCOPE_DISCOVERY,
    SCOPE_FULL,
    SCOPE_PASSAGES,
    PlannedQuery,
    SearchResult,
    SourceCard,
)
from .passages import select_passages
from .pipeline import LitSearch, search
from .providers import ProviderError, arxiv_query
from .queries import llm_from_provider

__all__ = [
    "SCOPE_ABSTRACT",
    "SCOPE_ABSTRACT_EXCERPTS",
    "SCOPE_DISCOVERY",
    "SCOPE_FULL",
    "SCOPE_PASSAGES",
    "LitSearch",
    "LitSearchConfig",
    "PlannedQuery",
    "ProviderError",
    "SearchResult",
    "SourceCard",
    "arxiv_query",
    "llm_from_provider",
    "search",
    "select_passages",
]
