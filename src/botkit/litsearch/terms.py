"""Search-term helpers."""

from __future__ import annotations

import re

__all__ = ["plain_query"]

_FIELD = re.compile(r"\b(?:all|ti|abs|au|cat|co|jr|rn|submittedDate):", re.IGNORECASE)
_OPERATOR = re.compile(r"\b(?:AND|OR|ANDNOT)\b")


def plain_query(query: str) -> str:
    """A query as plain words: no arXiv fields, operators, quotes or brackets."""
    text = _OPERATOR.sub(" ", _FIELD.sub(" ", query))
    return " ".join(text.replace('"', " ").replace("(", " ").replace(")", " ").split())
