"""Choosing the passages of a long text that answer the question (BM25 over ~1200-char chunks)."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache

from nltk.stem.snowball import SnowballStemmer

__all__ = ["Chunk", "PassageSelection", "select_passages", "split_chunks", "tokenize"]

CHUNK_CHARS = 1200
LONG_LINE = 1500
HEAD_CHARS = 300
MIN_REMAINING = 200
SEPARATOR = "\n\n[…]\n\n"
K1, B = 1.4, 0.75
FILL_BELOW = 0.5  # fill the rest of the budget when less than this share was used

_HEADING = re.compile(r"^\s*(?:#{1,6}\s|(?:статья|глава|раздел)\b|§)", re.IGNORECASE)
_TOKEN = re.compile(r"\d+(?:\.\d+)+|[0-9a-zа-яё]+")
_SENTENCE_END = re.compile(r"(?<=\. )|(?<=; )")
_NUMBER = re.compile(r"\d+(?:\.\d+)*")
_CYRILLIC = re.compile(r"[а-яё]")

# Interrogatives and auxiliaries carry no topic: they must not drive the search in the text.
QUESTION_WORDS = frozenset(
    """что как ли какой какая какое какие каких каким какую кто где когда куда откуда почему зачем
    сколько чем чему чего ли же бы это этот эта эти есть быть был была были может можно нужно
    what how why when where which who whom whose does did is are was were can could should would the
    and for with from that this these those about into than then there their they them you your
    in of to on at by or as an if it its be do not no so such via per using use used based""".split()
)


@lru_cache(maxsize=2)
def _stemmer(language: str) -> SnowballStemmer:
    return SnowballStemmer(language)


@lru_cache(maxsize=50_000)
def _stem(word: str) -> str:
    return _stemmer("russian" if _CYRILLIC.search(word) else "english").stem(word)


def tokenize(text: str) -> list[str]:
    """Lower case; one-letter tokens dropped; numbers kept as they are; the rest stemmed."""
    out = []
    for token in _TOKEN.findall(text.lower()):
        if len(token) < 2:
            continue
        out.append(token if _NUMBER.fullmatch(token) else _stem(token))
    return out


@dataclass
class Chunk:
    text: str
    heading: str  # the section heading in force (also for chunks from the middle of a section)
    starts_section: bool  # the chunk begins with its own heading line


def _pieces(line: str) -> list[str]:
    """A line longer than LONG_LINE is cut at '. ' or '; '; no break point → at LONG_LINE."""
    if len(line) <= LONG_LINE:
        return [line]
    out = []
    for sentence in _SENTENCE_END.split(line):
        while len(sentence) > LONG_LINE:
            out.append(sentence[:LONG_LINE])
            sentence = sentence[LONG_LINE:]
        if sentence:
            out.append(sentence)
    return out


def split_chunks(text: str) -> list[Chunk]:
    """~1200-char chunks made of whole lines; a heading line always opens a new chunk."""
    chunks: list[Chunk] = []
    buf: list[str] = []
    size = 0
    heading = ""
    starts = False

    def flush() -> None:
        nonlocal buf, size, starts
        if buf:
            chunks.append(Chunk("\n".join(buf), heading, starts))
        buf, size, starts = [], 0, False

    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        for piece in _pieces(line):
            if _HEADING.match(piece):
                flush()
                heading = piece.lstrip("# ").strip()
                starts = True
            buf.append(piece)
            size += len(piece) + 1
            if size >= CHUNK_CHARS:
                flush()
    flush()
    return chunks


def _query_words(query: str) -> list[str]:
    seen: dict[str, None] = {}
    for token in _TOKEN.findall(query.lower()):
        if len(token) < 2 or token in QUESTION_WORDS:
            continue
        seen[token if _NUMBER.fullmatch(token) else _stem(token)] = None
    return [w for w in seen if w not in QUESTION_WORDS]


def _filter_words(
    words: list[str], chunk_tokens: list[set[str]], heading_tokens: set[str], df: Counter[str]
) -> list[str]:
    """With 3+ chunks keep the words found in the middle of the document and not belonging to the
    header (first chunk: authors, affiliations). Applied only if a rare word (≤ 1/4 of the chunks)
    survives; otherwise every word is used."""
    n = len(chunk_tokens)
    if n < 3:
        return words
    middle = set().union(*chunk_tokens[1:-1])
    header = {w for w in chunk_tokens[0] if w not in heading_tokens and not _NUMBER.fullmatch(w)}
    kept = [w for w in words if w in middle and w not in header]
    return kept if any(df[w] <= n / 4 for w in kept) else words


def _head(text: str) -> str:
    if len(text) <= HEAD_CHARS:
        return text
    cut = text.rfind(" ", 0, HEAD_CHARS)
    return text[: cut if cut > HEAD_CHARS // 2 else HEAD_CHARS].rstrip()


@dataclass(frozen=True)
class PassageSelection:
    text: str
    whole: bool  # the entire text fitted into the budget
    matched: bool  # at least one chunk matched the query (False → the beginning of the text)


def select_passages(text: str, query: str, budget: int) -> PassageSelection:
    """Pick up to ``budget`` characters of ``text`` that answer ``query``.

    ``query`` is the user's question plus the search query that found the paper.
    """
    text = text.strip()
    if len(text) <= budget:
        return PassageSelection(text, True, True)
    chunks = split_chunks(text)
    beginning = PassageSelection(text[:budget].rstrip(), False, False)
    if not chunks:
        return beginning

    heading_tokens: set[str] = set()
    for chunk in chunks:
        heading_tokens.update(tokenize(chunk.heading))
    token_lists = [tokenize(c.text) + tokenize(c.heading) for c in chunks]
    sets = [set(tokens) for tokens in token_lists]
    df: Counter[str] = Counter()
    for tokens in sets:
        df.update(tokens)
    all_words = _query_words(query)
    words = _filter_words(all_words, sets, heading_tokens, df)
    if not words:
        return beginning

    n = len(chunks)
    avg = sum(len(t) for t in token_lists) / n or 1.0

    def rank(query_words: list[str]) -> list[int]:
        """Indexes of the chunks with a positive BM25 score, best first."""
        scored: list[tuple[float, int]] = []
        for i, tokens in enumerate(token_lists):
            tf = Counter(tokens)
            score = 0.0
            for w in query_words:
                if not tf[w]:
                    continue
                idf = math.log(1 + (n - df[w] + 0.5) / (df[w] + 0.5))
                score += idf * tf[w] * (K1 + 1) / (tf[w] + K1 * (1 - B + B * len(tokens) / avg))
            if score > 0:
                scored.append((score, i))
        scored.sort(key=lambda s: (-s[0], s[1]))
        return [i for _, i in scored]

    order = rank(words)
    if not order:
        return beginning

    head = _head(text)
    parts = [head]
    used = len(head)
    taken: set[int] = set()
    extended = False

    def fill(indexes: list[int]) -> None:
        nonlocal used, extended
        for i in indexes:
            if i in taken or budget - used < MIN_REMAINING:
                continue
            chunk = chunks[i]
            if chunk.text in head:
                continue
            if chunk.text.startswith(head):  # the opening chunk: it extends the head, not repeats it
                extra = len(chunk.text) - len(head)
                if not extended and used + extra <= budget:
                    parts[0], used, extended = chunk.text, used + extra, True
                    taken.add(i)
                continue
            body = chunk.text
            if chunk.heading and not chunk.starts_section:
                body = f"{chunk.heading}\n{body}"
            cost = len(SEPARATOR) + len(body)
            if used + cost > budget:
                continue  # does not fit: the next one may
            parts.append(body)
            taken.add(i)
            used += cost

    fill(order)
    # The header filter can leave one rare word that few chunks contain (a 92k-character paper gave 2.7k
    # characters). The chunks chosen above keep priority; the unused budget is then filled with the
    # chunks that match the full set of query words.
    if words != all_words and used < budget * FILL_BELOW:
        fill(rank(all_words))
    return PassageSelection(SEPARATOR.join(parts), False, True)
