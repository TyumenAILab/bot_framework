# A3. RAG Ingestion & Retrieval
# Источник: "Модули фреймворка — приоритет.md", раздел A3.
# Индексация PDF/DOCX в векторную БД, поиск релевантных фрагментов с метаданными источника.

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol

OnProgress = Callable[[int, int], None]
"""on_progress(done, total) — вызывается после каждой обработанной единицы
(строка CSV / страница PDF / глава DOCX). total может быть 0, если общее
число заранее неизвестно — вызывающий код сам решает, как это показать
(print, tqdm, логгер, прогресс-бар в UI бота); реализация ingest() не
форматирует вывод сама."""


@dataclass
class Chunk:
    text: str
    source: str
    page: int | None
    chunk_index: int
    metadata: dict
    score: float | None = None
    """Близость к запросу, 0..1 (1 — совпадение, 0 — ничего общего); равна
    косинусной близости, обрезанной снизу нулём. Заполняется поиском; у
    чанка, который ещё не искали (например, только что извлечён при ingest),
    None."""


@dataclass
class IngestReport:
    chunks_added: int
    warnings: list[str]
    errors: list[str]


class VectorStore(Protocol):
    async def ingest(
        self,
        documents_path: str,
        collection: str,
        *,
        on_progress: OnProgress | None = None,
    ) -> IngestReport:
        ...

    async def search(
        self,
        query: str,
        k: int,
        *,
        where: dict | None = None,
        min_score: float | None = None,
    ) -> list[Chunk]:
        """where — фильтр по метаданным чанков (синтаксис Chroma: {"species":
        "dog"}, {"page": {"$gte": 10}}, {"$and": [...]}); min_score —
        минимальная близость 0..1: более далёкие чанки отбрасываются, поэтому
        результат может быть короче k или пустым. Чанки в результате несут
        score и отсортированы от более близкого к менее близкому."""
        ...


# Поиск по нескольким коллекциям одновременно — не метод VectorStore
# (каждый VectorStore отвечает за одну коллекцию), а отдельная функция
# над несколькими уже открытыми store: см. botkit.rag.multi_search.search_across().
#
#   async def search_across(
#       stores: dict[str, VectorStore],
#       query: str,
#       collection_k: dict[str, int],
#       *,
#       where: dict | None = None,
#       min_score: float | None = None,
#   ) -> dict[str, list[Chunk]]: ...
#
# collection_k задаёт одновременно набор коллекций для поиска (её ключи)
# и число чанков на каждую (её значения) — не общий k на все сразу.


def format_citation(chunk: Chunk) -> str:
    """Единый формат 'Source: ..., page: ..., chapter: ...'.

    page и chapter добавляются, только если они есть у чанка. Функция
    живёт здесь, а не в chroma_store, чтобы её можно было использовать без
    установленной ChromaDB; из botkit.rag.chroma_store она по-прежнему
    импортируется."""
    parts = [f"Source: {chunk.source}"]
    if chunk.page is not None:
        parts.append(f"page: {chunk.page}")
    if "chapter" in chunk.metadata:
        parts.append(f"chapter: {chunk.metadata['chapter']}")
    return ", ".join(parts)
