# A3. RAG Ingestion & Retrieval — конкретная реализация VectorStore поверх
# ChromaDB. Источник наработок: build_raci_rag.py (PersistentClient, cosine
# distance для unit-normed bge-m3 векторов, идемпотентный ingest по id) +
# organizer_bot/app/vk_bot.py (выбор эмбеддера, embedder/collection
# согласованность). ingest() маршрутизирует по расширению файла на функции
# из ingest.py (CSV/PDF/DOCX) — сама эта реализация отвечает только за
# запись в Chroma и защиту от embedder mismatch, не за извлечение текста.

from __future__ import annotations

import asyncio
import hashlib
import os
from typing import Literal

import chromadb

from botkit.rag.base import (  # noqa: F401 — format_citation реэкспортируется
    Chunk,
    IngestReport,
    OnProgress,
    format_citation,
)
from botkit.rag.embeddings import Embedder, EmbedderConfig, load_embedder
from botkit.rag.ingest import ingest_csv, ingest_docx, ingest_pdf


def _default_on_progress(label: str) -> OnProgress | None:
    # По умолчанию (on_progress не передан явно) пробуем показать tqdm-бар —
    # только если tqdm установлен; если нет, тихо ничего не показываем,
    # как и раньше. on_progress=False (не None) явно отключает это.
    try:
        from botkit.rag.progress import tqdm_progress
    except ImportError:
        return None
    try:
        return tqdm_progress(label)
    except ImportError:
        return None


_EMBED_BATCH_SIZE = 64
"""Сколько чанков эмбеддится и пишется в Chroma за один вызов
add_documents(). Меньше — чаще обновляется прогресс, но больше накладных
расходов на сам вызов; выбрано эмпирически, без глубокого тюнинга."""

_EMBEDDER_NAME_KEY = "botkit_embedder_name"
"""Ключ в collection_metadata Chroma, под которым хранится имя эмбеддера,
которым коллекция была построена — источник инварианта: комментарий в
organizer_bot/app/vk_bot.py:1238-1246 про тихую поломку релевантности при
рассинхроне эмбеддера индексации и эмбеддера поиска."""


_SUPPORTED_METRICS = ("cosine", "l2", "ip")


def _collection_metric(raw_collection) -> str:
    """Метрика расстояния, с которой коллекция РЕАЛЬНО построена.

    Берётся из конфигурации самой коллекции, а не из того, что мы передали
    при открытии: у коллекций, созданных без указания метрики (например,
    у ботов до перехода на botkit), Chroma использует l2, и считать по ним
    оценку как по cosine значило бы молча получать неверные числа. Старые
    версии Chroma не отдают configuration — тогда читаем metadata."""
    metric = None
    configuration = getattr(raw_collection, "configuration", None)
    if configuration:
        for section in ("hnsw", "spann"):
            part = configuration.get(section) if hasattr(configuration, "get") else None
            if part and part.get("space"):
                metric = part["space"]
                break
    if metric is None:
        metric = (raw_collection.metadata or {}).get("hnsw:space")
    if metric is None:
        metric = "l2"  # значение по умолчанию в Chroma
    if metric not in _SUPPORTED_METRICS:
        raise ValueError(
            f"Unsupported distance metric {metric!r}, expected one of {_SUPPORTED_METRICS}."
        )
    return metric


def _distance_to_score(distance: float, metric: str) -> float:
    """Chroma-расстояние -> близость 0..1, равная косинусной близости.

    cosine: расстояние = 1 - cos. ip: расстояние = 1 - (a·b). l2: Chroma
    отдаёт КВАДРАТ евклидова расстояния, для единичных векторов он равен
    2·(1 - cos). Для ip и l2 формулы верны, если эмбеддинги нормированы
    (bge-m3 и большинство sentence-эмбеддеров так и делают). Так оценки
    сопоставимы между коллекциями с разной метрикой, а порог min_score
    означает одно и то же. Результат обрезается до [0, 1]."""
    similarity = 1.0 - distance / 2.0 if metric == "l2" else 1.0 - distance
    return max(0.0, min(1.0, similarity))


class EmbedderMismatchError(Exception):
    """Коллекция была построена другим эмбеддером — использовать текущий
    означало бы воспроизвести проблему из organizer_bot: поиск с score
    ~0.03-0.05 вместо ожидаемых значений, без явной ошибки где-либо."""


def _chunk_id(chunk: Chunk) -> str:
    # Стабильный id из source+chunk_index — повторный ingest того же файла
    # обновляет существующие записи вместо дублирования (идемпотентность,
    # как cunk_id в build_raci_rag.py, но не требует отдельной колонки).
    raw = f"{chunk.source}::{chunk.chunk_index}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


class ChromaVectorStore:
    """Реализация botkit.rag.base.VectorStore поверх персистентной ChromaDB."""

    def __init__(
        self,
        *,
        embedder_config: EmbedderConfig,
        persist_path: str,
        collection: str,
        search_timeout: float | None = None,
    ) -> None:
        """search_timeout — сколько секунд ждать результат search();
        None (по умолчанию) — без ограничения. См. search() про то, что
        происходит с потоком поиска при срабатывании таймаута."""
        self.embedder_config = embedder_config
        self.embedder: Embedder = load_embedder(embedder_config)
        self.persist_path = persist_path
        self.collection_name = collection
        self.search_timeout = search_timeout

        self._client = chromadb.PersistentClient(path=persist_path)
        self._store = self._open_collection()
        self.distance_metric = _collection_metric(self._client.get_collection(collection))

    def _open_collection(self):
        from langchain_chroma import Chroma

        existing_names = {c.name for c in self._client.list_collections()}
        is_new = self.collection_name not in existing_names

        store = Chroma(
            client=self._client,
            collection_name=self.collection_name,
            embedding_function=self.embedder,
            # bge-m3 и большинство современных sentence-эмбеддеров дают
            # unit-normed векторы — cosine distance держит relevance-score
            # в осмысленном диапазоне [0, 1] (см. build_raci_rag.py).
            collection_metadata={"hnsw:space": "cosine"},
        )

        raw_collection = self._client.get_collection(self.collection_name)
        stored_name = (raw_collection.metadata or {}).get(_EMBEDDER_NAME_KEY)

        if is_new or stored_name is None:
            # modify() требует полный metadata-объект и запрещает менять
            # "hnsw:space" — исключаем системные hnsw:* ключи из merge,
            # передаём только наши собственные плюс новый embedder-маркер.
            user_metadata = {
                k: v for k, v in (raw_collection.metadata or {}).items() if not k.startswith("hnsw:")
            }
            raw_collection.modify(metadata={**user_metadata, _EMBEDDER_NAME_KEY: self.embedder_config.name})
        elif stored_name != self.embedder_config.name:
            raise EmbedderMismatchError(
                f"Collection '{self.collection_name}' was built with embedder "
                f"'{stored_name}', but current embedder is '{self.embedder_config.name}'. "
                f"Search results would be silently unreliable — use the original "
                f"embedder, or ingest into a new collection."
            )

        return store

    async def ingest(
        self,
        documents_path: str,
        collection: str | None = None,
        *,
        on_progress: OnProgress | Literal[False] | None = None,
    ) -> IngestReport:
        """collection — принято для совместимости с VectorStore Protocol;
        эта реализация всегда пишет в self.collection_name, заданную в
        конструкторе (одна коллекция = один store = один проверенный
        эмбеддер, см. EmbedderMismatchError).

        on_progress(done, total) — прогресс извлечения текста (страница PDF
        / глава DOCX / строка CSV). Замерено (445-страничная книга): это
        самый долгий этап ~17s, против ~0.01s на сам чанкинг того же
        объёма текста — прогресс идёт именно здесь, не после того как весь
        текст уже извлечён. Эмбеддинги (self._add_chunks ниже) — отдельный,
        тоже долгий этап (~12.5s на той же книге, 1718 чанков) со своим
        прогресс-баром на число чанков, не страниц — оба идут
        ПОСЛЕДОВАТЕЛЬНО как два разных tqdm-бара, не смешиваются в один
        процент (страницы и чанки — разные единицы, разное их количество).

        По умолчанию (on_progress не передан, т.е. None) при установленном
        tqdm автоматически показываются оба бара — вызывать ingest() без
        какого-либо прогресса на молчаливом терминале не нужно. Передайте
        on_progress=False, чтобы явно отключить оба этапа, или свой
        callback (применяется только к этапу извлечения текста; для этапа
        эмбеддингов в этом случае прогресс не показывается — свой callback
        для этого этапа сейчас не настраивается отдельно)."""
        if collection is not None and collection != self.collection_name:
            raise ValueError(
                f"This ChromaVectorStore instance is bound to collection "
                f"'{self.collection_name}', not '{collection}'. "
                f"Create a separate ChromaVectorStore for a different collection."
            )

        label = os.path.basename(documents_path)
        use_default = on_progress is None
        extract_progress = _default_on_progress(f"{label} (текст)") if use_default else (
            None if on_progress is False else on_progress
        )

        ext = os.path.splitext(documents_path)[1].lower()
        if ext == ".csv":
            chunks, report = ingest_csv(documents_path, on_progress=extract_progress)
        elif ext == ".pdf":
            chunks, report = ingest_pdf(documents_path, on_progress=extract_progress)
        elif ext == ".docx":
            chunks, report = ingest_docx(documents_path, on_progress=extract_progress)
        else:
            return IngestReport(
                chunks_added=0, warnings=[], errors=[f"unsupported_extension: {ext}"]
            )

        if chunks:
            embed_progress = _default_on_progress(f"{label} (эмбеддинги)") if use_default else None
            self._add_chunks(chunks, on_progress=embed_progress)

        return report

    def _add_chunks(self, chunks: list[Chunk], *, on_progress: OnProgress | None = None) -> None:
        from langchain_core.documents import Document

        ids = [_chunk_id(c) for c in chunks]
        # chunk_index хранится в метаданных, иначе search() не сможет его
        # восстановить и вернёт 0 для всех чанков (поле Chunk.chunk_index
        # существует только в памяти). Значение из поля Chunk перекрывает
        # одноимённую колонку CSV — так же, как "collection" ниже, — чтобы
        # оно совпадало с тем, из чего построен id (_chunk_id).
        docs = [
            Document(
                page_content=c.text,
                metadata={**c.metadata, "chunk_index": c.chunk_index, "collection": self.collection_name},
            )
            for c in chunks
        ]

        total = len(docs)
        for start in range(0, total, _EMBED_BATCH_SIZE):
            end = min(start + _EMBED_BATCH_SIZE, total)
            self._store.add_documents(docs[start:end], ids=ids[start:end])
            if on_progress is not None:
                on_progress(end, total)

    async def search(
        self,
        query: str,
        k: int,
        *,
        where: dict | None = None,
        min_score: float | None = None,
    ) -> list[Chunk]:
        """Ищет k ближайших чанков; результат отсортирован от более близкого
        к менее близкому, у каждого чанка заполнен score.

        where — фильтр по метаданным в синтаксисе Chroma, применяется ДО
        отбора k ближайших (то есть вернётся k лучших среди подходящих, а не
        подходящие среди k лучших): {"species": "dog"},
        {"page": {"$gte": 10}}, {"$and": [{"a": 1}, {"b": 2}]}. Пустой
        фильтр равен его отсутствию. Чанки без нужного ключа метаданных под
        фильтр не попадают.

        min_score — минимальная близость (0..1, см. Chunk.score): более
        далёкие чанки отбрасываются ПОСЛЕ отбора k, поэтому результат может
        быть короче k или пустым — пустой список и есть честное «в источниках
        не нашёл». Для коллекций с метрикой l2 и ip оценка считается в
        предположении нормированных эмбеддингов.

        Эмбеддинг запроса и обращение к Chroma — синхронные и CPU/IO-тяжёлые
        вызовы, поэтому выполняются в отдельном потоке (asyncio.to_thread):
        пока один пользователь ждёт ответ, цикл событий бота продолжает
        обслуживать остальных, а search_across() реально ищет по коллекциям
        параллельно.

        Если задан search_timeout и поиск не уложился, поднимается
        TimeoutError. Ограничение: asyncio не умеет прерывать уже запущенный
        поток, поэтому сам поиск в нём дорабатывает до конца в фоне (результат
        отбрасывается) и до тех пор занимает поток из пула по умолчанию.
        """
        search = asyncio.to_thread(self._search_sync, query, k, where, min_score)
        if self.search_timeout is None:
            return await search
        return await asyncio.wait_for(search, timeout=self.search_timeout)

    def _search_sync(
        self, query: str, k: int, where: dict | None, min_score: float | None
    ) -> list[Chunk]:
        pairs = self._store.similarity_search_with_score(query, k=k, filter=where or None)
        chunks = []
        for doc, distance in pairs:
            score = _distance_to_score(float(distance), self.distance_metric)
            if min_score is not None and score < min_score:
                continue
            chunks.append(
                Chunk(
                    text=doc.page_content,
                    source=doc.metadata.get("source", ""),
                    page=doc.metadata.get("page"),
                    chunk_index=doc.metadata.get("chunk_index", 0),
                    metadata=doc.metadata,
                    score=round(score, 4),
                )
            )
        return chunks

    # Поиск сразу по нескольким коллекциям — это не метод одного store
    # (у одного ChromaVectorStore всегда ровно одна коллекция, см. ingest()
    # выше), а отдельная функция над несколькими уже созданными store:
    # см. botkit.rag.multi_search.search_across().
