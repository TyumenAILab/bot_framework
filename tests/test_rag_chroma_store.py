import csv

import pytest

from botkit.rag.chroma_store import ChromaVectorStore, EmbedderMismatchError
from botkit.rag.embeddings import EmbedderConfig

# These tests instantiate a real (small, CPU) HuggingFace embedder and a
# real on-disk Chroma collection — no mocks. They are slower than the pure
# ingest.py/quality.py/splitting.py tests but verify what actually matters
# here: that ingest+search work end to end and that the embedder-mismatch
# guard actually fires against real Chroma collection metadata.

EMBEDDER = EmbedderConfig(
    name="minilm-test",
    kind="huggingface",
    model="sentence-transformers/all-MiniLM-L6-v2",
    device="cpu",
)


def _make_csv(tmp_path):
    csv_path = tmp_path / "docs.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["text", "source", "category"])
        writer.writerow(["Bad faith means denying one's own freedom.", "beauvoir.pdf", "philosophy"])
        writer.writerow(["The state has a monopoly on legitimate violence.", "weber.pdf", "philosophy"])
    return str(csv_path)


@pytest.mark.asyncio
async def test_ingest_and_search_roundtrip(tmp_path):
    csv_path = _make_csv(tmp_path)
    store = ChromaVectorStore(
        embedder_config=EMBEDDER,
        persist_path=str(tmp_path / "db"),
        collection="test_collection",
    )

    report = await store.ingest(csv_path)
    assert report.chunks_added == 2
    assert report.errors == []

    results = await store.search("who has a monopoly on force", k=1)
    assert len(results) == 1
    assert "monopoly" in results[0].text.lower()
    assert results[0].source == "weber.pdf"
    assert "ingested_at" in results[0].metadata


@pytest.mark.asyncio
async def test_reingest_is_idempotent(tmp_path):
    csv_path = _make_csv(tmp_path)
    store = ChromaVectorStore(
        embedder_config=EMBEDDER,
        persist_path=str(tmp_path / "db"),
        collection="test_collection",
    )

    await store.ingest(csv_path)
    await store.ingest(csv_path)

    all_docs = store._store.get(include=["metadatas"])
    assert len(all_docs["ids"]) == 2  # not duplicated


@pytest.mark.asyncio
async def test_embedder_mismatch_is_rejected(tmp_path):
    csv_path = _make_csv(tmp_path)
    persist_path = str(tmp_path / "db")

    store = ChromaVectorStore(embedder_config=EMBEDDER, persist_path=persist_path, collection="test_collection")
    await store.ingest(csv_path)

    other_embedder = EmbedderConfig(
        name="a-different-embedder",
        kind="huggingface",
        model="sentence-transformers/all-MiniLM-L6-v2",
    )
    with pytest.raises(EmbedderMismatchError):
        ChromaVectorStore(embedder_config=other_embedder, persist_path=persist_path, collection="test_collection")


@pytest.mark.asyncio
async def test_collection_survives_reopen(tmp_path):
    csv_path = _make_csv(tmp_path)
    persist_path = str(tmp_path / "db")

    store1 = ChromaVectorStore(embedder_config=EMBEDDER, persist_path=persist_path, collection="test_collection")
    await store1.ingest(csv_path)
    del store1

    store2 = ChromaVectorStore(embedder_config=EMBEDDER, persist_path=persist_path, collection="test_collection")
    results = await store2.search("bad faith and freedom", k=2)
    assert len(results) == 2


@pytest.mark.asyncio
async def test_ingest_rejects_mismatched_collection_argument(tmp_path):
    csv_path = _make_csv(tmp_path)
    store = ChromaVectorStore(
        embedder_config=EMBEDDER,
        persist_path=str(tmp_path / "db"),
        collection="test_collection",
    )
    with pytest.raises(ValueError, match="bound to collection"):
        await store.ingest(csv_path, collection="some_other_collection")


@pytest.mark.asyncio
async def test_ingest_unsupported_extension_reports_error(tmp_path):
    bad_file = tmp_path / "notes.txt"
    bad_file.write_text("plain text file")

    store = ChromaVectorStore(
        embedder_config=EMBEDDER,
        persist_path=str(tmp_path / "db"),
        collection="test_collection",
    )
    report = await store.ingest(str(bad_file))
    assert report.chunks_added == 0
    assert any("unsupported_extension" in e for e in report.errors)


@pytest.mark.asyncio
async def test_ingest_shows_tqdm_progress_by_default(tmp_path, capsys):
    # tqdm is a dev/test-env dependency here — its presence is what makes
    # this test meaningful: on_progress not passed at all should still
    # produce visible progress output, not silence.
    csv_path = _make_csv(tmp_path)
    store = ChromaVectorStore(
        embedder_config=EMBEDDER,
        persist_path=str(tmp_path / "db"),
        collection="test_collection",
    )

    await store.ingest(csv_path)  # on_progress not passed at all

    captured = capsys.readouterr()
    assert "docs.csv" in captured.err


@pytest.mark.asyncio
async def test_ingest_on_progress_false_disables_default_tqdm(tmp_path, capsys):
    csv_path = _make_csv(tmp_path)
    store = ChromaVectorStore(
        embedder_config=EMBEDDER,
        persist_path=str(tmp_path / "db"),
        collection="test_collection",
    )

    await store.ingest(csv_path, on_progress=False)

    captured = capsys.readouterr()
    assert "docs.csv" not in captured.err


@pytest.mark.asyncio
async def test_search_does_not_block_event_loop(tmp_path):
    # Пока идёт (искусственно медленный) поиск, цикл событий должен
    # продолжать работать: фоновая корутина тикает каждые 10 мс.
    import asyncio
    import time

    store = ChromaVectorStore(
        embedder_config=EMBEDDER, persist_path=str(tmp_path / "db"), collection="test_collection"
    )
    await store.ingest(_make_csv(tmp_path))

    real = store._store.similarity_search_with_score

    def slow_search(*args, **kwargs):
        time.sleep(0.5)
        return real(*args, **kwargs)

    store._store.similarity_search_with_score = slow_search

    ticks = 0

    async def ticker():
        nonlocal ticks
        while True:
            await asyncio.sleep(0.01)
            ticks += 1

    task = asyncio.create_task(ticker())
    results = await store.search("monopoly on force", k=1)
    task.cancel()

    assert len(results) == 1
    assert ticks >= 20  # при блокирующем поиске было бы 0-1


@pytest.mark.asyncio
async def test_search_timeout_raises(tmp_path):
    import time

    store = ChromaVectorStore(
        embedder_config=EMBEDDER,
        persist_path=str(tmp_path / "db"),
        collection="test_collection",
        search_timeout=0.1,
    )
    await store.ingest(_make_csv(tmp_path))

    real = store._store.similarity_search_with_score

    def slow_search(*args, **kwargs):
        time.sleep(0.5)
        return real(*args, **kwargs)

    store._store.similarity_search_with_score = slow_search

    with pytest.raises(TimeoutError):
        await store.search("monopoly on force", k=1)


@pytest.mark.asyncio
async def test_concurrent_searches_on_one_store(tmp_path):
    import asyncio

    store = ChromaVectorStore(
        embedder_config=EMBEDDER, persist_path=str(tmp_path / "db"), collection="test_collection"
    )
    await store.ingest(_make_csv(tmp_path))

    queries = ["who has a monopoly on force", "denying one's own freedom"] * 5
    results = await asyncio.gather(*(store.search(q, k=1) for q in queries))

    for q, res in zip(queries, results):
        expected = "weber.pdf" if "monopoly" in q else "beauvoir.pdf"
        assert res[0].source == expected


def test_format_citation():
    from botkit.rag.base import Chunk, format_citation
    from botkit.rag.chroma_store import format_citation as reexported

    assert reexported is format_citation
    assert format_citation(Chunk("t", "a.pdf", None, 0, {})) == "Source: a.pdf"
    assert (
        format_citation(Chunk("t", "a.pdf", 3, 0, {"chapter": "II"}))
        == "Source: a.pdf, page: 3, chapter: II"
    )


# --- RAG2: оценки близости, RAG3: фильтр по метаданным ---------------------


def _make_categorized_csv(tmp_path):
    csv_path = tmp_path / "cats.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["text", "source", "category"])
        writer.writerow(["Bad faith means denying one's own freedom.", "beauvoir.pdf", "philosophy"])
        writer.writerow(["The state has a monopoly on legitimate violence.", "weber.pdf", "politics"])
    return str(csv_path)


async def _categorized_store(tmp_path):
    store = ChromaVectorStore(
        embedder_config=EMBEDDER, persist_path=str(tmp_path / "db"), collection="test_collection"
    )
    await store.ingest(_make_categorized_csv(tmp_path), on_progress=False)
    return store


def test_distance_to_score_conversion():
    from botkit.rag.chroma_store import _distance_to_score

    assert _distance_to_score(0.0, "cosine") == 1.0
    assert _distance_to_score(0.25, "cosine") == 0.75
    assert _distance_to_score(0.0, "ip") == 1.0
    assert _distance_to_score(0.0, "l2") == 1.0
    assert _distance_to_score(1.0, "l2") == 0.5  # квадрат расстояния: 2·(1 - cos)
    assert _distance_to_score(2.0, "l2") == 0.0
    assert _distance_to_score(5.0, "l2") == 0.0  # обрезка снизу
    assert _distance_to_score(-0.1, "cosine") == 1.0  # обрезка сверху


@pytest.mark.asyncio
async def test_search_returns_scores_best_first(tmp_path):
    store = await _categorized_store(tmp_path)

    results = await store.search("who has a monopoly on force", k=2)

    assert [r.source for r in results] == ["weber.pdf", "beauvoir.pdf"]
    assert all(0.0 <= r.score <= 1.0 for r in results)
    assert results[0].score > results[1].score
    assert store.distance_metric == "cosine"


@pytest.mark.asyncio
async def test_exact_text_scores_near_one(tmp_path):
    store = await _categorized_store(tmp_path)

    results = await store.search("The state has a monopoly on legitimate violence.", k=1)

    assert results[0].source == "weber.pdf"
    assert results[0].score > 0.99


@pytest.mark.asyncio
async def test_min_score_drops_far_chunks(tmp_path):
    store = await _categorized_store(tmp_path)
    everything = await store.search("who has a monopoly on force", k=2)
    middle = (everything[0].score + everything[1].score) / 2

    only_close = await store.search("who has a monopoly on force", k=2, min_score=middle)

    assert [r.source for r in only_close] == ["weber.pdf"]  # короче k — это нормально


@pytest.mark.asyncio
async def test_min_score_can_return_nothing(tmp_path):
    store = await _categorized_store(tmp_path)

    results = await store.search("recipe for borscht with beetroot", k=2, min_score=0.9)

    assert results == []  # «в источниках не нашёл»


@pytest.mark.asyncio
async def test_where_filters_before_top_k(tmp_path):
    store = await _categorized_store(tmp_path)

    # Запрос ближе всего к weber.pdf (politics), но фильтр оставляет только
    # philosophy: k=1 всё равно должен вернуть лучший из ПОДХОДЯЩИХ.
    results = await store.search("who has a monopoly on force", k=1, where={"category": "philosophy"})

    assert [r.source for r in results] == ["beauvoir.pdf"]


@pytest.mark.asyncio
async def test_where_with_no_match_returns_empty(tmp_path):
    store = await _categorized_store(tmp_path)

    assert await store.search("freedom", k=2, where={"category": "cooking"}) == []


@pytest.mark.asyncio
async def test_where_supports_chroma_operators(tmp_path):
    store = await _categorized_store(tmp_path)

    results = await store.search(
        "freedom", k=5, where={"$or": [{"category": "politics"}, {"source": "nothing.pdf"}]}
    )

    assert [r.source for r in results] == ["weber.pdf"]


@pytest.mark.asyncio
async def test_empty_where_is_no_filter(tmp_path):
    store = await _categorized_store(tmp_path)

    assert len(await store.search("freedom", k=2, where={})) == 2


@pytest.mark.asyncio
async def test_legacy_l2_collection_scores_equal_cosine_similarity(tmp_path):
    # Коллекция, созданная без указания метрики (как у ботов до botkit), —
    # l2. Оценка должна быть косинусной близостью, а не «сырым» числом,
    # иначе порог min_score значил бы разное для старых и новых коллекций.
    import chromadb

    persist_path = str(tmp_path / "db")
    probe = ChromaVectorStore(embedder_config=EMBEDDER, persist_path=str(tmp_path / "probe"), collection="probe")
    texts = ["Bad faith means denying one's own freedom.", "The state has a monopoly on legitimate violence."]
    vectors = probe.embedder.embed_documents(texts)

    legacy = chromadb.PersistentClient(path=persist_path).create_collection("legacy_l2")
    legacy.add(
        ids=["a", "b"],
        documents=texts,
        embeddings=vectors,
        metadatas=[{"source": "beauvoir.pdf"}, {"source": "weber.pdf"}],
    )

    store = ChromaVectorStore(embedder_config=EMBEDDER, persist_path=persist_path, collection="legacy_l2")
    assert store.distance_metric == "l2"

    query = "who has a monopoly on force"
    query_vector = probe.embedder.embed_query(query)
    expected = {
        src: sum(q * v for q, v in zip(query_vector, vec))
        for src, vec in zip(("beauvoir.pdf", "weber.pdf"), vectors)
    }
    for chunk in await store.search(query, k=2):
        assert chunk.score == pytest.approx(max(0.0, expected[chunk.source]), abs=2e-3)


@pytest.mark.asyncio
async def test_chunk_index_survives_ingest_and_search(tmp_path):
    # Раньше chunk_index не попадал в метаданные Chroma, и search() отдавал 0
    # для всех чанков.
    store = await _categorized_store(tmp_path)

    results = await store.search("who has a monopoly on force", k=2)

    by_source = {r.source: r.chunk_index for r in results}
    assert by_source == {"beauvoir.pdf": 0, "weber.pdf": 1}  # номера строк CSV
    assert all(r.metadata["chunk_index"] == r.chunk_index for r in results)


@pytest.mark.asyncio
async def test_reingest_after_chunk_index_fix_keeps_ids_and_backfills_metadata(tmp_path):
    # Коллекции, проиндексированные до исправления, не имеют chunk_index в
    # метаданных. Повторный ingest того же файла должен дописать его в те же
    # записи (id не меняются), а не плодить дубликаты.
    store = await _categorized_store(tmp_path)
    collection = store._client.get_collection("test_collection")
    before = collection.get(include=["metadatas", "documents", "embeddings"])
    # update() у Chroma объединяет метаданные и ключ не удаляет — поэтому
    # записи удаляются и добавляются заново без chunk_index, как у старых баз.
    legacy_metadatas = [
        {k: v for k, v in meta.items() if k != "chunk_index"} for meta in before["metadatas"]
    ]
    collection.delete(ids=before["ids"])
    collection.add(
        ids=before["ids"],
        documents=before["documents"],
        embeddings=before["embeddings"],
        metadatas=legacy_metadatas,
    )
    assert all("chunk_index" not in m for m in collection.get(include=["metadatas"])["metadatas"])

    await store.ingest(_make_categorized_csv(tmp_path), on_progress=False)

    after = collection.get(include=["metadatas"])
    assert sorted(after["ids"]) == sorted(before["ids"])
    assert sorted(m["chunk_index"] for m in after["metadatas"]) == [0, 1]
