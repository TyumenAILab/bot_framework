import asyncio
import json

import httpx
import pytest

import botkit.litsearch.providers.arxiv as arxiv_mod
from botkit.litsearch import (
    SCOPE_ABSTRACT,
    SCOPE_FULL,
    SCOPE_PASSAGES,
    LitSearch,
    LitSearchConfig,
    PlannedQuery,
    SearchResult,
    select_passages,
)
from botkit.litsearch.models import QueryBundle
from botkit.litsearch.passages import split_chunks, tokenize
from botkit.litsearch.pipeline import _run_until
from botkit.litsearch.providers import AlphaXivMCP, ProviderError, arxiv_query
from botkit.litsearch.providers.alphaxiv import parse_discover_papers, parse_rest
from botkit.litsearch.providers.emergent import parse_response as parse_emergent
from botkit.litsearch.queries import parse_json_object, plan_queries, translate_queries
from botkit.litsearch.select import (
    arxiv_id,
    dedupe_results,
    normalize_url,
    source_candidates,
    trim_candidates,
)


@pytest.fixture(autouse=True)
def no_arxiv_pause(monkeypatch):
    monkeypatch.setattr(arxiv_mod, "MIN_INTERVAL", 0.0)
    monkeypatch.setattr(arxiv_mod, "_next_slot", 0.0)


def res(url, snippet="", provider="arxiv", query="q", rank=0, title="T"):
    return SearchResult(provider, query, rank, title, url, snippet)


FEED = b"""<?xml version='1.0' encoding='UTF-8'?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry><id>http://arxiv.org/abs/2411.18583v2</id><title>Retrieval
   Augmented Review</title><summary>  An abstract
   about RAG.  </summary></entry>
  <entry><id>http://arxiv.org/api/errors#x</id><title>Error</title><summary>bad</summary></entry>
</feed>"""


# ---- selection ------------------------------------------------------------------------------------


def test_normalize_url():
    assert normalize_url("http://arxiv.org/abs/2411.18583v3/#top") == "https://arxiv.org/abs/2411.18583"
    assert normalize_url("https://www.arxiv.org/abs/2411.18583") == "https://arxiv.org/abs/2411.18583"
    assert normalize_url("https://x.org/a/?utm_source=z&id=1") == "https://x.org/a?id=1"
    assert normalize_url("https://x.org/a/") == "https://x.org/a"


def test_arxiv_id():
    assert arxiv_id("https://arxiv.org/abs/2411.18583v2") == "2411.18583"
    assert arxiv_id("https://www.alphaxiv.org/abs/2103.00001?utm_source=x") == "2103.00001"
    assert arxiv_id("https://arxiv.org/abs/hep-th/9901001") == "hep-th/9901001"
    assert arxiv_id("https://example.com/abs/2411.18583") is None
    assert arxiv_id("https://arxiv.org/pdf/2411.18583") is None


def test_dedupe_keeps_longer_snippet_with_its_source():
    a = res("https://arxiv.org/abs/1234.5678v1", "short", "arxiv")
    b = res("http://arxiv.org/abs/1234.5678", "a longer snippet", "emergentmind")
    out = dedupe_results([a, b, res("https://arxiv.org/abs/9999.0001")])
    assert [r.provider for r in out] == ["emergentmind", "arxiv"]


def test_source_candidates_round_robin_and_limits():
    q1 = QueryBundle(PlannedQuery("a", ("arxiv",)), [res(f"https://x/{i}") for i in range(1, 5)])
    q2 = QueryBundle(
        PlannedQuery("b", ("arxiv",)),
        [res("https://x/9"), res("https://x/1", "longer one"), res("https://x/8")],
    )
    out = source_candidates([q1, q2], max_pages=3, fetch_per_query=2)
    assert [c.result.url for c in out] == [
        "https://x/1",
        "https://x/9",
        "https://x/2",
        "https://x/3",
        "https://x/8",
        "https://x/4",
    ]
    # the longer duplicate replaced the first sighting and brought its query with it
    assert out[0].result.snippet == "longer one" and out[0].bundle is q2
    assert len(source_candidates([q1, q2], max_pages=1, fetch_per_query=5)) == 2  # max_pages * 2
    assert len(trim_candidates(out, 3, mcp_enabled=True)) == 3
    assert len(trim_candidates(out, 3, mcp_enabled=False)) == 6


# ---- queries --------------------------------------------------------------------------------------


def test_arxiv_query_adds_fields():
    assert arxiv_query('retrieval "augmented generation"') == 'all:"retrieval" AND all:"augmented generation"'
    assert arxiv_query("a OR b") == 'all:"a" OR all:"b"'
    assert arxiv_query('ti:"graph" AND abs:rag') == 'ti:"graph" AND abs:rag'


def test_parse_json_object_tolerates_fences_and_prose():
    assert parse_json_object('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json_object('Sure! {"a": 1} Done.') == {"a": 1}
    assert parse_json_object("no json") is None


CFG = LitSearchConfig(alphaxiv_api_key="k", emergentmind_api_key="e")


async def test_plan_keeps_one_query_per_single_source_and_dedupes():
    plan_json = json.dumps(
        {
            "queries": [
                {"query": "rag", "sources": ["arxiv", "alphaxiv"], "keywords": ["a"], "prioritize": "recent"},
                {"query": "rag", "sources": ["arxiv", "alphaxiv"]},
                {"query": "other", "sources": ["alphaxiv", "emergentmind"]},
                {"query": "", "sources": ["arxiv"]},
                "junk",
            ],
            "lookups": ["Attention Is All You Need", "Second", "Third"],
        }
    )

    async def llm(prompt):
        return plan_json

    plan = await plan_queries("question", llm, CFG)
    assert [(q.text, q.sources) for q in plan if not q.lookup] == [
        ("rag", ("arxiv", "alphaxiv")),
        ("other", ("emergentmind",)),  # alphaxiv already has its one query
    ]
    assert (
        plan[0].keywords == ("a",) and plan[0].prioritize == "recency"
    )  # "recent" is not a value the server knows
    lookups = [q for q in plan if q.lookup]
    assert [q.text for q in lookups] == ["Attention Is All You Need", "Second"]
    assert "alphaxiv" not in lookups[0].sources  # MCP skips lookups


async def test_plan_falls_back_to_the_question():
    async def bad(prompt):
        return "not json"

    async def boom(prompt):
        raise RuntimeError("down")

    for llm in (bad, boom):
        plan = await plan_queries("my question", llm, CFG)
        assert [(q.text, q.sources) for q in plan] == [("my question", CFG.enabled_providers)]


async def test_translation_one_call_and_drops_bad_items():
    calls = []

    async def llm(prompt):
        calls.append(prompt)
        return json.dumps({"queries": ["graph neural networks", "ещё кириллица"]})

    items = [
        PlannedQuery("графовые сети", ("arxiv",), keywords=("граф", "graph")),
        PlannedQuery("english already", ("arxiv",)),
        PlannedQuery("второй запрос", ("arxiv",)),
    ]
    out = await translate_queries(items, llm)
    assert [q.text for q in out] == ["graph neural networks", "english already"]
    assert out[0].keywords == ("graph",)
    assert len(calls) == 1 and "графовые сети" in calls[0]

    async def wrong_count(prompt):
        return json.dumps({"queries": ["one"]})

    assert await translate_queries(items[:1] + items[2:], wrong_count) == []

    async def never(prompt):
        raise AssertionError("no Cyrillic, no call")

    assert len(await translate_queries([items[1]], never)) == 1


# ---- providers ------------------------------------------------------------------------------------


def test_discover_papers_parsing():
    text = (
        "Found papers:\n"
        "1. [ID=2103.00001] **Some  Title** (https://www.alphaxiv.org/abs/2103.00001?utm_source=x) description one\n"
        "2. [ID=2103.00002] **Mismatch** (https://www.alphaxiv.org/abs/2103.99999) skipped\n"
    )
    out = parse_discover_papers(text, "q")
    assert [(r.title, r.url, r.snippet) for r in out] == [
        ("Some Title", "https://arxiv.org/abs/2103.00001", "description one")
    ]
    assert parse_discover_papers("No papers found.", "q") == []
    with pytest.raises(ProviderError, match="unexpected format"):
        parse_discover_papers("1. [ID=1] garbled line", "q")


def test_rest_parsing_removes_repeated_fragments():
    data = [
        {
            "paperId": "2611.03747",
            "title": "T",
            "abstract": "Abs.",
            "snippets": [{"pageNumber": 1, "snippet": "frag"}, {"pageNumber": 1, "snippet": "frag"}],
        },
        {"title": "no id"},
    ]
    out = parse_rest(data, "q")
    assert len(out) == 1 and out[0].snippet == "Abs.\n[p. 1] frag"
    with pytest.raises(ProviderError):
        parse_rest({"oops": 1}, "q")


def test_emergent_takes_only_exact_arxiv_abs_urls():
    data = {
        "papers": [
            {"title": "A", "abstract": "abs", "arxiv_abstract_url": "https://arxiv.org/abs/2401.00001"},
            {"title": "B", "arxiv_abstract_url": "https://example.com/x"},
            {"title": "C", "arxiv_abstract_url": "https://arxiv.org/abs/2401.00003v2"},
            {"title": "generated answer"},
        ]
    }
    assert [r.url for r in parse_emergent(data, "q")] == [
        "https://arxiv.org/abs/2401.00001",
        "https://arxiv.org/abs/2401.00003",
    ]


def mcp_server(log, *, tool_text, sse=False, session="sess-1", fail_connect_once=False):
    state = {"failed": False}

    def handler(request: httpx.Request) -> httpx.Response:
        if fail_connect_once and not state["failed"]:
            state["failed"] = True
            raise httpx.ConnectError("no route")
        assert request.headers["Authorization"] == "Bearer secret"
        if request.method == "DELETE":
            log.append(("DELETE", request.headers.get("mcp-session-id")))
            return httpx.Response(204)
        body = json.loads(request.content)
        log.append((body["method"], request.headers.get("mcp-session-id")))
        if body["method"] == "notifications/initialized":
            return httpx.Response(202)
        if body["method"] == "initialize":
            assert body["params"]["protocolVersion"] == "2025-03-26"
            payload = {"jsonrpc": "2.0", "id": body["id"], "result": {}}
            return httpx.Response(200, json=payload, headers={"Mcp-Session-Id": session} if session else {})
        payload = {
            "jsonrpc": "2.0",
            "id": body["id"],
            "result": {"content": [{"type": "text", "text": tool_text}]},
        }
        log.append(("args", body["params"]["name"], body["params"]["arguments"]))
        if sse:
            data = f"event: message\ndata: {json.dumps(payload)}\n\n"
            return httpx.Response(200, text=data, headers={"content-type": "text/event-stream"})
        return httpx.Response(200, json=payload)

    return handler


async def test_mcp_session_sequence_and_sse():
    log = []
    client = httpx.AsyncClient(transport=httpx.MockTransport(mcp_server(log, tool_text="hello", sse=True)))
    mcp = AlphaXivMCP(client, "secret")
    assert await mcp.discover_papers("why", ("kw",), "popular") == "hello"
    assert [e[0] for e in log if e[0] != "args"] == [
        "initialize",
        "notifications/initialized",
        "tools/call",
        "DELETE",
    ]
    assert (
        "args",
        "discover_papers",
        {"question": "why", "keywords": ["kw"], "difficulty": 3, "prioritize": "popular"},
    ) in log
    assert all(e[1] == "sess-1" for e in log if e[0] in ("tools/call", "DELETE"))


async def test_mcp_no_delete_without_session_and_paper_not_found():
    log = []
    client = httpx.AsyncClient(
        transport=httpx.MockTransport(mcp_server(log, tool_text="Paper not found: 1", session=""))
    )
    mcp = AlphaXivMCP(client, "secret")
    with pytest.raises(ProviderError, match="does not have this paper"):
        await mcp.get_paper_text("2401.00001")
    assert not any(e[0] == "DELETE" for e in log)
    assert ("args", "get_paper_content", {"url": "https://arxiv.org/abs/2401.00001", "fullText": True}) in log


async def test_mcp_retries_only_a_failed_connection():
    log = []
    ok = httpx.AsyncClient(
        transport=httpx.MockTransport(mcp_server(log, tool_text="x", fail_connect_once=True))
    )
    assert await AlphaXivMCP(ok, "secret").call_tool("t", {}) == "x"

    def dead(request):
        raise httpx.ConnectError("no route")

    with pytest.raises(ProviderError, match="connection failed"):
        await AlphaXivMCP(httpx.AsyncClient(transport=httpx.MockTransport(dead)), "secret").call_tool("t", {})

    def server_error(request):
        return httpx.Response(500, text="secret=leak")

    with pytest.raises(ProviderError) as info:
        await AlphaXivMCP(httpx.AsyncClient(transport=httpx.MockTransport(server_error)), "secret").call_tool(
            "t", {}
        )
    assert "leak" not in str(info.value) and "500" in str(info.value)


# ---- passages -------------------------------------------------------------------------------------


def make_paper():
    filler = "Generic discussion of unrelated things and general background. " * 30
    return "\n".join(
        [
            "# A Paper",
            "Alice Author, Bob Builder, University of Somewhere",
            "# Introduction",
            filler,
            "# Methods",
            filler,
            "# Results",
            "The hallucination rate dropped sharply with retrieval grounding in our experiments. " * 6,
            filler,
            "# Conclusion",
            filler,
        ]
    )


def test_tokenize_and_chunks():
    assert tokenize("The 3.14 Retrieval of a b2 x") == ["the", "3.14", "retriev", "of", "b2"]
    chunks = split_chunks(make_paper())
    assert all(len(c.text) < 2000 for c in chunks)
    assert chunks[0].text.startswith("# A Paper")
    assert any(c.heading == "Results" for c in chunks)


def test_short_text_is_returned_whole():
    sel = select_passages("short text", "anything", 1000)
    assert sel.whole and sel.text == "short text"


def test_passages_pick_the_matching_chunk_within_budget():
    sel = select_passages(make_paper(), "How does grounding reduce the hallucination rate?", 3000)
    assert not sel.whole and sel.matched
    assert len(sel.text) <= 3000
    assert "hallucination rate dropped" in sel.text
    assert sel.text.startswith("# A Paper")  # the document head comes first


def test_passages_without_match_return_the_beginning():
    sel = select_passages(make_paper(), "zebra giraffe", 1000)
    assert not sel.matched and sel.text == make_paper()[:1000].rstrip()


def test_question_words_do_not_drive_the_search():
    sel = select_passages(make_paper(), "что как ли what how", 1000)
    assert not sel.matched


# ---- deadlines ------------------------------------------------------------------------------------


async def test_deadline_keeps_what_has_arrived():
    async def fast():
        return "done"

    async def slow():
        await asyncio.sleep(5)

    async def broken():
        raise ValueError("x")

    results, failures, cut = await _run_until({"a": fast(), "b": slow(), "c": broken()}, 0.2)
    assert results == {"a": "done"} and cut == ["b"] and list(failures) == ["c"]


# ---- the whole pipeline ---------------------------------------------------------------------------

PAPER_TEXT = make_paper()


def full_stack(log, *, read_ok=True):
    def handler(request: httpx.Request) -> httpx.Response:
        url = request.url
        if url.host == "export.arxiv.org":
            log.append(("arxiv", url.params["search_query"], url.params["max_results"]))
            return httpx.Response(200, content=FEED)
        if url.host == "api.alphaxiv.org" and url.path == "/mcp/v1":
            body = {} if request.method == "DELETE" else json.loads(request.content)
            method = body.get("method")
            if request.method == "DELETE":
                return httpx.Response(204)
            if method == "notifications/initialized":
                return httpx.Response(202)
            if method == "initialize":
                return httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "result": {}})
            name = body["params"]["name"]
            log.append(("mcp", name))
            if name == "discover_papers":
                text = (
                    "1. [ID=2411.18583] **Retrieval Augmented Review** (https://www.alphaxiv.org/abs/2411.18583) desc\n"
                    "2. [ID=2501.00001] **Other Paper** (https://www.alphaxiv.org/abs/2501.00001) other desc"
                )
            elif read_ok:
                text = PAPER_TEXT if "2411.18583" in body["params"]["arguments"]["url"] else "Paper not found"
            else:
                return httpx.Response(500)
            return httpx.Response(
                200, json={"jsonrpc": "2.0", "id": 2, "result": {"content": [{"type": "text", "text": text}]}}
            )
        raise AssertionError(f"unexpected request {url}")

    return handler


def plan_llm(plan):
    async def llm(prompt):
        return json.dumps(plan)

    return llm


async def test_pipeline_end_to_end_with_mcp():
    log = []
    client = httpx.AsyncClient(transport=httpx.MockTransport(full_stack(log)))
    plan = {
        "queries": [
            {"query": "retrieval augmented generation", "sources": ["arxiv"], "category": "academic"},
            {"query": "does grounding reduce hallucination", "sources": ["alphaxiv"], "keywords": ["rag"]},
        ]
    }
    cfg = LitSearchConfig(alphaxiv_api_key="secret", search_limit=5, max_page_chars=3000)
    async with LitSearch(plan_llm(plan), cfg, client=client) as engine:
        cards = await engine.search("How does grounding reduce the hallucination rate?")
    assert ("arxiv", 'all:"retrieval" AND all:"augmented" AND all:"generation"', "5") in log
    assert [c.source_id for c in cards] == ["S01", "S02"]
    first, second = cards
    # the same paper came from both sources: one card, the longer snippet kept (alphaXiv's "desc")
    assert first.url == "https://arxiv.org/abs/2411.18583" and first.title.startswith("Retrieval")
    assert first.status == "ok" and first.fetched_via == "alphaxiv_mcp"
    assert first.evidence_scope == SCOPE_PASSAGES and first.original_text_chars == len(PAPER_TEXT)
    assert "hallucination rate dropped" in first.text and first.text_chars == len(first.text) <= 3000
    # "Paper not found" → snippet stays, the reason is kept, status ok
    assert second.url == "https://arxiv.org/abs/2501.00001"
    assert second.status == "ok" and second.fetched_via == "snippet" and second.text == "other desc"
    assert "does not have this paper" in second.error


async def test_pipeline_whole_paper_scope():
    log = []
    client = httpx.AsyncClient(transport=httpx.MockTransport(full_stack(log)))
    cfg = LitSearchConfig(alphaxiv_api_key="secret", max_page_chars=100_000)
    plan = {"queries": [{"query": "rag", "sources": ["alphaxiv"]}]}
    async with LitSearch(plan_llm(plan), cfg, client=client) as engine:
        cards = await engine.search("question")
    assert cards[0].evidence_scope == SCOPE_FULL and cards[0].text == PAPER_TEXT.strip()


async def test_pipeline_without_key_reads_only_abstracts():
    def handler(request):
        if request.url.host == "export.arxiv.org":
            return httpx.Response(200, content=FEED)
        assert request.url.path == "/search/v2/paper/full-text"  # no key → REST, not MCP
        return httpx.Response(200, json=[])

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    plan = {"queries": [{"query": "rag", "sources": ["arxiv", "alphaxiv"]}]}
    async with LitSearch(plan_llm(plan), LitSearchConfig(), client=client) as engine:
        cards = await engine.search("question")
    assert len(cards) == 1
    card = cards[0]
    assert card.fetched_via is None and card.original_text_chars is None and card.error is None
    assert card.evidence_scope == SCOPE_ABSTRACT and card.text == "An abstract about RAG."
    assert card.title == "Retrieval Augmented Review" and card.provider == "arxiv"


async def test_pipeline_survives_a_failing_source_and_reports_nothing_found():
    def handler(request):
        return httpx.Response(503)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    plan = {"queries": [{"query": "rag", "sources": ["arxiv", "alphaxiv"]}]}
    async with LitSearch(plan_llm(plan), LitSearchConfig(), client=client) as engine:
        assert await engine.search("question") == []
        assert await engine.search("   ") == []


async def test_pipeline_search_results_are_cached():
    log = []
    client = httpx.AsyncClient(transport=httpx.MockTransport(full_stack(log)))
    plan = {"queries": [{"query": "rag", "sources": ["arxiv"]}]}
    cfg = LitSearchConfig(alphaxiv_api_key="secret")
    async with LitSearch(plan_llm(plan), cfg, client=client) as engine:
        await engine.search("q")
        await engine.search("q")
    assert sum(1 for e in log if e[0] == "arxiv") == 1


async def test_read_deadline_keeps_snippets_for_unfinished_papers():
    async def slow_mcp_get(self, ident):
        await asyncio.sleep(5)

    def handler(request):
        if request.url.host == "export.arxiv.org":
            return httpx.Response(200, content=FEED)
        raise AssertionError("MCP is not reached")

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    plan = {"queries": [{"query": "rag", "sources": ["arxiv"]}]}
    cfg = LitSearchConfig(alphaxiv_api_key="secret", read_timeout=0.2)
    mcp = AlphaXivMCP(client, "secret")
    mcp.get_paper_text = lambda ident: slow_mcp_get(mcp, ident)
    async with LitSearch(plan_llm(plan), cfg, client=client, mcp=mcp) as engine:
        cards = await engine.search("q")
    assert cards[0].status == "ok" and cards[0].fetched_via == "snippet"
    assert cards[0].error == "read deadline reached" and cards[0].text == "An abstract about RAG."


# ---- OpenAlex (an ordinary source, like arXiv and Emergent Mind) ---------------------------------

from botkit.litsearch.providers import OpenAlexProvider  # noqa: E402
from botkit.litsearch.providers.openalex import reconstruct_abstract, work_to_result  # noqa: E402
from botkit.litsearch.terms import plain_query  # noqa: E402


def work(n, *, doi=None, abstract=None, journal=True):
    return {
        "id": f"https://openalex.org/W{n}",
        "doi": doi or f"https://doi.org/10.1000/x{n}",
        "title": f"Work {n}",
        "publication_year": 2005 + n,
        "authorships": [{"author": {"display_name": "A. Author"}}, {"author": None}],
        "primary_location": {
            "source": {"display_name": "A Journal", "type": "journal" if journal else "repository"}
        },
        "abstract_inverted_index": abstract
        if abstract is not None
        else {"A": [0], "study": [1], "of": [2], "law.": [3]},
        "concepts": [
            {"id": "https://openalex.org/C1", "display_name": "Top", "score": 0.9},
            {"id": "https://openalex.org/C2", "display_name": "Second", "score": 0.5},
        ],
    }


def oa_transport(log, answers=lambda p: [], *, status=200, headers=None):
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "api.openalex.org"
        params = dict(request.url.params)
        log.append(params)
        if status != 200:
            return httpx.Response(status, headers=headers or {})
        return httpx.Response(200, json={"results": answers(params)})

    return httpx.MockTransport(handler)


def oa_provider(transport, key=""):
    return OpenAlexProvider(httpx.AsyncClient(transport=transport), key)


def test_openalex_helpers():
    assert plain_query('ti:"graph nets" AND (abs:rag OR x)') == "graph nets rag x"
    assert reconstruct_abstract({"world": [1], "Hello": [0]}) == "Hello world"
    assert reconstruct_abstract(None) == ""


def test_openalex_work_mapping():
    r = work_to_result(work(3), "q", 0)
    assert (
        r.url == "https://doi.org/10.1000/x3" and r.snippet == "A study of law." and r.scope == SCOPE_ABSTRACT
    )
    assert r.meta["authors"] == ["A. Author"] and r.meta["year"] == 2008 and r.meta["venue"] == "A Journal"
    assert r.meta["peer_reviewed"] is True and r.meta["key_terms"] == ["Top", "Second"]
    pre = work_to_result(work(4, doi="https://doi.org/10.48550/arXiv.2401.00001", journal=False), "q", 0)
    assert pre.url == "https://arxiv.org/abs/2401.00001" and pre.meta["peer_reviewed"] is False
    no_abs = work_to_result(work(5, abstract={}), "q", 0)
    assert no_abs.snippet == "" and no_abs.scope != SCOPE_ABSTRACT
    assert (
        work_to_result({"id": "https://openalex.org/W9", "title": "T"}, "q", 0).url
        == "https://openalex.org/W9"
    )


async def test_openalex_one_plain_request():
    log = []
    provider = oa_provider(oa_transport(log, lambda p: [work(1), work(2), work(3)]))
    out = await provider.search(PlannedQuery('retrieval, "augmented" generation', ("openalex",)), 2)
    assert [r.title for r in out] == ["Work 1", "Work 2"] and [r.rank for r in out] == [0, 1]
    assert len(log) == 1 and "api_key" not in log[0]
    assert log[0]["filter"] == "title_and_abstract.search:retrieval augmented generation"
    assert log[0]["per_page"] == "2" and log[0]["sort"] == "relevance_score:desc"
    await oa_provider(oa_transport(log), "k").search(PlannedQuery("rag", ("openalex",)), 5)
    assert log[-1]["api_key"] == "k"


async def test_openalex_rate_limits_are_errors_not_retries():
    log = []
    with pytest.raises(ProviderError, match="retry in 30"):
        await oa_provider(oa_transport(log, status=503, headers={"Retry-After": "30"})).search(
            PlannedQuery("rag", ("openalex",)), 5
        )
    with pytest.raises(ProviderError, match="budget exhausted"):
        await oa_provider(oa_transport(log, status=429, headers={"X-RateLimit-Remaining": "0"})).search(
            PlannedQuery("rag", ("openalex",)), 5
        )
    with pytest.raises(ProviderError, match="429"):
        await oa_provider(oa_transport(log, status=429)).search(PlannedQuery("rag", ("openalex",)), 5)
    assert len(log) == 3  # one request each, no retry


def test_openalex_is_on_by_default_like_arxiv_and_needs_no_key():
    cfg = LitSearchConfig()
    assert cfg.enabled_providers == ("arxiv", "alphaxiv", "openalex")  # Emergent Mind waits for its key
    assert LitSearchConfig(providers=("arxiv",)).enabled_providers == ("arxiv",)
    with pytest.raises(ValueError, match="Unknown"):
        LitSearchConfig(providers=("arxiv", "nope"))


async def test_plan_gives_openalex_one_query_and_the_prompt_describes_it():
    prompts, plan_json = (
        [],
        {
            "queries": [
                {"query": "rag hallucination", "sources": ["arxiv", "openalex"]},
                {"query": "second openalex query", "sources": ["openalex"]},
            ],
            "lookups": ["Some Exact Title"],
        },
    )

    async def llm(prompt):
        prompts.append(prompt)
        return json.dumps(plan_json)

    plan = await plan_queries("question", llm, LitSearchConfig())
    assert "openalex: ONE short keyword query" in prompts[0]
    assert [(q.text, q.sources) for q in plan if not q.lookup] == [
        ("rag hallucination", ("arxiv", "openalex"))
    ]
    assert [q.sources for q in plan if q.lookup] == [("arxiv", "alphaxiv", "openalex")]  # REST takes lookups


async def test_pipeline_openalex_merges_with_arxiv_by_doi_and_keeps_meta():
    log = []

    def handler(request):
        if request.url.host == "export.arxiv.org":
            return httpx.Response(200, content=FEED)
        return oa_transport(
            log,
            lambda p: [
                work(1, abstract={"Only": [0], "abstract.": [1]}),
                work(
                    2,
                    doi="https://doi.org/10.48550/arXiv.2411.18583",
                    abstract={"Long": [0], "preprint": [1], "abstract": [2], "text.": [3]},
                ),
            ],
        ).handler(request)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    plan = {"queries": [{"query": "rag", "sources": ["arxiv", "openalex"]}]}
    async with LitSearch(plan_llm(plan), LitSearchConfig(), client=client) as engine:
        cards = await engine.search("question")
    by_url = {c.url: c for c in cards}
    assert len(cards) == 2  # the preprint came from both sources: one card
    journal = by_url["https://doi.org/10.1000/x1"]
    assert journal.provider == "openalex" and journal.text == "Only abstract."
    assert journal.evidence_scope == SCOPE_ABSTRACT and journal.fetched_via is None and journal.error is None
    assert journal.meta["venue"] == "A Journal" and journal.meta["year"] == 2006
    assert (
        by_url["https://arxiv.org/abs/2411.18583"].meta["doi"] == "https://doi.org/10.48550/arXiv.2411.18583"
    )


# ---- trace and command line -------------------------------------------------------------------------

from botkit.litsearch.__main__ import run as cli_run  # noqa: E402


async def test_trace_reports_every_stage_and_hides_secrets():
    events = []
    log = []

    def handler(request):
        if request.url.host == "api.openalex.org":
            return oa_transport(log, lambda p: [work(1)]).handler(request)
        return full_stack([])(request)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    plan = {
        "queries": [
            {"query": "rag", "sources": ["arxiv"]},
            {"query": "rag hallucination", "sources": ["alphaxiv", "openalex"]},
        ]
    }
    cfg = LitSearchConfig(alphaxiv_api_key="secret", openalex_api_key="oa-secret", max_page_chars=3000)
    engine = LitSearch(plan_llm(plan), cfg, client=client, trace=lambda e, d: events.append((e, d)))
    client.event_hooks["request"].append(engine._on_request)
    client.event_hooks["response"].append(engine._on_response)
    cards = await engine.search("How does grounding reduce the hallucination rate?")

    names = [e for e, _ in events]
    for stage in ("llm", "plan", "translated", "search_result", "bundle", "candidates", "read", "cards"):
        assert stage in names, stage
    assert names.index("llm") < names.index("plan") < names.index("translated") < names.index("search_result")
    assert names.index("candidates") < names.index("read") < names.index("cards")
    llm_event = next(d for e, d in events if e == "llm")
    assert (
        llm_event["label"] == "plan"
        and "How does grounding" in llm_event["prompt"]
        and "rag" in llm_event["reply"]
    )
    urls = [d["url"] for e, d in events if e == "http_request"]
    assert any("api.openalex.org" in u and "api_key=%2A%2A%2A" in u for u in urls)
    assert not any("oa-secret" in repr(d) or "secret" in repr(d).replace("oa-secret", "") for _, d in events)
    assert any(e == "http_response" and d["status"] == 200 for e, d in events)
    read_ok = [d for e, d in events if e == "read" and d["outcome"] == "ok"]
    assert (
        read_ok
        and "hallucination" in read_ok[0]["selection_query"]
        and read_ok[0]["original_chars"] == len(PAPER_TEXT)
    )
    assert next(d for e, d in events if e == "cards")["cards"] == cards


async def test_a_broken_trace_does_not_break_the_search():
    def broken(event, data):
        raise RuntimeError("boom")

    client = httpx.AsyncClient(transport=httpx.MockTransport(full_stack([])))
    plan = {"queries": [{"query": "rag", "sources": ["arxiv"]}]}
    async with LitSearch(plan_llm(plan), LitSearchConfig(), client=client, trace=broken) as engine:
        assert len(await engine.search("q")) == 1


async def test_trace_reports_source_errors():
    events = []
    client = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(503)))
    plan = {"queries": [{"query": "rag", "sources": ["arxiv"]}]}
    cfg = LitSearchConfig()
    async with LitSearch(
        plan_llm(plan), cfg, client=client, trace=lambda e, d: events.append((e, d))
    ) as engine:
        assert await engine.search("q") == []
    error = next(d for e, d in events if e == "search_error")
    assert error["provider"] == "arxiv" and "503" in error["error"]


async def test_cli_prints_the_stages_and_saves_json(tmp_path):
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"queries": [{"query": "rag", "sources": ["arxiv"]}]}), encoding="utf-8")
    saved = tmp_path / "run.json"
    lines = []
    client = httpx.AsyncClient(transport=httpx.MockTransport(full_stack([])))
    code = await cli_run(
        [
            "Q?",
            "--plan",
            str(plan),
            "--providers",
            "arxiv",
            "--env",
            str(tmp_path / "none.env"),
            "--json",
            str(saved),
        ],
        out=lines.append,
        client=client,
    )
    text = "\n".join(lines)
    assert code == 0
    for heading in ("1. ПЛАН ЗАПРОСОВ", "3. ПОИСК В ИСТОЧНИКАХ", "5. ОТБОР СТАТЕЙ", "7. ИТОГ: КАРТОЧКИ"):
        assert heading in text
    assert (
        "--- запрос к LLM (план запросов) ---" in text and "→ GET https://export.arxiv.org/api/query" in text
    )
    assert "Retrieval Augmented Review" in text and "abstract only; original not read" in text
    data = json.loads(saved.read_text(encoding="utf-8"))
    assert data["question"] == "Q?" and data["cards"][0]["source_id"] == "S01"
    assert {e["event"] for e in data["events"]} >= {"llm", "plan", "search_result", "cards"}


async def test_cli_reports_bad_input_without_a_traceback(tmp_path):
    bad_plan = tmp_path / "bad.json"
    bad_plan.write_text("not json", encoding="utf-8")
    lines = []
    assert await cli_run(["Q?", "--plan", str(bad_plan), "--env", str(tmp_path / "x")], out=lines.append) == 2
    assert "Не удалось подготовить LLM" in "\n".join(lines)
    lines.clear()
    good = tmp_path / "good.json"
    good.write_text("{}", encoding="utf-8")
    assert (
        await cli_run(
            ["Q?", "--plan", str(good), "--limit", "1", "--env", str(tmp_path / "x")], out=lines.append
        )
        == 2
    )
    assert "Неверные параметры" in "\n".join(lines)


def test_passages_fill_unused_budget_when_the_header_filter_leaves_one_rare_word():
    # Real case: "retrieval augmented generation hallucination" over a paper whose title/abstract hold the first
    # three words and which says "hallucination" in two places only. The rare word alone used to give 2.7k of 14k.
    body = "\n".join(
        [
            "Retrieval Augmented Generation Study",
            "Authors Somewhere University",
            "# Abstract",
            "retrieval augmented generation helps. " * 5,
        ]
        + [
            f"# Section {i}\n" + "We discuss retrieval and augmented generation steps in detail. " * 20
            for i in range(30)
        ]
        + ["# Limits\nThis single sentence mentions hallucination once. " * 2]
        + ["# Appendix\nA second note on hallucination appears here. " * 2]
    )
    sel = select_passages(body, "retrieval augmented generation hallucination", 10_000)
    assert "mentions hallucination" in sel.text and "second note on hallucination" in sel.text
    assert len(sel.text) > 5_000  # filled up with chunks that match the full set of words
    assert len(sel.text) <= 10_000
    # the chunks chosen by the rare word keep priority: they come right after the document head
    first_body = sel.text.split("\n\n[…]\n\n")[1]
    assert "hallucination" in first_body


async def test_unknown_prioritize_is_dropped_before_it_reaches_alphaxiv():
    from botkit.litsearch.providers.alphaxiv import normalize_prioritize

    assert [normalize_prioritize(v) for v in ("recency", "Recent", "popular", "hot", "", None, 3)] == [
        "recency",
        "recency",
        "popular",
        None,
        None,
        None,
        None,
    ]
    log = []
    client = httpx.AsyncClient(transport=httpx.MockTransport(mcp_server(log, tool_text="none")))
    await AlphaXivMCP(client, "secret").discover_papers("q", ("kw",), "hot")
    args = next(e for e in log if e[0] == "args")[2]
    assert "prioritize" not in args  # one invalid value would fail the whole call


def test_opening_chunk_extends_the_head_instead_of_repeating_it():
    first = (
        "Retrieval Augmented Generation Study. " + "Authors and abstract about retrieval augmentation. " * 22
    )
    rest = "\n".join(f"# Part {i}\n" + "Unrelated filler words about nothing. " * 40 for i in range(20))
    sel = select_passages(first + "\n" + rest, "retrieval augmentation study", 3000)
    assert sel.text.count("Retrieval Augmented Generation Study") == 1  # not repeated after the separator
    assert sel.text.startswith(first.strip()[:200])
    assert len(sel.text) <= 3000


# ---- limits: a source that ran out of requests is paused, the others keep working -----------------------

import time  # noqa: E402

from botkit.litsearch.providers import AlphaXivProvider  # noqa: E402
from botkit.litsearch.providers.alphaxiv import AlphaXivMCPProvider, AlphaXivRestProvider  # noqa: E402
from botkit.litsearch.providers.base import exhausted_for, limit_info  # noqa: E402


def test_limit_headers_in_the_formats_the_services_send():
    # copied from real answers
    openalex = httpx.Headers({"x-ratelimit-remaining": "922", "x-ratelimit-reset": "74587"})
    assert limit_info(openalex) == limit_info(openalex).__class__(922, 74587.0, None)
    alphaxiv = httpx.Headers({"ratelimit": "limit=1500000, remaining=1499999, reset=3600"})
    assert (limit_info(alphaxiv).remaining, limit_info(alphaxiv).reset) == (1499999, 3600.0)
    emergent = httpx.Headers(
        {
            "ratelimit": '"monthly";r=2481;t=305344',
            "x-ratelimit-remaining": "2481",
            "x-ratelimit-reset": str(int(time.time()) + 305344),
        }  # a Unix time here, not a delay
    )
    info = limit_info(emergent)
    assert info.remaining == 2481 and 305_000 < info.reset < 306_000
    assert limit_info(httpx.Headers({"retry-after": "30"})).retry_after == 30.0
    assert exhausted_for(httpx.Headers({"x-ratelimit-remaining": "0", "x-ratelimit-reset": "120"})) == 120.0
    assert exhausted_for(openalex) == 0.0 and exhausted_for(httpx.Headers({})) == 0.0


async def test_limit_answers_carry_a_cooldown():
    async def run(status, headers, body=b""):
        client = httpx.AsyncClient(
            transport=httpx.MockTransport(lambda r: httpx.Response(status, headers=headers, content=body))
        )
        return await oa_provider_for(client).search(PlannedQuery("rag", ("openalex",)), 3)

    def oa_provider_for(client):
        return OpenAlexProvider(client, "")

    for status, headers, cooldown, text in [
        (429, {"Retry-After": "30"}, 30, "retry in 30"),
        (503, {"Retry-After": "45"}, 45, "retry in 45"),
        (429, {"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": "900"}, 900, "budget exhausted"),
        (429, {}, 60, "429"),
    ]:
        with pytest.raises(ProviderError, match=text) as info:
            await run(status, headers)
        assert info.value.cooldown == cooldown
    with pytest.raises(ProviderError) as info:  # an outage is not a limit: no pause, just a failure
        await run(500, {})
    assert info.value.cooldown is None
    with pytest.raises(ProviderError) as info:  # the pause is capped at a month
        await run(429, {"Retry-After": "99999999"})
    assert info.value.cooldown == 31 * 24 * 3600


async def test_emergent_mind_quota_answer_pauses_the_source():
    from botkit.litsearch.providers import EmergentMindProvider

    def handler(request):
        return httpx.Response(
            403, json={"error": {"code": "quota_exceeded"}}, headers={"X-RateLimit-Reset": "7200"}
        )

    provider = EmergentMindProvider(httpx.AsyncClient(transport=httpx.MockTransport(handler)), "k")
    with pytest.raises(ProviderError, match="quota exceeded") as info:
        await provider.search(PlannedQuery("rag", ("emergentmind",)), 3)
    assert info.value.cooldown == 7200


def two_source_transport(counts, *, arxiv_answer):
    def handler(request):
        host = request.url.host
        counts[host] = counts.get(host, 0) + 1
        if host == "export.arxiv.org":
            return arxiv_answer()
        assert host == "api.openalex.org", host
        return httpx.Response(200, json={"results": [work(1), work(2)]})

    return httpx.MockTransport(handler)


async def test_a_limited_source_is_paused_and_the_others_keep_working():
    counts, events, prompts = {}, [], []
    client = httpx.AsyncClient(
        transport=two_source_transport(
            counts, arxiv_answer=lambda: httpx.Response(429, headers={"Retry-After": "120"})
        )
    )
    plan = {
        "queries": [{"query": "rag", "sources": ["arxiv"]}, {"query": "rag law", "sources": ["openalex"]}]
    }

    async def llm(prompt):
        prompts.append(prompt)
        return json.dumps(plan)

    cfg = LitSearchConfig(providers=("arxiv", "openalex"))
    async with LitSearch(llm, cfg, client=client, trace=lambda e, d: events.append((e, d))) as engine:
        cards = await engine.search("question")
        assert [c.provider for c in cards] == [
            "openalex",
            "openalex",
        ]  # the limited source did not stop the rest
        assert (
            engine.paused()["arxiv"]["seconds_left"] > 100
            and "retry in 120" in engine.paused()["arxiv"]["reason"]
        )
        assert any(e == "source_paused" and d["provider"] == "arxiv" for e, d in events)
        assert counts["export.arxiv.org"] == 1

        # next question: arXiv is not offered to the model and is not called
        await engine.search("another question")
        assert "Sources: arxiv" not in prompts[-1] and "Sources: openalex." in prompts[-1]
        assert counts["export.arxiv.org"] == 1
        assert any(e == "sources_skipped" for e, _ in events)

        # the pause is over → arXiv is asked again
        engine._paused["arxiv"] = (time.monotonic() - 1, "expired")
        await engine.search("a third question")
        assert counts["export.arxiv.org"] == 2 and "Sources: arxiv, openalex" in prompts[-1]


async def test_the_last_request_of_a_quota_pauses_the_source_but_keeps_its_results():
    def handler(request):
        return httpx.Response(
            200,
            json={"results": [work(1)]},
            headers={"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": "600"},
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    plan = {"queries": [{"query": "rag", "sources": ["openalex"]}]}
    async with LitSearch(plan_llm(plan), LitSearchConfig(providers=("openalex",)), client=client) as engine:
        cards = await engine.search("q")
        assert len(cards) == 1  # this answer is fine
        assert engine.paused()["openalex"]["seconds_left"] > 500
        assert engine.available_sources() == ()
        assert await engine.search("q2") == []  # nothing left to ask; no exception


async def test_all_sources_paused_returns_nothing_and_says_why():
    client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda r: httpx.Response(429, headers={"Retry-After": "60"}))
    )
    plan = {"queries": [{"query": "rag", "sources": ["openalex"]}]}
    async with LitSearch(plan_llm(plan), LitSearchConfig(providers=("openalex",)), client=client) as engine:
        assert await engine.search("q") == []
        assert list(engine.paused()) == ["openalex"]


def alphaxiv_stack(counts, *, discover="limit", read="ok"):
    paper = {"paperId": "2411.18583", "title": "REST Paper", "abstract": "REST abstract.", "snippets": []}

    def handler(request):
        if request.url.path == "/search/v2/paper/full-text":
            counts["rest"] = counts.get("rest", 0) + 1
            return httpx.Response(200, json=[paper])
        assert request.url.path == "/mcp/v1"
        if request.method == "DELETE":
            return httpx.Response(204)
        body = json.loads(request.content)
        if body["method"] == "notifications/initialized":
            return httpx.Response(202)
        if body["method"] == "initialize":
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "result": {}})
        tool = body["params"]["name"]
        counts[tool] = counts.get(tool, 0) + 1
        mode = discover if tool == "discover_papers" else read
        if mode == "limit":
            result = {
                "isError": True,
                "content": [{"type": "text", "text": "Quota exceeded for this API key"}],
            }
        else:
            result = {"content": [{"type": "text", "text": PAPER_TEXT}]}
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": 2, "result": result})

    return httpx.MockTransport(handler)


async def test_alphaxiv_search_falls_back_to_rest_when_the_mcp_is_limited():
    counts = {}
    client = httpx.AsyncClient(transport=alphaxiv_stack(counts))
    provider = AlphaXivProvider(
        AlphaXivMCPProvider(AlphaXivMCP(client, "secret")), AlphaXivRestProvider(client)
    )
    first = await provider.search(PlannedQuery("rag", ("alphaxiv",)), 3)
    second = await provider.search(PlannedQuery("rag two", ("alphaxiv",)), 3)
    assert [r.title for r in first] == [r.title for r in second] == ["REST Paper"]
    assert counts["discover_papers"] == 1  # the second search did not touch the limited MCP
    assert counts["rest"] == 2 and provider.mcp_paused


async def test_pipeline_alphaxiv_keeps_working_with_the_mcp_search_limited():
    counts = {}
    client = httpx.AsyncClient(transport=alphaxiv_stack(counts))
    plan = {"queries": [{"query": "rag", "sources": ["alphaxiv"]}]}
    cfg = LitSearchConfig(alphaxiv_api_key="secret", providers=("alphaxiv",), max_page_chars=3000)
    async with LitSearch(plan_llm(plan), cfg, client=client) as engine:
        cards = await engine.search("How does grounding reduce the hallucination rate?")
    assert len(cards) == 1 and cards[0].title == "REST Paper"
    assert cards[0].fetched_via == "alphaxiv_mcp"  # reading originals is a different MCP call and still works


async def test_reading_pauses_after_an_mcp_limit_and_cards_fall_back_to_snippets():
    counts = {}

    def handler(request):
        if request.url.host == "api.openalex.org":
            works = [work(n, doi=f"https://doi.org/10.48550/arXiv.2401.0000{n}") for n in range(1, 5)]
            return httpx.Response(200, json={"results": works})
        return alphaxiv_stack(counts, read="limit").handler(request)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    plan = {"queries": [{"query": "rag", "sources": ["openalex"]}]}
    cfg = LitSearchConfig(
        alphaxiv_api_key="secret", providers=("openalex",), read_concurrency=1, search_limit=5
    )
    async with LitSearch(plan_llm(plan), cfg, client=client) as engine:
        cards = await engine.search("q")
        assert "alphaxiv-read" in engine.paused()
    assert counts["get_paper_content"] == 1  # the rest were not even tried
    assert [c.status for c in cards] == ["ok"] * 4 and all(c.fetched_via == "snippet" for c in cards)
    assert "limit reached" in cards[0].error and all("paused" in c.error for c in cards[1:])
