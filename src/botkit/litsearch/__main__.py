"""Run one literature search and show every stage.

    python -m botkit.litsearch "Снижает ли RAG галлюцинации?"
    python -m botkit.litsearch "question" --plan plan.json     # no LLM: use a saved query plan
    python -m botkit.litsearch "question" --providers arxiv,openalex --limit 5 --json run.json

What is printed: the prompt and the reply of the planning LLM, the plan, the translation, every HTTP request
(secrets hidden) with status and time, what each source returned, deduplication, the choice of papers,
the reading of originals with the passages selected, and the final cards.
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx

from .config import LitSearchConfig
from .models import PlannedQuery
from .pipeline import LitSearch
from .queries import llm_from_provider

STAGES = {
    "llm": None,  # printed under the stage that is running
    "plan": "1. ПЛАН ЗАПРОСОВ",
    "translated": "2. ПЕРЕВОД НА АНГЛИЙСКИЙ",
    "search_result": "3. ПОИСК В ИСТОЧНИКАХ",
    "bundle": "4. СЛИЯНИЕ И ДЕДУП ВНУТРИ ЗАПРОСА",
    "candidates": "5. ОТБОР СТАТЕЙ",
    "read": "6. ЧТЕНИЕ ОРИГИНАЛОВ И ВЫБОР КУСКОВ",
    "cards": "7. ИТОГ: КАРТОЧКИ",
}


def jsonable(value: Any) -> Any:
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: jsonable(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, list | tuple | set):
        return [jsonable(v) for v in value]
    return value


class Printer:
    """Turns trace events into readable text."""

    def __init__(self, out: Callable[[str], None], *, full: bool):
        self.out, self.full = out, full
        self.stage = ""
        self.events: list[dict[str, Any]] = []
        self.t0 = time.monotonic()
        self._plan: list[PlannedQuery] = []
        self._noted_unread = False

    def cut(self, text: str, n: int) -> str:
        text = " ".join(text.split()) if n < 10_000 else text
        if self.full or len(text) <= n + 15:
            return text
        return text[:n] + f"… [+{len(text) - n} зн.]"

    def head(self, event: str, data: dict[str, Any] | None = None) -> None:
        if event == "llm" and data:  # the LLM call belongs to the stage it serves
            event = {"plan": "plan", "translate": "translated"}.get(data["label"], event)
        title = STAGES.get(event)
        if title and title != self.stage:
            self.stage = title
            self.out(f"\n{'=' * 78}\n{title}\n{'=' * 78}")

    @staticmethod
    def q(query: PlannedQuery) -> str:
        extra = []
        if query.keywords:
            extra.append(f"keywords={list(query.keywords)}")
        if query.prioritize:
            extra.append(f"prioritize={query.prioritize}")
        if query.lookup:
            extra.append("lookup")
        return f"{query.text!r} → {', '.join(query.sources)}" + (f"  ({'; '.join(extra)})" if extra else "")

    def __call__(self, event: str, data: dict[str, Any]) -> None:
        self.events.append({"t": round(time.monotonic() - self.t0, 2), "event": event, **jsonable(data)})
        self.head(event, data)
        getattr(self, f"on_{event}", self.on_other)(data)

    def on_other(self, data: dict[str, Any]) -> None:
        pass

    def on_llm(self, d: dict[str, Any]) -> None:
        label = {"plan": "план запросов", "translate": "перевод"}.get(d["label"], d["label"])
        self.out(f"\n--- запрос к LLM ({label}) ---")
        self.out(d["prompt"].rstrip())
        self.out(
            f"--- ответ LLM ---\n{d['reply'].rstrip() if d['reply'] is not None else '(ошибка: ' + str(d['error']) + ')'}"
        )

    def on_plan(self, d: dict[str, Any]) -> None:
        self._plan = d["queries"]
        self.out("\nРазобранный план (что пойдёт в источники):")
        for i, query in enumerate(d["queries"], 1):
            self.out(f"  {i}. {self.q(query)}")

    def on_translated(self, d: dict[str, Any]) -> None:
        before = {i: q for i, q in enumerate(self._plan)}
        self.out("\nПосле перевода (кириллица уходит только в английском виде):")
        kept = d["queries"]
        for i, query in enumerate(kept, 1):
            self.out(f"  {i}. {self.q(query)}")
        if d["dropped"]:
            self.out(f"  ⚠ отброшено запросов без перевода: {d['dropped']} (в индексы они не уходят)")
        if (
            before
            and len(kept) == len(before)
            and all(a.text == b.text for a, b in zip(before.values(), kept, strict=True))
        ):
            self.out("  (перевод не понадобился)")

    def on_http_request(self, d: dict[str, Any]) -> None:
        body = f"  тело: {self.cut(d['body'], 400)}" if d["body"] else ""
        self.out(f"    → {d['method']} {self.cut(d['url'], 300)}{body}")

    def on_http_response(self, d: dict[str, Any]) -> None:
        host = d["url"].split("/")[2] if d["url"].count("/") >= 2 else d["url"]
        self.out(f"    ← {d['status']} {host} {d['content_type'].split(';')[0]} за {d['seconds']} с")

    def on_search_result(self, d: dict[str, Any]) -> None:
        mark = " (из кэша)" if d["cached"] else ""
        self.out(f"\n[{d['provider']}] запрос {d['query'].text!r}{mark}: {len(d['results'])} результатов")
        for r in d["results"]:
            self.out(
                f"  #{r.rank + 1} {self.cut(r.title, 110)}\n      {r.url}\n      [{r.scope}] {self.cut(r.snippet, 200)}"
            )

    def on_source_paused(self, d: dict[str, Any]) -> None:
        self.out(
            f"\n⏸ источник {d['provider']} приостановлен на {d['seconds']} с: {d['reason']}. Остальные продолжают работать."
        )

    def on_sources_skipped(self, d: dict[str, Any]) -> None:
        for name, info in d["paused"].items():
            self.out(
                f"⏸ {name} пропущен в плане: приостановлен ещё на {info['seconds_left']} с ({info['reason']})"
            )

    def on_search_error(self, d: dict[str, Any]) -> None:
        self.out(f"\n[{d['provider']}] запрос {d['query'].text!r}: ОШИБКА — {d['error']}")

    def on_bundle(self, d: dict[str, Any]) -> None:
        self.out(
            f"\nЗапрос {d['query'].text!r}: по источникам {d['per_source']} → слито {d['merged']} → "
            f"после дедупа {d['after_dedupe']}"
        )
        for url in d["removed"]:
            self.out(f"  дубль убран: {url}")

    def on_candidates(self, d: dict[str, Any]) -> None:
        kept = d["kept"]
        self.out(
            f"\nКруговой отбор по запросам дал {d['selected']} статей, оставлено {len(kept)} "
            "(лимит max_pages):"
        )
        for i, c in enumerate(kept, 1):
            self.out(
                f"  S{i:02d} [{c.result.provider}] {self.cut(c.result.title, 110)}\n       {c.result.url}"
                f"\n       найдена запросом: {c.bundle.query.text!r}"
            )

    def on_read(self, d: dict[str, Any]) -> None:
        sid = d["source_id"]
        if d["outcome"] == "ok":
            kind = (
                "весь текст"
                if d["whole"]
                else ("выбранные куски" if d["matched"] else "начало текста (совпадений нет)")
            )
            self.out(
                f"\n{sid} {d['url']}\n  оригинал прочитан: {d['original_chars']} зн. → в карточку {len(d['text'])} зн. ({kind})"
            )
            self.out(f"  запрос для выбора кусков: {self.cut(d['selection_query'], 300)}")
            self.out(f"  текст: {self.cut(d['text'], 700)}")
        elif d["outcome"] == "not_readable":
            if not self._noted_unread:
                self._noted_unread = True
                self.out(
                    "\nОригиналы читаются только через alphaXiv MCP (нужен ALPHAXIV_API_KEY) и только для\n"
                    "статей с arXiv-адресом. Для остальных в карточку идёт аннотация из поиска:"
                )
            self.out(f"  {sid} только аннотация: {self.cut(d['url'], 90)}")
        else:
            self.out(f"\n{sid} {d['url']}\n  оригинал не прочитан ({d['outcome']}): {d['error']}")

    def on_cards(self, d: dict[str, Any]) -> None:
        cards = d["cards"]
        self.out(f"\nКарточек: {len(cards)}")
        for c in cards:
            self.out(
                f"\n{c.source_id} [{c.provider}] {c.status}  {self.cut(c.title, 110)}\n  {c.url}"
                f"\n  evidence_scope: {c.evidence_scope}\n  fetched_via={c.fetched_via} text_chars={c.text_chars}"
                f" original_text_chars={c.original_text_chars} error={c.error}"
            )
            if c.meta:
                self.out(f"  meta: {json.dumps(jsonable(c.meta), ensure_ascii=False)}")
            if self.full:
                self.out(f"  text:\n{c.text}")


def build_llm(args: argparse.Namespace):
    """The LLM of the planner: a saved plan (no network) or the one configured in the environment."""
    if args.plan:
        raw = Path(args.plan).read_text(encoding="utf-8")
        json.loads(raw)  # fail early on a broken file

        async def scripted(prompt: str) -> str:
            if "You plan a search" in prompt:
                return raw
            raise RuntimeError("no LLM with --plan: write the plan in English")

        return scripted, None
    from botkit.llm import load_llm

    provider = load_llm()
    return llm_from_provider(provider), provider


async def run(
    argv: list[str] | None = None,
    *,
    out: Callable[[str], None] = print,
    client: httpx.AsyncClient | None = None,
    llm: Callable[[str], Any] | None = None,
) -> int:
    ap = argparse.ArgumentParser(prog="python -m botkit.litsearch", description=__doc__.split("\n\n")[0])
    ap.add_argument("question", help="вопрос пользователя")
    ap.add_argument("--plan", help="JSON-файл с планом запросов вместо вызова LLM")
    ap.add_argument("--providers", help="источники через запятую: arxiv,alphaxiv,emergentmind,openalex")
    ap.add_argument("--limit", type=int, help="результатов на запрос у источника (3-200)")
    ap.add_argument("--pages", type=int, help="сколько статей читать (max_pages)")
    ap.add_argument("--env", default=".env", help="файл с ключами (по умолчанию .env в текущей папке)")
    ap.add_argument("--full", action="store_true", help="не сокращать аннотации и тексты")
    ap.add_argument("--json", metavar="FILE", help="сохранить все события и карточки в файл")
    args = ap.parse_args(argv)

    from dotenv import load_dotenv

    load_dotenv(args.env)  # keys for the sources (and the LLM); a missing file is fine
    provider = None
    if llm is not None:
        llm_func = llm
    else:
        try:
            llm_func, provider = build_llm(args)
        except Exception as exc:
            out(f"Не удалось подготовить LLM: {type(exc).__name__}: {exc}\nИспользуйте --plan plan.json.")
            return 2

    overrides: dict[str, Any] = {}
    if args.providers:
        overrides["providers"] = tuple(p.strip() for p in args.providers.split(",") if p.strip())
    if args.limit:
        overrides["search_limit"] = args.limit
    if args.pages:
        overrides["max_pages"] = args.pages
    try:
        config = LitSearchConfig.from_env(**overrides)
    except ValueError as exc:
        out(f"Неверные параметры: {exc}")
        return 2

    printer = Printer(out, full=args.full)
    out(f"Вопрос: {args.question}")
    out(
        f"Источники: {', '.join(config.enabled_providers)}"
        f" | alphaXiv: {'MCP (ключ есть)' if config.alphaxiv_mcp_enabled else 'REST (без ключа, оригиналы не читаются)'}"
        f" | лимит на запрос: {config.search_limit}"
    )
    try:
        async with LitSearch(llm_func, config, client=client, trace=printer) as engine:
            if client is not None:  # a caller's client has no trace hooks of its own
                client.event_hooks["request"].append(engine._on_request)
                client.event_hooks["response"].append(engine._on_response)
            cards = await engine.search(args.question)
    finally:
        if provider is not None and hasattr(provider, "aclose"):
            await provider.aclose()
    if not cards:
        printer.head("cards")
        out("Ничего не найдено.")
    out(f"\nГотово за {time.monotonic() - printer.t0:.1f} с.")
    if args.json:
        Path(args.json).write_text(
            json.dumps(
                {"question": args.question, "events": printer.events, "cards": jsonable(cards)},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        out(f"Сохранено: {args.json}")
    return 0


def main() -> None:
    sys.exit(asyncio.run(run()))


if __name__ == "__main__":
    main()
