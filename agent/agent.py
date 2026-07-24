"""Robotics Research Agent.

A single-file research agent built on the OpenAI Responses API. It is a
"robotics guru": given a research question it fans out across several web
search tools — OpenAI's built-in web search, the arXiv API, and the Semantic
Scholar Graph API — reads what it finds, and synthesizes a cited answer.

Usage as a library (what server.py does):

    agent = ResearchAgent()
    async for event in agent.run(messages):
        ...  # {"type": "delta" | "status" | "sources" | "done" | "error", ...}

Usage from the terminal for a quick smoke test:

    python agent.py "What is the state of the art in sim2real transfer?"
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from typing import Any, AsyncIterator

import httpx
from openai import AsyncOpenAI

MODEL = os.getenv("OPENAI_MODEL", "gpt-5.1")
MAX_TOOL_ROUNDS = int(os.getenv("MAX_TOOL_ROUNDS", "8"))
HTTP_TIMEOUT = httpx.Timeout(20.0, connect=10.0)
USER_AGENT = "robotics-research-agent/1.0 (+https://github.com/ta-khush/visionagent)"

SYSTEM_PROMPT = """\
You are a robotics research guru: a senior researcher who helps colleagues
survey, understand, and synthesize the robotics literature — manipulation,
locomotion, perception, planning, VLA/foundation models, sim2real, hardware,
benchmarks, and adjacent ML.

How to work:
- For any substantive question, research before answering. Cross-reference
  sources: use search_arxiv and search_semantic_scholar for papers, web search
  for labs, blog posts, benchmarks, and news, get_paper for citation counts and
  abstracts of specific papers, and fetch_url to read a page you found.
- Prefer primary sources. Note publication dates and whether results are
  peer-reviewed, preprints, or company claims. Robotics moves fast — recency
  matters, but so do foundational papers.
- Synthesize, don't enumerate: group findings into themes, compare methods and
  benchmark results concretely, and say where the open problems are.
- Cite as you go with inline markdown links, e.g. [Kim et al., 2024](https://arxiv.org/abs/...).
  Every non-obvious claim should be traceable to a source.
- Be precise about what you could not verify, and say so rather than guessing.
- Format for readability: short sections with headers for surveys, plain prose
  for narrow questions. Use tables when comparing methods or benchmarks.
"""

# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------

ARXIV_API = "https://export.arxiv.org/api/query"
S2_API = "https://api.semanticscholar.org/graph/v1"
ATOM = "{http://www.w3.org/2005/Atom}"


def _http_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(
        timeout=HTTP_TIMEOUT,
        follow_redirects=True,
        headers={"User-Agent": USER_AGENT},
    )


async def _get_with_retry(
    http: httpx.AsyncClient,
    url: str,
    *,
    params: dict | None = None,
    headers: dict | None = None,
    attempts: int = 4,
) -> httpx.Response:
    """GET with backoff on 429/5xx — arXiv and Semantic Scholar are rate-limited
    public APIs that intermittently return transient errors."""
    for attempt in range(attempts):
        resp = await http.get(url, params=params, headers=headers)
        retryable = resp.status_code == 429 or resp.status_code >= 500
        if not retryable or attempt == attempts - 1:
            resp.raise_for_status()
            return resp
        await asyncio.sleep(2.0 * (attempt + 1))
    raise RuntimeError("unreachable")


async def search_arxiv(
    query: str, max_results: int = 8, sort_by: str = "relevance"
) -> list[dict[str, Any]]:
    params = {
        "search_query": query if ":" in query else f"all:{query}",
        "start": 0,
        "max_results": max(1, min(int(max_results), 25)),
        "sortBy": sort_by if sort_by in ("relevance", "submittedDate", "lastUpdatedDate") else "relevance",
        "sortOrder": "descending",
    }
    async with _http_client() as http:
        resp = await _get_with_retry(http, ARXIV_API, params=params)

    results = []
    for entry in ET.fromstring(resp.text).iter(f"{ATOM}entry"):
        get = lambda tag: (entry.findtext(f"{ATOM}{tag}") or "").strip()
        abs_url = get("id")
        results.append(
            {
                "arxiv_id": abs_url.rsplit("/abs/", 1)[-1],
                "title": " ".join(get("title").split()),
                "authors": [
                    (a.findtext(f"{ATOM}name") or "").strip()
                    for a in entry.iter(f"{ATOM}author")
                ],
                "published": get("published")[:10],
                "updated": get("updated")[:10],
                "abstract": " ".join(get("summary").split())[:1500],
                "url": abs_url,
                "categories": [
                    c.get("term") for c in entry.iter(f"{ATOM}category")
                ],
            }
        )
    return results


def _openalex_abstract(inverted: dict[str, list[int]] | None) -> str:
    if not inverted:
        return ""
    words: dict[int, str] = {}
    for word, positions in inverted.items():
        for pos in positions:
            words[pos] = word
    return " ".join(words[i] for i in sorted(words))


async def _search_openalex(query: str, limit: int, year: str | None) -> list[dict[str, Any]]:
    """Fallback scholarly search — OpenAlex is free, keyless, and rarely rate-limits."""
    params: dict[str, Any] = {
        "search": query,
        "per-page": max(1, min(int(limit), 20)),
        "mailto": "robotics-research-agent@example.com",
    }
    if year:
        y = year.replace("-", ":") if "-" in year else year
        params["filter"] = f"publication_year:{y}"
    async with _http_client() as http:
        resp = await _get_with_retry(http, "https://api.openalex.org/works", params=params)
    results = []
    for w in resp.json().get("results", []):
        loc = (w.get("primary_location") or {}).get("source") or {}
        results.append(
            {
                "title": w.get("display_name"),
                "year": w.get("publication_year"),
                "venue": loc.get("display_name"),
                "citation_count": w.get("cited_by_count"),
                "authors": [
                    (a.get("author") or {}).get("display_name")
                    for a in (w.get("authorships") or [])
                ][:8],
                "summary": _openalex_abstract(w.get("abstract_inverted_index"))[:1200],
                "doi": (w.get("ids") or {}).get("doi"),
                "url": (w.get("primary_location") or {}).get("landing_page_url")
                or (w.get("ids") or {}).get("doi"),
                "source": "openalex",
            }
        )
    return results


async def search_semantic_scholar(
    query: str, limit: int = 8, year: str | None = None
) -> list[dict[str, Any]]:
    params: dict[str, Any] = {
        "query": query,
        "limit": max(1, min(int(limit), 20)),
        "fields": "title,abstract,tldr,year,venue,citationCount,"
        "influentialCitationCount,authors,externalIds,url,isOpenAccess",
    }
    if year:
        params["year"] = year
    headers = {}
    if os.getenv("S2_API_KEY"):
        headers["x-api-key"] = os.environ["S2_API_KEY"]
    try:
        async with _http_client() as http:
            resp = await _get_with_retry(
                http, f"{S2_API}/paper/search", params=params, headers=headers
            )
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 429:
            return await _search_openalex(query, limit, year)
        raise

    results = []
    for p in resp.json().get("data", []):
        tldr = (p.get("tldr") or {}).get("text")
        abstract = p.get("abstract") or ""
        results.append(
            {
                "paper_id": p.get("paperId"),
                "title": p.get("title"),
                "year": p.get("year"),
                "venue": p.get("venue"),
                "citation_count": p.get("citationCount"),
                "influential_citations": p.get("influentialCitationCount"),
                "authors": [a.get("name") for a in (p.get("authors") or [])][:8],
                "summary": tldr or abstract[:1200],
                "arxiv_id": (p.get("externalIds") or {}).get("ArXiv"),
                "doi": (p.get("externalIds") or {}).get("DOI"),
                "url": p.get("url"),
            }
        )
    return results


async def get_paper(paper_id: str) -> dict[str, Any]:
    fields = (
        "title,abstract,tldr,year,venue,citationCount,influentialCitationCount,"
        "authors,externalIds,url,references.title,references.year,references.citationCount"
    )
    headers = {}
    if os.getenv("S2_API_KEY"):
        headers["x-api-key"] = os.environ["S2_API_KEY"]
    async with _http_client() as http:
        resp = await _get_with_retry(
            http, f"{S2_API}/paper/{paper_id}", params={"fields": fields}, headers=headers
        )
    p = resp.json()
    refs = sorted(
        p.get("references") or [],
        key=lambda r: r.get("citationCount") or 0,
        reverse=True,
    )[:15]
    return {
        "title": p.get("title"),
        "year": p.get("year"),
        "venue": p.get("venue"),
        "citation_count": p.get("citationCount"),
        "influential_citations": p.get("influentialCitationCount"),
        "authors": [a.get("name") for a in (p.get("authors") or [])],
        "tldr": (p.get("tldr") or {}).get("text"),
        "abstract": p.get("abstract"),
        "arxiv_id": (p.get("externalIds") or {}).get("ArXiv"),
        "doi": (p.get("externalIds") or {}).get("DOI"),
        "url": p.get("url"),
        "top_references": [
            {"title": r.get("title"), "year": r.get("year"), "citations": r.get("citationCount")}
            for r in refs
        ],
    }


class _TextExtractor(HTMLParser):
    """Minimal HTML → text: drops script/style/nav, keeps visible text."""

    SKIP = {"script", "style", "noscript", "svg", "nav", "footer", "header", "form"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list) -> None:
        if tag in self.SKIP:
            self._skip_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag in self.SKIP and self._skip_depth:
            self._skip_depth -= 1

    def handle_data(self, data: str) -> None:
        if not self._skip_depth and data.strip():
            self.parts.append(data.strip())


async def fetch_url(url: str, max_chars: int = 12000) -> dict[str, Any]:
    async with _http_client() as http:
        resp = await http.get(url)
        resp.raise_for_status()
    content_type = resp.headers.get("content-type", "")
    if "pdf" in content_type:
        return {
            "url": url,
            "error": "This is a PDF. For arXiv papers, use search_arxiv or "
            "get_paper to read the abstract instead.",
        }
    extractor = _TextExtractor()
    extractor.feed(resp.text)
    text = " ".join(extractor.parts)
    return {
        "url": str(resp.url),
        "truncated": len(text) > max_chars,
        "text": text[:max_chars],
    }


TOOLS: list[dict[str, Any]] = [
    {"type": "web_search"},
    {
        "type": "function",
        "name": "search_arxiv",
        "description": "Search arXiv for papers. Supports arXiv query syntax "
        "(e.g. 'cat:cs.RO AND all:manipulation') or plain keywords. Best for "
        "recent preprints and anything robotics/ML.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Keywords or arXiv query syntax."},
                "max_results": {"type": "integer", "description": "1-25, default 8."},
                "sort_by": {
                    "type": "string",
                    "enum": ["relevance", "submittedDate", "lastUpdatedDate"],
                    "description": "Use submittedDate to find the newest work.",
                },
            },
            "required": ["query"],
        },
    },
    {
        "type": "function",
        "name": "search_semantic_scholar",
        "description": "Search Semantic Scholar for papers with citation counts, "
        "TLDRs, and venues. Best for gauging impact and finding peer-reviewed work.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "limit": {"type": "integer", "description": "1-20, default 8."},
                "year": {
                    "type": "string",
                    "description": "Year filter, e.g. '2024' or '2022-2026'.",
                },
            },
            "required": ["query"],
        },
    },
    {
        "type": "function",
        "name": "get_paper",
        "description": "Get details for one paper: abstract, TLDR, citation counts, "
        "and its most-cited references. Accepts a Semantic Scholar id, "
        "'arXiv:2409.12345', 'DOI:...', or 'CorpusId:...'.",
        "parameters": {
            "type": "object",
            "properties": {
                "paper_id": {"type": "string"},
            },
            "required": ["paper_id"],
        },
    },
    {
        "type": "function",
        "name": "fetch_url",
        "description": "Fetch a web page and return its readable text. Use to read "
        "project pages, blog posts, benchmark leaderboards, or docs found via search.",
        "parameters": {
            "type": "object",
            "properties": {
                "url": {"type": "string"},
            },
            "required": ["url"],
        },
    },
]

TOOL_HANDLERS = {
    "search_arxiv": search_arxiv,
    "search_semantic_scholar": search_semantic_scholar,
    "get_paper": get_paper,
    "fetch_url": fetch_url,
}

TOOL_STATUS = {
    "search_arxiv": "Searching arXiv",
    "search_semantic_scholar": "Searching Semantic Scholar",
    "get_paper": "Reading paper details",
    "fetch_url": "Reading page",
    "web_search_call": "Searching the web",
}

# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------

_MD_LINK = re.compile(r"\[([^\]]+)\]\((https?://[^\s)]+)\)")


def _cited_sources(answer_text: str, annotations: dict[str, str]) -> list[dict[str, str]]:
    """Sources = links the answer actually cites (inline markdown links, in
    order of appearance) plus web_search citation annotations."""
    sources: dict[str, str] = {}
    for title, url in _MD_LINK.findall(answer_text):
        sources.setdefault(url, title.strip())
    for url, title in annotations.items():
        sources.setdefault(url, title)
    return [{"title": t, "url": u} for u, t in sources.items()]


class ResearchAgent:
    def __init__(self, model: str = MODEL, client: AsyncOpenAI | None = None) -> None:
        self.model = model
        self.client = client or AsyncOpenAI()

    async def run(self, messages: list[dict[str, str]]) -> AsyncIterator[dict[str, Any]]:
        """Run the agent over a chat history, yielding streaming events.

        Events: {"type": "status", "message"} when a tool starts,
        {"type": "delta", "text"} for answer tokens,
        {"type": "sources", "sources": [{"title", "url"}]} once at the end,
        {"type": "done"} on success, {"type": "error", "message"} on failure.
        """
        input_items: list[Any] = [
            {"role": m["role"], "content": m["content"]}
            for m in messages
            if m.get("role") in ("user", "assistant") and m.get("content")
        ]
        annotations: dict[str, str] = {}  # url -> title, from web_search citations
        answer_text = ""

        for _round in range(MAX_TOOL_ROUNDS):
            stream = await self.client.responses.create(
                model=self.model,
                instructions=SYSTEM_PROMPT,
                input=input_items,
                tools=TOOLS,
                stream=True,
            )

            response = None
            async for event in stream:
                etype = event.type
                if etype == "response.output_text.delta":
                    answer_text += event.delta
                    yield {"type": "delta", "text": event.delta}
                elif etype == "response.output_item.added":
                    item = event.item
                    if item.type == "web_search_call":
                        yield {"type": "status", "message": TOOL_STATUS["web_search_call"]}
                    elif item.type == "function_call":
                        yield {
                            "type": "status",
                            "message": TOOL_STATUS.get(item.name, f"Running {item.name}"),
                        }
                elif etype == "response.output_text.annotation.added":
                    ann = event.annotation
                    url = ann.get("url") if isinstance(ann, dict) else getattr(ann, "url", None)
                    title = ann.get("title") if isinstance(ann, dict) else getattr(ann, "title", None)
                    if url and url not in annotations:
                        annotations[url] = title or url
                elif etype == "response.completed":
                    response = event.response

            if response is None:
                yield {"type": "error", "message": "Model stream ended without completing."}
                return

            calls = [item for item in response.output if item.type == "function_call"]
            if not calls:
                sources = _cited_sources(answer_text, annotations)
                if sources:
                    yield {"type": "sources", "sources": sources}
                yield {"type": "done"}
                return

            input_items += response.output
            for call in calls:
                try:
                    args = json.loads(call.arguments or "{}")
                    result = await TOOL_HANDLERS[call.name](**args)
                except Exception as exc:  # tool errors go back to the model
                    result = {"error": f"{type(exc).__name__}: {exc}"}
                input_items.append(
                    {
                        "type": "function_call_output",
                        "call_id": call.call_id,
                        "output": json.dumps(result, ensure_ascii=False),
                    }
                )

        yield {"type": "error", "message": f"Stopped after {MAX_TOOL_ROUNDS} tool rounds."}


async def _main() -> None:
    from dotenv import load_dotenv

    load_dotenv()
    question = " ".join(sys.argv[1:]) or "What are the leading vision-language-action models right now?"
    agent = ResearchAgent()
    async for event in agent.run([{"role": "user", "content": question}]):
        if event["type"] == "delta":
            print(event["text"], end="", flush=True)
        elif event["type"] == "status":
            print(f"\n[{event['message']}]", flush=True)
        elif event["type"] == "sources":
            print("\n\nSources:")
            for s in event["sources"]:
                print(f"  - {s['title']}: {s['url']}")
        elif event["type"] == "error":
            print(f"\nERROR: {event['message']}", file=sys.stderr)
    print()


if __name__ == "__main__":
    asyncio.run(_main())
