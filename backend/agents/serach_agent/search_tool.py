"""Web search tool (DDGS free multi-engine default + optional Serper upgrade)."""

from __future__ import annotations

import logging
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any
from urllib.parse import urlparse

import httpx
from crewai.tools import tool
from ddgs import DDGS

from agents.serach_agent.config import (
    AGGREGATOR_DOMAINS,
    SEARCH_BACKEND,
    SEARCH_MAX_RESULTS,
    SERPER_API_KEY,
)
from agents.serach_agent.page_fetcher import _matches_domain, is_marketplace_domain
from agents.serach_agent.schema import normalize_url
from pipeline.config import PIPELINE_SEARCH_CONCURRENCY, PIPELINE_SEARCH_DELAY_SECONDS

logger = logging.getLogger(__name__)


def is_aggregator_domain(url: str) -> bool:
    """Return True if the URL belongs to a generic job aggregator directory."""
    host = urlparse(url).hostname or ""
    return _matches_domain(host, AGGREGATOR_DOMAINS)


def is_bing_ad_url(url: str) -> bool:
    """Return True if the URL is a Bing ad-click redirect link."""
    lowered = (url or "").lower()
    return "bing.com/aclick" in lowered or "r.bing.com/" in lowered


def format_search_results(results: list[dict[str, Any]]) -> str:
    """Format DDGS search results into readable text while skipping Bing ads."""
    entries: list[str] = []
    for item in results:
        href = str(item.get("href") or item.get("link") or "").strip()
        if not href or is_bing_ad_url(href):
            continue

        title = str(item.get("title") or "No title").strip()
        body = str(item.get("body") or item.get("snippet") or "").strip()
        entries.append(f"Title: {title}\nURL: {href}\nSnippet: {body}")

    if not entries:
        return "No usable search results found for this query."
    return "\n---\n".join(entries)


def search_raw_hits(
    query: str,
    max_results: int = SEARCH_MAX_RESULTS,
    pause_seconds: float = 2.0,
    backend: str | None = None,
    serper_api_key: str | None = None,
) -> list[dict[str, str]]:
    """Run a single search query and return structured, ad-filtered hit dicts."""
    selected = (backend if backend is not None else SEARCH_BACKEND).strip().lower()
    if pause_seconds > 0:
        time.sleep(pause_seconds)

    raw_items: list[dict[str, Any]] = []
    try:
        if selected == "serper":
            api_key = serper_api_key if serper_api_key is not None else SERPER_API_KEY
            if not api_key:
                raise ValueError("SEARCH_BACKEND=serper requires SERPER_API_KEY.")
            resp = httpx.post(
                "https://google.serper.dev/search",
                headers={"X-API-KEY": api_key, "Content-Type": "application/json"},
                json={"q": query, "num": max_results},
                timeout=20.0,
            )
            resp.raise_for_status()
            raw_items = list(resp.json().get("organic") or [])
        else:
            results = DDGS(timeout=20).text(
                query,
                region="us-en",
                max_results=max_results,
                backend="duckduckgo,bing,brave,yahoo",
            )
            raw_items = list(results or [])
    except Exception as exc:
        logger.warning("Search failed for query '%s': %s", query, exc)
        return []

    hits: list[dict[str, str]] = []
    for item in raw_items:
        url = normalize_url(str(item.get("href") or item.get("link") or ""))
        if not url or is_bing_ad_url(url):
            continue
        hits.append(
            {
                "query": query,
                "title": str(item.get("title") or "No title").strip(),
                "url": url,
                "snippet": str(item.get("body") or item.get("snippet") or "").strip(),
            }
        )
    return hits


def run_daily_searches(
    queries: list[str],
    max_results: int = SEARCH_MAX_RESULTS,
    pause_seconds: float = PIPELINE_SEARCH_DELAY_SECONDS,
    seen_urls: set[str] | None = None,
    search_fn=search_raw_hits,
    max_workers: int = PIPELINE_SEARCH_CONCURRENCY,
) -> list[dict[str, str]]:
    """Run daily queries concurrently (bounded), deduplicating URLs and skipping marketplaces/aggregators."""
    already_seen = set(seen_urls or set())
    collected: list[dict[str, str]] = []
    if not queries:
        return collected

    workers = max(1, min(max_workers, len(queries)))
    throttle_lock = threading.Lock()
    last_ts = 0.0

    def _run_one(idx: int, query: str) -> tuple[int, str, list[dict[str, str]]]:
        if pause_seconds > 0:
            with throttle_lock:
                nonlocal last_ts
                now = time.monotonic()
                wait_for = (pause_seconds + random.uniform(0.0, 0.4)) - (now - last_ts)
                if idx > 1 and wait_for > 0:
                    time.sleep(wait_for)
                last_ts = time.monotonic()
        # Pass pause_seconds=0.0 since pacing is handled by throttle_lock
        return idx, query, search_fn(query, max_results=max_results, pause_seconds=0.0)

    ordered_results: dict[int, tuple[str, list[dict[str, str]]]] = {}
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(_run_one, idx, q) for idx, q in enumerate(queries, start=1)]
        for future in as_completed(futures):
            idx, query, hits = future.result()
            ordered_results[idx] = (query, hits)

    for idx in sorted(ordered_results):
        _, hits = ordered_results[idx]
        logger.info("Query %d/%d returned %d raw hits", idx, len(queries), len(hits))
        for hit in hits:
            url = normalize_url(hit.get("url", ""))
            if (
                not url
                or url in already_seen
                or is_marketplace_domain(url)
                or is_aggregator_domain(url)
            ):
                continue
            already_seen.add(url)
            collected.append(hit)

    return collected


def run_ddgs_search(
    query: str,
    max_results: int = SEARCH_MAX_RESULTS,
    pause_seconds: float = 2.0,
) -> str:
    """Run a single DDGS query across free public search engines."""
    if pause_seconds > 0:
        time.sleep(pause_seconds)

    try:
        results = DDGS(timeout=20).text(
            query,
            region="us-en",
            max_results=max_results,
            backend="duckduckgo,bing,brave,yahoo",
        )
        return format_search_results(list(results or []))
    except Exception as exc:
        return f"Search unavailable or rate-limited for query '{query}': {exc}"


@tool("Free web search")
def free_search(query: str) -> str:
    """Search public web pages using DDGS across DuckDuckGo, Bing, Brave, and Yahoo."""
    return run_ddgs_search(query)


def build_search_tool(
    backend: str | None = None,
    serper_api_key: str | None = None,
):
    """Return the configured search tool ('ddg' free search or 'serper')."""
    selected = (backend if backend is not None else SEARCH_BACKEND).strip().lower()

    if selected == "ddg":
        return free_search

    if selected == "serper":
        api_key = serper_api_key if serper_api_key is not None else SERPER_API_KEY
        if not api_key:
            raise ValueError("SEARCH_BACKEND=serper requires SERPER_API_KEY to be set in .env.")
        from crewai_tools import SerperDevTool

        return SerperDevTool(n_results=SEARCH_MAX_RESULTS)

    raise ValueError(f"Unsupported SEARCH_BACKEND '{selected}'. Expected 'ddg' or 'serper'.")
