"""Tests for DDGS search formatting, Bing ad filtering, and tool builder."""

import pytest

from agents.serach_agent.search_tool import (
    build_search_tool,
    format_search_results,
    is_bing_ad_url,
    run_daily_searches,
)


def test_is_bing_ad_url():
    assert is_bing_ad_url("https://www.bing.com/aclick?ld=abc") is True
    assert is_bing_ad_url("https://r.bing.com/rp/xyz") is True
    assert is_bing_ad_url("https://jobs.lever.co/acme/123") is False


def test_format_search_results_skips_bing_ads():
    raw = [
        {"title": "Sponsored Ad", "href": "https://www.bing.com/aclick?ld=123", "body": "Ad"},
        {"title": "React Dev - Acme", "href": "https://boards.greenhouse.io/acme/jobs/1", "body": "Hiring React"},
    ]
    formatted = format_search_results(raw)
    assert "bing.com/aclick" not in formatted
    assert "boards.greenhouse.io/acme/jobs/1" in formatted
    assert "Hiring React" in formatted


def test_build_search_tool_ddg_and_serper_validation():
    ddg_tool = build_search_tool(backend="ddg", serper_api_key="")
    assert ddg_tool.name == "Free web search"

    with pytest.raises(ValueError, match="SERPER_API_KEY"):
        build_search_tool(backend="serper", serper_api_key="")


def test_run_daily_searches_skips_seen_marketplaces_and_duplicates():
    def fake_search(query, max_results=8, pause_seconds=0.0):
        return [
            {"query": query, "title": "Seen", "href": "", "url": "https://seen.example/job/1", "snippet": "old"},
            {"query": query, "title": "Upwork", "url": "https://www.upwork.com/jobs/99", "snippet": "marketplace"},
            {"query": query, "title": "Acme", "url": "https://acme.example/careers/", "snippet": "hiring"},
            {"query": query, "title": "Acme Dup", "url": "https://acme.example/careers", "snippet": "hiring"},
        ]

    hits = run_daily_searches(
        queries=["q1", "q2"],
        max_results=8,
        pause_seconds=0.0,
        seen_urls={"https://seen.example/job/1"},
        search_fn=fake_search,
    )
    assert len(hits) == 1
    assert hits[0]["title"] == "Acme"

