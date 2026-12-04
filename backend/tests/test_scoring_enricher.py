"""Tests for public-web enrichment extractors and SSRF/blocked-domain safety."""

from datetime import datetime

from agents.scoring_agent.enricher import (
    build_enrichment_queries,
    enrich_candidate,
    extract_employee_count,
    extract_funding_info,
    extract_review_or_scaling_summary,
)
from agents.scoring_agent.schema import normalize_input_candidate


def test_extract_employee_count_and_funding():
    label, count = extract_employee_count("Acme Corp has 50-200 employees across US offices.")
    assert label == "50-200"
    assert count == 200

    label2, count2 = extract_employee_count("Fast-growing team of 75 in Austin.")
    assert label2 == "75"
    assert count2 == 75

    ref_now = datetime(2026, 12, 3)
    stage, fund_date, recency = extract_funding_info(
        "Acme raised Series A funding in 2026 to scale support.",
        now=ref_now,
    )
    assert stage == "Series A"
    assert fund_date == "2026"
    assert recency is not None and recency < 12


def test_build_enrichment_queries_and_summary():
    candidate = normalize_input_candidate(
        {"company_name": "Acme Health", "company_website": "https://acmehealth.example"}
    )
    queries = build_enrichment_queries(candidate)
    assert len(queries) == 2
    assert '"Acme Health"' in queries[0]

    summary = extract_review_or_scaling_summary(
        ["Generic boilerplate", "Employees say the fast-paced growing team is understaffed."]
    )
    assert "understaffed" in summary


def test_enrich_candidate_respects_blocked_domains_and_populates_fields():
    candidate = normalize_input_candidate(
        {
            "company_name": "Acme Health",
            "company_website": "https://acmehealth.example",
            "source_url": "https://acmehealth.example/careers/1",
            "job_title": "Medical Biller",
        }
    )

    fetched_urls = []

    def fake_search(query, max_results=5, pause_seconds=0.0):
        return [
            {
                "query": query,
                "title": "Acme Health Profile",
                "url": "https://www.glassdoor.com/Overview/Acme",
                "snippet": "Acme Health has 80 employees and raised Series A in 2026. Growing team.",
            },
            {
                "query": query,
                "title": "Acme About",
                "url": "https://acmehealth.example/about",
                "snippet": "Scaling healthcare billing operations.",
            },
        ]

    def fake_fetch(url):
        fetched_urls.append(url)
        return {
            "url": url,
            "emails": "hello@acmehealth.example",
            "phones": "",
            "linkedin": "https://linkedin.com/company/acmehealth",
            "instagram": "",
            "text_excerpt": "About Acme Health: 80 employees helping clinics scale.",
        }

    enriched = enrich_candidate(
        candidate,
        enabled=True,
        search_fn=fake_search,
        page_fetcher=fake_fetch,
        max_pages=2,
        now=datetime(2026, 12, 3),
    )

    # Blocked glassdoor URL must NOT be fetched; public company pages can be fetched
    assert "https://www.glassdoor.com/Overview/Acme" not in fetched_urls
    assert "https://acmehealth.example" in fetched_urls
    assert enriched["employee_count_verified"] == "80"
    assert enriched["employee_count_int"] == 80
    assert enriched["latest_funding_stage"] == "Series A"
    assert enriched["email"] == "hello@acmehealth.example"
    assert "Growing team" in enriched["reviews_summary"]
