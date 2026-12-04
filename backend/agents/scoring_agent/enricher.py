"""Public-web enrichment for V7 Scoring Agent (company size, funding, scaling/reviews)."""

from __future__ import annotations

import logging
import re
from datetime import datetime
from typing import Any, Callable
from urllib.parse import urlparse

from agents.scoring_agent.config import (
    IST_TIMEZONE,
    SCORING_ENRICH_ENABLED,
    SCORING_ENRICH_MAX_PAGES_PER_LEAD,
    SCORING_ENRICH_MAX_QUERIES_PER_LEAD,
    SCORING_ENRICH_PAUSE_SECONDS,
)
from agents.serach_agent.page_fetcher import (
    fetch_public_page_raw,
    is_blocked_domain,
    is_marketplace_domain,
    is_private_or_local_url,
)
from agents.serach_agent.search_tool import search_raw_hits

logger = logging.getLogger(__name__)

# Matches "50-200 employees", "1,001-5,000 employees", "company size: 51-200", "120+ staff", "headcount of 150"
_EMP_RANGE_RE = re.compile(
    r"(?:\b(\d{1,3}(?:,\d{3})*)\s*(?:-|to|–)\s*(\d{1,3}(?:,\d{3})*)\s*"
    r"(?:employees|staff|team members|people)\b"
    r"|\bcompany\s+size[:\s]+(\d{1,3}(?:,\d{3})*)\s*(?:-|to|–)\s*(\d{1,3}(?:,\d{3})*))",
    flags=re.IGNORECASE,
)
_EMP_SINGLE_RE = re.compile(
    r"(?:\b(\d{1,3}(?:,\d{3})*)\+?\s*(?:employees|staff|team members)\b"
    r"|\b(?:team of|headcount of|headcount[:\s]+|company\s+size[:\s]+|over)\s+(\d{1,3}(?:,\d{3})*)\+?(?:\s+(?:employees|staff|people))?)",
    flags=re.IGNORECASE,
)

# Funding stage and year patterns
_FUNDING_STAGE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("Series C+", re.compile(r"\bseries\s+[c-g]\b", re.IGNORECASE)),
    ("Series B", re.compile(r"\bseries\s+b\b", re.IGNORECASE)),
    ("Series A", re.compile(r"\bseries\s+a\b", re.IGNORECASE)),
    ("Seed", re.compile(r"\b(?:pre-?seed|seed\s+(?:round|funding|stage)|raised\s+seed)\b", re.IGNORECASE)),
    ("Private Equity / Growth", re.compile(r"\b(?:private equity|growth equity|venture round)\b", re.IGNORECASE)),
    ("Bootstrapped", re.compile(r"\bbootstrapped\b", re.IGNORECASE)),
)
_FUNDING_YEAR_RE = re.compile(
    r"(?:raised|funding|series\s+[a-g]|seed|closed|announced)[^.\n]{0,60}\b(20\d{2})\b",
    flags=re.IGNORECASE,
)

_SCALING_SIGNAL_TERMS = (
    "growing",
    "growth",
    "scaling",
    "fast-paced",
    "understaffed",
    "burnout",
    "workload",
    "expanding",
    "funded",
    "raised",
    "series a",
    "series b",
    "seed",
    "review",
    "culture",
    "work-life",
    "hiring",
    "backlog",
)


def _clean_int(num_text: str) -> int | None:
    """Parse comma-formatted integer text like '1,200' -> 1200."""
    try:
        return int(num_text.replace(",", "").strip())
    except (ValueError, TypeError):
        return None


def extract_employee_count(text: str) -> tuple[str, int | None]:
    """Extract an employee count label and conservative upper-bound integer from text."""
    if not text:
        return "", None

    range_match = _EMP_RANGE_RE.search(text)
    if range_match:
        low_raw = range_match.group(1) or range_match.group(3)
        high_raw = range_match.group(2) or range_match.group(4)
        high_val = _clean_int(high_raw or "")
        return f"{low_raw}-{high_raw}", high_val

    single_match = _EMP_SINGLE_RE.search(text)
    if single_match:
        raw_num = single_match.group(1) or single_match.group(2)
        val = _clean_int(raw_num or "")
        return (raw_num or ""), val

    return "", None


def extract_funding_info(
    text: str,
    now: datetime | None = None,
) -> tuple[str, str, int | None]:
    """Extract funding stage, approximate year/date, and recency in months."""
    if not text:
        return "", "", None

    stage = ""
    for label, pattern in _FUNDING_STAGE_PATTERNS:
        if pattern.search(text):
            stage = label
            break

    year_match = _FUNDING_YEAR_RE.search(text)
    date_str = year_match.group(1) if year_match else ""

    recency_months: int | None = None
    if date_str:
        ref_now = now or datetime.now(IST_TIMEZONE)
        try:
            year = int(date_str)
            # Approximate mid-year if only year is known; clamp at 0
            recency_months = max(0, (ref_now.year - year) * 12 + (ref_now.month - 6))
        except ValueError:
            recency_months = None

    return stage, date_str, recency_months


def extract_review_or_scaling_summary(snippets: list[str], max_chars: int = 800) -> str:
    """Build a compact summary of public review, culture, and scaling snippets."""
    relevant: list[str] = []
    for raw in snippets:
        cleaned = re.sub(r"\s+", " ", raw or "").strip()
        if not cleaned:
            continue
        lowered = cleaned.lower()
        if any(term in lowered for term in _SCALING_SIGNAL_TERMS):
            if cleaned not in relevant:
                relevant.append(cleaned)

    if not relevant:
        # Fall back to non-empty snippets if none matched explicit terms
        relevant = [re.sub(r"\s+", " ", s).strip() for s in snippets if (s or "").strip()]

    joined = " | ".join(relevant)
    return joined[:max_chars].strip()


def build_enrichment_queries(candidate: dict[str, Any]) -> list[str]:
    """Build 1-2 targeted public search queries to verify size, funding, and scaling signals."""
    name = (candidate.get("company_name") or "").strip()
    website = (candidate.get("company_website") or "").strip()
    domain = urlparse(website).hostname or "" if website else ""
    if domain.startswith("www."):
        domain = domain[4:]

    target = f'"{name}"' if name else (domain or "")
    if not target:
        return []

    queries = [
        f'{target} (employees OR headcount OR funding OR "Series A" OR "Series B" OR Crunchbase)',
        f'{target} (reviews OR Glassdoor OR "growing team" OR "fast growing" OR hiring)',
    ]
    return queries[:SCORING_ENRICH_MAX_QUERIES_PER_LEAD]


def enrich_candidate(
    candidate: dict[str, Any],
    enabled: bool = SCORING_ENRICH_ENABLED,
    search_fn: Callable[..., list[dict[str, str]]] = search_raw_hits,
    page_fetcher: Callable[[str], dict[str, Any]] = fetch_public_page_raw,
    max_pages: int = SCORING_ENRICH_MAX_PAGES_PER_LEAD,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Enrich a normalized candidate with public-web size, funding, and scaling evidence."""
    enriched = dict(candidate)
    if not enabled:
        enriched["enrichment_notes"] = enriched.get("enrichment_notes") or "Enrichment skipped."
        return enriched

    snippets: list[str] = []
    sources: list[str] = list(enriched.get("enrichment_sources") or [])
    notes: list[str] = []
    pages_fetched = 0

    # Include existing text evidence from Search Agent first
    for existing_text in (
        enriched.get("company_description", ""),
        enriched.get("job_description", ""),
        enriched.get("page_excerpt", ""),
    ):
        if existing_text:
            snippets.append(existing_text)

    # 1. Optionally fetch company_website if it is public, unblocked, and not already source_url
    website = (enriched.get("company_website") or "").strip()
    source_url = (enriched.get("source_url") or "").strip()
    if (
        website
        and website != source_url
        and pages_fetched < max_pages
        and not is_blocked_domain(website)
        and not is_marketplace_domain(website)
        and not is_private_or_local_url(website)
    ):
        page_info = page_fetcher(website)
        pages_fetched += 1
        if "error" not in page_info and page_info.get("text_excerpt"):
            snippets.append(page_info["text_excerpt"])
            sources.append(website)
            # Fill missing contact details if found on public homepage
            for field, info_key in (
                ("email", "emails"),
                ("phone", "phones"),
                ("linkedin", "linkedin"),
                ("instagram", "instagram"),
            ):
                if not enriched.get(field) and page_info.get(info_key):
                    enriched[field] = page_info[info_key]
        elif page_info.get("error"):
            notes.append(f"website_fetch: {page_info['error']}")

    # 2. Run public search queries for firmographics, funding, and review snippets
    queries = build_enrichment_queries(enriched)
    for idx, query in enumerate(queries):
        delay = SCORING_ENRICH_PAUSE_SECONDS if idx > 0 else 0.0
        hits = search_fn(query, max_results=5, pause_seconds=delay)
        for hit in hits:
            hit_url = (hit.get("url") or "").strip()
            hit_title = (hit.get("title") or "").strip()
            hit_snippet = (hit.get("snippet") or "").strip()
            combined_hit = f"{hit_title} — {hit_snippet}".strip(" —")
            if combined_hit:
                snippets.append(combined_hit)
            if hit_url and hit_url not in sources:
                sources.append(hit_url)

            # Fetch non-blocked public company/news pages up to max_pages
            if (
                hit_url
                and pages_fetched < max_pages
                and not is_blocked_domain(hit_url)
                and not is_marketplace_domain(hit_url)
                and not is_private_or_local_url(hit_url)
                and hit_url != source_url
                and hit_url != website
            ):
                page_info = page_fetcher(hit_url)
                pages_fetched += 1
                if "error" not in page_info and page_info.get("text_excerpt"):
                    snippets.append(page_info["text_excerpt"][:1200])

    full_corpus = "\n".join(snippets)

    # Extract employee count if not already populated
    emp_label, emp_int = extract_employee_count(
        f"{enriched.get('employee_count_verified', '')} {full_corpus}"
    )
    if not enriched.get("employee_count_verified") and emp_label:
        enriched["employee_count_verified"] = emp_label
    if not enriched.get("employee_count_estimate") and emp_label:
        enriched["employee_count_estimate"] = emp_label
    if enriched.get("employee_count_int") is None and emp_int is not None:
        enriched["employee_count_int"] = emp_int

    # Extract funding info if not already populated
    stage, fund_date, recency = extract_funding_info(full_corpus, now=now)
    if not enriched.get("latest_funding_stage") and stage:
        enriched["latest_funding_stage"] = stage
    if not enriched.get("latest_funding_round_date") and fund_date:
        enriched["latest_funding_round_date"] = fund_date
    if enriched.get("funding_recency_months") is None and recency is not None:
        enriched["funding_recency_months"] = recency

    if not enriched.get("reviews_summary"):
        enriched["reviews_summary"] = extract_review_or_scaling_summary(snippets)

    enriched["enrichment_sources"] = sources[:6]
    if not notes:
        notes.append(f"queries={len(queries)}, pages_fetched={pages_fetched}")
    enriched["enrichment_notes"] = "; ".join(notes)
    return enriched
