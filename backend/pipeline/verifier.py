"""Deterministic lead verification layer before Outreach drafting."""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable

from agents.serach_agent.page_fetcher import (
    _is_valid_public_email,
    fetch_public_page_raw,
    is_blocked_domain,
    is_private_or_local_url,
)
from pipeline.config import PIPELINE_HTTP_CONCURRENCY
from pipeline.http_pool import extract_domain

_EXPIRED_JOB_PHRASES = (
    "this job is no longer available",
    "this position has been filled",
    "job has expired",
    "no longer accepting applications",
    "this role has been closed",
    "posting has expired",
)


def _significant_tokens(text: str) -> list[str]:
    """Extract lowercase alphanumeric tokens of length >= 3 for grounding checks."""
    return [tok for tok in re.findall(r"[a-z0-9]{3,}", (text or "").lower()) if tok not in {"inc", "llc", "ltd", "the", "and", "for"}]


def _is_evidence_grounded(lead: dict[str, Any], fetched_text: str = "") -> bool:
    """Return True if company name/domain or job title tokens appear in collected evidence."""
    corpus = " ".join(
        [
            str(lead.get("page_excerpt") or ""),
            str(lead.get("job_description") or ""),
            str(lead.get("reviews_summary") or ""),
            str(fetched_text or ""),
        ]
    ).lower()

    if not corpus.strip():
        return False

    company_tokens = _significant_tokens(str(lead.get("company_name") or ""))
    domain = extract_domain(str(lead.get("company_website") or ""))
    if domain and domain.split(".")[0] in corpus:
        return True
    if any(tok in corpus for tok in company_tokens):
        return True

    title_tokens = _significant_tokens(str(lead.get("job_title") or ""))
    return any(tok in corpus for tok in title_tokens)


def _sanitize_contacts(lead: dict[str, Any]) -> dict[str, str]:
    """Filter invalid/noreply emails and normalize social links."""
    raw_emails = [e.strip() for e in str(lead.get("email") or "").split(",") if e.strip()]
    clean_emails = [e for e in raw_emails if _is_valid_public_email(e)]

    linkedin = str(lead.get("linkedin") or "").strip()
    if linkedin and "linkedin.com/" not in linkedin.lower():
        linkedin = ""

    instagram = str(lead.get("instagram") or "").strip()
    if instagram and "instagram.com/" not in instagram.lower():
        instagram = ""

    return {
        "email": ", ".join(clean_emails[:3]),
        "linkedin": linkedin,
        "instagram": instagram,
    }


def verify_lead(
    lead: dict[str, Any],
    page_fetcher: Callable[[str], dict[str, Any]] = fetch_public_page_raw,
) -> dict[str, Any]:
    """Verify source liveness, evidence grounding, and contact sanity for a scored lead."""
    verified = dict(lead)
    decision = str(verified.get("decision") or "").upper()

    # Fast-path: already rejected leads don't need live verification
    if decision == "REJECT":
        verified["verification_status"] = "SKIPPED_REJECT"
        verified["verification_checks"] = {"source_live": None, "grounded": None, "expired": False}
        return verified

    # Clean contact fields deterministically
    verified.update(_sanitize_contacts(verified))

    source_url = str(verified.get("source_url") or "").strip()
    source_live: bool | None = None
    expired = False
    fetched_text = ""

    if source_url and not is_blocked_domain(source_url) and not is_private_or_local_url(source_url):
        page_info = page_fetcher(source_url)
        if "error" in page_info:
            err_text = str(page_info["error"])
            if "HTTP 404" in err_text or "HTTP 410" in err_text:
                source_live = False
            else:
                source_live = None  # e.g., 403 bot wall — don't falsely mark dead
        else:
            source_live = True
            fetched_text = str(page_info.get("text_excerpt") or "")
            lowered_text = fetched_text.lower()
            if any(phrase in lowered_text for phrase in _EXPIRED_JOB_PHRASES):
                expired = True

    grounded = _is_evidence_grounded(verified, fetched_text=fetched_text)

    if source_live is False or expired:
        status = "UNVERIFIED"
        reason_note = "Expired job posting" if expired else "Dead source URL (404/410)"
        verified["decision"] = "REJECT"
        verified["priority"] = "-"
        failures = list(verified.get("gate_failures") or [])
        if reason_note not in failures:
            failures.append(reason_note)
        verified["gate_failures"] = failures
        verified["reason"] = f"REJECTED: {reason_note}. {verified.get('reason', '')}".strip()
    elif source_live is True and grounded:
        status = "VERIFIED"
    elif grounded:
        status = "PARTIAL"
    else:
        status = "UNVERIFIED"

    verified["verification_status"] = status
    verified["verification_checks"] = {
        "source_live": source_live,
        "grounded": grounded,
        "expired": expired,
    }
    return verified


def verify_scored_leads(
    leads: list[dict[str, Any]],
    page_fetcher: Callable[[str], dict[str, Any]] = fetch_public_page_raw,
    max_workers: int = PIPELINE_HTTP_CONCURRENCY,
) -> list[dict[str, Any]]:
    """Verify a list of scored leads concurrently, preserving input order."""
    if not leads:
        return []

    results: dict[int, dict[str, Any]] = {}
    workers = max(1, min(max_workers, len(leads)))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(verify_lead, lead, page_fetcher): idx
            for idx, lead in enumerate(leads)
        }
        for future in as_completed(futures):
            idx = futures[future]
            results[idx] = future.result()

    return [results[i] for i in range(len(leads))]
