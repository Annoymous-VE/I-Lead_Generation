"""Deterministic V7 eligibility gates, rule-based dimensions (D2/D4/D6/D7), and tiers."""

from __future__ import annotations

import re
from typing import Any

from agents.scoring_agent.config import (
    AGENCY_KEYWORDS,
    REJECT_ON_ZERO_D4,
    SCORING_MAX_EMPLOYEE_LIMIT,
    TARGET_COUNTRY_ALIASES,
    TIER_THRESHOLDS,
)
from agents.scoring_agent.enricher import extract_employee_count
from agents.scoring_agent.schema import clamp_score
from agents.serach_agent.page_fetcher import is_marketplace_domain

_MULTI_ROLE_PHRASES = (
    "multiple openings",
    "multiple positions",
    "multiple roles",
    "growing team",
    "several openings",
    "various roles",
)

_URGENCY_OR_REPOST_PHRASES = (
    "reposted",
    "still hiring",
    "urgently hiring",
    "immediate start",
    "urgent hire",
)

_EMPTY_VALUES = {"", "unknown", "none", "null", "n/a", "na", "not_found", "-"}


def _has_real_value(value: Any) -> bool:
    """Return True if value is populated and not a placeholder like 'Unknown' or 'N/A'."""
    cleaned = str(value or "").strip().lower()
    return cleaned not in _EMPTY_VALUES


def is_target_market(country: str) -> bool:
    """Return True if country is empty (unknown) or matches US/UK/Canada/Australia/Europe."""
    cleaned = (country or "").strip().lower()
    if not cleaned:
        return True

    # Split multi-region strings like "Remote (US / UK)" into individual tokens
    tokens = [part.strip() for part in re.split(r"[,;/()|]+", cleaned) if part.strip()]
    for token in tokens:
        if token in TARGET_COUNTRY_ALIASES:
            return True
    # Also check whole-word matches inside phrases like "United States of America"
    for alias in TARGET_COUNTRY_ALIASES:
        if re.search(rf"(?<![a-z]){re.escape(alias)}(?![a-z])", cleaned):
            return True
    return False


def parse_employee_int(candidate: dict[str, Any]) -> int | None:
    """Extract an integer employee count (upper bound for ranges) from candidate fields."""
    existing = candidate.get("employee_count_int")
    if isinstance(existing, int) and existing >= 0:
        return existing

    raw_label = str(
        candidate.get("employee_count_verified")
        or candidate.get("employee_count_estimate")
        or ""
    ).strip()
    if not raw_label:
        return None

    # First try structured extractor (handles "50-200 employees")
    _, parsed = extract_employee_count(f"{raw_label} employees")
    if parsed is not None:
        return parsed

    # Fallback: parse bare ranges like "50-200" or numbers like "1,200+"
    nums = [int(n.replace(",", "")) for n in re.findall(r"\d{1,3}(?:,\d{3})*|\d+", raw_label)]
    return max(nums) if nums else None


def has_agency_keyword(candidate: dict[str, Any]) -> bool:
    """Return True if company name, sector, or description indicates staffing/BPO/agency."""
    text = " ".join(
        [
            str(candidate.get("company_name") or ""),
            str(candidate.get("sector") or ""),
            str(candidate.get("company_description") or ""),
        ]
    ).lower()
    if not text.strip():
        return False

    for keyword in AGENCY_KEYWORDS:
        if re.search(rf"(?<![a-z]){re.escape(keyword)}(?![a-z])", text):
            return True
    return False


def evaluate_eligibility_gates(
    candidate: dict[str, Any],
    llm_scores: dict[str, Any] | None = None,
    max_employee_limit: int = SCORING_MAX_EMPLOYEE_LIMIT,
) -> list[str]:
    """Evaluate V7 hard eligibility gates and return human-readable failure reasons."""
    failures: list[str] = []

    source_url = str(candidate.get("source_url") or "")
    company_website = str(candidate.get("company_website") or "")
    if (source_url and is_marketplace_domain(source_url)) or (
        company_website and is_marketplace_domain(company_website)
    ):
        failures.append("Freelancer marketplace domain")

    llm_flagged_agency = bool((llm_scores or {}).get("is_agency_or_marketplace"))
    if has_agency_keyword(candidate) or llm_flagged_agency:
        failures.append("Staffing, recruiting, BPO, or agency firm")

    country = str(candidate.get("country") or "")
    if not is_target_market(country):
        failures.append(f"Non-target market ({country})")

    emp_int = parse_employee_int(candidate)
    if emp_int is not None and emp_int > max_employee_limit:
        failures.append(f"Enterprise size ({emp_int} > {max_employee_limit} employees)")

    has_job_evidence = any(
        [
            bool(str(candidate.get("job_title") or "").strip()),
            bool(str(candidate.get("job_description") or "").strip()),
            bool(str(candidate.get("page_excerpt") or "").strip()),
        ]
    )
    if not has_job_evidence:
        failures.append("Ghost or empty job listing")

    return failures


def score_d2_hiring_intent(candidate: dict[str, Any]) -> int:
    """Score D2 Hiring Intent (0-3) from open roles, repeatability, and hiring signals."""
    # Preserve explicit legacy Repeatability if provided
    repeatability = candidate.get("repeatability")
    if repeatability is not None:
        return clamp_score(repeatability, 0, 3)

    open_roles = candidate.get("open_roles_count")
    if isinstance(open_roles, int):
        if open_roles >= 3:
            return 3
        if open_roles == 2:
            return 2

    signals = [str(s).lower() for s in (candidate.get("hiring_signals") or [])]
    combined_text = " ".join(
        signals
        + [
            str(candidate.get("job_title") or "").lower(),
            str(candidate.get("job_description") or "").lower(),
        ]
    )

    if any(phrase in combined_text for phrase in _MULTI_ROLE_PHRASES):
        return 3

    is_reposted = bool(candidate.get("is_reposted"))
    if is_reposted or any(phrase in combined_text for phrase in _URGENCY_OR_REPOST_PHRASES):
        return 2

    # A live job post or career opening with unknown/0 open_roles_count still shows 1 active signal
    has_active_role = any(
        [
            isinstance(open_roles, int) and open_roles == 1,
            bool(str(candidate.get("job_title") or "").strip()),
            bool(str(candidate.get("job_description") or "").strip()),
            bool(signals),
        ]
    )
    return 1 if has_active_role else 0


def score_d4_remote_readiness(candidate: dict[str, Any]) -> int:
    """Score D4 Remote Readiness (0-2): 2=remote, 1=hybrid, 0=onsite/unknown."""
    work_type = str(candidate.get("work_type") or "").strip().lower()
    if "remote" in work_type:
        return 2
    if "hybrid" in work_type:
        return 1
    return 0


def score_d6_repost_bonus(d2: int, is_reposted: bool = False) -> int:
    """Score D6 Repost / Repeat Bonus (0-2), matching max(0, d2 - 1) plus repost bump."""
    base = max(0, d2 - 1)
    if is_reposted and base == 0 and d2 >= 1:
        base = 1
    return min(2, base)


def score_d7_enrichment_confidence(candidate: dict[str, Any]) -> int:
    """Score D7 Enrichment Confidence (0-2) from 3 verified public signals."""
    has_emp = _has_real_value(candidate.get("employee_count_verified")) or _has_real_value(
        candidate.get("employee_count_estimate")
    )
    has_funding = _has_real_value(candidate.get("latest_funding_stage"))
    has_reviews = _has_real_value(candidate.get("reviews_summary"))

    count = sum([has_emp, has_funding, has_reviews])
    if count == 3:
        return 2
    if count == 2:
        return 1
    return 0


def get_decision(total_score: int) -> tuple[str, str]:
    """Map V7 17-point total score to (decision, priority)."""
    if total_score >= TIER_THRESHOLDS["HIGH_MIN"]:
        return "KEEP", "HIGH"
    if total_score >= TIER_THRESHOLDS["MEDIUM_MIN"]:
        return "KEEP", "MEDIUM"
    if total_score >= TIER_THRESHOLDS["HOLD_MIN"]:
        return "HOLD", "MONITOR"
    return "REJECT", "-"


def combine_lead_score(
    candidate: dict[str, Any],
    llm_scores: dict[str, Any],
    scored_at: str = "",
    reject_on_zero_d4: bool = REJECT_ON_ZERO_D4,
) -> dict[str, Any]:
    """Combine LLM scores (D1/D3/D5) and deterministic rules (D2/D4/D6/D7) into V7 output."""
    merged = dict(candidate)

    # Merge optional firmographics discovered by the LLM if enricher didn't already find them
    if not _has_real_value(merged.get("employee_count_verified")) and _has_real_value(
        llm_scores.get("detected_employee_count")
    ):
        merged["employee_count_verified"] = llm_scores["detected_employee_count"]
        if not _has_real_value(merged.get("employee_count_estimate")):
            merged["employee_count_estimate"] = llm_scores["detected_employee_count"]
    if not _has_real_value(merged.get("latest_funding_stage")) and _has_real_value(
        llm_scores.get("detected_funding_stage")
    ):
        merged["latest_funding_stage"] = llm_scores["detected_funding_stage"]
    if (
        merged.get("funding_recency_months") is None
        and llm_scores.get("detected_funding_recency_months") is not None
    ):
        merged["funding_recency_months"] = llm_scores["detected_funding_recency_months"]

    gate_failures = evaluate_eligibility_gates(merged, llm_scores=llm_scores)

    d1 = clamp_score(llm_scores.get("D1", 0), 0, 3)
    d2 = score_d2_hiring_intent(merged)
    d3 = clamp_score(llm_scores.get("D3", 0), 0, 2)
    d4 = score_d4_remote_readiness(merged)
    d5 = clamp_score(llm_scores.get("D5", 0), 0, 3)
    d6 = score_d6_repost_bonus(d2, is_reposted=bool(merged.get("is_reposted")))
    d7 = score_d7_enrichment_confidence(merged)

    total_score = d1 + d2 + d3 + d4 + d5 + d6 + d7
    llm_reason = str(llm_scores.get("Reason") or "").strip()

    critical = {
        "Execution Signal": d1,
        "Hiring Intent": d2,
        "Company Fit": d3,
        "Buying Trigger": d5,
    }
    zero_dims = [name for name, val in critical.items() if val == 0]
    if reject_on_zero_d4 and d4 == 0:
        zero_dims.append("Remote Readiness")

    if gate_failures or zero_dims:
        decision, priority = "REJECT", "-"
        reject_parts: list[str] = []
        if gate_failures:
            reject_parts.append(f"Gate failed ({'; '.join(gate_failures)})")
        if zero_dims:
            reject_parts.append(f"{', '.join(zero_dims)} is 0")
        prefix = f"REJECTED: {'; '.join(reject_parts)}."
        reason = f"{prefix} {llm_reason}".strip()
    else:
        decision, priority = get_decision(total_score)
        reason = llm_reason

    # Drop internal-only helper key before output
    merged.pop("repeatability", None)

    merged.update(
        {
            "d1_execution_signal": d1,
            "d2_hiring_intent": d2,
            "d3_company_fit": d3,
            "d4_remote_readiness": d4,
            "d5_buying_trigger": d5,
            "d6_repost_bonus": d6,
            "d7_enrichment_confidence": d7,
            "dimension_scores": {
                "Execution Signal": d1,
                "Hiring Intent": d2,
                "Company Fit": d3,
                "Remote Readiness": d4,
                "Buying Trigger": d5,
                "Repost Bonus": d6,
                "Enrichment Confidence": d7,
            },
            "total_score": total_score,
            "decision": decision,
            "priority": priority,
            "gate_failures": gate_failures,
            "reason": reason,
            "scored_at": scored_at,
        }
    )
    return merged
