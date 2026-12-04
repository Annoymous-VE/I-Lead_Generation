"""Input/output schemas, candidate normalization, and LLM score JSON parsing."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from agents.serach_agent.schema import (
    CANDIDATE_FIELDS,
    _extract_json_substring,
    normalize_url,
    normalize_work_type,
    strip_thinking_blocks,
)

logger = logging.getLogger(__name__)

# Complete output schema for a scored lead (preserves all search fields + V7 scoring)
SCORED_LEAD_FIELDS: list[str] = list(CANDIDATE_FIELDS) + [
    "employee_count_verified",
    "employee_count_int",
    "latest_funding_stage",
    "latest_funding_round_date",
    "funding_recency_months",
    "reviews_summary",
    "enrichment_sources",
    "enrichment_notes",
    "d1_execution_signal",
    "d2_hiring_intent",
    "d3_company_fit",
    "d4_remote_readiness",
    "d5_buying_trigger",
    "d6_repost_bonus",
    "d7_enrichment_confidence",
    "dimension_scores",
    "total_score",
    "decision",
    "priority",
    "gate_failures",
    "reason",
    "scored_at",
]


def _to_str(value: Any) -> str:
    """Convert optional values to stripped strings without inventing defaults."""
    if value is None:
        return ""
    return str(value).strip()


def _to_bool(value: Any) -> bool:
    """Convert booleans or common truthy strings to bool."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes"}
    return bool(value)


def _to_int_or_none(value: Any) -> int | None:
    """Convert numeric values to int, returning None when unavailable."""
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (ValueError, TypeError):
        return None


def _to_list(value: Any) -> list[str]:
    """Normalize list or comma-separated string values into clean string lists."""
    if isinstance(value, list):
        return [str(v).strip() for v in value if str(v).strip()]
    if isinstance(value, str) and value.strip():
        return [part.strip() for part in value.split(",") if part.strip()]
    return []


def clamp_score(value: Any, low: int, high: int) -> int:
    """Safely parse an integer score and clamp it within [low, high]."""
    try:
        parsed = int(float(value))
    except (ValueError, TypeError):
        return low
    return max(low, min(parsed, high))


def normalize_input_candidate(raw: dict[str, Any]) -> dict[str, Any]:
    """Normalize a candidate from serach_agent or legacy references/scoring.py format."""
    open_roles = _to_int_or_none(
        raw.get("open_roles_count")
        if raw.get("open_roles_count") is not None
        else raw.get("Repeatability")
    )
    employee_est = _to_str(
        raw.get("employee_count_estimate") or raw.get("companyEmployeeCount")
    )

    return {
        # Standard SearchCandidate fields
        "company_name": _to_str(raw.get("company_name") or raw.get("name")),
        "company_website": normalize_url(_to_str(raw.get("company_website"))),
        "country": _to_str(raw.get("country")),
        "sector": _to_str(raw.get("sector")),
        "company_description": _to_str(
            raw.get("company_description") or raw.get("companyDescription")
        ),
        "employee_count_estimate": employee_est,
        "job_title": _to_str(raw.get("job_title") or raw.get("jobTitle") or raw.get("need")),
        "job_description": _to_str(raw.get("job_description") or raw.get("jobDescription")),
        "work_type": normalize_work_type(raw.get("work_type") or raw.get("workType")),
        "hiring_signals": _to_list(raw.get("hiring_signals") or raw.get("signal")),
        "open_roles_count": open_roles,
        "is_reposted": _to_bool(raw.get("is_reposted")),
        "source_url": normalize_url(_to_str(raw.get("source_url"))),
        "email": _to_str(raw.get("email")),
        "phone": _to_str(raw.get("phone")),
        "linkedin": _to_str(raw.get("linkedin")),
        "instagram": _to_str(raw.get("instagram")),
        "page_excerpt": _to_str(raw.get("page_excerpt")),
        "query_used": _to_str(raw.get("query_used")),
        "fetched_at": _to_str(raw.get("fetched_at")),
        # Optional pre-populated enrichment fields (legacy or already enriched)
        "employee_count_verified": _to_str(raw.get("employee_count_verified") or employee_est),
        "employee_count_int": _to_int_or_none(raw.get("employee_count_int")),
        "latest_funding_stage": _to_str(raw.get("latest_funding_stage")),
        "latest_funding_round_date": _to_str(raw.get("latest_funding_round_date")),
        "funding_recency_months": _to_int_or_none(raw.get("funding_recency_months")),
        "reviews_summary": _to_str(raw.get("reviews_summary") or raw.get("Reviews")),
        "enrichment_sources": _to_list(raw.get("enrichment_sources")),
        "enrichment_notes": _to_str(raw.get("enrichment_notes")),
        "repeatability": _to_int_or_none(raw.get("Repeatability")),
    }


def load_candidates_payload(input_path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Load candidates JSON produced by serach_agent (or a raw JSON list of candidates)."""
    if not input_path.exists():
        raise FileNotFoundError(f"Input candidates file not found: {input_path}")

    raw_text = input_path.read_text(encoding="utf-8")
    data = json.loads(raw_text)

    if isinstance(data, dict):
        items = data.get("candidates")
        if not isinstance(items, list):
            raise ValueError(
                f"Expected 'candidates' list in {input_path}, got {type(items).__name__}"
            )
        metadata = {k: v for k, v in data.items() if k != "candidates"}
    elif isinstance(data, list):
        items = data
        metadata = {}
    else:
        raise ValueError(f"Expected JSON object or array in {input_path}, got {type(data).__name__}")

    normalized = [normalize_input_candidate(item) for item in items if isinstance(item, dict)]
    return metadata, normalized


def parse_llm_score_response(raw_output: str) -> dict[str, Any]:
    """Parse raw LLM JSON output for D1, D3, D5, agency flag, and reason."""
    fallback = {
        "D1": 0,
        "D3": 0,
        "D5": 0,
        "is_agency_or_marketplace": False,
        "detected_employee_count": "",
        "detected_funding_stage": "",
        "detected_funding_recency_months": None,
        "Reason": "Unable to parse LLM scoring response.",
    }

    cleaned = strip_thinking_blocks(raw_output)
    if not cleaned:
        return fallback

    json_str = _extract_json_substring(cleaned)
    try:
        parsed = json.loads(json_str)
    except json.JSONDecodeError as exc:
        logger.warning("Failed to parse scoring LLM JSON: %s", exc)
        return fallback

    if isinstance(parsed, list) and parsed:
        parsed = parsed[0]
    if not isinstance(parsed, dict):
        logger.warning("Expected dict from scoring LLM, got %s", type(parsed).__name__)
        return fallback

    return {
        "D1": clamp_score(parsed.get("D1", 0), 0, 3),
        "D3": clamp_score(parsed.get("D3", 0), 0, 2),
        "D5": clamp_score(parsed.get("D5", 0), 0, 3),
        "is_agency_or_marketplace": _to_bool(parsed.get("is_agency_or_marketplace", False)),
        "detected_employee_count": _to_str(parsed.get("detected_employee_count")),
        "detected_funding_stage": _to_str(parsed.get("detected_funding_stage")),
        "detected_funding_recency_months": _to_int_or_none(
            parsed.get("detected_funding_recency_months")
        ),
        "Reason": _to_str(parsed.get("Reason") or parsed.get("reason")) or "No reason provided.",
    }
