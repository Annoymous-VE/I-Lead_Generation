"""Input/output schemas, scored lead normalization, and LLM outreach JSON parsing."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from agents.scoring_agent.schema import (
    SCORED_LEAD_FIELDS,
    _to_bool,
    _to_int_or_none,
    _to_list,
    _to_str,
)
from agents.serach_agent.schema import (
    _extract_json_substring,
    normalize_url,
    normalize_work_type,
    strip_thinking_blocks,
)

logger = logging.getLogger(__name__)

# Complete output schema for an outreach-ready lead (preserves all search + scoring fields)
OUTREACH_LEAD_FIELDS: list[str] = list(SCORED_LEAD_FIELDS) + [
    "recommended_channel",
    "available_channels",
    "draft_subject",
    "draft_body",
    "dm_variant",
    "call_opener",
    "quoted_signal",
    "draft_word_count",
    "approve",
    "status",
    "notes",
    "drafted_at",
]

# Columns matching V7 IT Setup Guide Section 9 for Google Sheet / CSV import
REVIEW_SHEET_COLUMNS: list[str] = [
    "date",
    "tier",
    "score",
    "d1_execution_signal",
    "d2_hiring_intent",
    "d3_company_fit",
    "d4_remote_readiness",
    "d5_buying_trigger",
    "d6_repost_bonus",
    "d7_enrichment_confidence",
    "name",
    "country",
    "need",
    "signal",
    "source_url",
    "email",
    "phone",
    "linkedin",
    "instagram",
    "channel",
    "draft_subject",
    "draft_body",
    "approve",
    "status",
    "notes",
]


def normalize_scored_lead(raw: dict[str, Any]) -> dict[str, Any]:
    """Normalize a scored lead record from scoring_agent without losing scoring fields."""
    dim_scores = raw.get("dimension_scores")
    if not isinstance(dim_scores, dict):
        dim_scores = {
            "Execution Signal": _to_int_or_none(raw.get("d1_execution_signal")) or 0,
            "Hiring Intent": _to_int_or_none(raw.get("d2_hiring_intent")) or 0,
            "Company Fit": _to_int_or_none(raw.get("d3_company_fit")) or 0,
            "Remote Readiness": _to_int_or_none(raw.get("d4_remote_readiness")) or 0,
            "Buying Trigger": _to_int_or_none(raw.get("d5_buying_trigger")) or 0,
            "Repost Bonus": _to_int_or_none(raw.get("d6_repost_bonus")) or 0,
            "Enrichment Confidence": _to_int_or_none(raw.get("d7_enrichment_confidence")) or 0,
        }

    return {
        # SearchCandidate fields
        "company_name": _to_str(raw.get("company_name") or raw.get("name")),
        "company_website": normalize_url(_to_str(raw.get("company_website"))),
        "country": _to_str(raw.get("country")),
        "sector": _to_str(raw.get("sector")),
        "company_description": _to_str(raw.get("company_description")),
        "employee_count_estimate": _to_str(raw.get("employee_count_estimate")),
        "job_title": _to_str(raw.get("job_title") or raw.get("need")),
        "job_description": _to_str(raw.get("job_description")),
        "work_type": normalize_work_type(raw.get("work_type")),
        "hiring_signals": _to_list(raw.get("hiring_signals") or raw.get("signal")),
        "open_roles_count": _to_int_or_none(raw.get("open_roles_count")),
        "is_reposted": _to_bool(raw.get("is_reposted")),
        "source_url": normalize_url(_to_str(raw.get("source_url"))),
        "email": _to_str(raw.get("email")),
        "phone": _to_str(raw.get("phone")),
        "linkedin": _to_str(raw.get("linkedin")),
        "instagram": _to_str(raw.get("instagram")),
        "page_excerpt": _to_str(raw.get("page_excerpt")),
        "query_used": _to_str(raw.get("query_used")),
        "fetched_at": _to_str(raw.get("fetched_at")),
        # Scoring enrichment + V7 score fields
        "employee_count_verified": _to_str(raw.get("employee_count_verified")),
        "employee_count_int": _to_int_or_none(raw.get("employee_count_int")),
        "latest_funding_stage": _to_str(raw.get("latest_funding_stage")),
        "latest_funding_round_date": _to_str(raw.get("latest_funding_round_date")),
        "funding_recency_months": _to_int_or_none(raw.get("funding_recency_months")),
        "reviews_summary": _to_str(raw.get("reviews_summary")),
        "enrichment_sources": _to_list(raw.get("enrichment_sources")),
        "enrichment_notes": _to_str(raw.get("enrichment_notes")),
        "d1_execution_signal": _to_int_or_none(raw.get("d1_execution_signal")) or 0,
        "d2_hiring_intent": _to_int_or_none(raw.get("d2_hiring_intent")) or 0,
        "d3_company_fit": _to_int_or_none(raw.get("d3_company_fit")) or 0,
        "d4_remote_readiness": _to_int_or_none(raw.get("d4_remote_readiness")) or 0,
        "d5_buying_trigger": _to_int_or_none(raw.get("d5_buying_trigger")) or 0,
        "d6_repost_bonus": _to_int_or_none(raw.get("d6_repost_bonus")) or 0,
        "d7_enrichment_confidence": _to_int_or_none(raw.get("d7_enrichment_confidence")) or 0,
        "dimension_scores": dim_scores,
        "total_score": _to_int_or_none(raw.get("total_score")) or 0,
        "decision": _to_str(raw.get("decision")).upper(),
        "priority": _to_str(raw.get("priority")).upper() or "-",
        "gate_failures": _to_list(raw.get("gate_failures")),
        "reason": _to_str(raw.get("reason")),
        "scored_at": _to_str(raw.get("scored_at")),
    }


def load_scored_leads_payload(input_path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Load scored leads JSON produced by scoring_agent (or a raw JSON list of leads)."""
    if not input_path.exists():
        raise FileNotFoundError(f"Scored leads file not found: {input_path}")

    raw_text = input_path.read_text(encoding="utf-8")
    data = json.loads(raw_text)

    if isinstance(data, dict):
        items = data.get("scored_leads")
        if not isinstance(items, list):
            raise ValueError(
                f"Expected 'scored_leads' list in {input_path}, got {type(items).__name__}"
            )
        metadata = {k: v for k, v in data.items() if k != "scored_leads"}
    elif isinstance(data, list):
        items = data
        metadata = {}
    else:
        raise ValueError(
            f"Expected JSON object or array in {input_path}, got {type(data).__name__}"
        )

    normalized = [normalize_scored_lead(item) for item in items if isinstance(item, dict)]
    return metadata, normalized


def parse_llm_outreach_response(raw_output: str) -> dict[str, Any]:
    """Parse raw LLM JSON output into structured outreach draft fields."""
    fallback = {
        "draft_subject": "",
        "draft_body": "",
        "dm_variant": "",
        "call_opener": "",
        "quoted_signal": "",
        "notes": "Unable to parse LLM outreach response.",
        "parse_error": True,
    }

    cleaned = strip_thinking_blocks(raw_output)
    if not cleaned:
        return fallback

    json_str = _extract_json_substring(cleaned)
    try:
        parsed = json.loads(json_str)
    except json.JSONDecodeError as exc:
        logger.warning("Failed to parse outreach LLM JSON: %s", exc)
        return fallback

    if isinstance(parsed, list) and parsed:
        parsed = parsed[0]
    if not isinstance(parsed, dict):
        logger.warning("Expected dict from outreach LLM, got %s", type(parsed).__name__)
        return fallback

    subject = _to_str(parsed.get("draft_subject") or parsed.get("subject"))
    body = _to_str(parsed.get("draft_body") or parsed.get("body") or parsed.get("message"))
    dm_variant = _to_str(parsed.get("dm_variant") or parsed.get("short_dm"))
    call_opener = _to_str(parsed.get("call_opener"))
    quoted_signal = _to_str(parsed.get("quoted_signal"))
    notes = _to_str(parsed.get("notes"))

    if not body:
        return fallback

    return {
        "draft_subject": subject,
        "draft_body": body,
        "dm_variant": dm_variant,
        "call_opener": call_opener,
        "quoted_signal": quoted_signal,
        "notes": notes,
        "parse_error": False,
    }
