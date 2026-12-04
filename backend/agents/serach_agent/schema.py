"""Standardized SearchCandidate schema and Qwen/LLM JSON parser."""

from __future__ import annotations

import json
import logging
import re
from typing import Any

logger = logging.getLogger(__name__)

# Fields aligned with V7 eligibility gates and scoring dimensions (D1-D7)
CANDIDATE_FIELDS = [
    "company_name",
    "company_website",
    "country",
    "sector",
    "company_description",
    "employee_count_estimate",
    "job_title",
    "job_description",
    "work_type",
    "hiring_signals",
    "open_roles_count",
    "is_reposted",
    "source_url",
    "email",
    "phone",
    "linkedin",
    "instagram",
    "page_excerpt",
    "query_used",
    "fetched_at",
]

# Matches <think>...</think> reasoning blocks emitted by models such as Qwen3
_THINK_PATTERN = re.compile(r"<think>.*?</think>", flags=re.IGNORECASE | re.DOTALL)
# Matches ```json ... ``` or ``` ... ``` markdown code fences
_FENCE_PATTERN = re.compile(r"```(?:json)?\s*(.*?)```", flags=re.IGNORECASE | re.DOTALL)


def strip_thinking_blocks(text: str) -> str:
    """Remove <think>...</think> blocks from model output."""
    if not text:
        return ""
    return _THINK_PATTERN.sub("", text).strip()


def normalize_url(url: str) -> str:
    """Normalize a URL for consistent deduplication."""
    cleaned = (url or "").strip()
    if cleaned.endswith("/") and len(cleaned) > 8:
        cleaned = cleaned.rstrip("/")
    return cleaned


def normalize_work_type(value: Any) -> str:
    """Normalize work_type into 'remote', 'hybrid', 'onsite', or 'unknown'."""
    text = str(value or "").strip().lower()
    if not text:
        return "unknown"
    if any(k in text for k in ("remote", "wfh", "work from home", "telecommute")):
        return "remote"
    if "hybrid" in text:
        return "hybrid"
    if any(k in text for k in ("onsite", "on-site", "on site", "in-office", "in office", "wfo")):
        return "onsite"
    return "unknown"


def _to_str(value: Any) -> str:
    """Safely convert optional value to stripped string without fabricating defaults."""
    if value is None:
        return ""
    return str(value).strip()


def _to_bool(value: Any) -> bool:
    """Convert common truthy values to bool."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes"}
    return bool(value)


def _to_int_or_none(value: Any) -> int | None:
    """Convert numeric values to int, or return None if unavailable."""
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (ValueError, TypeError):
        return None


def _to_signal_list(value: Any) -> list[str]:
    """Normalize hiring_signals into a clean list of non-empty strings."""
    if isinstance(value, list):
        return [str(v).strip() for v in value if str(v).strip()]
    if isinstance(value, str) and value.strip():
        return [part.strip() for part in value.split(",") if part.strip()]
    return []


def normalize_candidate(raw: dict[str, Any], fetched_at: str = "") -> dict[str, Any]:
    """Normalize a candidate lead dictionary to match CANDIDATE_FIELDS."""
    return {
        "company_name": _to_str(raw.get("company_name") or raw.get("name")),
        "company_website": _to_str(raw.get("company_website")),
        "country": _to_str(raw.get("country")),
        "sector": _to_str(raw.get("sector")),
        "company_description": _to_str(raw.get("company_description")),
        "employee_count_estimate": _to_str(raw.get("employee_count_estimate")),
        "job_title": _to_str(raw.get("job_title") or raw.get("need")),
        "job_description": _to_str(raw.get("job_description")),
        "work_type": normalize_work_type(raw.get("work_type")),
        "hiring_signals": _to_signal_list(raw.get("hiring_signals") or raw.get("signal")),
        "open_roles_count": _to_int_or_none(raw.get("open_roles_count")),
        "is_reposted": _to_bool(raw.get("is_reposted")),
        "source_url": normalize_url(_to_str(raw.get("source_url"))),
        "email": _to_str(raw.get("email")),
        "phone": _to_str(raw.get("phone")),
        "linkedin": _to_str(raw.get("linkedin")),
        "instagram": _to_str(raw.get("instagram")),
        "page_excerpt": _to_str(raw.get("page_excerpt")),
        "query_used": _to_str(raw.get("query_used")),
        "fetched_at": _to_str(raw.get("fetched_at")) or fetched_at,
    }


def _extract_json_substring(text: str) -> str:
    """Extract the most likely JSON array/object substring from cleaned model text."""
    fence_match = _FENCE_PATTERN.search(text)
    if fence_match:
        return fence_match.group(1).strip()

    first_bracket = text.find("[")
    last_bracket = text.rfind("]")
    if first_bracket != -1 and last_bracket > first_bracket:
        return text[first_bracket : last_bracket + 1]

    first_brace = text.find("{")
    last_brace = text.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        return text[first_brace : last_brace + 1]

    return text


def parse_candidates(raw_output: str, fetched_at: str = "") -> list[dict[str, Any]]:
    """Parse raw LLM output into normalized, batch-deduplicated candidate dicts.

    Returns an empty list on empty or malformed output (never fabricates records).
    """
    cleaned = strip_thinking_blocks(raw_output)
    if not cleaned:
        return []

    candidate_json = _extract_json_substring(cleaned)
    try:
        parsed = json.loads(candidate_json)
    except json.JSONDecodeError as exc:
        logger.error("Failed to parse search agent JSON output: %s", exc)
        return []

    if isinstance(parsed, dict):
        # Handle {"candidates": [...]} or a single candidate object
        if isinstance(parsed.get("candidates"), list):
            items = parsed["candidates"]
        else:
            items = [parsed]
    elif isinstance(parsed, list):
        items = parsed
    else:
        logger.error("Expected JSON list or dict from search agent, got %s", type(parsed).__name__)
        return []

    seen_urls: set[str] = set()
    normalized: list[dict[str, Any]] = []

    for item in items:
        if not isinstance(item, dict):
            continue
        record = normalize_candidate(item, fetched_at=fetched_at)
        url = record["source_url"]
        if url:
            if url in seen_urls:
                continue
            seen_urls.add(url)
        normalized.append(record)

    return normalized
