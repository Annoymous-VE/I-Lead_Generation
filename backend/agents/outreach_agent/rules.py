"""Deterministic outreach eligibility, channel routing, signal extraction, and draft guardrails."""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import urlparse

from agents.outreach_agent.config import (
    CHANNEL_PRIORITY_ORDER,
    OUTREACH_ALLOWED_DOMAINS,
    OUTREACH_DEFAULT_STATUS,
    OUTREACH_ELIGIBLE_DECISIONS,
    OUTREACH_ELIGIBLE_PRIORITIES,
    OUTREACH_TARGET_WORD_MAX,
    OUTREACH_TARGET_WORD_MIN,
)

_EMPTY_MARKERS = {"", "none", "null", "n/a", "na", "unknown", "not_found", "-"}
_URL_RE = re.compile(r"https?://[^\s<>()\"']+", flags=re.IGNORECASE)
_EMAIL_RE = re.compile(r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}")
_PLACEHOLDER_RE = re.compile(r"(\{\{[^}]+\}\}|\[[A-Za-z][A-Za-z0-9 _/\-]{1,30}\])")


def _is_valid_contact(value: Any) -> bool:
    """Return True when a contact handle/address is genuinely populated."""
    cleaned = str(value or "").strip()
    return cleaned.lower() not in _EMPTY_MARKERS


def is_outreach_eligible(
    lead: dict[str, Any],
    include_hold: bool = False,
) -> tuple[bool, str]:
    """Check whether a scored lead qualifies for Message Drafter (KEEP HIGH/MEDIUM)."""
    company = str(lead.get("company_name") or "").strip()
    job_title = str(lead.get("job_title") or "").strip()
    if not company or not job_title:
        return False, "Missing company_name or job_title"

    decision = str(lead.get("decision") or "").strip().upper()
    priority = str(lead.get("priority") or "").strip().upper()

    if decision in OUTREACH_ELIGIBLE_DECISIONS and priority in OUTREACH_ELIGIBLE_PRIORITIES:
        return True, ""

    if include_hold and decision == "HOLD":
        return True, ""

    return False, f"Ineligible tier ({decision or 'UNKNOWN'}/{priority or '-'})"


def get_available_channels(lead: dict[str, Any]) -> list[str]:
    """Return all populated public contact channels in priority order."""
    available: list[str] = []
    for channel in CHANNEL_PRIORITY_ORDER:
        if _is_valid_contact(lead.get(channel)):
            available.append(channel)
    return available


def select_recommended_channel(lead: dict[str, Any]) -> str:
    """Choose the primary outreach channel based on verified public contact fields."""
    available = get_available_channels(lead)
    if available:
        return available[0]

    if _is_valid_contact(lead.get("company_website")) or _is_valid_contact(lead.get("source_url")):
        return "website_contact_form"
    return "manual_lookup"


def build_verified_signal_summary(lead: dict[str, Any]) -> str:
    """Build a concise summary of verified signals from search and scoring outputs."""
    parts: list[str] = []

    job_title = str(lead.get("job_title") or "").strip()
    work_type = str(lead.get("work_type") or "unknown").strip()
    if job_title:
        parts.append(f"Hiring for {job_title} ({work_type})")

    open_roles = lead.get("open_roles_count")
    if isinstance(open_roles, int) and open_roles > 1:
        parts.append(f"{open_roles} open roles")

    if lead.get("is_reposted"):
        parts.append("reposted/still-hiring signal")

    signals = [str(s).strip() for s in (lead.get("hiring_signals") or []) if str(s).strip()]
    if signals:
        parts.append(f"Signals: {', '.join(signals[:3])}")

    funding_stage = str(lead.get("latest_funding_stage") or "").strip()
    funding_date = str(lead.get("latest_funding_round_date") or "").strip()
    if funding_stage and funding_stage.lower() != "unknown":
        funding_text = f"Funding: {funding_stage}"
        if funding_date:
            funding_text += f" ({funding_date})"
        parts.append(funding_text)

    return " | ".join(parts) if parts else "Active public hiring post"


def _is_allowed_ve_url(url: str) -> bool:
    """Return True only if URL points to Virtual Employee's approved domain."""
    host = (urlparse(url).hostname or "").lower().rstrip(".")
    return any(host == dom or host.endswith(f".{dom}") for dom in OUTREACH_ALLOWED_DOMAINS)


def _strip_disallowed_urls(text: str) -> tuple[str, list[str]]:
    """Remove any URLs not belonging to OUTREACH_ALLOWED_DOMAINS and return removed URLs."""
    removed: list[str] = []

    def _replace(match: re.Match[str]) -> str:
        raw_url = match.group(0)
        trimmed = raw_url.rstrip(".,;:!?")
        if _is_allowed_ve_url(trimmed):
            return raw_url
        removed.append(trimmed)
        return ""

    cleaned = _URL_RE.sub(_replace, text)
    # Collapse extra spaces created by URL removal while preserving paragraph breaks
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()
    return cleaned, removed


def sanitize_and_validate_draft(
    draft: dict[str, Any],
    lead: dict[str, Any],
) -> tuple[dict[str, Any], list[str]]:
    """Enforce V7 draft guardrails: allowed links, no fabricated contacts, soft CTA, word count."""
    sanitized = dict(draft)
    warnings: list[str] = []

    body = str(sanitized.get("draft_body") or "").strip()
    dm = str(sanitized.get("dm_variant") or "").strip()
    subject = str(sanitized.get("draft_subject") or "").strip()
    call_opener = str(sanitized.get("call_opener") or "").strip()

    # 1. Strip any external URLs other than Virtual Employee's official website
    body, removed_body_urls = _strip_disallowed_urls(body)
    dm, removed_dm_urls = _strip_disallowed_urls(dm)
    all_removed = removed_body_urls + removed_dm_urls
    if all_removed:
        warnings.append(f"Removed unapproved URL(s): {', '.join(all_removed)}")

    # 2. Flag leftover template placeholders like [Name] or {{company}}
    placeholders = _PLACEHOLDER_RE.findall(f"{subject} {body} {dm} {call_opener}")
    if placeholders:
        warnings.append(f"Contains template placeholder(s): {', '.join(sorted(set(placeholders)))}")

    # 3. Flag email addresses injected into the body that were not in the lead record
    lead_email = str(lead.get("email") or "").lower()
    for found_email in _EMAIL_RE.findall(body):
        lowered = found_email.lower()
        if lowered != lead_email and not lowered.endswith("@virtualemployee.com"):
            warnings.append(f"Unverified email mentioned in draft: {found_email}")

    # 4. Word count and soft-question CTA checks
    word_count = len(body.split()) if body else 0
    if body:
        if word_count < OUTREACH_TARGET_WORD_MIN or word_count > OUTREACH_TARGET_WORD_MAX:
            warnings.append(
                f"Draft word count ({word_count}) outside target {OUTREACH_TARGET_WORD_MIN}-{OUTREACH_TARGET_WORD_MAX}"
            )
        if not body.rstrip().endswith("?"):
            warnings.append("Draft body does not end with a soft question (?)")

    sanitized["draft_subject"] = subject
    sanitized["draft_body"] = body
    sanitized["dm_variant"] = dm
    sanitized["call_opener"] = call_opener
    sanitized["draft_word_count"] = word_count
    return sanitized, warnings


def assemble_outreach_record(
    lead: dict[str, Any],
    draft: dict[str, Any],
    warnings: list[str] | None = None,
    drafted_at: str = "",
) -> dict[str, Any]:
    """Combine a scored lead with validated outreach draft fields and human approval gate."""
    record = dict(lead)
    available_channels = get_available_channels(lead)
    recommended_channel = select_recommended_channel(lead)

    parse_error = bool(draft.get("parse_error")) or not str(draft.get("draft_body") or "").strip()
    status = "DRAFT_FAILED" if parse_error else OUTREACH_DEFAULT_STATUS

    note_parts: list[str] = []
    if draft.get("notes"):
        note_parts.append(str(draft["notes"]).strip())
    if warnings:
        note_parts.append("Guardrails: " + "; ".join(warnings))
    if not available_channels:
        note_parts.append("No direct email/phone/social extracted; check company website or source_url")

    quoted_signal = str(draft.get("quoted_signal") or "").strip()
    if not quoted_signal:
        quoted_signal = build_verified_signal_summary(lead)

    record.update(
        {
            "recommended_channel": recommended_channel,
            "available_channels": available_channels,
            "draft_subject": str(draft.get("draft_subject") or "").strip(),
            "draft_body": str(draft.get("draft_body") or "").strip(),
            "dm_variant": str(draft.get("dm_variant") or "").strip(),
            "call_opener": str(draft.get("call_opener") or "").strip(),
            "quoted_signal": quoted_signal,
            "draft_word_count": int(draft.get("draft_word_count") or 0),
            # Human-in-the-loop gate: always blank approve until a sales executive signs off
            "approve": "",
            "status": status,
            "notes": " | ".join(note_parts),
            "drafted_at": drafted_at,
        }
    )
    return record
