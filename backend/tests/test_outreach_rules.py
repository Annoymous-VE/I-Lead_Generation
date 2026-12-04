"""Tests for Outreach Agent eligibility filtering, channel routing, and guardrails."""

from agents.outreach_agent.rules import (
    assemble_outreach_record,
    get_available_channels,
    is_outreach_eligible,
    sanitize_and_validate_draft,
    select_recommended_channel,
)


def test_is_outreach_eligible_filters_tiers():
    assert is_outreach_eligible({"company_name": "A", "job_title": "QA", "decision": "KEEP", "priority": "HIGH"}) == (True, "")
    assert is_outreach_eligible({"company_name": "B", "job_title": "QA", "decision": "KEEP", "priority": "MEDIUM"}) == (True, "")

    hold_lead = {"company_name": "C", "job_title": "QA", "decision": "HOLD", "priority": "MONITOR"}
    assert is_outreach_eligible(hold_lead)[0] is False
    assert is_outreach_eligible(hold_lead, include_hold=True) == (True, "")

    reject_lead = {"company_name": "D", "job_title": "QA", "decision": "REJECT", "priority": "-"}
    assert is_outreach_eligible(reject_lead)[0] is False
    assert is_outreach_eligible(reject_lead, include_hold=True)[0] is False


def test_channel_detection_and_priority():
    full_lead = {
        "email": "jobs@acme.example",
        "phone": "+1-555-0100",
        "linkedin": "https://linkedin.com/company/acme",
        "instagram": "https://instagram.com/acme",
        "company_website": "https://acme.example",
    }
    assert get_available_channels(full_lead) == ["email", "linkedin", "phone", "instagram"]
    assert select_recommended_channel(full_lead) == "email"

    social_only = {
        "email": "NOT_FOUND",
        "phone": "",
        "linkedin": "https://linkedin.com/company/acme",
        "instagram": "",
    }
    assert get_available_channels(social_only) == ["linkedin"]
    assert select_recommended_channel(social_only) == "linkedin"

    web_only = {"email": "", "phone": "", "linkedin": "", "instagram": "", "company_website": "https://acme.example"}
    assert get_available_channels(web_only) == []
    assert select_recommended_channel(web_only) == "website_contact_form"


def test_sanitize_and_validate_draft_enforces_url_and_cta_guardrails():
    lead = {
        "company_name": "Alpha SaaS",
        "job_title": "Customer Support Specialist",
        "email": "careers@alphasaas.example",
    }
    body_80_words = " ".join(["word"] * 78) + " https://www.virtualemployee.com https://evil-competitor.example/spam ?"
    draft = {
        "draft_subject": "Support specialist for [Company]",
        "draft_body": body_80_words,
        "dm_variant": "Check https://random-site.example for info?",
        "call_opener": "Hi Alpha SaaS team!",
        "quoted_signal": "Multiple openings",
        "notes": "",
    }

    sanitized, warnings = sanitize_and_validate_draft(draft, lead)
    assert "https://www.virtualemployee.com" in sanitized["draft_body"]
    assert "evil-competitor.example" not in sanitized["draft_body"]
    assert "random-site.example" not in sanitized["dm_variant"]
    assert any("Removed unapproved URL(s)" in w for w in warnings)
    assert any("template placeholder" in w for w in warnings)

    record = assemble_outreach_record(lead, sanitized, warnings=warnings, drafted_at="2026-12-03T15:10:00+05:30")
    assert record["approve"] == ""
    assert record["status"] == "PENDING_HUMAN_APPROVAL"
    assert "Guardrails:" in record["notes"]
