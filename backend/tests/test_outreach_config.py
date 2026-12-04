"""Tests for Outreach Agent configuration and V7 defaults."""

from agents.outreach_agent.config import (
    CHANNEL_PRIORITY_ORDER,
    LOGS_DIR,
    OUTREACH_ALLOWED_DOMAINS,
    OUTREACH_DEFAULT_STATUS,
    OUTREACH_ELIGIBLE_DECISIONS,
    OUTREACH_ELIGIBLE_PRIORITIES,
    OUTREACH_INPUT_FILE,
    OUTPUT_DIR,
    PROJECT_ROOT,
    VE_BRAND_NAME,
    VE_WEBSITE_URL,
)


def test_outreach_paths_and_defaults():
    assert PROJECT_ROOT.name == "backend"
    assert (PROJECT_ROOT / "pyproject.toml").exists()
    assert OUTPUT_DIR == PROJECT_ROOT / "output"
    assert LOGS_DIR == PROJECT_ROOT / "logs"
    assert OUTREACH_INPUT_FILE == OUTPUT_DIR / "latest_scored_leads.json"
    assert OUTREACH_ELIGIBLE_DECISIONS == ("KEEP",)
    assert OUTREACH_ELIGIBLE_PRIORITIES == ("HIGH", "MEDIUM")
    assert OUTREACH_DEFAULT_STATUS == "PENDING_HUMAN_APPROVAL"
    assert VE_BRAND_NAME == "Virtual Employee"
    assert "virtualemployee.com" in VE_WEBSITE_URL
    assert "virtualemployee.com" in OUTREACH_ALLOWED_DOMAINS
    assert CHANNEL_PRIORITY_ORDER == ("email", "linkedin", "phone", "instagram")
