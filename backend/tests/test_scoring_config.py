"""Tests for Scoring Agent V7 configuration and thresholds."""

from agents.scoring_agent.config import (
    AGENCY_KEYWORDS,
    LOGS_DIR,
    OUTPUT_DIR,
    PROJECT_ROOT,
    REJECT_ON_ZERO_D4,
    SCORING_MAX_EMPLOYEE_LIMIT,
    TARGET_MARKETS,
    TIER_THRESHOLDS,
    VE_EXECUTION_KEYWORDS,
)


def test_project_root_and_thresholds():
    assert PROJECT_ROOT.name == "backend"
    assert (PROJECT_ROOT / "pyproject.toml").exists()
    assert OUTPUT_DIR == PROJECT_ROOT / "output"
    assert LOGS_DIR == PROJECT_ROOT / "logs"
    assert TIER_THRESHOLDS["HIGH_MIN"] == 13
    assert TIER_THRESHOLDS["MEDIUM_MIN"] == 9
    assert TIER_THRESHOLDS["HOLD_MIN"] == 6


def test_v7_defaults_and_keywords():
    assert REJECT_ON_ZERO_D4 is False
    assert SCORING_MAX_EMPLOYEE_LIMIT == 500
    assert "US" in TARGET_MARKETS
    assert "Customer Support" in VE_EXECUTION_KEYWORDS
    assert "staffing agency" in AGENCY_KEYWORDS
