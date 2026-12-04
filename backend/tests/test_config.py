"""Tests for weekday query rotation and targeting configuration."""

from agents.serach_agent.config import (
    BLOCKED_SCRAPE_DOMAINS,
    LOGS_DIR,
    MARKETPLACE_DOMAINS,
    OUTPUT_DIR,
    PROJECT_ROOT,
    QUERY_ROTATION,
    TARGET_MARKETS,
    get_queries_for_weekday,
)


def test_query_rotation_has_six_queries_per_weekday():
    assert set(QUERY_ROTATION.keys()) == {0, 1, 2, 3, 4}
    for day, queries in QUERY_ROTATION.items():
        assert len(queries) == 6, f"Weekday {day} must have 6 queries"
        for q in queries:
            assert "-onsite" not in q.lower()


def test_weekend_falls_back_to_friday_queries():
    assert get_queries_for_weekday(0) == QUERY_ROTATION[0]
    assert get_queries_for_weekday(5) == QUERY_ROTATION[4]
    assert get_queries_for_weekday(6) == QUERY_ROTATION[4]


def test_target_markets_and_blocklists_present():
    assert "US" in TARGET_MARKETS
    assert "linkedin.com" in BLOCKED_SCRAPE_DOMAINS
    assert "upwork.com" in MARKETPLACE_DOMAINS


def test_project_root_points_to_backend():
    assert PROJECT_ROOT.name == "backend"
    assert (PROJECT_ROOT / "pyproject.toml").exists()
    assert OUTPUT_DIR == PROJECT_ROOT / "output"
    assert LOGS_DIR == PROJECT_ROOT / "logs"

