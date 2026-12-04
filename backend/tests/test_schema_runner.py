"""Tests for SearchCandidate schema parsing and URL deduplication."""

from agents.serach_agent.runner import (
    filter_new_candidates,
    load_seen_urls,
    run_search_pipeline,
    save_seen_urls,
)
from agents.serach_agent.schema import CANDIDATE_FIELDS, normalize_work_type, parse_candidates


def test_parse_candidates_strips_think_block_and_normalizes_fields():
    raw = (
        "<think>Thinking about which leads match...</think>\n"
        "```json\n"
        "[\n"
        "  {\n"
        '    "company_name": "Acme Clinic",\n'
        '    "company_website": "https://acmeclinic.example",\n'
        '    "country": "US",\n'
        '    "job_title": "Medical Biller",\n'
        '    "work_type": "In-Office",\n'
        '    "hiring_signals": ["multiple openings"],\n'
        '    "is_reposted": true,\n'
        '    "source_url": "https://acmeclinic.example/jobs/1/"\n'
        "  },\n"
        "  {\n"
        '    "company_name": "Acme Duplicate",\n'
        '    "source_url": "https://acmeclinic.example/jobs/1"\n'
        "  }\n"
        "]\n"
        "```"
    )
    candidates = parse_candidates(raw, fetched_at="2026-12-03T12:00:00+05:30")
    assert len(candidates) == 1
    lead = candidates[0]
    assert set(lead.keys()) == set(CANDIDATE_FIELDS)
    assert lead["company_name"] == "Acme Clinic"
    assert lead["work_type"] == "onsite"
    assert lead["is_reposted"] is True
    assert lead["email"] == ""
    assert lead["source_url"] == "https://acmeclinic.example/jobs/1"


def test_parse_candidates_handles_empty_or_invalid_json():
    assert parse_candidates("") == []
    assert parse_candidates("<think>only reasoning</think>") == []
    assert parse_candidates("not valid json [{") == []


def test_normalize_work_type_variants():
    assert normalize_work_type("Remote (US)") == "remote"
    assert normalize_work_type("Hybrid") == "hybrid"
    assert normalize_work_type("On-site") == "onsite"
    assert normalize_work_type("") == "unknown"


def test_filter_new_candidates_deduplicates_against_seen_urls(tmp_path):
    seen_file = tmp_path / "seen_urls.txt"
    save_seen_urls(seen_file, {"https://acme.example/jobs/1"})
    loaded = load_seen_urls(seen_file)

    candidates = [
        {"company_name": "Acme", "source_url": "https://acme.example/jobs/1/"},
        {"company_name": "Beta", "source_url": "https://beta.example/jobs/2"},
    ]
    new_only, updated = filter_new_candidates(candidates, loaded)
    assert len(new_only) == 1
    assert new_only[0]["company_name"] == "Beta"
    assert "https://beta.example/jobs/2" in updated


def test_run_search_pipeline_writes_logs_to_logs_dir_only(tmp_path, monkeypatch):
    out_dir = tmp_path / "output"
    logs_dir = tmp_path / "logs"

    monkeypatch.setattr("agents.serach_agent.runner.run_daily_searches", lambda **_kwargs: [])
    monkeypatch.setattr("agents.serach_agent.runner.prefetch_hits", lambda hits, **_kwargs: [])

    payload = run_search_pipeline(weekday=0, output_dir=out_dir, logs_dir=logs_dir)
    assert payload["new_count"] == 0
    assert (out_dir / "latest_candidates.json").exists()
    assert not list(out_dir.glob("*.log"))
    assert (logs_dir / "last_search_raw.txt").exists()
    assert list(logs_dir.glob("search_run_*.log"))
