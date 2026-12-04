"""Tests for Scoring Agent schema normalization and LLM JSON parsing."""

import json

from agents.scoring_agent.schema import (
    load_candidates_payload,
    normalize_input_candidate,
    parse_llm_score_response,
)


def test_normalize_serach_agent_and_legacy_formats():
    search_row = {
        "company_name": "Acme Health",
        "company_website": "https://acmehealth.example/",
        "country": "United States",
        "job_title": "Medical Biller",
        "work_type": "On-site",
        "hiring_signals": ["multiple openings"],
        "open_roles_count": 3,
        "is_reposted": True,
        "source_url": "https://acmehealth.example/jobs/1/",
    }
    norm = normalize_input_candidate(search_row)
    assert norm["company_name"] == "Acme Health"
    assert norm["company_website"] == "https://acmehealth.example"
    assert norm["work_type"] == "onsite"
    assert norm["open_roles_count"] == 3
    assert norm["source_url"] == "https://acmehealth.example/jobs/1"

    legacy_row = {
        "name": "Legacy SaaS",
        "jobTitle": "QA Engineer",
        "jobDescription": "Manual and automated testing",
        "companyEmployeeCount": "50-200",
        "companyDescription": "B2B SaaS platform",
        "workType": "Remote",
        "Repeatability": 2,
        "Reviews": "Fast growing team",
    }
    legacy_norm = normalize_input_candidate(legacy_row)
    assert legacy_norm["company_name"] == "Legacy SaaS"
    assert legacy_norm["job_title"] == "QA Engineer"
    assert legacy_norm["employee_count_estimate"] == "50-200"
    assert legacy_norm["work_type"] == "remote"
    assert legacy_norm["repeatability"] == 2
    assert legacy_norm["reviews_summary"] == "Fast growing team"


def test_load_candidates_payload_reads_envelope(tmp_path):
    payload_file = tmp_path / "latest_candidates.json"
    payload_file.write_text(
        json.dumps(
            {
                "run_at_ist": "2026-12-03T13:45:29+05:30",
                "candidates": [{"company_name": "Acme", "job_title": "Dev"}],
            }
        ),
        encoding="utf-8",
    )
    meta, candidates = load_candidates_payload(payload_file)
    assert meta["run_at_ist"] == "2026-12-03T13:45:29+05:30"
    assert len(candidates) == 1
    assert candidates[0]["company_name"] == "Acme"


def test_parse_llm_score_response_clamps_and_handles_think_blocks():
    raw = (
        "<think>Evaluating D1, D3, D5...</think>\n"
        "```json\n"
        '{"D1": 5, "D3": 2, "D5": -1, "is_agency_or_marketplace": false, '
        '"detected_employee_count": "80", "Reason": "Strong operational fit."}\n'
        "```"
    )
    parsed = parse_llm_score_response(raw)
    assert parsed["D1"] == 3  # clamped from 5
    assert parsed["D3"] == 2
    assert parsed["D5"] == 0  # clamped from -1
    assert parsed["is_agency_or_marketplace"] is False
    assert parsed["detected_employee_count"] == "80"
    assert parsed["Reason"] == "Strong operational fit."


def test_parse_llm_score_response_handles_malformed_output():
    parsed = parse_llm_score_response("not valid json")
    assert parsed["D1"] == 0
    assert parsed["D3"] == 0
    assert parsed["D5"] == 0
    assert "Unable to parse" in parsed["Reason"]
