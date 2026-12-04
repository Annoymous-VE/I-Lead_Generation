"""Tests for Scoring Agent end-to-end runner with mocked LLM and enricher."""

import json
from dataclasses import dataclass

from agents.scoring_agent.runner import run_scoring_pipeline


@dataclass(frozen=True)
class _FakeChoice:
    provider: str
    model_name: str
    llm: object


class _FakeCrew:
    def __init__(self, response_text: str):
        self._response_text = response_text

    def kickoff(self) -> str:
        return self._response_text


def test_run_scoring_pipeline_scores_and_persists_outputs(tmp_path):
    input_file = tmp_path / "latest_candidates.json"
    out_dir = tmp_path / "output"
    logs_dir = tmp_path / "logs"

    input_payload = {
        "run_at_ist": "2026-12-03T13:45:29+05:30",
        "candidates": [
            {
                "company_name": "Alpha SaaS",
                "company_website": "https://alphasaas.example",
                "country": "United States",
                "sector": "B2B SaaS",
                "company_description": "Cloud workflow platform for clinics.",
                "employee_count_estimate": "90",
                "job_title": "Customer Support Specialist",
                "job_description": "Remote support role with growing ticket volume.",
                "work_type": "remote",
                "hiring_signals": ["multiple openings"],
                "open_roles_count": 3,
                "is_reposted": True,
                "source_url": "https://alphasaas.example/jobs/1",
            },
            {
                "company_name": "Upwork Client",
                "country": "US",
                "job_title": "Web Developer",
                "source_url": "https://www.upwork.com/jobs/12345",
            },
        ],
    }
    input_file.write_text(json.dumps(input_payload), encoding="utf-8")

    def fake_enrich(candidate, enabled=True):
        copy = dict(candidate)
        if copy["company_name"] == "Alpha SaaS":
            copy["employee_count_verified"] = "90"
            copy["latest_funding_stage"] = "Series A"
            copy["reviews_summary"] = "Growing team, high workload"
        return copy

    def fake_crew_builder(candidate, llm):
        return _FakeCrew(
            json.dumps(
                {
                    "D1": 3,
                    "D3": 2,
                    "D5": 3,
                    "is_agency_or_marketplace": False,
                    "Reason": "High-fit SaaS SMB scaling support.",
                }
            )
        )

    llm_calls = []

    def fake_llm_runner(run_fn):
        choice = _FakeChoice(provider="gemini", model_name="gemini/test", llm=object())
        llm_calls.append(choice.provider)
        return run_fn(choice), choice

    result = run_scoring_pipeline(
        input_path=input_file,
        output_dir=out_dir,
        logs_dir=logs_dir,
        enrich=True,
        enrich_fn=fake_enrich,
        crew_builder=fake_crew_builder,
        llm_runner=fake_llm_runner,
    )

    # Marketplace lead was skipped via pre-gate, so LLM ran only once for Alpha SaaS
    assert llm_calls == ["gemini"]
    assert result["input_count"] == 2
    assert result["scored_count"] == 2
    assert result["keep_high_count"] == 1
    assert result["reject_count"] == 1

    leads = result["scored_leads"]
    assert leads[0]["company_name"] == "Alpha SaaS"
    assert leads[0]["total_score"] == 17
    assert leads[0]["decision"] == "KEEP"
    assert leads[0]["priority"] == "HIGH"

    assert leads[1]["company_name"] == "Upwork Client"
    assert leads[1]["decision"] == "REJECT"

    assert (out_dir / "latest_scored_leads.json").exists()
    assert not list(out_dir.glob("*.log"))
    assert (logs_dir / "last_scoring_raw.txt").exists()
    assert list(logs_dir.glob("scoring_run_*.log"))
