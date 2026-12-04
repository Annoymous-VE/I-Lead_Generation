"""Tests for Outreach Agent end-to-end runner with mocked CrewAI LLM."""

import csv
import json
from dataclasses import dataclass

from agents.outreach_agent.runner import run_outreach_pipeline
from agents.outreach_agent.schema import REVIEW_SHEET_COLUMNS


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


def _sample_scored_payload():
    return {
        "run_at_ist": "2026-12-03T14:44:25+05:30",
        "scored_leads": [
            {
                "company_name": "Alpha SaaS",
                "company_website": "https://alphasaas.example",
                "country": "United States",
                "sector": "B2B SaaS",
                "job_title": "Customer Support Specialist",
                "work_type": "remote",
                "hiring_signals": ["multiple openings"],
                "source_url": "https://alphasaas.example/jobs/1",
                "email": "careers@alphasaas.example",
                "phone": "+1-555-0199",
                "linkedin": "https://linkedin.com/company/alphasaas",
                "instagram": "",
                "total_score": 15,
                "decision": "KEEP",
                "priority": "HIGH",
                "reason": "Strong SaaS SMB scaling support.",
            },
            {
                "company_name": "Midwest Clinic",
                "company_website": "https://midwestclinic.example",
                "country": "US",
                "sector": "Healthcare",
                "job_title": "Medical Biller",
                "work_type": "onsite",
                "hiring_signals": ["reposted"],
                "source_url": "https://midwestclinic.example/careers",
                "email": "",
                "phone": "",
                "linkedin": "https://linkedin.com/company/midwestclinic",
                "instagram": "",
                "total_score": 10,
                "decision": "KEEP",
                "priority": "MEDIUM",
                "reason": "Valid US clinic hiring medical biller.",
            },
            {
                "company_name": "Timmons Group",
                "company_website": "https://www.timmons.com",
                "country": "United States",
                "job_title": "Civil Engineer",
                "source_url": "https://www.timmons.com/careers",
                "total_score": 7,
                "decision": "HOLD",
                "priority": "MONITOR",
                "reason": "Moderate fit, weak trigger.",
            },
            {
                "company_name": "Dewberry",
                "company_website": "https://www.dewberry.com",
                "country": "United States",
                "job_title": "Engineering Professional",
                "source_url": "https://www.dewberry.com/careers",
                "total_score": 4,
                "decision": "REJECT",
                "priority": "-",
                "reason": "Buying Trigger is 0.",
            },
        ],
    }


def test_run_outreach_pipeline_drafts_keep_only_and_deduplicates(tmp_path):
    input_file = tmp_path / "latest_scored_leads.json"
    out_dir = tmp_path / "output"
    logs_dir = tmp_path / "logs"
    input_file.write_text(json.dumps(_sample_scored_payload()), encoding="utf-8")

    draft_body_words = " ".join(
        [
            "Hi team, I noticed your active job post and hiring signal for this role.",
            "At Virtual Employee, we provide dedicated full-time specialists who work in your exact",
            "time zone without local recruiting delays or high agency markups. Whether you are",
            "scaling support queues or streamlining operations, our pre-vetted professionals integrate",
            "directly into your workflows and tools from day one. We handle HR, payroll, and",
            "infrastructure so your core leaders stay focused on growth. Would you be open to a",
            "brief 15-minute chat or seeing 2-3 relevant candidate profiles this week?",
        ]
    )

    drafted_companies = []

    def fake_crew_builder(lead, llm):
        drafted_companies.append(lead["company_name"])
        return _FakeCrew(
            json.dumps(
                {
                    "draft_subject": f"Dedicated {lead['job_title']} support for {lead['company_name']}",
                    "draft_body": draft_body_words,
                    "dm_variant": f"Hi {lead['company_name']} team, saw your {lead['job_title']} post — open to 2-3 vetted remote profiles?",
                    "call_opener": f"Hi, reaching out regarding {lead['company_name']}'s {lead['job_title']} opening.",
                    "quoted_signal": f"Hiring {lead['job_title']}",
                    "notes": "Ready for sales review.",
                }
            )
        )

    def fake_llm_runner(run_fn):
        choice = _FakeChoice(provider="gemini", model_name="gemini/test", llm=object())
        return run_fn(choice), choice

    result = run_outreach_pipeline(
        input_path=input_file,
        output_dir=out_dir,
        logs_dir=logs_dir,
        crew_builder=fake_crew_builder,
        llm_runner=fake_llm_runner,
    )

    assert drafted_companies == ["Alpha SaaS", "Midwest Clinic"]
    assert result["input_count"] == 4
    assert result["eligible_count"] == 2
    assert result["skipped_ineligible_count"] == 2
    assert result["drafted_count"] == 2
    assert result["pending_approval_count"] == 2

    leads = result["outreach_leads"]
    assert leads[0]["recommended_channel"] == "email"
    assert leads[0]["available_channels"] == ["email", "linkedin", "phone"]
    assert leads[0]["approve"] == ""
    assert leads[0]["status"] == "PENDING_HUMAN_APPROVAL"
    assert leads[1]["recommended_channel"] == "linkedin"

    # Check output files and ensure logs stay strictly in logs_dir
    assert (out_dir / "latest_outreach.json").exists()
    assert not list(out_dir.glob("*.log"))
    assert (logs_dir / "last_outreach_raw.txt").exists()
    assert list(logs_dir.glob("outreach_run_*.log"))

    # Verify today_rows.csv (2 drafted rows) and daily_leads.csv (all 4 tiers)
    with (out_dir / "today_rows.csv").open("r", encoding="utf-8-sig", newline="") as handle:
        today_rows = list(csv.DictReader(handle))
    assert len(today_rows) == 2
    assert list(today_rows[0].keys()) == REVIEW_SHEET_COLUMNS
    assert today_rows[0]["tier"] == "KEEP HIGH"
    assert today_rows[0]["status"] == "PENDING_HUMAN_APPROVAL"
    assert today_rows[0]["approve"] == ""

    with (out_dir / "daily_leads.csv").open("r", encoding="utf-8-sig", newline="") as handle:
        daily_rows = list(csv.DictReader(handle))
    assert len(daily_rows) == 4
    statuses = {row["name"]: row["status"] for row in daily_rows}
    assert statuses["Timmons Group"] == "HOLD_MONITOR"
    assert statuses["Dewberry"] == "REJECTED"

    # Second run skips already-drafted URLs via seen_outreach_urls.txt
    drafted_companies.clear()
    second_result = run_outreach_pipeline(
        input_path=input_file,
        output_dir=out_dir,
        logs_dir=logs_dir,
        crew_builder=fake_crew_builder,
        llm_runner=fake_llm_runner,
    )
    assert drafted_companies == []
    assert second_result["skipped_seen_count"] == 2
    assert second_result["drafted_count"] == 0

    # --skip-dedup allows re-drafting
    third_result = run_outreach_pipeline(
        input_path=input_file,
        output_dir=out_dir,
        logs_dir=logs_dir,
        skip_dedup=True,
        crew_builder=fake_crew_builder,
        llm_runner=fake_llm_runner,
    )
    assert third_result["drafted_count"] == 2
